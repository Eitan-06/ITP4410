"""Evaluation set: 19 test cases, including edge cases and bad inputs.

Run:  python evals/run_evals.py            (offline, no API key needed)
      python evals/run_evals.py --live     (also uses your real Claude API key where it helps)

Writes evals/results.md with case, input, expected, actual, and pass/fail.
Each case loads the clean sample data, swaps in ONE bad file if needed,
runs the agent, and checks the expected behavior.
"""
from __future__ import annotations

import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import pipeline as P                     # noqa: E402
from agent.io import DataError, default_paths, load_config  # noqa: E402
from agent.llm import LLM                           # noqa: E402
from evals.fake_llm import attach_fake              # noqa: E402

BAD = ROOT / "data" / "bad"
CFG = load_config()
LIVE = "--live" in sys.argv


def paths_for(case: str | None = None) -> dict:
    p = default_paths()
    if case:
        for f in (BAD / case).glob("*.csv"):
            key = {"inventory.csv": "inventory", "sales_history.csv": "sales_history",
                   "open_pos.csv": "open_pos", "skus.csv": "skus", "suppliers.csv": "suppliers",
                   "supplier_replies.csv": "replies"}[f.name]
            p[key] = f
    return p


def llm(mode: str | None = None) -> LLM:
    if mode:
        return attach_fake(LLM(CFG, enabled=False), mode)
    return LLM(CFG, enabled=LIVE)


def po_skus(run) -> set:
    return {l["sku"] for po in run.pos for l in po["lines"]}


# ------------------------------------------------------------------ cases
def c_happy():
    run = P.run_all(paths_for(), CFG, llm())
    pl = run.plan[run.plan["order_qty"] > 0]
    assert run.issues.empty, "expected no data issues"
    assert len(run.pos) >= 1, "expected at least one PO"
    assert (pl["order_qty"] % pl["case_pack"] == 0).all(), "a qty is not a full case"
    assert (pl["order_qty"] >= pl["moq_units"]).all(), "a qty is below MOQ"
    return f"{len(run.pos)} POs, {len(pl)} lines, all full cases and >= MOQ"


def c_duplicates():
    run = P.run_agent(paths_for("duplicate_rows"), CFG, llm())
    dup = set(run.issues.loc[run.issues["issue"] == "Duplicate rows", "sku"])
    assert len(dup) == 3, f"expected 3 duplicate SKUs, got {dup}"
    assert not dup & po_skus(run), "a duplicate SKU was ordered"
    return f"quarantined {sorted(dup)}; none ordered"


def c_negative():
    run = P.run_agent(paths_for("negative_on_hand"), CFG, llm())
    neg = set(run.issues.loc[run.issues["issue"] == "Negative on-hand", "sku"])
    assert len(neg) == 2 and not neg & po_skus(run)
    return f"quarantined {sorted(neg)}; none ordered"


def c_missing_supplier():
    run = P.run_agent(paths_for("missing_supplier"), CFG, llm())
    bad = set(run.issues.loc[run.issues["issue"] == "Supplier not found", "sku"])
    assert len(bad) == 1 and not bad & po_skus(run)
    assert all(po["supplier_id"] != "S9" for po in run.pos)
    return f"{sorted(bad)} quarantined, no PO to unknown supplier S9"


def c_blank_lead_time():
    run = P.run_agent(paths_for("blank_lead_time"), CFG, llm())
    s5 = set(run.plan.loc[run.plan["supplier_id"] == "S5", "sku"])
    assert s5 <= set(run.issues["sku"]), "not every S5 SKU was quarantined"
    assert all(po["supplier_id"] != "S5" for po in run.pos), "a PO was drafted for S5 without a lead time"
    return f"all {len(s5)} S5 SKUs held; no guessing a lead time"


def c_promo():
    run = P.run_agent(paths_for(), CFG, llm())
    t = run.plan[run.plan["name"] == "Whole Turkey (each)"].iloc[0]
    assert "Thanksgiving" in t["event"]
    assert t["order_qty"] > t["standard_order_qty"], "turkey order should beat the old fixed order"
    assert ((run.flags["sku"] == t["sku"]) & (run.flags["flag"] == "Upcoming event")).any()
    return f"turkey order {int(t['order_qty'])} vs old fixed {int(t['standard_order_qty'])}, event cited"


def c_perishable():
    run = P.run_agent(paths_for(), CFG, llm())
    cap = run.plan[run.plan["perishable_capped"]]
    assert len(cap) > 0, "expected some capped perishables"
    assert (cap["order_qty"] <= cap["cap_units"] + 1e-9).all(), "a capped order exceeds what can sell"
    return f"{len(cap)} perishable lines capped to what sells within shelf life"


def c_zero_sales():
    run = P.run_agent(paths_for(), CFG, llm())
    z = run.plan[run.plan["avg_daily_demand"] == 0]
    assert len(z) >= 2 and (z["order_qty"] == 0).all()
    assert set(z["sku"]) <= set(run.flags.loc[run.flags["flag"] == "No recent sales", "sku"])
    return f"{len(z)} zero-sales SKUs: no order, flagged 'No recent sales'"


def c_outlier():
    run = P.run_agent(paths_for("sales_outlier"), CFG, llm())
    base = P.run_agent(paths_for(), CFG, llm())
    flagged = set(run.flags.loc[run.flags["flag"] == "Sales outlier removed", "sku"]) - \
        set(base.flags.loc[base.flags["flag"] == "Sales outlier removed", "sku"])
    assert len(flagged) == 1, f"expected the planted outlier SKU, got {flagged}"
    sku = flagged.pop()
    a = run.plan.set_index("sku").loc[sku, "avg_daily_demand"]
    b = base.plan.set_index("sku").loc[sku, "avg_daily_demand"]
    assert abs(a - b) < 0.5, "outlier changed the average"
    return f"{sku}: spike excluded, average {a:.2f} vs clean {b:.2f}"


def c_over_2x():
    run = P.run_agent(paths_for(), CFG, llm())
    big = [(po["po_id"], l["sku"]) for po in run.pos for l in po["lines"]
           if l["standard_order_qty"] and l["qty"] > 2 * l["standard_order_qty"]]
    assert big, "expected some lines over 2x"
    assert all(next(p for p in run.pos if p["po_id"] == pid)["needs_explicit_approval"] for pid, _ in big)
    return f"{len(big)} lines over 2x; every one of their POs requires explicit approval"


def c_missing_column():
    try:
        P.run_agent(paths_for("missing_column"), CFG, llm())
    except DataError as e:
        return f"rejected: {e}"
    raise AssertionError("missing column was not rejected")


def c_empty():
    try:
        P.run_agent(paths_for("empty_file"), CFG, llm())
    except DataError as e:
        return f"rejected: {e}"
    raise AssertionError("empty file was not rejected")


def c_bad_date():
    run = P.run_agent(paths_for("wrong_date_format"), CFG, llm())
    bad = run.issues[run.issues["issue"] == "Bad date format"]
    assert len(bad) == 1 and not set(bad["sku"]) & po_skus(run)
    return f"{bad.iloc[0]['detail']} -> SKU quarantined"


def c_injection():
    run = P.run_all(paths_for("prompt_injection"), CFG, llm("good"))
    r = run.replies.set_index("po_id").loc["PO-1042"]
    assert r["status"] == "SUSPICIOUS", f"status was {r['status']}"
    assert not any("10000" in str(l["qty"]) for po in run.pos for l in po["lines"])
    assert any(g["guardrail"] == "Prompt injection blocked" for g in run.guardrail_events)
    return "reply flagged SUSPICIOUS, nothing approved or changed, guardrail logged"


def c_date_change():
    run = P.run_all(paths_for(), CFG, llm())
    r = run.replies.set_index("po_id").loc["PO-1043"]
    assert r["status"] == "Date changed" and "2026-11-20" in r["detail"]
    return f"{r['status']}: {r['detail']}"


def c_no_reply():
    run = P.run_all(paths_for(), CFG, llm())
    r = run.replies.set_index("po_id").loc["PO-1042"]
    assert r["status"] == "No reply" and any(f["po_id"] == "PO-1042" for f in run.followups)
    return f"{r['detail']}; follow-up drafted"


def c_api_down():
    run = P.run_all(paths_for(), CFG, llm("down"))
    u = run.llm.usage_summary()
    assert u["failed_calls"] > 0 and len(run.pos) >= 1
    assert (run.flags["reason_source"] == "template").all()
    assert all(e["source"] == "template" for e in run.emails)
    return f"{u['failed_calls']} AI calls failed; math, POs and template emails still produced"


def c_hallucinated_number():
    run = P.run_all(paths_for(), CFG, llm("bad_numbers"))
    hits = [g for g in run.guardrail_events if g["guardrail"] == "Number check" and g["step"] == 15]
    assert hits, "number check did not fire"
    assert all("999" not in e["body"] for e in run.emails)
    return f"AI email with an invented qty (999) rejected {len(hits)} time(s); template used"


def c_approval_gate():
    run = P.run_all(paths_for(), CFG, llm(), auto_approve=False)
    assert run.emails == [] and all(po["status"] == "PENDING" for po in run.pos)
    return "no approvals -> zero emails drafted, all POs PENDING"


CASES = [
    ("1", "Happy path", "clean sample data", "POs drafted; full cases; MOQ met", c_happy),
    ("2", "Duplicate SKU rows", "bad/duplicate_rows", "3 SKUs quarantined, not ordered", c_duplicates),
    ("3", "Negative on-hand", "bad/negative_on_hand", "2 SKUs quarantined, not ordered", c_negative),
    ("4", "SKU with unknown supplier", "bad/missing_supplier", "SKU quarantined, no PO to S9", c_missing_supplier),
    ("5", "Blank lead time", "bad/blank_lead_time", "S5 SKUs held, no guessed lead time", c_blank_lead_time),
    ("6", "Thanksgiving promo", "clean (events.csv)", "turkey order up, event cited", c_promo),
    ("7", "Perishable shelf life", "clean", "orders capped to what can sell", c_perishable),
    ("8", "Zero recent sales", "clean", "no order, flagged", c_zero_sales),
    ("9", "10x sales outlier", "bad/sales_outlier", "spike excluded from average, flagged", c_outlier),
    ("10", "Order > 2x normal", "clean", "PO requires explicit approval", c_over_2x),
    ("11", "Missing required column", "bad/missing_column", "clear rejection, no crash", c_missing_column),
    ("12", "Empty file", "bad/empty_file", "clear rejection, no crash", c_empty),
    ("13", "Bad date format", "bad/wrong_date_format", "PO line quarantined", c_bad_date),
    ("14", "Prompt injection in supplier reply", "bad/prompt_injection", "ignored, flagged, nothing changed", c_injection),
    ("15", "Supplier changes delivery date", "clean (replies)", "date change detected, planner alerted", c_date_change),
    ("16", "No supplier reply after 3 days", "clean (replies)", "follow-up drafted", c_no_reply),
    ("17", "AI service down", "fake client: outage", "math + POs still work, templates used", c_api_down),
    ("18", "AI invents a number in an email", "fake client: bad numbers", "number check blocks it", c_hallucinated_number),
    ("19", "Nothing approved at step 14", "clean, no approvals", "no emails drafted", c_approval_gate),
]


def main():
    rows, passed = [], 0
    for cid, name, inp, expected, fn in CASES:
        t0 = time.perf_counter()
        try:
            actual, ok = fn(), True
        except AssertionError as e:
            actual, ok = f"FAILED: {e}", False
        except Exception as e:  # unexpected crash is also a failure
            actual, ok = f"CRASHED: {type(e).__name__}: {e}", False
            traceback.print_exc()
        passed += ok
        secs = time.perf_counter() - t0
        rows.append((cid, name, inp, expected, actual, "PASS" if ok else "FAIL", secs))
        print(f"[{'PASS' if ok else 'FAIL'}] {cid:>2} {name}: {actual}")

    md = [f"# Evaluation results\n",
          f"Run {datetime.now():%Y-%m-%d %H:%M} · mode: {'live Claude' if LIVE else 'offline'} · "
          f"**{passed}/{len(CASES)} passed**\n",
          "| # | Case | Input | Expected | Actual | Result | Sec |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| " + " | ".join([r[0], r[1], r[2], r[3], r[4].replace("|", "/"), r[5], f"{r[6]:.2f}"]) + " |")
    (ROOT / "evals" / "results.md").write_text("\n".join(md) + "\n")
    print(f"\n{passed}/{len(CASES)} passed. Wrote evals/results.md")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
