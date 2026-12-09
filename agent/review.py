"""Step 14 assist: an AI reviewer that double-checks each draft PO before the planner decides.

For every PO the reviewer gets a fact sheet (each line's stock, demand, event, flags,
recommendations and last-cycle result) and returns a recommendation:
approve / approve_with_changes / hold / reject, with reasons and suggested line changes.

The AI only RECOMMENDS. The planner still approves (guardrail #3). Its output is checked:
- decision and confidence must be from a fixed list
- suggested quantities must be for a SKU on this PO, are rounded up to full cases and the MOQ,
  may not exceed the perishable cap, and may not be wildly larger than the calculated order
- every number in its text must exist in the fact sheet (guardrail #5)
If the AI is off, fails, or fails the checks, a rule-based review is used instead (guardrail #8).
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import checks
from .llm import prompt

DECISIONS = {"approve", "approve_with_changes", "hold", "reject"}
CONFIDENCE = {"high", "medium", "low"}
MAX_UP_MULTIPLE = 1.5   # the AI may raise a line to at most 1.5x the calculated qty (or 1 case)
RISK_FLAGS = {"Out of stock", "Stockout before next delivery"}

# Structured output schema: the API guarantees the reply is JSON in exactly this shape.
REVIEW_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["decision", "confidence", "summary", "risks", "line_changes"],
    "properties": {
        "decision": {"type": "string", "enum": sorted(DECISIONS)},
        "confidence": {"type": "string", "enum": sorted(CONFIDENCE)},
        "summary": {"type": "string"},
        "risks": {"type": "array", "items": {"type": "string"}},
        "line_changes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["sku", "suggested_qty", "reason"],
            "properties": {"sku": {"type": "string"}, "suggested_qty": {"type": "integer"},
                           "reason": {"type": "string"}}}},
    },
}


# ------------------------------------------------------------------ fact sheet
def _lines(po: dict, overrides: dict | None) -> list[dict]:
    out = []
    for l in po["lines"]:
        l = dict(l)
        if overrides and l["sku"] in overrides:
            l["qty"] = int(overrides[l["sku"]])
            l["line_value"] = round(l["qty"] * l["unit_cost"], 2)
        out.append(l)
    return out


def po_facts(run, po: dict, overrides: dict | None = None) -> tuple[str, list[dict]]:
    """Plain-text fact sheet for one PO, plus the per-line context used for validation."""
    plan = run.plan.set_index("sku")
    flags = run.flags.groupby("sku")["flag"].apply(list).to_dict() if len(run.flags) else {}
    recs = (run.exceptions.groupby("sku")["recommendation"].apply(list).to_dict()
            if len(run.exceptions) else {})
    last = run.data.tables["last_cycle"].set_index("sku") if "last_cycle" in run.data.tables else pd.DataFrame()
    sup = run.data.tables["suppliers"].set_index("supplier_id")
    g = run.cfg["guardrails"]
    lines = _lines(po, overrides)
    total = round(sum(l["line_value"] for l in lines), 2)
    min_val = sup.loc[po["supplier_id"], "min_order_value"] if po["supplier_id"] in sup.index else "n/a"
    lead = sup.loc[po["supplier_id"], "lead_time_days"] if po["supplier_id"] in sup.index else "n/a"

    ctx, rows = [], []
    for l in lines:
        p = plan.loc[l["sku"]] if l["sku"] in plan.index else None
        avg = float(p["avg_daily_demand"]) if p is not None else 0.0
        on_hand = int(float(p["on_hand"])) if p is not None else 0
        on_order = int(float(p["on_order"])) if p is not None else 0
        cover_now = round((on_hand + on_order) / avg, 1) if avg > 0 else None
        cover_after = round((on_hand + on_order + l["qty"]) / avg, 1) if avg > 0 else None
        cap = p["cap_units"] if p is not None else float("nan")
        moq = int(float(p["moq_units"])) if p is not None else l["case_pack"]
        line_flags = sorted(set(flags.get(l["sku"], [])) | set(l.get("flags", [])))
        lc = last.loc[l["sku"]] if l["sku"] in last.index else None
        parts = [
            f"- {l['sku']} | {l['name']} | order {l['qty']} (case pack {l['case_pack']}, MOQ {moq}, "
            f"usual order {l['standard_order_qty']}) | ${l['unit_cost']:.2f} each, line ${l['line_value']:,.2f}",
            f"  on hand {on_hand}, on order {on_order}, avg daily demand {avg:.1f}"
            + (f", forecast demand through next cycle incl. events {float(p['lead_time_demand']) + float(p['review_demand']):.0f}"
               f", target stock {float(p['target_stock']):.0f}" if p is not None else ""),
            f"  days of cover now {cover_now if cover_now is not None else 'n/a'}, "
            f"after this order {cover_after if cover_after is not None else 'n/a'}",
        ]
        if p is not None and str(p.get("event", "")).strip():
            parts.append(f"  event: {p['event']}")
        if p is not None and int(float(p["shelf_life_days"])) <= run.cfg["planning"]["perishable_shelf_life_days"]:
            parts.append(f"  perishable: shelf life {int(float(p['shelf_life_days']))} days"
                         + (f", most that can sell in time {int(cap)}" if not pd.isna(cap) else ""))
        if line_flags:
            parts.append("  flags: " + "; ".join(line_flags))
        if recs.get(l["sku"]):
            parts.append("  recommendations: " + "; ".join(recs[l["sku"]]))
        if lc is not None:
            parts.append(f"  last cycle: ordered {lc['ordered_qty']}, sold {lc['units_sold']}, "
                         f"stockout days {lc['stockout_days']}, lost units {lc['lost_sales_units']}, "
                         f"ending on hand {lc['ending_on_hand']}")
        rows.append("\n".join(parts))
        ctx.append({**l, "moq": moq, "cap": None if pd.isna(cap) else float(cap),
                    "flags_all": line_flags, "event": str(p.get("event", "")).strip() if p is not None else "",
                    "on_hand": on_hand, "avg": avg})

    n_risk = sum(bool(RISK_FLAGS & set(c["flags_all"])) for c in ctx)
    n_big = sum(c["standard_order_qty"] and c["qty"] > g["max_multiple_of_normal"] * c["standard_order_qty"]
                for c in ctx)
    header = (f"PO {po['po_id']} to {po['supplier_name']} (supplier {po['supplier_id']})\n"
              f"Requested delivery {po['requested_delivery']}, lead time {lead} days\n"
              f"PO total ${total:,.2f}; approval limit ${g['po_value_limit']:,.2f}; "
              f"supplier minimum order ${float(min_val):,.2f}\n" if min_val != "n/a" else
              f"PO {po['po_id']} to {po['supplier_name']}\nPO total ${total:,.2f}\n")
    header += (f"Lines: {len(ctx)}; lines at stockout risk: {n_risk}; "
               f"lines over {g['max_multiple_of_normal']:g}x the usual order: {n_big}\n")
    if po.get("flags"):
        header += "PO flags: " + "; ".join(po["flags"]) + "\n"
    return header + "\nLines:\n" + "\n".join(rows), ctx


# ------------------------------------------------------------------ validation
def _fit_qty(q: int, c: dict) -> int:
    """Round a suggested qty up to full cases and the MOQ, then cap for shelf life."""
    if q <= 0:
        return 0
    cp = max(int(c["case_pack"]), 1)
    q = int(math.ceil(q / cp) * cp)
    if q < c["moq"]:
        q = int(math.ceil(c["moq"] / cp) * cp)
    if c["cap"] is not None and q > c["cap"]:
        q = int(math.floor(c["cap"] / cp) * cp)
    return q


def validate(run, po: dict, raw: dict, ctx: list[dict], facts: str) -> tuple[dict | None, list[str]]:
    """Check an AI review. Returns (clean review or None, list of problems)."""
    problems = []
    if not isinstance(raw, dict):
        return None, ["not a JSON object"]
    decision = str(raw.get("decision", "")).strip().lower()
    if decision not in DECISIONS:
        return None, [f"unknown decision '{decision}'"]
    conf = str(raw.get("confidence", "medium")).strip().lower()
    conf = conf if conf in CONFIDENCE else "medium"
    by_sku = {c["sku"]: c for c in ctx}
    changes = []
    for ch in raw.get("line_changes") or []:
        try:
            sku, q = str(ch.get("sku", "")).strip(), int(float(ch.get("suggested_qty")))
        except (TypeError, ValueError, AttributeError):
            problems.append("a line change had no usable quantity")
            continue
        c = by_sku.get(sku)
        if c is None:
            problems.append(f"{sku} is not on this PO")
            continue
        upper = max(c["qty"] * MAX_UP_MULTIPLE, c["qty"] + c["case_pack"])
        if q < 0 or q > upper:
            problems.append(f"{sku}: suggested {q} is outside the allowed range 0-{int(upper)}")
            continue
        fitted = _fit_qty(q, c)
        if fitted == c["qty"]:
            continue
        changes.append({"sku": sku, "name": c["name"], "current_qty": c["qty"], "suggested_qty": fitted,
                        "reason": str(ch.get("reason", "")).strip()[:240],
                        "rounded": fitted != q})
    if decision == "approve_with_changes" and not changes:
        decision = "approve"
    if changes and decision == "approve":
        decision = "approve_with_changes"
    summary = str(raw.get("summary", "")).strip()[:500]
    risks = [str(r).strip()[:200] for r in (raw.get("risks") or []) if str(r).strip()][:3]
    allowed = checks.numbers_in(facts) | {str(ch["suggested_qty"]) for ch in changes} \
        | {str(ch.get("suggested_qty")) for ch in raw.get("line_changes") or [] if isinstance(ch, dict)}
    text = " ".join([summary, *risks, *(c["reason"] for c in changes)])
    bad = checks.number_check(text, allowed)
    if bad:
        return None, problems + [f"used numbers not in the data {bad}"]
    if not summary:
        return None, problems + ["no summary"]
    return {"decision": decision, "confidence": conf, "summary": summary, "risks": risks,
            "changes": changes, "source": "AI", "problems": problems}, problems


# ------------------------------------------------------------------ rules fallback
def rules_review(run, po: dict, ctx: list[dict], facts: str) -> dict:
    g = run.cfg["guardrails"]
    total = round(sum(c["line_value"] for c in ctx), 2)
    risk = [c for c in ctx if RISK_FLAGS & set(c["flags_all"])]
    big = [c for c in ctx if c["standard_order_qty"] and c["qty"] > g["max_multiple_of_normal"] * c["standard_order_qty"]]
    unexplained = [c for c in big if not c["event"] and not (RISK_FLAGS & set(c["flags_all"]))]
    changes = []
    for c in unexplained:
        q = _fit_qty(int(g["max_multiple_of_normal"] * c["standard_order_qty"]), c)
        if q < c["qty"]:
            changes.append({"sku": c["sku"], "name": c["name"], "current_qty": c["qty"], "suggested_qty": q,
                            "reason": f"More than {g['max_multiple_of_normal']:g}x the usual order with no event "
                                      "or stockout risk to explain it.", "rounded": False})
    sup = run.data.tables["suppliers"].set_index("supplier_id")
    min_val = float(sup.loc[po["supplier_id"], "min_order_value"]) if po["supplier_id"] in sup.index else 0.0
    risks = []
    if risk:
        risks.append(f"{len(risk)} item(s) on this order are at stockout risk: "
                     + ", ".join(c["name"] for c in risk[:3]) + ("…" if len(risk) > 3 else ""))
    explained = [c for c in big if c["event"]]
    if explained:
        risks.append("Large lines are driven by events: " + ", ".join(sorted({c["event"] for c in explained}))[:180])
    capped = [c for c in ctx if "Capped for shelf life" in c["flags_all"]]
    if capped:
        risks.append(f"{len(capped)} perishable line(s) were capped to what can sell before spoiling.")
    if min_val and total < min_val:
        decision, conf = "hold", "high"
        summary = (f"Total ${total:,.2f} is below the supplier minimum of ${min_val:,.2f}. "
                   "Add items or combine with next week's order.")
    elif changes:
        decision, conf = "approve_with_changes", "medium"
        summary = "Approve after trimming the line(s) that are well above the usual order without a clear reason."
    else:
        decision, conf = "approve", "high" if total <= g["po_value_limit"] else "medium"
        summary = ("Quantities line up with demand, events and stock on hand."
                   + (f" The total is over the ${g['po_value_limit']:,.0f} limit, explained by the "
                      "event and stockout lines above." if total > g["po_value_limit"] else ""))
    return {"decision": decision, "confidence": conf, "summary": summary, "risks": risks[:3],
            "changes": changes, "source": "Rules", "problems": []}


# ------------------------------------------------------------------ entry points
def review_po(run, po: dict, overrides: dict | None = None) -> dict:
    """Review one PO (optionally with the planner's edited quantities)."""
    t0 = time.perf_counter()
    facts, ctx = po_facts(run, po, overrides)
    result, note = None, ""
    if run.llm.available:
        for attempt in range(1 + run.cfg["llm"]["max_retries"]):
            raw = run.llm.json(prompt("po_review", facts=facts), purpose="step 14 AI order review", step=14,
                               schema=REVIEW_SCHEMA, effort=run.cfg["llm"].get("review_effort", "medium"),
                               model=run.llm.review_model)
            if raw is None:
                note = "AI did not respond"
                break
            result, problems = validate(run, po, raw, ctx, facts)
            for pr in problems:
                run.guard(14, "AI review check", f"{po['po_id']}: {pr}")
            if result:
                break
            note = "AI review failed the checks"
    if result is None:
        result = rules_review(run, po, ctx, facts)
        if run.llm.available:
            result["note"] = note + "; rule-based review shown instead"
            run.guard(14, "AI review fallback", f"{po['po_id']}: {note}; rules used")
    result["po_id"] = po["po_id"]
    result["reviewed_qty"] = {c["sku"]: c["qty"] for c in ctx}
    run.log_tool("review_purchase_order", {"po_id": po["po_id"], "edited": bool(overrides)},
                 {k: result[k] for k in ("decision", "confidence", "source")} | {"changes": len(result["changes"])},
                 time.perf_counter() - t0)
    return result


def review_all(run, max_workers: int = 5) -> dict:
    """Review every draft PO (in parallel when the AI is on). Stored on run.reviews."""
    t0 = time.perf_counter()
    workers = max_workers if run.llm.available else 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda po: review_po(run, po), run.pos))
    run.reviews = {r["po_id"]: r for r in results}
    run.time_step(14, time.perf_counter() - t0, actor="agent")
    return run.reviews
