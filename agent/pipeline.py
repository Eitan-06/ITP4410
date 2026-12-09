"""Orchestration: runs steps 1-17 in a fixed order and times every step.

Why a fixed pipeline instead of letting the LLM decide what to do next?
A reorder cycle is the same 17 steps every week. A fixed order is
predictable, testable, and cheap. The LLM is called only at the points that
need language or judgment (steps 9, 12, 15, 16, 17 and the planner chat).

Execution order note: step 10 (data checks) runs right after the files are
loaded, BEFORE any math, so bad rows never reach the calculations. It keeps
its number (10) everywhere so it lines up with the process map.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from . import calc, checks
from .io import InputData, load_inputs, read_table
from .llm import LLM, prompt

ROOT = Path(__file__).resolve().parent.parent

STEPS = {  # number: (short name, tag, who in the future state)
    1: ("Read current inventory and sales", "Read", "Agent"),
    2: ("Read sales history", "Read", "Agent"),
    3: ("Read open POs and incoming shipments", "Read", "Agent"),
    4: ("Look up supplier lead time, MOQ, case pack, cost", "Lookup", "Agent"),
    5: ("Check events calendar (planner adds promos)", "Lookup", "Agent and Human"),
    6: ("Join all data (replaces VLOOKUP)", "Do", "Agent"),
    7: ("Forecast demand and weeks of supply", "Do", "Agent"),
    8: ("Calculate reorder point", "Do", "Agent"),
    9: ("Flag risky and out-of-stock items", "Judge", "Agent flags for review"),
    10: ("Check suspicious data", "Control", "Agent flags for review"),
    11: ("Decide order quantity", "Do", "Agent"),
    12: ("Recommend exceptions", "Judge", "Agent (recommends)"),
    13: ("Draft purchase orders", "Do", "Agent (draft only)"),
    14: ("Review and approve POs", "Judge", "Human"),
    15: ("Draft supplier emails", "Do", "Agent (draft only)"),
    16: ("Track confirmations and follow up", "Do", "Agent"),
    17: ("Review last cycle", "Control", "Agent reports, human decides"),
}
TAG_COLORS = {"Read": "#378ADD", "Lookup": "#7F77DD", "Do": "#1D9E75", "Judge": "#EF9F27", "Control": "#D85A30"}


@dataclass
class Run:
    cfg: dict
    llm: LLM
    today: date
    data: InputData | None = None
    issues: pd.DataFrame | None = None
    plan: pd.DataFrame | None = None
    flags: pd.DataFrame | None = None
    exceptions: pd.DataFrame | None = None
    pos: list = field(default_factory=list)
    emails: list = field(default_factory=list)
    replies: pd.DataFrame | None = None
    followups: list = field(default_factory=list)
    review: dict | None = None
    review_summary: str = ""
    reviews: dict = field(default_factory=dict)   # step 14 AI order review, po_id -> review
    timings: list = field(default_factory=list)
    tool_log: list = field(default_factory=list)
    guardrail_events: list = field(default_factory=list)
    done: set = field(default_factory=set)
    started_at: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d-%H%M%S"))

    # ------------------------------------------------------------ logging
    def time_step(self, step: int, seconds: float, actor: str = "agent"):
        self.timings.append({"step": step, "name": STEPS[step][0], "tag": STEPS[step][1],
                             "actor": actor, "seconds": round(seconds, 3)})
        self.done.add(step)

    def log_tool(self, name, args, result, seconds, source="pipeline"):
        summary = json.dumps(result, default=str)
        self.tool_log.append({"source": source, "tool": name, "args": args,
                              "result": summary[:400] + ("..." if len(summary) > 400 else ""),
                              "seconds": round(seconds, 3)})

    def guard(self, step: int, rule: str, detail: str):
        self.guardrail_events.append({"step": step, "guardrail": rule, "detail": detail})


class _Timer:
    def __init__(self, run: Run, step: int, tool: str | None = None, args: dict | None = None):
        self.run, self.step, self.tool, self.args = run, step, tool, args or {}

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t
        if exc[0] is None:
            self.run.time_step(self.step, dt)
            if self.tool:
                self.run.log_tool(self.tool, self.args, getattr(self, "result", "ok"), dt)
        return False


# ======================================================================= 1-13
def run_agent(paths: dict, cfg: dict, llm: LLM, extra_events: pd.DataFrame | None = None) -> Run:
    """Run steps 1-13 (everything before the human approval gate)."""
    today = cfg["today"] if isinstance(cfg["today"], date) else date.fromisoformat(str(cfg["today"]))
    run = Run(cfg=cfg, llm=llm, today=today, data=InputData())
    t = run.data.tables

    def read(key):
        t[key] = read_table(key, paths[key])
        run.data.sources[key] = str(getattr(paths[key], "name", paths[key]))
        return {"rows": len(t[key])}

    with _Timer(run, 1, "read_inventory_file") as tm:
        tm.result = read("inventory")
    with _Timer(run, 2, "read_sales_history_file") as tm:
        tm.result = read("sales_history")
    with _Timer(run, 3, "read_open_pos_file") as tm:
        tm.result = read("open_pos")
    with _Timer(run, 4, "lookup_supplier_terms") as tm:
        tm.result = {"skus": read("skus")["rows"], "suppliers": read("suppliers")["rows"]}
    with _Timer(run, 5, "read_events_calendar") as tm:
        read("events")
        if extra_events is not None and len(extra_events):
            t["events"] = pd.concat([t["events"], extra_events.astype(str)], ignore_index=True)
        tm.result = {"events": len(t["events"]),
                     "added_by_planner": 0 if extra_events is None else len(extra_events)}
    read("last_cycle")   # used in step 17
    read("replies")      # used in step 16

    # Step 10 runs before the math so bad rows never reach it.
    with _Timer(run, 10, "data_quality_checks") as tm:
        run.issues = checks.data_quality_issues(t)
        quarantined = set(run.issues["sku"])
        tm.result = {"issues": len(run.issues), "quarantined_skus": len(quarantined)}
    for _, i in run.issues.iterrows():
        run.guard(10, "Quarantine bad data", f"{i['sku']}: {i['issue']} ({i['detail']})")

    p = cfg["planning"]
    with _Timer(run, 6, "join_all_data") as tm:
        master = calc.build_master(t, quarantined)
        tm.result = {"rows": len(master)}
    with _Timer(run, 7, "forecast_demand") as tm:
        mat = calc.daily_matrix(t["sales_history"], today, int(p["demand_window_days"]))
        stats = calc.demand_stats(mat, float(p["outlier_sigma"]))
        lift, event_names = calc.lift_table(t["events"], master, today, horizon=60)
        tm.result = {"skus_with_sales": len(stats), "skus_with_events": len(event_names)}
    with _Timer(run, 8, "calculate_reorder_points") as tm:
        plan = calc.compute_plan(master, stats, lift, event_names, cfg)
        tm.result = {"below_reorder_point": int((plan["position"] < plan["reorder_point"]).sum())}
    with _Timer(run, 11, "calculate_order_quantities") as tm:
        run.plan = calc.order_quantities(plan, cfg)
        tm.result = {"lines_to_order": int((run.plan["order_qty"] > 0).sum()),
                     "capped_for_shelf_life": int(run.plan["perishable_capped"].sum())}
    for _, r in run.plan[run.plan["perishable_capped"]].iterrows():
        run.guard(11, "Perishable cap", f"{r['sku']} {r['name']} capped to {int(r['order_qty'])}")

    with _Timer(run, 9, "flag_risks") as tm:
        run.flags = calc.risk_flags(run.plan, cfg)
        _add_reasons(run, run.flags, "flag_reasons", "flag", step=9)
        tm.result = {"flags": len(run.flags)}
    with _Timer(run, 12, "recommend_exceptions") as tm:
        run.exceptions = calc.exception_candidates(run.plan, t, cfg)
        _add_reasons(run, run.exceptions, "exceptions", "recommendation", step=12)
        tm.result = {"recommendations": len(run.exceptions)}
    with _Timer(run, 13, "draft_purchase_orders") as tm:
        run.pos = calc.draft_pos(run.plan, cfg, today)
        tm.result = {"draft_pos": len(run.pos), "need_explicit_approval":
                     sum(po["needs_explicit_approval"] for po in run.pos)}
    for po in run.pos:
        for f in po["flags"]:
            run.guard(13, "Needs explicit approval", f"{po['po_id']}: {f}")
    return run


def _add_reasons(run: Run, df: pd.DataFrame, prompt_name: str, label_col: str, step: int):
    """Ask the LLM for one plain-English sentence per row; check its numbers; else use a template."""
    df["reason_source"] = "template"
    df["reason"] = df[label_col] + ": " + df["facts"] + "."
    if df.empty or not run.llm.available:
        return
    items = [{"id": str(i), "item": f"{r['sku']} {r['name']}", label_col: r[label_col], "facts": r["facts"]}
             for i, r in df.head(60).iterrows()]
    out = run.llm.json(prompt(prompt_name, items=json.dumps(items, indent=1),
                              business_type=run.cfg.get("business_type", "retail store")), purpose=f"step {step} reasons", effort="low",
                       step=step)
    if not out:
        return
    for i, r in df.head(60).iterrows():
        text = str(out.get(str(i), "")).strip()
        if not text:
            continue
        bad = checks.number_check(text, checks.numbers_in(r["facts"]))
        if bad:
            run.guard(step, "Number check", f"{r['sku']}: LLM reason used numbers not in the data {bad}; "
                                            "template used instead")
            continue
        df.at[i, "reason"] = text
        df.at[i, "reason_source"] = "AI"


# ======================================================================= 14
def approve(run: Run, decisions: dict, human_seconds: float):
    """Step 14 (human gate). decisions: po_id -> {"action": approve|reject, "edits": {sku: qty}}."""
    for po in run.pos:
        d = decisions.get(po["po_id"], {"action": "pending"})
        for line in po["lines"]:
            new = d.get("edits", {}).get(line["sku"])
            if new is not None and int(new) != line["qty"]:
                if int(new) % line["case_pack"]:
                    run.guard(14, "Case pack warning",
                              f"{po['po_id']} {line['sku']}: planner set {int(new)}, not a full case of {line['case_pack']}")
                line["planner_changed_from"] = line["qty"]
                line["qty"] = int(new)
                line["line_value"] = round(line["qty"] * line["unit_cost"], 2)
        po["lines"] = [l for l in po["lines"] if l["qty"] > 0]
        po["total_value"] = round(sum(l["line_value"] for l in po["lines"]), 2)
        po["status"] = {"approve": "APPROVED", "reject": "REJECTED"}.get(d["action"], "PENDING")
    run.time_step(14, human_seconds, actor="human")


# ======================================================================= 15
def draft_emails(run: Run, out_dir: Path | None = None) -> list[dict]:
    """Step 15: email drafts for APPROVED POs only. Nothing is ever sent."""
    t0 = time.perf_counter()
    store = run.cfg["store_name"]
    run.emails = []
    approved = []
    for po in run.pos:
        if po["status"] != "APPROVED":
            run.guard(15, "Approval gate", f"{po['po_id']} is {po['status']}; no email drafted")
        else:
            approved.append(po)

    def draft(po):
        lines_txt = "\n".join(f"  {l['sku']}  {l['name']}  qty {l['qty']}  @ ${l['unit_cost']:.2f}"
                              for l in po["lines"])
        allowed = checks.allowed_numbers(po["po_id"], po["requested_delivery"], po["total_value"],
                                         f"{po['total_value']:,.2f}", lines_txt)
        body, source = None, "template"
        for attempt in range(1 + run.cfg["llm"]["max_retries"]):
            text = run.llm.text(prompt("email", store_name=store, supplier_name=po["supplier_name"],
                                       po_id=po["po_id"], requested_delivery=po["requested_delivery"],
                                       lines=lines_txt, total_value=f"{po['total_value']:,.2f}"),
                                purpose="step 15 email", step=15, effort="low")
            if text is None:
                break
            bad = checks.number_check(text, allowed)
            if not bad:
                body, source = text, "AI"
                break
            run.guard(15, "Number check", f"{po['po_id']} email attempt {attempt + 1} had numbers "
                                          f"not in the PO {bad}; regenerating" if attempt == 0 else
                      f"{po['po_id']} still failed; template used")
        if body is None:
            body = (f"Subject: Purchase order {po['po_id']} from {store}\n\n"
                    f"Hello {po['supplier_name']},\n\nPlease see our purchase order {po['po_id']} below "
                    f"and confirm the quantities and the delivery date of {po['requested_delivery']}.\n\n"
                    f"{lines_txt}\n\n  PO total: ${po['total_value']:,.2f}\n\n"
                    f"Thank you,\nSupply Planner, {store}")
        return {"po_id": po["po_id"], "to": po["supplier_email"], "body": body,
                "source": source, "status": "DRAFT (not sent)"}

    # all emails are written at the same time (one AI call each), in PO order
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(approved)))) as ex:
        run.emails = list(ex.map(draft, approved))
    if out_dir:
        d = out_dir / "emails"
        d.mkdir(parents=True, exist_ok=True)
        for e in run.emails:
            (d / f"{e['po_id']}.txt").write_text(f"To: {e['to']}\nStatus: {e['status']}\n\n{e['body']}\n")
    run.time_step(15, time.perf_counter() - t0)
    run.log_tool("draft_supplier_emails", {}, {"drafts": len(run.emails)}, time.perf_counter() - t0)
    return run.emails


# ======================================================================= 16
DATE_RE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")


def _regex_extract(body: str, po_lines: pd.DataFrame) -> dict:
    """Fallback parser when the LLM is off."""
    low = body.lower()
    dates = DATE_RE.findall(body)
    sku = next((s for s in po_lines["sku"] if s.lower() in low), None)
    qty = re.search(r"only (?:ship|send|deliver) (\d+)", low)
    if qty and sku:
        return {"status": "qty_change", "new_qty": int(qty.group(1)), "sku": sku, "new_date": None,
                "summary": f"Supplier can only ship {qty.group(1)} of {sku}."}
    if ("instead of" in low or "delay" in low) and dates:
        return {"status": "date_change", "new_date": dates[0], "sku": None, "new_qty": None,
                "summary": f"Delivery moved to {dates[0]}."}
    if "confirm" in low:
        return {"status": "confirmed", "new_date": None, "sku": None, "new_qty": None,
                "summary": "Supplier confirmed the order."}
    return {"status": "other", "new_date": None, "sku": None, "new_qty": None, "summary": "Needs a read."}


def _nullable(t: str) -> dict:
    return {"anyOf": [{"type": t}, {"type": "null"}]}


REPLY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "new_date", "sku", "new_qty", "summary"],
    "properties": {"status": {"type": "string", "enum": ["confirmed", "date_change", "qty_change", "other"]},
                   "new_date": _nullable("string"), "sku": _nullable("string"),
                   "new_qty": _nullable("integer"), "summary": {"type": "string"}},
}


def track_replies(run: Run) -> pd.DataFrame:
    """Step 16: match supplier replies to open POs, flag changes, draft follow-ups."""
    t0 = time.perf_counter()
    t, g, store = run.data.tables, run.cfg["guardrails"], run.cfg["store_name"]
    pos, replies = t["open_pos"], t["replies"]
    sups = t["suppliers"].set_index("supplier_id")
    rows = []
    run.followups = []
    for po_id, grp in pos.groupby("po_id", sort=True):
        first = grp.iloc[0]
        row = {"po_id": po_id, "supplier_id": first["supplier_id"], "sent": first["order_date"],
               "expected": first["expected_date"], "status": "", "detail": "", "action": "", "source": ""}
        if first["status"] == "confirmed":
            row.update(status="Confirmed earlier", action="None")
            rows.append(row); continue
        rep = replies[replies["po_id"] == po_id]
        if rep.empty:
            try:
                age = (run.today - date.fromisoformat(first["order_date"])).days
            except ValueError:
                age = 0
            if age >= g["followup_after_days"]:
                row.update(status="No reply", detail=f"No confirmation {age} days after sending",
                           action="Follow-up email drafted, planner alerted")
                run.followups.append(_followup(run, po_id, first, sups, store))
            else:
                row.update(status="Waiting", detail=f"Sent {age} day(s) ago", action="None yet")
            rows.append(row); continue
        body = rep.iloc[-1]["body"]
        hit = checks.injection_check(body, g["injection_patterns"])
        if hit:
            row.update(status="SUSPICIOUS", detail=f"Reply contains an instruction ('{hit}'). Ignored as data.",
                       action="Nothing changed. Planner should call the supplier.", source="guardrail")
            run.guard(16, "Prompt injection blocked", f"{po_id}: '{hit}'")
            rows.append(row); continue
        ext = run.llm.json(prompt("reply_extract", po_id=po_id, body=body), purpose="step 16 reply", step=16,
                           schema=REPLY_SCHEMA, effort="low")
        source = "AI"
        if not ext or ext.get("status") not in {"confirmed", "date_change", "qty_change", "other"}:
            ext, source = _regex_extract(body, grp), "rules"
        # validate anything the LLM extracted against the PO itself
        if ext.get("sku") and ext["sku"] not in set(grp["sku"]):
            ext.update(status="other", summary="Mentioned a SKU not on this PO; please read the reply.")
        if ext.get("new_date") and not DATE_RE.fullmatch(str(ext["new_date"])):
            ext["new_date"] = None
        st = ext["status"]
        if st == "confirmed":
            row.update(status="Confirmed", action="Mark confirmed")
        elif st == "date_change":
            row.update(status="Date changed", detail=f"New date {ext.get('new_date')} (was {first['expected_date']})",
                       action="Planner alerted; check stock covers the delay")
        elif st == "qty_change":
            row.update(status="Quantity changed", detail=f"{ext.get('sku')}: supplier can ship {ext.get('new_qty')}",
                       action="Planner alerted; consider another supplier or next PO")
        else:
            row.update(status="Needs review", detail=ext.get("summary", ""), action="Planner reads reply")
        row["source"] = source
        rows.append(row)
    run.replies = pd.DataFrame(rows)
    run.time_step(16, time.perf_counter() - t0)
    run.log_tool("track_supplier_replies", {}, {"open_pos": len(rows), "followups": len(run.followups)},
                 time.perf_counter() - t0)
    return run.replies


def _followup(run, po_id, first, sups, store) -> dict:
    name = sups.loc[first["supplier_id"], "name"] if first["supplier_id"] in sups.index else first["supplier_id"]
    email = sups.loc[first["supplier_id"], "email"] if first["supplier_id"] in sups.index else ""
    allowed = checks.allowed_numbers(po_id, first["order_date"], first["expected_date"])
    text = run.llm.text(prompt("followup", store_name=store, supplier_name=name, po_id=po_id,
                               order_date=first["order_date"], expected_date=first["expected_date"]),
                        purpose="step 16 follow-up", step=16, effort="low")
    if text and not checks.number_check(text, allowed):
        return {"po_id": po_id, "to": email, "body": text, "source": "AI", "status": "DRAFT (not sent)"}
    return {"po_id": po_id, "to": email, "source": "template", "status": "DRAFT (not sent)",
            "body": f"Subject: Following up on {po_id}\n\nHello {name},\n\nWe sent purchase order {po_id} on "
                    f"{first['order_date']} and have not received a confirmation yet. Could you please confirm "
                    f"the quantities and the delivery date of {first['expected_date']}?\n\n"
                    f"Thank you,\nSupply Planner, {store}"}


OPEN_COLS = ["po_id", "supplier_id", "sku", "qty", "order_date", "expected_date", "status", "added_by"]


def approved_as_open_orders(run: Run) -> pd.DataFrame:
    """Approved POs as rows for the open-orders file, so next week's run counts them as already
    on the way (pipeline inventory) instead of ordering the same stock again."""
    rows = [{"po_id": po["po_id"], "supplier_id": po["supplier_id"], "sku": line["sku"], "qty": int(line["qty"]),
             "order_date": run.today.isoformat(), "expected_date": str(po["requested_delivery"]),
             "status": "sent_unconfirmed", "added_by": "ReorderDesk"}
            for po in run.pos if po["status"] == "APPROVED" for line in po["lines"] if line["qty"] > 0]
    return pd.DataFrame(rows, columns=OPEN_COLS)


def merge_open_orders(current: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Add new orders to the open-orders table; resubmitting the same PO replaces its old rows."""
    if current is None or current.empty:
        return new.copy()
    keep = current[~current["po_id"].isin(set(new["po_id"]))]
    return pd.concat([keep, new], ignore_index=True).fillna("")


# ======================================================================= 17
def review_cycle(run: Run) -> dict:
    """Step 17: report last cycle's stockouts and excess. The planner decides what to change."""
    t0 = time.perf_counter()
    run.review = calc.cycle_review(run.data.tables, run.plan)
    rv = run.review
    facts = (f"- SKUs that ran out: {rv['skus_with_stockouts']} (total stockout days {rv['total_stockout_days']})\n"
             f"- Lost sales value: ${rv['lost_sales_value']:,.2f}\n"
             f"- SKUs with excess stock: {rv['skus_with_excess']} (excess value ${rv['excess_value']:,.2f})\n"
             f"- Last week used the fixed standard order for every SKU")
    text = run.llm.text(prompt("cycle_review", facts=facts), purpose="step 17 summary", step=17, effort="low")
    allowed = checks.numbers_in(facts)
    if text and not checks.number_check(text, allowed):
        run.review_summary = text
    else:
        run.review_summary = (facts + "\nSuggestion: the fixed standard order both ran out and overstocked. "
                              "Use the agent's demand-based quantities and review the top items below.")
    run.time_step(17, time.perf_counter() - t0)
    run.log_tool("review_last_cycle", {}, {k: v for k, v in rv.items() if not isinstance(v, pd.DataFrame)},
                 time.perf_counter() - t0)
    return run.review


# ======================================================================= metrics + save
def metrics(run: Run) -> dict:
    tm = pd.DataFrame(run.timings)
    agent_s = float(tm.loc[tm["actor"] == "agent", "seconds"].sum()) if len(tm) else 0.0
    human_s = float(tm.loc[tm["actor"] == "human", "seconds"].sum()) if len(tm) else 0.0
    base = run.cfg["baseline"]["human_minutes_per_cycle"]
    u = run.llm.usage_summary()
    return {"agent_seconds": round(agent_s, 1), "human_minutes": round(human_s / 60, 1),
            "baseline_human_minutes": base,
            "human_time_saved_pct": round(100 * (1 - (human_s / 60) / base), 1) if base else None,
            "pipeline_tool_calls": sum(1 for x in run.tool_log if x["source"] == "pipeline"),
            "llm_tool_calls": sum(1 for x in run.tool_log if x["source"] != "pipeline"),
            "guardrail_events": len(run.guardrail_events), **u}


def save_run(run: Run, out_root: Path | None = None) -> Path:
    out = (out_root or ROOT / "outputs" / "runs") / run.started_at
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(run.timings).sort_values("step").to_csv(out / "timings.csv", index=False)
    if run.plan is not None:
        run.plan.drop(columns=[c for c in ["usable"] if c in run.plan]).to_csv(out / "plan.csv", index=False)
    payload = {"metrics": metrics(run), "llm_status": run.llm.status, "llm_calls": run.llm.calls,
               "tool_log": run.tool_log, "guardrail_events": run.guardrail_events, "pos": run.pos,
               "emails": run.emails, "followups": run.followups, "ai_reviews": run.reviews,
               "review_summary": run.review_summary}
    (out / "run.json").write_text(json.dumps(payload, indent=2, default=str))
    for e in run.emails + run.followups:
        d = out / "emails"
        d.mkdir(exist_ok=True)
        suffix = "" if e in run.emails else "_followup"
        (d / f"{e['po_id']}{suffix}.txt").write_text(f"To: {e['to']}\nStatus: {e['status']}\n\n{e['body']}\n")
    return out


def run_all(paths: dict, cfg: dict, llm: LLM, auto_approve: bool = True, human_seconds: float = 0.0) -> Run:
    """Convenience for scripts/evals: steps 1-17 with every PO auto-approved."""
    run = run_agent(paths, cfg, llm)
    decisions = {po["po_id"]: {"action": "approve" if auto_approve else "pending"} for po in run.pos}
    approve(run, decisions, human_seconds)
    draft_emails(run)
    track_replies(run)
    review_cycle(run)
    return run
