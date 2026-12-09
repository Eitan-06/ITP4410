"""Function-calling tools the LLM can use in the planner chat.

The LLM cannot read the data directly. To answer "why are we ordering 48 of
X?", it must CALL one of these tools, which return numbers computed in
calc.py. Every call is logged (name, arguments, result, time) so you can walk
through a run in Q&A.
"""
from __future__ import annotations

import json
import math
import time

import pandas as pd

FORMULAS = {
    "weeks_of_supply": "weeks_of_supply = (on_hand + on_order) / (avg_daily_demand x 7)",
    "safety_stock": "safety_stock = z (1.65 for 95% service) x daily demand std dev x sqrt(lead time days)",
    "reorder_point": "reorder_point = forecast demand during the lead time + safety_stock",
    "target_stock": "target_stock = reorder_point + forecast demand during the 7 day review period",
    "order_qty": ("order_qty = max(0, target_stock - (on_hand + on_order)), rounded UP to full cases, "
                  "raised to the MOQ, and capped for perishables so it can sell within shelf life"),
    "forecast": ("forecast per day = average daily demand over the last 8 weeks (outlier days removed) "
                 "x (1 + event lift %) on event days"),
}

TOOL_SPECS = [
    {
        "name": "find_sku",
        "description": "Search SKUs by code or part of the item name. Returns matching SKU codes and names.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {
        "name": "get_sku_plan",
        "description": "Get every planning number for one SKU: on hand, on order, demand, lead time, "
                       "safety stock, reorder point, target, order qty, case pack, MOQ, events, flags, data issues.",
        "input_schema": {"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]}},
    {
        "name": "list_flags",
        "description": "List risk flags from step 9, optionally filtered by flag type "
                       "(e.g. 'Out of stock', 'Overstock', 'Spoilage risk').",
        "input_schema": {"type": "object", "properties": {"flag": {"type": "string"}}}},
    {
        "name": "get_draft_po",
        "description": "Get the draft purchase order for a supplier (S1-S5) with lines, totals and guardrail flags.",
        "input_schema": {"type": "object", "properties": {"supplier_id": {"type": "string"}},
                       "required": ["supplier_id"]}},
    {
        "name": "explain_formula",
        "description": "Get the exact formula the agent uses. Names: " + ", ".join(FORMULAS),
        "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
]


def _clean(v):
    if isinstance(v, float):
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "no recent sales"
        return round(v, 2)
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def call_tool(run, name: str, args: dict) -> dict:
    plan: pd.DataFrame = run.plan
    if name == "find_sku":
        q = str(args.get("query", "")).lower()
        hit = plan[plan["sku"].str.lower().str.contains(q, regex=False)
                   | plan["name"].str.lower().str.contains(q, regex=False)]
        return {"matches": hit[["sku", "name"]].head(10).to_dict("records")}
    if name == "get_sku_plan":
        sku = str(args.get("sku", "")).upper()
        row = plan[plan["sku"] == sku]
        if row.empty:
            return {"error": f"SKU {sku} not found"}
        r = row.iloc[0]
        cols = ["sku", "name", "category", "supplier_id", "on_hand", "on_order", "avg_daily_demand",
                "sigma_daily", "lead_time_days", "lead_time_demand", "safety_stock", "reorder_point",
                "review_demand", "target_stock", "position", "weeks_of_supply", "raw_need", "order_qty",
                "case_pack", "moq_units", "standard_order_qty", "shelf_life_days", "perishable_capped",
                "event", "quarantined"]
        out = {c: _clean(r[c]) for c in cols}
        out["flags"] = run.flags[run.flags["sku"] == sku][["flag", "facts"]].to_dict("records")
        out["data_issues"] = run.issues[run.issues["sku"] == sku][["issue", "detail"]].to_dict("records")
        return out
    if name == "list_flags":
        f = run.flags
        if args.get("flag"):
            f = f[f["flag"].str.lower().str.contains(str(args["flag"]).lower(), regex=False)]
        return {"count": int(len(f)), "flags": f[["sku", "name", "flag", "facts"]].head(25).to_dict("records")}
    if name == "get_draft_po":
        sid = str(args.get("supplier_id", "")).upper()
        for po in run.pos:
            if po["supplier_id"] == sid:
                return po
        return {"error": f"No draft PO for supplier {sid} this cycle"}
    if name == "explain_formula":
        key = str(args.get("name", "")).lower().replace(" ", "_")
        return {"formula": FORMULAS.get(key, "Unknown. Options: " + ", ".join(FORMULAS))}
    return {"error": f"Unknown tool {name}"}


def chat(run, llm, question: str, history: list[dict] | None = None, max_rounds: int = 8) -> str:
    """Planner chat with Claude tool use. Every tool call is logged on run.tool_log.

    history holds earlier turns as plain {"role", "content": str} pairs.
    """
    if not llm.available:
        return ("The AI assistant is off (no Claude API key). Every number is still shown on the "
                "Inventory and Review pages.")
    system = (llm.system() + "\nUse the tools to look up numbers. Quote numbers exactly as the tools "
              "return them. Answer in a few short sentences or bullets.")
    messages = [{"role": m["role"], "content": m["content"]} for m in (history or [])]
    messages.append({"role": "user", "content": question})
    for _ in range(max_rounds):
        resp = llm.chat(messages, purpose="planner chat", tools=TOOL_SPECS, system=system, effort="low", cache=True)
        if resp is None:
            return "The AI service did not respond. Please try again; the tables are unaffected."
        if resp.stop_reason != "tool_use":
            return llm.text_of(resp) or "I don't have an answer for that."
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if getattr(block, "type", "") != "tool_use":
                continue
            start = time.perf_counter()
            args = block.input if isinstance(block.input, dict) else {}
            result = call_tool(run, block.name, args)
            run.log_tool(block.name, args, result, time.perf_counter() - start, source="LLM (chat)")
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(result, default=str)[:6000],
                            **({"is_error": True} if "error" in result else {})})
        messages.append({"role": "user", "content": results})
    return "I hit the limit of tool calls for one question. Try asking about one SKU at a time."
