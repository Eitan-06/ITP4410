"""Supabase storage for finished cycles: POs, AI reviews, planner decisions, emails, safeguards, AI calls.

Optional. Set SUPABASE_URL and SUPABASE_SECRET_KEY in .env (server-side only) and run
supabase/schema.sql once. Without them the app still works and saves runs to outputs/runs/.
Saving never blocks the planner: errors are returned as a message, not raised.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from functools import lru_cache

from .pipeline import ROOT, metrics

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

CHILD_TABLES = ["purchase_orders", "ai_reviews", "email_drafts", "guardrail_events", "ai_calls"]


def _creds() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip()
    # people often paste the API endpoint (".../rest/v1/"); the client wants just https://<ref>.supabase.co
    m = re.match(r"^(https?://[^/]+)", url)
    url = m.group(1) if m else url
    key = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    return url, key


def configured() -> bool:
    url, key = _creds()
    return bool(url and key)


@lru_cache(maxsize=1)
def client():
    from supabase import create_client
    url, key = _creds()
    return create_client(url, key)


def status() -> tuple[bool, str]:
    """(ok, message) for the Settings page."""
    if not configured():
        return False, "Not configured"
    try:
        client().table("cycles").select("id").limit(1).execute()
        return True, "Connected"
    except Exception as exc:
        return False, f"Can't reach the database: {str(exc)[:200]}"


def save_cycle(run) -> tuple[bool, str]:
    """Upsert one cycle and replace its child rows. Safe to call again after later edits."""
    if not configured():
        return False, "Supabase not configured"
    try:
        sb = client()
        row = {"run_key": run.started_at, "store_name": run.cfg["store_name"],
               "cycle_date": run.today.isoformat(),
               "status": "approved" if any(p["status"] != "DRAFT" for p in run.pos) else "draft",
               "ai_model": run.llm.model if run.llm.available else None,
               "metrics": {**metrics(run), "company": run.cfg.get("company")}, "review_summary": run.review_summary or None,
               "updated_at": datetime.now(timezone.utc).isoformat()}
        res = sb.table("cycles").upsert(row, on_conflict="run_key").execute()
        cycle_id = res.data[0]["id"]
        for t in CHILD_TABLES:
            sb.table(t).delete().eq("cycle_id", cycle_id).execute()

        pos = [{"cycle_id": cycle_id, "po_id": p["po_id"], "supplier_id": p["supplier_id"],
                "supplier_name": p["supplier_name"], "supplier_email": p.get("supplier_email"),
                "requested_delivery": p["requested_delivery"], "total_value": p["total_value"],
                "status": p["status"], "flags": p["flags"], "lines": p["lines"]} for p in run.pos]
        reviews = [{"cycle_id": cycle_id, "po_id": pid, "source": r["source"], "decision": r["decision"],
                    "confidence": r.get("confidence"), "summary": r.get("summary"), "risks": r.get("risks", []),
                    "changes": r.get("changes", []), "planner_action": r.get("planner_action"),
                    "agreed": r.get("agreed")} for pid, r in run.reviews.items()]
        emails = [{"cycle_id": cycle_id, "po_id": e["po_id"], "kind": kind, "to_email": e.get("to"),
                   "source": e.get("source"), "body": e["body"]}
                  for kind, items in (("order", run.emails), ("followup", run.followups)) for e in items]
        guards = [{"cycle_id": cycle_id, **{k: g.get(k) for k in ("step", "guardrail", "detail")}}
                  for g in run.guardrail_events]
        calls = [{"cycle_id": cycle_id, **{k: c.get(k) for k in ("purpose", "step", "model", "ok", "input_tokens",
                                                                "output_tokens", "cached_tokens", "cost_usd", "seconds",
                                                                "error")}}
                 for c in run.llm.calls]
        for table, rows in (("purchase_orders", pos), ("ai_reviews", reviews), ("email_drafts", emails),
                            ("guardrail_events", guards), ("ai_calls", calls)):
            if rows:
                sb.table(table).insert(rows).execute()
        return True, "Saved to Supabase"
    except Exception as exc:
        return False, f"Couldn't save to Supabase: {str(exc)[:200]}"


def list_cycles(company: str | None = None, limit: int = 50) -> list[dict]:
    """Saved cycles, newest first. With company, only that company's (stored in metrics.company)."""
    sb = client()
    q = sb.table("cycles").select("id, run_key, cycle_date, store_name, status, ai_model, metrics, created_at")
    if company:
        q = q.eq("metrics->>company", company)
    cycles = q.order("created_at", desc=True).limit(limit).execute().data
    if not cycles:
        return []
    ids = [c["id"] for c in cycles]
    pos = sb.table("purchase_orders").select("cycle_id, status, total_value").in_("cycle_id", ids).execute().data
    revs = sb.table("ai_reviews").select("cycle_id, agreed, source").in_("cycle_id", ids).execute().data
    for c in cycles:
        mine = [p for p in pos if p["cycle_id"] == c["id"]]
        r = [x for x in revs if x["cycle_id"] == c["id"] and x["agreed"] is not None]
        c["orders"] = len(mine)
        c["approved"] = sum(p["status"] == "APPROVED" for p in mine)
        c["approved_value"] = sum(float(p["total_value"]) for p in mine if p["status"] == "APPROVED")
        c["agreement"] = (sum(bool(x["agreed"]) for x in r) / len(r)) if r else None
    return cycles


def cycle_detail(cycle_id: str) -> dict:
    sb = client()
    out = {}
    for t in CHILD_TABLES:
        out[t] = sb.table(t).select("*").eq("cycle_id", cycle_id).execute().data
    return out
