"""Tests for the all-pages AI assistant (no network). Run: pytest"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import assistant as A  # noqa: E402
from agent import pipeline as P  # noqa: E402
from agent.io import default_paths, load_config  # noqa: E402
from agent.llm import LLM  # noqa: E402

CFG = load_config()


def scripted_llm(responses):
    llm = LLM(CFG, enabled=False)
    sent = []

    def create(**kw):
        sent.append(kw)
        return responses.pop(0)
    llm.client = NS(beta=NS(messages=NS(create=create)))
    return llm, sent


def msg(content, stop="end_turn"):
    return NS(content=content, stop_reason=stop, stop_details=None, usage=NS(input_tokens=10, output_tokens=5))


def context(run=None):
    tables, problems = A.load_tables(default_paths())
    return A.build_snapshot("Test Store", "2026-11-16", tables, problems, {}, run=run), tables


def test_snapshot_has_files_plan_and_is_stable():
    run = P.run_agent(default_paths(), CFG, LLM(CFG, enabled=False))
    from agent import review as R
    R.review_all(run)
    snap, tables = context(run)
    assert "## File: inventory" in snap and "sales_history" in snap and "too big" in snap
    assert "This week's plan: every item" in snap and "G0056" in snap
    assert run.pos[0]["po_id"] in snap and "AI order reviews" in snap
    assert context(run)[0] == snap          # deterministic -> prompt cache hits


def test_snapshot_before_any_cycle():
    snap, _ = context()
    assert "Not generated yet" in snap and "## File: skus" in snap


def test_file_tools_read_uploaded_data():
    _, tables = context()
    r = A.call_file_tool(tables, "read_file", {"file": "inventory.csv", "sku": "G0056"})
    assert r["matching_rows"] == 1 and "G0056" in r["csv"]
    s = A.call_file_tool(tables, "sales_summary", {"sku": "G0056", "days": 7})
    assert s["days"] == 7 and len(s["daily"]) == 7
    assert "error" in A.call_file_tool(tables, "read_file", {"file": "nope"})
    top = A.call_file_tool(tables, "top_sellers", {"days": 7, "limit": 3})
    assert len(top["items"]) == 3 and top["items"][0]["units_sold"] >= top["items"][1]["units_sold"]


def test_ask_caches_context_and_uses_tools():
    snap, tables = context()
    llm, sent = scripted_llm([
        msg([NS(type="tool_use", id="t1", name="sales_summary", input={"sku": "G0056"})], stop="tool_use"),
        msg([NS(type="text", text="Turkeys sold steadily.")]),
    ])
    r = A.ask(llm, "How are turkeys selling?", snapshot=snap, tables=tables, state="Page open: Inventory",
              history=[{"role": "assistant", "content": "hi"}, {"role": "user", "content": "q"},
                       {"role": "assistant", "content": "a"}])
    assert r["answer"] == "Turkeys sold steadily."
    first = sent[0]
    assert first["system"][0]["cache_control"]["type"] == "ephemeral" and snap in first["system"][0]["text"]
    assert first["cache_control"]["type"] == "ephemeral" and first["output_config"]["effort"] == "low"
    assert first["messages"][0]["role"] == "user"                       # leading assistant turn dropped
    question = [m for m in first["messages"] if isinstance(m["content"], str)][-1]
    assert "Page open: Inventory" in question["content"]           # live state is not in the cached part
    assert sent[1]["messages"][-1]["content"][0]["type"] == "tool_result"
    assert {t["name"] for t in first["tools"]} == {"read_file", "sales_summary", "top_sellers"}   # no plan tools before a run


def test_ask_when_ai_off():
    snap, tables = context()
    r = A.ask(LLM(CFG, enabled=False), "hi", snapshot=snap, tables=tables)
    assert "off" in r["answer"] and r["cost_usd"] == 0
