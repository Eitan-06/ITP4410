"""Tests for the Claude wrapper and the planner chat tool loop (no network). Run: pytest"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import pipeline as P  # noqa: E402
from agent.io import default_paths, load_config  # noqa: E402
from agent.llm import LLM  # noqa: E402
from agent.tools import chat  # noqa: E402

CFG = load_config()


def scripted_llm(responses):
    """LLM backed by a client that returns the given responses in order and records requests."""
    llm = LLM(CFG, enabled=False)
    sent = []

    def create(**kw):
        sent.append(kw)
        return responses.pop(0)
    llm.client = NS(beta=NS(messages=NS(create=create)))
    return llm, sent


def msg(content, stop="end_turn"):
    return NS(content=content, stop_reason=stop, stop_details=None, usage=NS(input_tokens=10, output_tokens=5))


def test_chat_runs_tools_and_returns_answer():
    run = P.run_agent(default_paths(), CFG, LLM(CFG, enabled=False))
    llm, sent = scripted_llm([
        msg([NS(type="tool_use", id="tu_1", name="get_sku_plan", input={"sku": "G0056"})], stop="tool_use"),
        msg([NS(type="text", text="We order 56 turkeys for Thanksgiving.")]),
    ])
    answer = chat(run, llm, "Why so many turkeys?")
    assert answer == "We order 56 turkeys for Thanksgiving."
    # second request carries the assistant tool_use turn and a matching tool_result
    second = sent[1]["messages"]
    assert second[-1]["content"][0]["type"] == "tool_result"
    assert second[-1]["content"][0]["tool_use_id"] == "tu_1"
    assert any(t["tool"] == "get_sku_plan" for t in run.tool_log)
    assert all(t.get("input_schema") for t in sent[0]["tools"])


def test_refusal_returns_none_and_is_logged():
    llm, _ = scripted_llm([NS(content=[], stop_reason="refusal", stop_details=NS(category="cyber"),
                              usage=NS(input_tokens=3, output_tokens=0))])
    assert llm.text("hi", purpose="test") is None
    assert llm.calls[-1]["ok"] is False and "declined" in llm.calls[-1]["error"]


def test_requests_use_effort_schema_and_fallbacks():
    llm, sent = scripted_llm([msg([NS(type="text", text='{"a": 1}')])] * 2)
    assert llm.json("x", purpose="t", schema={"type": "object"}, effort="low",
                    model="claude-sonnet-5-5") == {"a": 1}
    kw = sent[0]
    assert kw["output_config"]["effort"] == "low" and kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["fallbacks"] == "default" and "temperature" not in kw
    llm.text("x", purpose="t", model="claude-haiku-5-5")       # Haiku has no server-side fallback
    assert "fallbacks" not in sent[1] and "betas" not in sent[1]


def test_tiers_pick_cheaper_models(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    from agent.llm import TIERS
    llm = LLM(CFG, enabled=False, tier="balanced")
    assert llm.model == "claude-haiku-5-5" and llm.review_model == "claude-sonnet-5-5"
    llm.set_tier("premium")
    assert llm.model == llm.review_model == "claude-opus-5-5"
    assert set(TIERS) == {"economy", "balanced", "premium"}


def test_cost_counts_cache_reads_cheaply():
    from agent.llm import price_of
    full = price_of("claude-haiku-5-5", 10_000, 0)
    cached = price_of("claude-haiku-5-5", 0, 0, cache_read=10_000)
    assert abs(full - 0.001) < 1e-9 and cached < full / 5
    assert price_of("claude-opus-5-5", 1_000_000, 0) == 4.0
    llm, _ = scripted_llm([NS(content=[NS(type="text", text="ok")], stop_reason="end_turn", stop_details=None,
                              usage=NS(input_tokens=100, output_tokens=10, cache_read_input_tokens=9000,
                                       cache_creation_input_tokens=0))])
    llm.text("hi", purpose="t")
    c = llm.calls[-1]
    assert c["cached_tokens"] == 9000 and c["input_tokens"] == 9100 and c["cost_usd"] > 0


def test_no_credentials_means_ai_off(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))                    # no saved `ant auth login` profile
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    llm = LLM(CFG, enabled=True)
    assert not llm.available and llm.status.startswith("off")


def test_api_key_turns_ai_on(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    llm = LLM(CFG, enabled=True)
    assert llm.available and llm.auth == "API key"
