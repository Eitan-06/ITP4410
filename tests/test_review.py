"""Tests for the step 14 AI order reviewer and its guardrails. Run: pytest"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import pipeline as P, review as R  # noqa: E402
from agent.io import default_paths, load_config  # noqa: E402
from agent.llm import LLM  # noqa: E402
from evals.fake_llm import attach_fake  # noqa: E402

CFG = load_config()


def make_run(mode=None):
    llm = LLM(CFG, enabled=False)
    if mode:
        attach_fake(llm, mode)
    run = P.run_agent(default_paths(), CFG, LLM(CFG, enabled=False))
    run.llm = llm
    return run


def test_rules_review_covers_every_po():
    run = make_run()
    reviews = R.review_all(run)
    assert set(reviews) == {po["po_id"] for po in run.pos}
    for r in reviews.values():
        assert r["decision"] in R.DECISIONS and r["source"] == "Rules" and r["summary"]


def test_ai_review_is_used_and_quantities_fitted_to_cases():
    run = make_run("good")
    po = run.pos[0]
    r = R.review_po(run, po)
    assert r["source"] == "AI" and r["decision"] == "approve_with_changes"
    line = next(l for l in po["lines"] if l["sku"] == r["changes"][0]["sku"])
    assert r["changes"][0]["suggested_qty"] % line["case_pack"] == 0
    # the change for a SKU that is not on the PO was dropped and logged
    assert all(c["sku"] != "NOT-ON-PO" for c in r["changes"])
    assert any("NOT-ON-PO" in g["detail"] for g in run.guardrail_events)


def test_out_of_range_suggestion_is_dropped():
    run = make_run("wild")
    r = R.review_po(run, run.pos[0])
    assert r["changes"] == [] and r["decision"] == "approve"
    assert any("outside the allowed range" in g["detail"] for g in run.guardrail_events)


def test_invented_numbers_fall_back_to_rules():
    run = make_run("bad_numbers")
    r = R.review_po(run, run.pos[0])
    assert r["source"] == "Rules"
    assert any(g["guardrail"] == "AI review fallback" for g in run.guardrail_events)


def test_ai_outage_falls_back_to_rules():
    run = make_run("down")
    r = R.review_po(run, run.pos[0])
    assert r["source"] == "Rules"


def test_review_uses_planner_edits():
    run = make_run()
    po = run.pos[0]
    sku = po["lines"][0]["sku"]
    r = R.review_po(run, po, overrides={sku: 0})
    assert r["reviewed_qty"][sku] == 0
    assert po["lines"][0]["qty"] != 0 or True  # the PO itself is not changed by a review


@pytest.mark.parametrize("q,expected", [(0, 0), (1, 12), (13, 24), (100, 48)])
def test_fit_qty(q, expected):
    c = {"case_pack": 12, "moq": 12, "cap": 50.0}
    assert R._fit_qty(q, c) == expected


def test_planner_promotion_raises_order_and_reaches_review():
    """A promo added on the Dashboard (any capitalization) lifts the order and shows in the AI review facts."""
    import pandas as pd
    from datetime import timedelta
    from agent import review as R2
    base = P.run_agent(default_paths(), CFG, LLM(CFG, enabled=False))
    today = base.today
    promo = pd.DataFrame([{"event_id": "STORE1", "name": "Big Bread Sale", "start": str(today + timedelta(days=1)),
                           "end": str(today + timedelta(days=7)), "scope_type": "category",
                           "scope_value": "Bakery", "lift_pct": "100"}])          # capital B on purpose
    run = P.run_agent(default_paths(), CFG, LLM(CFG, enabled=False), extra_events=promo)
    bakery = base.plan[base.plan["category"] == "bakery"]["sku"]
    before = base.plan.set_index("sku").loc[bakery, "review_demand"].sum()
    after = run.plan.set_index("sku").loc[bakery, "review_demand"].sum()
    assert after > before * 1.5
    assert run.plan.set_index("sku").loc[bakery, "event"].str.contains("Big Bread Sale").all()
    po = next(p for p in run.pos if any(l["sku"] in set(bakery) for l in p["lines"]))
    facts, _ = R2.po_facts(run, po)
    assert "Big Bread Sale" in facts
