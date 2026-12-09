"""Company sign-in: create a company, sign in again, wrong passwords, access code, demo store. Run: pytest

Uses the local company store in a temp folder (Supabase is switched off for these tests).
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agent import company as CO

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def local_store(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "")
    monkeypatch.setenv("APP_PASSWORD", "")
    monkeypatch.setattr(CO, "LOCAL_ROOT", tmp_path)
    return tmp_path


def signed_in(at) -> bool:
    return any("This week's reorder" in t.value for t in at.title)


def form_inputs(at, form_key):
    return [w for w in at.text_input if form_key in str(w.form_id)]


def test_gate_blocks_until_signed_in():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not signed_in(at)
    assert any(b.label == "Sign in" for b in at.button)


def test_create_then_sign_in(local_store):
    at = AppTest.from_file(APP, default_timeout=30).run()
    name, btype, pw, pw2 = form_inputs(at, "signup")
    name.input("Corner Hardware")
    btype.input("hardware store")
    pw.input("secret-123")
    pw2.input("secret-123")
    next(b for b in at.button if b.label == "Create company").click().run()
    assert signed_in(at)
    assert (local_store / "companies" / "corner-hardware" / "profile.json").exists()

    # a new browser session signs in with the same name (any capitalization)
    at2 = AppTest.from_file(APP, default_timeout=30).run()
    n, p = form_inputs(at2, "login")
    n.input("corner hardware")
    p.input("wrong-pass")
    next(b for b in at2.button if b.label == "Sign in").click().run()
    assert any("wrong" in e.value for e in at2.error)
    n, p = form_inputs(at2, "login")
    n.input("corner hardware")
    p.input("secret-123")
    next(b for b in at2.button if b.label == "Sign in").click().run()
    assert signed_in(at2)


def test_duplicate_company_rejected():
    CO.create("Corner Hardware", "secret-123", {})
    with pytest.raises(CO.CompanyError):
        CO.create("corner   hardware", "other-pass", {})


def test_access_code_needed_to_create(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "class-code")
    at = AppTest.from_file(APP, default_timeout=30).run()
    name, btype, pw, pw2, code = form_inputs(at, "signup")
    name.input("Corner Hardware")
    pw.input("secret-123")
    pw2.input("secret-123")
    code.input("nope")
    next(b for b in at.button if b.label == "Create company").click().run()
    assert any("access code" in e.value for e in at.error)
    assert not signed_in(at)


def test_demo_store_opens_without_account():
    at = AppTest.from_file(APP, default_timeout=30).run()
    next(b for b in at.button if b.label == "Open the demo store").click().run()
    assert signed_in(at)


def test_saved_files_and_settings_come_back(local_store):
    prof = CO.create("Corner Hardware", "secret-123", {})
    CO.save_file(prof["slug"], "inventory", b"sku,on_hand\nA1,5\n", "stock export.csv", 1,
                 {"sku": "Item Code", "on_hand": "Qty On Hand"})
    CO.update_settings(prof["slug"], {"guardrails": {"po_value_limit": 900.0}, "planning": {"service_level_pct": 99.0}})
    again = CO.verify("Corner Hardware", "secret-123")
    assert CO.load_files(again)["inventory"][0] == "stock export.csv"
    assert again["column_maps"]["inventory"]["on_hand"] == "Qty On Hand"
    cfg = CO.effective_config({"store_name": "x", "planning": {"service_level_z": 1.65}, "guardrails":
                               {"po_value_limit": 2500.0}}, again["settings"])
    assert cfg["guardrails"]["po_value_limit"] == 900.0
    assert abs(cfg["planning"]["service_level_z"] - 2.326) < 0.01
