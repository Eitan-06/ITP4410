"""Step 10: data quality checks (Control) plus the order guardrails.

Guardrail #2: rows with bad data are QUARANTINED. A quarantined SKU gets no
order line at all; it is shown to the planner to fix. The agent never guesses
which of two duplicate rows is right or what a blank lead time should be.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace("", np.nan), errors="coerce")


def data_quality_issues(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return one row per problem: sku, file, issue, detail, action."""
    issues = []

    def add(sku, file, issue, detail, action="Quarantined: no order until fixed"):
        issues.append({"sku": sku, "file": file, "issue": issue, "detail": detail, "action": action})

    inv, skus, sups = t["inventory"], t["skus"], t["suppliers"]
    pos, sales = t["open_pos"], t["sales_history"]
    known_skus = set(skus["sku"])
    known_sups = set(sups["supplier_id"])

    # inventory
    for sku, n in inv["sku"].value_counts().items():
        if n > 1:
            add(sku, "inventory.csv", "Duplicate rows", f"{sku} appears {n} times")
    oh = _num(inv["on_hand"])
    for sku, raw, val in zip(inv["sku"], inv["on_hand"], oh):
        if pd.isna(val):
            add(sku, "inventory.csv", "Blank or non-numeric on-hand", f"on_hand = '{raw}'")
        elif val < 0:
            add(sku, "inventory.csv", "Negative on-hand", f"on_hand = {int(val)}")
    for sku in set(inv["sku"]) - known_skus:
        add(sku, "inventory.csv", "Unknown SKU", "Not in the SKU master (skus.csv)")
    for sku in known_skus - set(inv["sku"]):
        add(sku, "inventory.csv", "Missing inventory count", "SKU has no on-hand row")

    # sku master
    for _, r in skus.iterrows():
        if r["supplier_id"] not in known_sups:
            add(r["sku"], "skus.csv", "Supplier not found",
                f"supplier_id '{r['supplier_id']}' is not in suppliers.csv")
        for col in ["unit_cost", "case_pack", "moq_units", "shelf_life_days"]:
            v = pd.to_numeric(r[col], errors="coerce")
            if pd.isna(v) or v <= 0:
                add(r["sku"], "skus.csv", f"Bad {col}", f"{col} = '{r[col]}'")

    # supplier sheet
    lt = _num(sups["lead_time_days"])
    for sid, raw, val in zip(sups["supplier_id"], sups["lead_time_days"], lt):
        if pd.isna(val) or val <= 0:
            for sku in skus.loc[skus["supplier_id"] == sid, "sku"]:
                add(sku, "suppliers.csv", "Blank or invalid lead time",
                    f"Supplier {sid} lead_time_days = '{raw}'")

    # open POs
    if len(pos):
        exp = pd.to_datetime(pos["expected_date"], format="%Y-%m-%d", errors="coerce")
        qty = _num(pos["qty"])
        for (_, r), e, q in zip(pos.iterrows(), exp, qty):
            if pd.isna(e):
                add(r["sku"], "open_pos.csv", "Bad date format",
                    f"{r['po_id']} expected_date = '{r['expected_date']}' (use YYYY-MM-DD)")
            if pd.isna(q) or q < 0:
                add(r["sku"], "open_pos.csv", "Bad PO quantity", f"{r['po_id']} qty = '{r['qty']}'")
            if r["sku"] not in known_skus:
                add(r["sku"], "open_pos.csv", "Unknown SKU on PO", f"{r['po_id']}")

    # sales history
    units = _num(sales["units_sold"])
    bad_sales = sales[units.isna() | (units < 0)]
    for sku in bad_sales["sku"].unique():
        add(sku, "sales_history.csv", "Bad sales values", "Blank or negative units_sold")

    df = pd.DataFrame(issues, columns=["sku", "file", "issue", "detail", "action"])
    return df.drop_duplicates().reset_index(drop=True)


def injection_check(text: str, patterns: list[str]) -> str | None:
    """Guardrail #6: return the matched phrase if supplier text looks like an instruction."""
    for pat in patterns:
        m = re.search(pat, text or "", flags=re.IGNORECASE)
        if m:
            return m.group(0)
    return None


NUM_RE = re.compile(r"(?<![A-Za-z0-9.])\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    """All numbers in a text, normalized (commas removed, trailing .0 dropped)."""
    out = set()
    for tok in NUM_RE.findall(text or ""):
        tok = tok.replace(",", "").rstrip(".")
        if "." in tok:
            tok = tok.rstrip("0").rstrip(".")
        out.add(tok)
    return out


def allowed_numbers(*values) -> set[str]:
    """Numbers the LLM is allowed to mention: anything inside the given values."""
    allowed = set()
    for v in values:
        if isinstance(v, float):
            allowed |= numbers_in(f"{v:.2f}") | numbers_in(str(int(v)) if v == int(v) else str(v))
        else:
            allowed |= numbers_in(str(v))
    return allowed


def number_check(text: str, allowed: set[str]) -> list[str]:
    """Guardrail #5: numbers in LLM text that do NOT appear in the computed data."""
    return sorted(numbers_in(text) - allowed)
