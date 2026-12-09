"""Column matching: map a store's own export headers (e.g. "Qty On Hand") to the names ReorderDesk uses.

Real register/ERP exports never use our exact names, so after upload the planner confirms a mapping.
We pre-fill it with a guess (synonyms + fuzzy match) and remember it per company, so next week's
upload of the same export maps itself.
"""
from __future__ import annotations

import difflib
import io
import re

import pandas as pd

from .io import SCHEMA

# Columns we use when present but can live without.
EXTRA = {
    "skus": ["unit_price"],
    "inventory": ["last_count_date"],
    "suppliers": ["order_days"],
}

# Common names in register / ERP exports, per column (compared after normalizing).
SYNONYMS = {
    "sku": ["item", "item code", "item number", "item no", "item id", "product id", "product code", "upc",
            "barcode", "plu", "article", "part number", "sku id", "stock code"],
    "on_hand": ["qty on hand", "quantity on hand", "on hand qty", "stock", "in stock", "stock on hand", "soh",
                "quantity", "qty", "current stock", "available", "inventory", "units on hand", "count"],
    "date": ["sale date", "sales date", "transaction date", "trans date", "day", "business date", "order date"],
    "units_sold": ["qty sold", "quantity sold", "units", "sold", "sales qty", "sales units", "qty", "quantity",
                   "unit sales", "items sold", "net units"],
    "po_id": ["po", "po number", "po no", "purchase order", "order id", "order number"],
    "supplier_id": ["vendor", "vendor id", "vendor code", "vendor number", "supplier", "supplier code",
                    "supplier number"],
    "qty": ["quantity", "order qty", "qty ordered", "units ordered", "ordered"],
    "order_date": ["ordered on", "po date", "date ordered", "created"],
    "expected_date": ["due date", "eta", "delivery date", "expected", "arrival date", "expected delivery"],
    "status": ["po status", "state"],
    "name": ["description", "item description", "product name", "item name", "product", "title",
             "vendor name", "supplier name", "company", "company name", "vendor"],
    "category": ["department", "dept", "class", "group", "product category", "family"],
    "unit_cost": ["cost", "unit cost", "cost price", "last cost", "avg cost", "purchase price"],
    "unit_price": ["price", "retail", "retail price", "sell price", "selling price", "regular price"],
    "shelf_life_days": ["shelf life", "shelf life days", "days of shelf life", "expiry days", "life days"],
    "case_pack": ["pack", "pack size", "case size", "units per case", "case qty", "inner pack"],
    "moq_units": ["moq", "min order", "minimum order", "min order qty", "minimum order quantity"],
    "standard_order_qty": ["standard order", "par", "par level", "usual order", "default order", "order qty"],
    "email": ["e-mail", "email address", "contact email", "vendor email"],
    "lead_time_days": ["lead time", "lead days", "lt", "lead time days", "days to deliver"],
    "min_order_value": ["min order value", "minimum order value", "min order $", "minimum spend", "min po"],
    "event_id": ["id", "promo id", "promotion id"],
    "start": ["start date", "from", "begins"],
    "end": ["end date", "to", "ends"],
    "scope_type": ["applies to type", "level"],
    "scope_value": ["applies to", "target", "item or category"],
    "lift_pct": ["lift", "uplift", "lift %", "expected lift", "increase %"],
    "ordered_qty": ["ordered", "qty ordered", "order qty"],
    "lost_sales_units": ["lost sales", "lost units", "missed sales"],
    "stockout_days": ["days out", "out of stock days", "oos days"],
    "ending_on_hand": ["ending stock", "closing stock", "end on hand", "closing on hand"],
    "reply_id": ["id", "message id"],
    "received_at": ["received", "date received", "sent at", "timestamp"],
    "body": ["message", "text", "content", "reply"],
}


# Plain-English meaning of each column, shown next to the matching boxes.
DESCRIBE = {
    "sku": "Your item code (SKU, UPC, item number)", "on_hand": "Units in stock right now",
    "last_count_date": "When the stock was last counted", "date": "Day of the sale",
    "units_sold": "Units sold that day", "po_id": "Purchase order number", "supplier_id": "Supplier / vendor code",
    "qty": "Units ordered", "order_date": "When the order was placed", "expected_date": "When it should arrive",
    "status": "Order status (e.g. OPEN)", "name": "Item name", "category": "Department or category",
    "unit_cost": "What you pay per unit", "unit_price": "What you sell it for",
    "shelf_life_days": "Days before it expires (use a big number if it doesn't)",
    "case_pack": "Units per case", "moq_units": "Smallest order the supplier accepts (units)",
    "standard_order_qty": "What you usually order", "email": "Supplier email",
    "lead_time_days": "Days from order to delivery", "min_order_value": "Smallest order the supplier accepts ($)",
    "order_days": "Days the supplier delivers", "event_id": "Promotion ID", "start": "First day",
    "end": "Last day", "scope_type": "\"sku\" or \"category\"", "scope_value": "Which item or category",
    "lift_pct": "Expected sales increase %", "ordered_qty": "Units ordered last cycle",
    "lost_sales_units": "Sales missed while out of stock", "stockout_days": "Days it was out of stock",
    "ending_on_hand": "Stock at the end of last cycle", "reply_id": "Message ID",
    "received_at": "When the reply arrived", "body": "The reply text",
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9%$]+", " ", str(s).lower()).strip()


def wanted(key: str) -> tuple[list[str], list[str]]:
    """(required columns, optional extra columns) for one file."""
    return list(SCHEMA[key][1]), EXTRA.get(key, [])


def read_any(data: bytes, name: str = "file.csv") -> pd.DataFrame:
    """Read an uploaded file as text, whatever its headers. CSV directly; Excel / TSV / JSON via the
    converter's reader (first table, title rows skipped)."""
    if name.rsplit(".", 1)[-1].lower() not in ("csv", ""):
        from .convert import read_sources
        tables = read_sources([(name, data)])
        if not tables:
            raise ValueError("no table found in the file")
        return next(iter(tables.values()))
    df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def guess_key(filename: str, columns: list[str]) -> str | None:
    """Which of our files is this? Exact file name first, then best column overlap."""
    base = filename.rsplit("/", 1)[-1].lower()
    for k, (fname, _, _) in SCHEMA.items():
        if base == fname:
            return k
    stem = norm(base.rsplit(".", 1)[0])
    for k, (fname, _, _) in SCHEMA.items():
        if norm(fname.rsplit(".", 1)[0]) in stem:
            return k
    best, score = None, 0.0
    for k in SCHEMA:
        req, _ = wanted(k)
        m = guess_mapping(k, columns)
        s = sum(v is not None for c, v in m.items() if c in req) / len(req)
        if s > score:
            best, score = k, s
    return best if score >= 0.6 else None


def guess_mapping(key: str, columns: list[str], saved: dict | None = None) -> dict[str, str | None]:
    """Our column -> their column (or None). A saved mapping wins when its column still exists."""
    req, extra = wanted(key)
    cols = list(columns)
    by_norm = {norm(c): c for c in cols}
    out: dict[str, str | None] = {}
    used: set[str] = set()
    for ours in req + extra:
        pick = None
        if saved and saved.get(ours) in cols:
            pick = saved[ours]
        elif norm(ours) in by_norm:
            pick = by_norm[norm(ours)]
        else:
            for syn in SYNONYMS.get(ours, []):
                if norm(syn) in by_norm and by_norm[norm(syn)] not in used:
                    pick = by_norm[norm(syn)]
                    break
            if pick is None:
                close = difflib.get_close_matches(norm(ours), [n for n in by_norm if by_norm[n] not in used],
                                                  n=1, cutoff=0.8)
                pick = by_norm[close[0]] if close else None
        if pick is not None and pick in used:
            pick = None
        out[ours] = pick
        if pick:
            used.add(pick)
    return out


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    """A copy with our column names (only mapped columns kept, in our order)."""
    keep = {ours: theirs for ours, theirs in mapping.items() if theirs}
    return pd.DataFrame({ours: df[theirs] for ours, theirs in keep.items()})


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()
