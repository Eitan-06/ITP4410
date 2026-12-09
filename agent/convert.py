"""Convert a store's own exports (Excel, CSV, TSV, JSON; any layout) into ReorderDesk's files.

The AI only sees column names and a few sample rows per table and returns a *recipe*
(which table and column feeds each of our columns, constants for what's missing). The code
below applies that recipe to every row, so no numbers are retyped by the model and every
assumed value is listed for the planner to check before anything is saved.
"""
from __future__ import annotations

import csv
import io
import json
import re

import pandas as pd

from .columns import DESCRIBE, EXTRA, guess_key, guess_mapping, wanted
from .io import OPTIONAL, SCHEMA, DataError, read_table
from .llm import prompt

TARGETS = ["inventory", "sales_history", "open_pos", "skus", "suppliers", "events"]
FORMATS = ["csv", "xlsx", "xls", "xlsm", "tsv", "txt", "json"]
DATE_COLS = {"date", "order_date", "expected_date", "start", "end", "last_count_date"}
NUM_COLS = {"on_hand", "units_sold", "qty", "unit_cost", "unit_price", "shelf_life_days", "case_pack",
            "moq_units", "standard_order_qty", "lead_time_days", "min_order_value", "lift_pct"}
INT_COLS = {"on_hand", "units_sold", "qty", "shelf_life_days", "case_pack", "moq_units",
            "standard_order_qty", "lead_time_days"}
DEFAULTS = {"case_pack": 1, "moq_units": 1, "standard_order_qty": 0, "lead_time_days": 3,
            "min_order_value": 0, "status": "open", "email": "", "shelf_life_days": 365,
            "category": "General", "unit_cost": 0}
MAX_ROWS = 500_000


# ----------------------------------------------------------------------------- reading
def _header_row(raw: pd.DataFrame) -> int:
    """Exports often start with title lines ("Item Library Export", a date). Use the first row
    that is about as full as the fullest row near the top, and mostly text."""
    top = raw.head(20)
    filled = top.apply(lambda r: sum(str(v).strip() not in ("", "nan", "None") for v in r), axis=1)
    if filled.empty:
        return 0
    best = filled.max()
    for i, n in filled.items():
        texty = sum(bool(re.search(r"[A-Za-z]", str(v))) for v in top.loc[i])
        if n >= max(2, 0.7 * best) and texty >= 0.6 * n:
            return int(i)
    return 0


def _frame(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        return raw
    h = _header_row(raw)
    cols, seen = [], {}
    for c in raw.iloc[h]:
        c = str(c).strip()
        c = "" if c in ("nan", "None") else c
        c = c or f"column_{len(cols) + 1}"
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
    df = raw.iloc[h + 1:].copy()
    df.columns = cols
    df = df.fillna("").astype(str).replace({"nan": "", "None": "", "NaT": ""})
    df = df[df.apply(lambda r: any(str(v).strip() for v in r), axis=1)]
    # drop summary lines like "Total" / "Grand total" / "Subtotal" at the bottom of reports
    first = df.iloc[:, 0].str.strip().str.lower() if len(df.columns) else pd.Series(dtype=str)
    df = df[~first.str.match(r"^(grand |sub)?total\b")]
    return df.reset_index(drop=True).head(MAX_ROWS)


def read_sources(files: list[tuple[str, bytes]]) -> dict[str, pd.DataFrame]:
    """Every table in the uploads: one per CSV, one per non-empty Excel sheet."""
    out = {}
    for name, data in files:
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else "csv"
        try:
            if ext in ("xlsx", "xlsm", "xls"):
                sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=str)
                for sheet, raw in sheets.items():
                    df = _frame(raw)
                    if not df.empty:
                        out[name if len(sheets) == 1 else f"{name} › {sheet}"] = df
                continue
            if ext == "json":
                obj = json.loads(data.decode("utf-8-sig"))
                if isinstance(obj, dict):   # {"items": [...]} → the first list of records inside
                    obj = next((v for v in obj.values() if isinstance(v, list)), [obj])
                df = pd.json_normalize(obj).fillna("").astype(str).replace({"nan": "", "None": ""})
            else:
                text = data.decode("utf-8-sig", errors="replace")
                sep = "\t" if ext == "tsv" or text.split("\n", 1)[0].count("\t") > text.split("\n", 1)[0].count(",") \
                    else None
                if sep is None:
                    try:
                        sep = csv.Sniffer().sniff(text[:20000], delimiters=",;|\t").delimiter
                    except csv.Error:
                        sep = ","
                rows = [r for r in csv.reader(io.StringIO(text), delimiter=sep) if any(c.strip() for c in r)]
                width = max((len(r) for r in rows), default=0)
                raw = pd.DataFrame([r + [""] * (width - len(r)) for r in rows])
                df = _frame(raw)
            if not df.empty:
                out[name] = df
        except Exception as exc:  # noqa: BLE001
            raise DataError(f"Couldn't read {name}: {str(exc)[:150]}") from exc
    return out


def describe_tables(tables: dict[str, pd.DataFrame], rows: int = 5) -> str:
    parts = []
    for name, df in tables.items():
        sample = df.head(rows).to_csv(index=False)[:2500]
        few = []
        for c in df.columns:
            vals = df[c].str.strip().replace("", pd.NA).dropna().unique()
            if 1 < len(vals) <= 40 and not all(re.fullmatch(r"[\d.,$%-]+", v) for v in vals):
                few.append(f"- {c}: {json.dumps(sorted(map(str, vals)))}")
        cats = ("All values of short-list columns:\n" + "\n".join(few) + "\n") if few else ""
        parts.append(f'### Table "{name}" ({len(df):,} rows)\nColumns: {json.dumps(list(df.columns))}\n'
                     f"First rows:\n```\n{sample}```\n{cats}")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------- recipe
COLUMN_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string"},
        "from": {"type": ["string", "null"]},
        "value": {"type": ["string", "null"]},
        "lookup_from": {"type": ["string", "null"]},
        "lookup": {"type": "array", "items": {
            "type": "object", "properties": {"match": {"type": "string"}, "value": {"type": "string"}},
            "required": ["match", "value"], "additionalProperties": False}},
    },
    "required": ["target", "from", "value", "lookup_from", "lookup"],
    "additionalProperties": False,
}
RECIPE_SCHEMA = {
    "type": "object",
    "properties": {
        "files": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "enum": TARGETS},
                "source": {"type": ["string", "null"]},
                "mode": {"type": "string", "enum": ["rows", "distinct", "sum"]},
                "key": {"type": "array", "items": {"type": "string"}},
                "columns": {"type": "array", "items": COLUMN_SCHEMA},
                "assumed": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["target", "source", "mode", "key", "columns", "assumed"],
            "additionalProperties": False}},
        "summary": {"type": "string"},
    },
    "required": ["files", "summary"],
    "additionalProperties": False,
}


def ai_recipe(tables: dict[str, pd.DataFrame], llm, business: str = "grocery store") -> dict | None:
    targets = "\n".join(f"- {k}{' (optional)' if k in OPTIONAL else ''}: "
                        f"{', '.join(wanted(k)[0] + EXTRA.get(k, []))}" for k in TARGETS)
    meanings = "\n".join(f"- {c}: {d}" for c, d in DESCRIBE.items())
    return llm.json(prompt("convert", targets=targets, meanings=meanings, tables=describe_tables(tables),
                           business_type=business),
                    purpose="convert uploaded files", schema=RECIPE_SCHEMA, effort="medium",
                    model=getattr(llm, "review_model", None))


def rules_recipe(tables: dict[str, pd.DataFrame]) -> dict:
    """No AI: match each table to our file by its columns, fill the rest with defaults."""
    files, used = [], set()
    for name, df in tables.items():
        key = guess_key(name, list(df.columns))
        if not key or key in used or key not in TARGETS:
            continue
        used.add(key)
        m = guess_mapping(key, list(df.columns))
        files.append({"target": key, "source": name, "mode": "sum" if key == "sales_history" else "rows",
                      "key": ["date", "sku"] if key == "sales_history" else [],
                      "columns": [{"target": c, "from": src, "value": None, "lookup_from": None, "lookup": []}
                                  for c, src in m.items()],
                      "assumed": []})
    return {"files": files, "summary": "Matched your tables by their column names (AI is off, so nothing "
                                       "was combined or estimated)."}


def remember(recipe: dict, tables: dict[str, pd.DataFrame]) -> dict:
    """What to keep per company: the recipe plus each source table's columns."""
    used = {f.get("source") for f in recipe.get("files", []) if f.get("source")}
    return {"recipe": recipe, "sources": {n: list(tables[n].columns) for n in used if n in tables}}


def reuse(saved: dict | None, tables: dict[str, pd.DataFrame]) -> dict | None:
    """Last time's recipe, if this week's exports have the same columns (file names may differ)."""
    if not saved or not saved.get("sources"):
        return None
    rename = {}
    for old, cols in saved["sources"].items():
        hit = next((n for n, df in tables.items() if list(df.columns) == cols and n not in rename.values()), None)
        if hit is None:
            return None
        rename[old] = hit
    recipe = json.loads(json.dumps(saved["recipe"]))
    for f in recipe.get("files", []):
        if f.get("source"):
            f["source"] = rename.get(f["source"], f["source"])
    recipe["summary"] = "Same exports as last time, so your saved conversion was reused (no AI needed)."
    return recipe


# ----------------------------------------------------------------------------- applying it
def _num(s: pd.Series) -> pd.Series:
    clean = s.astype(str).str.replace(r"[,$€£\s]", "", regex=True).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(clean, errors="coerce")


def _date(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce", format="mixed")
    return d.dt.strftime("%Y-%m-%d").fillna("")


def build_file(spec: dict, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Apply one recipe. Returns (frame in our column names, notes about what was assumed)."""
    key = spec["target"]
    req, extra = wanted(key)
    notes = list(spec.get("assumed") or [])
    src = tables.get(spec.get("source") or "")
    n = len(src) if src is not None else 0
    cols = {c["target"]: c for c in spec.get("columns", []) if c.get("target") in req + extra}
    out = pd.DataFrame(index=range(n))
    for col in req + extra:
        c = cols.get(col)
        if c and src is not None and c.get("from") in src.columns:
            out[col] = src[c["from"]].values
        elif c and src is not None and c.get("lookup_from") in src.columns and c.get("lookup"):
            table = {str(p["match"]).strip().lower(): p["value"] for p in c["lookup"]}
            dflt = c.get("value") if c.get("value") not in (None, "") else DEFAULTS.get(col, "")
            out[col] = [table.get(str(v).strip().lower(), dflt) for v in src[c["lookup_from"]]]
        elif c and c.get("value") not in (None, ""):
            out[col] = c["value"]
        elif col in req:
            if col not in DEFAULTS:
                if n or key not in ("open_pos", "events"):
                    raise DataError(f"{SCHEMA[key][0]}: nothing in your files gives “{DESCRIBE.get(col, col)}”.")
                out[col] = ""
            else:
                out[col] = DEFAULTS[col]
                if n:
                    notes.append(f"{col.replace('_', ' ').capitalize()} set to {DEFAULTS[col]!r} for every row "
                                 "(not in your files).")
    out = out.astype(str)
    for col in out.columns:
        if col in DATE_COLS:
            out[col] = _date(out[col])
        elif col in NUM_COLS:
            v = _num(out[col])
            out[col] = v
    mode, keys = spec.get("mode", "rows"), [k for k in spec.get("key", []) if k in out.columns]
    if n and mode == "sum" and keys:
        qty = next((c for c in ("units_sold", "qty", "on_hand") if c in out.columns and c not in keys), None)
        rest = {c: "first" for c in out.columns if c not in keys and c != qty}
        out = out.groupby(keys, as_index=False, sort=True).agg({qty: "sum", **rest} if qty else rest)[list(out.columns)]
    elif n and mode == "distinct" and keys:
        out = out[out[keys].ne("").all(axis=1)].drop_duplicates(keys)
    for col in out.columns:
        if col in NUM_COLS:
            v = pd.to_numeric(out[col], errors="coerce")
            bad = int(v.isna().sum())
            if bad and len(out):
                fill = DEFAULTS.get(col, 0)
                notes.append(f"{bad} row(s) had no usable {col.replace('_', ' ')}; set to {fill}.")
                v = v.fillna(fill)
            out[col] = v.round().astype(int).astype(str) if col in INT_COLS else v.round(2).astype(str)
    for col in DATE_COLS & set(out.columns) & set(req):
        missing = int((out[col] == "").sum())
        if missing and len(out):
            notes.append(f"{missing} row(s) had a date that couldn't be read and were dropped.")
            out = out[out[col] != ""]
    if key == "sales_history" and len(out):
        out = out[pd.to_numeric(out["units_sold"], errors="coerce") > 0]
    return out.reset_index(drop=True), notes


def convert(tables: dict[str, pd.DataFrame], recipe: dict) -> dict:
    """Build every file in the recipe and check it the same way a normal upload is checked.
    Returns {key: {"df", "notes", "source", "error"}}."""
    results = {}
    for spec in recipe.get("files", []):
        key = spec.get("target")
        if key not in TARGETS or key in results:
            continue
        try:
            df, notes = build_file(spec, tables)
            read_table(key, io.BytesIO(df.to_csv(index=False).encode()))
            results[key] = {"df": df, "notes": notes, "source": spec.get("source") or "(defaults only)",
                            "error": ""}
        except DataError as exc:
            results[key] = {"df": None, "notes": [], "source": spec.get("source") or "", "error": str(exc)}
    # cross-file links: items must point at suppliers that exist
    sk, su = results.get("skus", {}).get("df"), results.get("suppliers", {}).get("df")
    if sk is not None and su is not None:
        missing = sorted(set(sk["supplier_id"]) - set(su["supplier_id"]))
        if missing:
            results["skus"]["notes"].append(
                f"{len(missing)} supplier(s) used by items aren't in the supplier list "
                f"(e.g. {', '.join(missing[:3])}); add them or those items can't be ordered.")
    return results
