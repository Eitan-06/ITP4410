"""Steps 1-5: read the input files and validate their structure.

Guardrail #1 (schema validation): every file is checked for required columns
and at least one row BEFORE anything is calculated. A broken file stops the
run with a clear message instead of crashing or producing silent garbage.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "sample"

# file key -> (file name, required columns, which step reads it)
SCHEMA = {
    "inventory":     ("inventory.csv", ["sku", "on_hand"], 1),
    "sales_history": ("sales_history.csv", ["date", "sku", "units_sold"], 2),
    "open_pos":      ("open_pos.csv", ["po_id", "supplier_id", "sku", "qty", "order_date",
                                       "expected_date", "status"], 3),
    "skus":          ("skus.csv", ["sku", "name", "category", "supplier_id", "unit_cost",
                                   "shelf_life_days", "case_pack", "moq_units",
                                   "standard_order_qty"], 4),
    "suppliers":     ("suppliers.csv", ["supplier_id", "name", "email", "lead_time_days",
                                        "min_order_value"], 4),
    "events":        ("events.csv", ["event_id", "name", "start", "end", "scope_type",
                                     "scope_value", "lift_pct"], 5),
    "last_cycle":    ("last_cycle.csv", ["sku", "ordered_qty", "units_sold",
                                         "lost_sales_units", "stockout_days", "ending_on_hand"], 17),
    "replies":       ("supplier_replies.csv", ["reply_id", "po_id", "supplier_id",
                                               "received_at", "body"], 16),
}
# These may legitimately have zero rows (no events planned, no replies yet, first week)
ALLOW_EMPTY = {"events", "replies", "open_pos", "last_cycle"}
# A new store may not have these yet; a blank one (header only) is used when none is given
OPTIONAL = {"events", "replies", "last_cycle"}


def blank_file(key: str) -> io.BytesIO:
    """A header-only CSV for an optional file the planner didn't provide."""
    fname, cols, _ = SCHEMA[key]
    buf = io.BytesIO((",".join(cols) + "\n").encode())
    buf.name = f"{fname} (not provided)"
    return buf


def template_zip() -> bytes:
    """Blank CSV templates (headers only) for all eight files."""
    import zipfile
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for fname, cols, _ in SCHEMA.values():
            z.writestr(fname, ",".join(cols) + "\n")
    return out.getvalue()


class DataError(Exception):
    """A file is unusable. The message is shown to the planner as-is."""


@dataclass
class InputData:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    # Scripts, tests and evals run on the sample data, so they plan as of the sample date.
    # The app replaces this with the real date (or the company's choice) for a company's own files.
    cfg.setdefault("today", cfg.get("sample_today") or date.today().isoformat())
    return cfg


def default_paths(folder: Path = SAMPLE_DIR) -> dict[str, Path]:
    return {key: Path(folder) / spec[0] for key, spec in SCHEMA.items()}


def read_table(key: str, source) -> pd.DataFrame:
    """Read one CSV (path or uploaded file object) and validate its columns."""
    fname, required, step = SCHEMA[key]
    try:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise DataError(f"Step {step}: {fname} is completely empty (no header row).")
    except Exception as exc:  # unreadable file
        raise DataError(f"Step {step}: could not read {fname} ({exc}).")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataError(f"Step {step}: {fname} is missing required column(s): {', '.join(missing)}.")
    if df.empty and key not in ALLOW_EMPTY:
        raise DataError(f"Step {step}: {fname} has a header but no rows.")
    return df.apply(lambda col: col.str.strip())


def load_inputs(paths: dict) -> InputData:
    """Load every file. `paths` maps file key -> path or uploaded file."""
    data = InputData()
    for key in SCHEMA:
        if key not in paths:
            raise DataError(f"No file provided for {SCHEMA[key][0]}.")
        data.tables[key] = read_table(key, paths[key])
        data.sources[key] = str(getattr(paths[key], "name", paths[key]))
    return data
