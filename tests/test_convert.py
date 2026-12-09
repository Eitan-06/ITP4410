"""The 'convert any export' feature: reading messy files, applying a recipe, reusing it."""
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import convert as C  # noqa: E402
from agent import pipeline as P  # noqa: E402
from agent.io import blank_file, default_paths, load_config  # noqa: E402
from agent.llm import LLM  # noqa: E402

MESSY = ROOT / "data" / "messy_exports"


def tables():
    return C.read_sources([(p.name, p.read_bytes()) for p in sorted(MESSY.glob("*")) if p.suffix != ".json"])


def test_reads_excel_with_title_rows_and_footer():
    t = tables()
    assert list(t["item_library.xlsx"].columns)[:2] == ["Item Name", "SKU"]   # title rows skipped
    assert len(t["item_library.xlsx"]) == 150
    raw = b"Sales report\nStore 1\n\nDate,Item,Qty\n1/2/2026,Milk,3\n1/2/2026,Milk,2\nTotal,,5\n"
    df = C.read_sources([("r.csv", raw)])["r.csv"]
    assert list(df.columns) == ["Date", "Item", "Qty"] and len(df) == 2       # footer "Total" dropped


def test_recipe_rebuilds_the_store_exactly():
    """Transactions summed per day give the same forecast as the clean sample files."""
    recipe = json.loads((MESSY / "recipe_from_ai.json").read_text())
    res = C.convert(tables(), recipe)
    assert all(not r["error"] for r in res.values())
    sales = res["sales_history"]["df"]
    assert set(sales.columns) == {"date", "sku", "units_sold"} and sales["date"].str.match(r"\d{4}-\d\d-\d\d").all()
    assert res["skus"]["df"]["unit_cost"].map(float).gt(0).all()                # "$2.80" read as 2.8
    paths = {k: io.BytesIO(r["df"].to_csv(index=False).encode()) for k, r in res.items() if r["df"] is not None}
    for k in ("events", "last_cycle", "replies"):
        paths.setdefault(k, blank_file(k))
    cfg = load_config(); cfg["today"] = "2026-11-16"
    llm = LLM(cfg, enabled=False)
    ref_paths = default_paths(); ref_paths["events"] = blank_file("events")
    a = P.run_agent(paths, cfg, llm).plan.set_index("sku")["avg_daily_demand"]
    b = P.run_agent(ref_paths, cfg, llm).plan.set_index("sku")["avg_daily_demand"]
    assert (a.round(6) == b.reindex(a.index).round(6)).all()


def test_saved_recipe_is_reused_when_columns_match():
    recipe = json.loads((MESSY / "recipe_from_ai.json").read_text())
    t = tables()
    saved = C.remember(recipe, t)
    renamed = {n.replace("item_library", "items_week2"): df for n, df in t.items()}
    again = C.reuse(saved, renamed)
    assert again and any(f["source"] == "items_week2.xlsx" for f in again["files"])
    t2 = dict(renamed); t2["items_week2.xlsx"] = t2["items_week2.xlsx"].rename(columns={"SKU": "Code"})
    assert C.reuse(saved, t2) is None                                            # layout changed -> ask AI again


def test_rules_fallback_without_ai():
    raw = b"Item Code,Qty On Hand\nA1,5\nA2,0\n"
    t = C.read_sources([("stock.csv", raw)])
    res = C.convert(t, C.rules_recipe(t))
    assert res["inventory"]["df"].to_dict("records") == [{"sku": "A1", "on_hand": "5"}, {"sku": "A2", "on_hand": "0"}]


def test_missing_required_data_is_reported_not_invented():
    t = {"x.csv": pd.DataFrame({"Item": ["a"], "Qty": ["1"]})}
    spec = {"target": "sales_history", "source": "x.csv", "mode": "sum", "key": ["date", "sku"],
            "columns": [{"target": "sku", "from": "Item", "value": None, "lookup_from": None, "lookup": []},
                        {"target": "units_sold", "from": "Qty", "value": None, "lookup_from": None, "lookup": []}],
            "assumed": []}
    res = C.convert(t, {"files": [spec]})
    assert res["sales_history"]["error"] and "Day of the sale" in res["sales_history"]["error"]
