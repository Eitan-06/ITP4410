"""Column matching for real register exports. Run: pytest"""
import io

from agent import columns as C
from agent.io import read_table


def test_guesses_common_export_names():
    m = C.guess_mapping("inventory", ["Item Code", "Qty On Hand", "Location"])
    assert m["sku"] == "Item Code" and m["on_hand"] == "Qty On Hand"
    m = C.guess_mapping("sales_history", ["Business Date", "UPC", "Qty Sold", "Net Sales $"])
    assert (m["date"], m["sku"], m["units_sold"]) == ("Business Date", "UPC", "Qty Sold")


def test_file_kind_from_name_or_columns():
    assert C.guess_key("skus.csv", []) == "skus"
    assert C.guess_key("POS export.csv", ["Business Date", "UPC", "Qty Sold"]) == "sales_history"
    assert C.guess_key("random.csv", ["a", "b"]) is None


def test_saved_mapping_wins():
    m = C.guess_mapping("inventory", ["Code", "Stock A", "Stock B"], saved={"sku": "Code", "on_hand": "Stock B"})
    assert m["on_hand"] == "Stock B"


def test_mapped_file_passes_validation():
    df = C.read_any(b"Item Code,Qty On Hand\nA1,5\nA2,0\n")
    out = C.apply_mapping(df, C.guess_mapping("inventory", list(df.columns)))
    assert list(read_table("inventory", io.BytesIO(C.to_csv_bytes(out))).columns) == ["sku", "on_hand"]


def test_no_column_used_twice():
    m = C.guess_mapping("sales_history", ["Date", "SKU", "Qty"])
    picked = [v for v in m.values() if v]
    assert len(picked) == len(set(picked))
