"""Supabase storage tests with an in-memory fake client (no network). Run: pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import pipeline as P, review as R, store  # noqa: E402
from agent.io import default_paths, load_config  # noqa: E402
from agent.llm import LLM  # noqa: E402

CFG = load_config()


class FakeQuery:
    def __init__(self, db, table):
        self.db, self.table, self.op, self.payload, self.filters = db, table, None, None, {}

    def upsert(self, row, on_conflict=None):
        self.op, self.payload = "upsert", row
        return self

    def insert(self, rows):
        self.op, self.payload = "insert", rows
        return self

    def delete(self):
        self.op = "delete"
        return self

    def select(self, cols="*"):
        self.op = "select"
        return self

    def order(self, col, desc=False):
        self.filters["_order"] = (col, desc)
        return self

    def limit(self, n):
        return self

    def in_(self, col, vals):
        self.filters[col] = ("in", list(vals))
        return self

    def eq(self, col, val):
        self.filters[col] = val
        return self

    def execute(self):
        rows = self.db.setdefault(self.table, [])
        if self.op == "upsert":
            existing = next((r for r in rows if r["run_key"] == self.payload["run_key"]), None)
            if existing:
                existing.update(self.payload)
            else:
                rows.append({"id": f"cycle-{len(rows) + 1}", **self.payload})
            return type("R", (), {"data": [existing or rows[-1]]})
        if self.op == "select":
            def match(r):
                for k, v in self.filters.items():
                    if k == "_order":
                        continue
                    if isinstance(v, tuple) and v[0] == "in":
                        if r.get(k) not in v[1]:
                            return False
                    elif r.get(k) != v:
                        return False
                return True
            return type("R", (), {"data": [dict(r) for r in rows if match(r)]})
        if self.op == "delete":
            self.db[self.table] = [r for r in rows if any(r.get(k) != v for k, v in self.filters.items())]
        if self.op == "insert":
            rows.extend(self.payload)
        return type("R", (), {"data": []})


class FakeSupabase:
    def __init__(self):
        self.db = {}

    def table(self, name):
        return FakeQuery(self.db, name)


def test_save_cycle_writes_all_tables_and_is_idempotent(monkeypatch):
    fake = FakeSupabase()
    monkeypatch.setattr(store, "configured", lambda: True)
    monkeypatch.setattr(store, "client", lambda: fake)
    run = P.run_all(default_paths(), CFG, LLM(CFG, enabled=False))
    R.review_all(run)
    ok, msg = store.save_cycle(run)
    assert ok, msg
    assert len(fake.db["cycles"]) == 1
    assert len(fake.db["purchase_orders"]) == len(run.pos)
    assert len(fake.db["ai_reviews"]) == len(run.pos)
    assert len(fake.db["email_drafts"]) == len(run.emails) + len(run.followups)
    ok, _ = store.save_cycle(run)          # saving again replaces, never duplicates
    assert ok and len(fake.db["cycles"]) == 1 and len(fake.db["purchase_orders"]) == len(run.pos)


def test_save_cycle_without_config_is_a_no_op(monkeypatch):
    monkeypatch.setattr(store, "configured", lambda: False)
    run = P.run_agent(default_paths(), CFG, LLM(CFG, enabled=False))
    assert store.save_cycle(run) == (False, "Supabase not configured")


def test_history_queries_summarize_saved_cycles(monkeypatch):
    fake = FakeSupabase()
    monkeypatch.setattr(store, "configured", lambda: True)
    monkeypatch.setattr(store, "client", lambda: fake)
    run = P.run_all(default_paths(), CFG, LLM(CFG, enabled=False))
    R.review_all(run)
    for i, r in enumerate(run.reviews.values()):
        r["planner_action"], r["agreed"] = "approve", i != 0   # disagreed once
    fake.db.setdefault("cycles", [])
    assert store.save_cycle(run)[0]
    fake.db["cycles"][0]["created_at"] = "2026-11-16T09:00:00+00:00"
    cycles = store.list_cycles()
    assert len(cycles) == 1
    c = cycles[0]
    assert c["orders"] == len(run.pos) and c["approved"] == len(run.pos)
    assert abs(c["approved_value"] - sum(p["total_value"] for p in run.pos)) < 0.01
    assert abs(c["agreement"] - (len(run.pos) - 1) / len(run.pos)) < 1e-9
    detail = store.cycle_detail(c["id"])
    assert len(detail["purchase_orders"]) == len(run.pos) and len(detail["ai_reviews"]) == len(run.pos)
