"""Steps 6, 7, 8, 9, 11, 12, 13, 17: all the math, as plain pandas functions.

DESIGN RULE: the LLM never calculates or changes a number. Every quantity the
planner sees comes from the functions in this file, which are unit tested
(tests/test_calc.py). The LLM only explains and writes.

Formulas (all parameters in config.yaml):
  avg_daily_demand  = mean daily units over the last `demand_window_days`,
                      with outlier days removed
  sigma_daily       = std dev of the same clean daily series
  forecast(day)     = avg_daily_demand x (1 + event lift % / 100) for that date
  lead_time_demand  = sum of forecast over the supplier lead time
  safety_stock      = z x sigma_daily x sqrt(lead_time_days)
  reorder_point     = lead_time_demand + safety_stock
  review_demand     = sum of forecast over the review period after arrival
  target_stock      = reorder_point + review_demand
  position          = on_hand + on_order (open POs)
  weeks_of_supply   = position / (avg_daily_demand x 7)
  order_qty         = max(0, target_stock - position), rounded UP to the case
                      pack, then raised to the minimum order quantity (MOQ)
  perishable cap    = never order more than can sell within shelf life
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ step 6
def build_master(t: dict[str, pd.DataFrame], quarantined: set[str]) -> pd.DataFrame:
    """Join inventory + SKU master + supplier terms + open POs into one table.

    Replaces the planner's VLOOKUP master sheet. Quarantined SKUs are kept
    in the table (so they can be shown) but marked and never ordered.
    """
    skus = t["skus"].copy()
    for col in ["unit_cost", "unit_price", "shelf_life_days", "case_pack", "moq_units",
                "standard_order_qty"]:
        if col in skus:
            skus[col] = pd.to_numeric(skus[col], errors="coerce")

    if "unit_price" not in skus:          # optional column: fall back to cost so value math still works
        skus["unit_price"] = skus["unit_cost"]

    sups = t["suppliers"].copy()
    sups["lead_time_days"] = pd.to_numeric(sups["lead_time_days"].replace("", np.nan), errors="coerce")
    sups["min_order_value"] = pd.to_numeric(sups["min_order_value"], errors="coerce")
    sups = sups.rename(columns={"name": "supplier_name", "email": "supplier_email"})

    inv = t["inventory"].drop_duplicates("sku", keep="first").copy()
    inv["on_hand"] = pd.to_numeric(inv["on_hand"].replace("", np.nan), errors="coerce")

    pos = t["open_pos"].copy()
    if len(pos):
        pos["qty"] = pd.to_numeric(pos["qty"], errors="coerce")
        pos["expected_dt"] = pd.to_datetime(pos["expected_date"], format="%Y-%m-%d", errors="coerce")
        on_order = pos.dropna(subset=["qty"]).groupby("sku")["qty"].sum()
    else:
        on_order = pd.Series(dtype=float)

    m = skus.merge(inv[["sku", "on_hand"]], on="sku", how="left")
    m = m.merge(sups[["supplier_id", "supplier_name", "supplier_email", "lead_time_days",
                      "min_order_value"]], on="supplier_id", how="left")
    m["on_order"] = m["sku"].map(on_order).fillna(0).astype(float)
    m["quarantined"] = m["sku"].isin(quarantined)
    return m


# ------------------------------------------------------------------ demand
def daily_matrix(sales: pd.DataFrame, today: date, window_days: int) -> pd.DataFrame:
    """SKU x day table of units sold for the last `window_days` days (missing days = 0)."""
    s = sales.copy()
    s["date"] = pd.to_datetime(s["date"], errors="coerce")
    s["units_sold"] = pd.to_numeric(s["units_sold"], errors="coerce")
    s = s.dropna(subset=["date", "units_sold"])
    start = pd.Timestamp(today - timedelta(days=window_days))
    end = pd.Timestamp(today - timedelta(days=1))
    s = s[(s["date"] >= start) & (s["date"] <= end)]
    days = pd.date_range(start, end, freq="D")
    mat = s.pivot_table(index="sku", columns="date", values="units_sold", aggfunc="sum")
    return mat.reindex(columns=days).fillna(0)


def demand_stats(mat: pd.DataFrame, outlier_sigma: float) -> pd.DataFrame:
    """Average and std dev of daily demand, with outlier days removed.

    An outlier is a day above median + k x robust sigma, where robust sigma
    is 1.4826 x MAD (floored at sqrt(median) so low sellers aren't over-flagged).
    """
    rows = []
    for sku, vals in mat.iterrows():
        v = vals.to_numpy(dtype=float)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        robust = max(1.4826 * mad, math.sqrt(max(med, 1.0)))
        limit = med + outlier_sigma * robust
        out_mask = (v > limit) & (v >= 10)
        clean = v[~out_mask]
        rows.append({
            "sku": sku,
            "avg_daily_demand": float(clean.mean()) if len(clean) else 0.0,
            "sigma_daily": float(clean.std(ddof=0)) if len(clean) else 0.0,
            "outlier_days": int(out_mask.sum()),
            "outlier_max": float(v[out_mask].max()) if out_mask.any() else 0.0,
            "units_last_7d": float(v[-7:].sum()),
        })
    return pd.DataFrame(rows)


def lift_table(events: pd.DataFrame, skus: pd.DataFrame, today: date, horizon: int):
    """SKU x future-day multiplier (1 + lift%) from the events calendar."""
    days = pd.date_range(pd.Timestamp(today + timedelta(days=1)), periods=horizon, freq="D")
    lift = pd.DataFrame(1.0, index=skus["sku"], columns=days)
    names = {}
    if events is None or events.empty:
        return lift, names
    for _, e in events.iterrows():
        try:
            s, f = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
            pct = float(e["lift_pct"])
        except Exception:
            continue
        value = str(e["scope_value"]).strip()
        if str(e["scope_type"]).strip().lower() == "sku":   # matching ignores case and spaces
            targets = [k for k in lift.index if str(k).strip().upper() == value.upper()]
        else:
            targets = list(skus.loc[skus["category"].astype(str).str.strip().str.lower() == value.lower(), "sku"])
        cols = [d for d in days if s <= d <= f]
        if not targets or not cols:
            continue
        lift.loc[targets, cols] = lift.loc[targets, cols] * (1 + pct / 100.0)
        for sku in targets:
            names.setdefault(sku, set()).add(f"{e['name']} (+{pct:g}%)")
    return lift, {k: "; ".join(sorted(v)) for k, v in names.items()}


# ------------------------------------------------------------------ steps 8 and 11
def round_order(raw: float, case_pack: int, moq: int) -> int:
    """Round UP to whole cases, then raise to the minimum order quantity."""
    if raw <= 0:
        return 0
    qty = int(math.ceil(raw / case_pack - 1e-9) * case_pack)
    if qty < moq:
        qty = int(math.ceil(moq / case_pack) * case_pack)
    return qty


def compute_plan(master: pd.DataFrame, stats: pd.DataFrame, lift: pd.DataFrame,
                 event_names: dict, cfg: dict) -> pd.DataFrame:
    """Steps 7-8: weeks of supply, safety stock, reorder point, target stock."""
    p = cfg["planning"]
    R, z = int(p["review_period_days"]), float(p["service_level_z"])
    df = master.merge(stats, on="sku", how="left")
    for c in ["avg_daily_demand", "sigma_daily", "outlier_days", "outlier_max", "units_last_7d"]:
        df[c] = df[c].fillna(0.0)
    df["event"] = df["sku"].map(event_names).fillna("")

    out = []
    for _, r in df.iterrows():
        rec = r.to_dict()
        lt = r["lead_time_days"]
        usable = (not r["quarantined"]) and pd.notna(lt) and pd.notna(r["on_hand"])
        rec["usable"] = bool(usable)
        if not usable:
            for k in ["lead_time_demand", "safety_stock", "reorder_point", "review_demand",
                      "target_stock", "position", "weeks_of_supply", "raw_need", "shelf_window_demand"]:
                rec[k] = np.nan
            out.append(rec)
            continue
        avg = float(r["avg_daily_demand"])
        lt = int(lt)
        fc = avg * lift.loc[r["sku"]].to_numpy()        # daily forecast with event lifts
        ltd = float(fc[:lt].sum())
        rvd = float(fc[lt:lt + R].sum())
        # Periodic review: stock must cover the review period AND the lead time, so safety stock
        # protects sqrt(P + L) days of uncertainty (textbook). "lead_only" is the continuous-review version.
        exposure = lt + R if p.get("safety_stock_mode", "review_plus_lead") == "review_plus_lead" else lt
        ss = z * float(r["sigma_daily"]) * math.sqrt(exposure)
        position = float(r["on_hand"]) + float(r["on_order"])
        rec.update(
            lead_time_demand=ltd, safety_stock=ss, reorder_point=ltd + ss, review_demand=rvd,
            target_stock=ltd + ss + rvd, position=position,
            weeks_of_supply=(position / (avg * 7)) if avg > 0 else np.inf,
            raw_need=max(0.0, ltd + ss + rvd - position),
            # demand that can sell between arrival and the end of shelf life (perishable cap)
            shelf_window_demand=float(fc[lt:lt + int(r["shelf_life_days"])].sum()),
        )
        out.append(rec)
    return pd.DataFrame(out)


def order_quantities(plan: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Step 11: order qty = need rounded up to case pack, raised to MOQ, capped for shelf life."""
    life_limit = cfg["planning"]["perishable_shelf_life_days"]
    plan = plan.copy()
    qtys, capped, caps = [], [], []
    for _, r in plan.iterrows():
        if not r["usable"] or r["avg_daily_demand"] <= 0:
            qtys.append(0); capped.append(False); caps.append(np.nan)
            continue
        cp, moq = int(r["case_pack"]), int(r["moq_units"])
        qty = round_order(r["raw_need"], cp, moq)
        was_capped, cap_units = False, np.nan
        if r["shelf_life_days"] <= life_limit and qty > 0:
            left_at_arrival = max(0.0, r["position"] - r["lead_time_demand"])
            cap_units = max(0.0, r["shelf_window_demand"] - left_at_arrival)
            if qty > cap_units:
                new_qty = int(math.floor(cap_units / cp) * cp)
                if new_qty < moq:
                    new_qty = 0
                qty, was_capped = new_qty, True
        qtys.append(int(qty)); capped.append(was_capped); caps.append(cap_units)
    plan["order_qty"] = qtys
    plan["perishable_capped"] = capped
    plan["cap_units"] = caps
    plan["order_value"] = (plan["order_qty"] * plan["unit_cost"]).round(2)
    return plan


# ------------------------------------------------------------------ step 9
def risk_flags(plan: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Step 9 (Judge, agent flags for review): rule-based risk flags with the facts behind them."""
    p = cfg["planning"]
    rows = []

    def add(r, code, facts):
        rows.append({"sku": r["sku"], "name": r["name"], "supplier_id": r["supplier_id"],
                     "flag": code, "facts": facts, "reason": ""})

    for _, r in plan.iterrows():
        if not r["usable"]:
            continue
        oh, avg = float(r["on_hand"]), float(r["avg_daily_demand"])
        if avg == 0:
            add(r, "No recent sales", f"0 units sold in the last {p['demand_window_days']} days; on hand {oh:g}")
            continue
        if oh <= 0:
            add(r, "Out of stock", f"on hand {oh:g}; on order {r['on_order']:g}; avg daily demand {avg:.1f}")
        if oh < r["lead_time_demand"] and r["on_order"] == 0 and oh > 0:
            add(r, "Stockout before next delivery",
                f"on hand {oh:g} covers {oh/avg:.1f} days; lead time {int(r['lead_time_days'])} days")
        if r["weeks_of_supply"] > p["overstock_weeks"]:
            add(r, "Overstock", f"{r['weeks_of_supply']:.1f} weeks of supply")
        if r["shelf_life_days"] <= p["perishable_shelf_life_days"]:
            sells_in_life = avg * r["shelf_life_days"]
            if oh > sells_in_life:
                add(r, "Spoilage risk", f"on hand {oh:g} but only about {sells_in_life:.0f} sell within "
                                       f"{int(r['shelf_life_days'])} day shelf life")
        if r["outlier_days"] > 0:
            add(r, "Sales outlier removed", f"{int(r['outlier_days'])} unusual day(s) up to "
                                           f"{r['outlier_max']:g} units excluded from the average")
        if r["event"]:
            add(r, "Upcoming event", r["event"])
    return pd.DataFrame(rows, columns=["sku", "name", "supplier_id", "flag", "facts", "reason"])


# ------------------------------------------------------------------ step 12
def exception_candidates(plan: pd.DataFrame, t: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    """Step 12: rule-based exception RECOMMENDATIONS (expedite / delay / skip / markdown).

    These are suggestions only. The planner accepts or rejects them at step 14.
    """
    p = cfg["planning"]
    pos = t["open_pos"]
    rows = []
    for _, r in plan.iterrows():
        if not r["usable"] or r["avg_daily_demand"] == 0:
            continue
        oh, avg = float(r["on_hand"]), float(r["avg_daily_demand"])
        lt = int(r["lead_time_days"])
        # expedite only when stock runs out in less than HALF the lead time
        if r["order_qty"] > 0 and oh < avg * lt * 0.5 and r["on_order"] == 0:
            rows.append({"sku": r["sku"], "name": r["name"], "supplier_id": r["supplier_id"],
                         "recommendation": "Expedite",
                         "facts": f"on hand {oh:g} lasts about {oh/avg:.1f} days but lead time is {lt} days",
                         "reason": ""})
        if r["weeks_of_supply"] > p["overstock_weeks"] and r["sku"] in set(pos["sku"]):
            po_ids = ", ".join(sorted(pos.loc[pos["sku"] == r["sku"], "po_id"].unique()))
            rows.append({"sku": r["sku"], "name": r["name"], "supplier_id": r["supplier_id"],
                         "recommendation": "Delay open PO",
                         "facts": f"{r['weeks_of_supply']:.1f} weeks of supply and open {po_ids}",
                         "reason": ""})
        elif r["weeks_of_supply"] > p["overstock_weeks"]:
            rows.append({"sku": r["sku"], "name": r["name"], "supplier_id": r["supplier_id"],
                         "recommendation": "Skip this cycle",
                         "facts": f"{r['weeks_of_supply']:.1f} weeks of supply", "reason": ""})
        if r["shelf_life_days"] <= p["perishable_shelf_life_days"] and oh > avg * r["shelf_life_days"]:
            rows.append({"sku": r["sku"], "name": r["name"], "supplier_id": r["supplier_id"],
                         "recommendation": "Markdown to sell before expiry",
                         "facts": f"on hand {oh:g}, about {avg*r['shelf_life_days']:.0f} sell within shelf life",
                         "reason": ""})
    return pd.DataFrame(rows, columns=["sku", "name", "supplier_id", "recommendation", "facts", "reason"])


# ------------------------------------------------------------------ step 13
def draft_pos(plan: pd.DataFrame, cfg: dict, today: date) -> list[dict]:
    """Step 13: group order lines into one DRAFT PO per supplier, with guardrail flags."""
    g = cfg["guardrails"]
    lines = plan[(plan["order_qty"] > 0) & (plan["usable"])].copy()
    pos = []
    for sid, grp in lines.groupby("supplier_id"):
        first = grp.iloc[0]
        po_lines, flags = [], []
        for _, r in grp.sort_values("sku").iterrows():
            line_flags = []
            std = float(r["standard_order_qty"])
            if std > 0 and r["order_qty"] > g["max_multiple_of_normal"] * std:
                line_flags.append(f"More than {g['max_multiple_of_normal']:g}x the usual order of {int(std)}")
            if r["perishable_capped"]:
                line_flags.append("Capped for shelf life")
            if r["event"]:
                line_flags.append(f"Event: {r['event']}")
            po_lines.append({
                "sku": r["sku"], "name": r["name"], "qty": int(r["order_qty"]),
                "case_pack": int(r["case_pack"]), "unit_cost": float(r["unit_cost"]),
                "line_value": round(float(r["order_qty"] * r["unit_cost"]), 2),
                "standard_order_qty": int(std), "flags": line_flags,
            })
        total = round(sum(l["line_value"] for l in po_lines), 2)
        if total > g["po_value_limit"]:
            flags.append(f"PO value ${total:,.2f} is over the ${g['po_value_limit']:,.0f} limit")
        if total < float(first["min_order_value"]):
            flags.append(f"Below supplier minimum order of ${float(first['min_order_value']):,.0f}")
        if any(l["flags"] for l in po_lines if any("x the usual" in f for f in l["flags"])):
            flags.append("Has lines over 2x the usual order")
        delivery = today + timedelta(days=int(first["lead_time_days"]))
        pos.append({
            "po_id": f"DRAFT-{today:%Y%m%d}-{sid}", "supplier_id": sid,
            "supplier_name": first["supplier_name"], "supplier_email": first["supplier_email"],
            "requested_delivery": delivery.isoformat(), "lines": po_lines, "total_value": total,
            # PO-level flags (over $ limit, below supplier minimum, lines over 2x) require an
            # active approval; line notes like events or shelf-life caps are informational only
            "flags": flags, "needs_explicit_approval": bool(flags),
            "status": "DRAFT",
        })
    return pos


# ------------------------------------------------------------------ step 17
def cycle_review(t: dict[str, pd.DataFrame], plan: pd.DataFrame) -> dict:
    """Step 17: how did last cycle's fixed standard order perform?"""
    lc = t["last_cycle"].copy()
    for c in ["ordered_qty", "units_sold", "lost_sales_units", "stockout_days", "ending_on_hand"]:
        lc[c] = pd.to_numeric(lc[c], errors="coerce").fillna(0)
    lc = lc.merge(plan[["sku", "name", "unit_cost", "unit_price", "avg_daily_demand", "order_qty"]],
                  on="sku", how="left")
    lc["excess_units"] = (lc["ending_on_hand"] - lc["avg_daily_demand"] * 14).clip(lower=0).round()
    lc["excess_value"] = (lc["excess_units"] * lc["unit_cost"]).round(2)
    lc["lost_sales_value"] = (lc["lost_sales_units"] * lc["unit_price"]).round(2)
    stockouts = lc[lc["stockout_days"] > 0].sort_values("lost_sales_value", ascending=False)
    excess = lc[lc["excess_units"] > 0].sort_values("excess_value", ascending=False)
    return {
        "skus_with_stockouts": int(len(stockouts)),
        "total_stockout_days": int(lc["stockout_days"].sum()),
        "lost_sales_value": round(float(lc["lost_sales_value"].sum()), 2),
        "skus_with_excess": int(len(excess)),
        "excess_value": round(float(lc["excess_value"].sum()), 2),
        "top_stockouts": stockouts[["sku", "name", "stockout_days", "lost_sales_units",
                                    "lost_sales_value"]].head(5),
        "top_excess": excess[["sku", "name", "excess_units", "excess_value"]].head(5),
        "table": lc,
    }
