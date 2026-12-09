"""ReorderDesk: weekly purchasing workspace for the store's supply planner.

Run:  streamlit run app.py
(The original single-screen class demo is kept in app_classic.py.)
"""
from __future__ import annotations

import hmac
import io
import re
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st

from agent import pipeline as P
from agent import assistant as A
from agent import columns as COL
from agent import convert as CONV
from agent import company as CO
from agent import review as R
from agent import store
from agent.io import (OPTIONAL, SAMPLE_DIR, SCHEMA, DataError, blank_file, default_paths, load_config,
                      read_table, template_zip)
from agent.llm import LLM, TIERS
from agent.tools import chat

ROOT = Path(__file__).resolve().parent
BAD_DIR = ROOT / "data" / "bad"
ASSETS = ROOT / "assets"

def secrets_to_env():
    """Hosted on Streamlit Cloud, keys live in the app's Secrets box. The app reads keys from environment
    variables, so copy them over (also handles secrets saved under a [section] header). No-op locally."""
    import os
    try:
        items = {k: st.secrets[k] for k in st.secrets}
    except Exception:  # noqa: BLE001  (no secrets file: running locally with .env)
        return
    flat = {}
    for k, v in items.items():
        if hasattr(v, "items"):
            flat.update({kk: vv for kk, vv in v.items() if not hasattr(vv, "items")})
        else:
            flat[k] = v
    for k, v in flat.items():
        if isinstance(v, (str, int, float)) and str(v).strip() and not os.environ.get(k):
            os.environ[k] = str(v).strip()


secrets_to_env()
st.set_page_config(page_title="ReorderDesk", page_icon=str(ASSETS / "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")
BASE_CFG = load_config()   # config.yaml defaults; each company's own settings go on top after sign-in
cfg = BASE_CFG
ss = st.session_state
for k, v in {"run": None, "stage": "start", "chat": [], "loaded_at": time.time(), "use_llm": True,
             "scenario": "Your files", "uploads": {}, "promos": [], "run_error": None,
             "decision_note": "", "overrides": {}, "ed_ver": {}, "decisions": {},
             "ai_tier": cfg["llm"].get("tier", "balanced"), "po_chat": {}, "company": None}.items():
    ss.setdefault(k, v)

FILE_LABELS = {
    "inventory": "Inventory on hand", "sales_history": "Sales history", "open_pos": "Open purchase orders",
    "skus": "Item master", "suppliers": "Supplier list", "events": "Events & promotions calendar",
    "last_cycle": "Last cycle results", "replies": "Supplier replies inbox",
}
# "Your files" starts empty: nothing is loaded until the planner uploads it.
SAMPLE = "Sample store (demo data)"
SCENARIOS = {"Your files": None, SAMPLE: SAMPLE_DIR} | {
    "Test: " + p.name.replace("_", " "): p for p in sorted(BAD_DIR.iterdir()) if p.is_dir()
}

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1280px;}
  h1 {font-weight: 700 !important; letter-spacing: -0.02em; font-size: 1.75rem !important;}
  h3 {font-weight: 650 !important; letter-spacing: -0.01em;}
  [data-testid="stMetric"] {background: #fff; border: 1px solid #E5E7EB; border-radius: 12px;
                            padding: 14px 16px;}
  [data-testid="stMetricLabel"] p {color: #6B7280; font-size: 0.8rem; font-weight: 500;}
  [data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 650;}
  .rd-sub {color: #6B7280; margin-top: -0.6rem; margin-bottom: 1.2rem;}
  .rd-row {display: flex; gap: 10px; align-items: flex-start; padding: 10px 2px;
           border-bottom: 1px solid #F0F1F3;}
  .rd-row:last-child {border-bottom: none;}
  .rd-dot {width: 8px; height: 8px; border-radius: 50%; margin-top: 7px; flex: none;}
  .rd-title {font-weight: 600; color: #111827;}
  .rd-detail {color: #6B7280; font-size: 0.88rem;}
  .rd-steps {display: flex; gap: 0; margin: 4px 0 18px 0;}
  .rd-step {flex: 1; display: flex; align-items: center; gap: 10px; color: #9CA3AF; font-weight: 500;
            font-size: 0.92rem;}
  .rd-step .n {width: 26px; height: 26px; border-radius: 50%; border: 2px solid #D1D5DB;
               display: flex; align-items: center; justify-content: center; font-size: 0.8rem; flex: none;}
  .rd-step .bar {flex: 1; height: 2px; background: #E5E7EB; margin: 0 10px;}
  .rd-step.done {color: #0F766E;} .rd-step.done .n {background: #0F766E; border-color: #0F766E; color: #fff;}
  .rd-step.now {color: #111827;} .rd-step.now .n {border-color: #0F766E; color: #0F766E;}
  .rd-muted {color: #6B7280; font-size: 0.85rem;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def clean(s) -> str:
    return re.sub(r"\s*\(fictional\)", "", str(s))


def nice_date(d) -> str:
    try:
        return date.fromisoformat(str(d)).strftime("%a, %b %-d")
    except ValueError:
        return str(d)


def money(x: float, cents: bool = False) -> str:
    return f"${x:,.2f}" if cents else f"${x:,.0f}"


TODAY = date.fromisoformat(str(cfg["today"]))
STORE = clean(cfg["store_name"])


def supplier_names() -> dict:
    run = ss.run
    if run is None or run.data is None or "suppliers" not in run.data.tables:
        return {}
    s = run.data.tables["suppliers"]
    return {r["supplier_id"]: clean(r["name"]) for _, r in s.iterrows()}


def page_header(title: str, sub: str | None = None):
    st.title(title)
    if sub:
        st.markdown(f"<div class='rd-sub'>{sub}</div>", unsafe_allow_html=True)


def progress_bar():
    stage = ss.stage
    steps = [("Generate orders", stage in ("ran", "approved")),
             ("Review & approve", stage == "approved"),
             ("Send to suppliers", False)]
    current = next((i for i, (_, d) in enumerate(steps) if not d), None)
    html = "<div class='rd-steps'>"
    for i, (label, d) in enumerate(steps):
        cls = "done" if d else ("now" if i == current else "")
        mark = "✓" if d else str(i + 1)
        bar = "<div class='bar'></div>" if i < len(steps) - 1 else ""
        html += f"<div class='rd-step {cls}'><div class='n'>{mark}</div>{label}{bar}</div>"
    st.markdown(html + "</div>", unsafe_allow_html=True)


def attention_rows(items: list[tuple[str, str, str]]):
    colors = {"high": "#DC2626", "med": "#D97706", "low": "#2563EB", "ok": "#16A34A"}
    html = "".join(
        f"<div class='rd-row'><div class='rd-dot' style='background:{colors[sev]}'></div>"
        f"<div><div class='rd-title'>{t}</div><div class='rd-detail'>{d}</div></div></div>"
        for sev, t, d in items)
    st.markdown(html, unsafe_allow_html=True)


def needs_run(what: str) -> bool:
    if ss.run is None:
        with st.container(border=True):
            st.markdown(f"#### Nothing here yet\n{what}")
            if st.button("Go to Dashboard", type="primary"):
                st.switch_page(PAGES["home"])
        return True
    return False


def build_paths(fill_optional: bool = True) -> dict:
    """Files for the next run: the chosen data set (none for "Your files"), then uploads on top.
    Optional files nobody provided are filled with a blank (header-only) file."""
    folder = SCENARIOS.get(ss.scenario)
    paths = {} if folder is None else default_paths()
    if folder:
        for f in folder.glob("*.csv"):
            key = next(k for k, v in SCHEMA.items() if v[0] == f.name)
            paths[key] = f
    if folder is None:                      # a company's own (saved) files
        for key, (name, data) in ss.uploads.items():
            buf = io.BytesIO(data)
            buf.name = name
            paths[key] = buf
    if fill_optional:
        for key in OPTIONAL - set(paths):
            paths[key] = blank_file(key)
    return paths


def missing_required() -> list[str]:
    """Required files that haven't been provided yet (file names)."""
    have = build_paths(fill_optional=False)
    return [SCHEMA[k][0] for k in SCHEMA if k not in OPTIONAL and k not in have]


def use_sample():
    ss.scenario = SAMPLE          # the company's saved files stay; switching back to "Your files" restores them
    ss.pop("_snap_key", None)


def promos_df() -> pd.DataFrame | None:
    if not ss.promos:
        return None
    return pd.DataFrame(ss.promos).drop(columns=["label"], errors="ignore")


def generate():
    llm = LLM(cfg, enabled=ss.use_llm, tier=ss.ai_tier)
    ss.run_error = None
    try:
        planner_s = time.time() - ss.loaded_at
        extra = promos_df()
        run = P.run_agent(build_paths(), cfg, llm, extra_events=extra)
        if extra is not None:
            run.time_step(5, planner_s, actor="human")
        R.review_all(run)
        ss.run, ss.stage = run, "ran"
        ss.po_chat = {}
        ss.overrides, ss.ed_ver, ss.decisions = {}, {}, {}
        ss.review_start = time.time()
    except DataError as e:
        ss.run, ss.stage = None, "start"
        ss.run_error = re.sub(r"^Step \d+:\s*", "", str(e))


def reset_cycle():
    ss.run, ss.stage, ss.run_error = None, "start", None
    ss.po_chat = {}
    ss.db_result = None
    ss.overrides, ss.ed_ver, ss.decisions = {}, {}, {}
    ss.loaded_at = time.time()
    for k in [k for k in ss if str(k).startswith(("ed_", "_dec_"))]:
        del ss[k]


# ------------------------------------------------------------------ AI assistant
def get_llm() -> LLM:
    """The run's LLM once a cycle exists (so its calls show in the Activity log), else a standalone one."""
    if ss.run is not None:
        return ss.run.llm
    key = (ss.use_llm, ss.ai_tier)
    if ss.get("_llm_key") != key:
        ss._llm, ss._llm_key = LLM(cfg, enabled=ss.use_llm, tier=ss.ai_tier), key
    return ss._llm


def set_tier():
    ss.ai_tier = ss._ai_tier
    if ss.run is not None:
        ss.run.llm.set_tier(ss.ai_tier)


def assistant_context() -> tuple[str, dict]:
    """Snapshot of every file + the plan, rebuilt only when the data changes (keeps the prompt cache warm)."""
    key = (id(ss.run), ss.scenario, tuple((k, n, len(d)) for k, (n, d) in sorted(ss.uploads.items())))
    if ss.get("_snap_key") != key:
        tables, problems = A.load_tables(build_paths())
        sources = {k: f"uploaded by the planner as {n}" for k, (n, _) in ss.uploads.items()}
        if SCENARIOS.get(ss.scenario):
            kind = "sample (demo) file" if ss.scenario == SAMPLE else "test file"
            for f in SCENARIOS[ss.scenario].glob("*.csv"):
                sources.setdefault(next(k for k, v in SCHEMA.items() if v[0] == f.name), kind)
        snap = A.build_snapshot(clean(STORE), TODAY, tables, problems, sources, run=ss.run)
        ss._snap_key, ss._snap = key, (snap, tables)
    return ss._snap


def app_state() -> str:
    lines = [f"Page open: {ss.get('_page_title', 'Dashboard')}"]
    run = ss.run
    if run is None:
        lines.append("Cycle: not generated yet.")
        if ss.run_error:
            lines.append(f"Last attempt failed: {ss.run_error}")
    else:
        lines.append("Cycle: orders " + ("approved and sent to email drafts." if ss.stage == "approved"
                                         else "generated, waiting for the planner's review."))
        for po in run.pos:
            pid = po["po_id"]
            d = ss.decisions.get(pid, "not decided")
            ov = ss.overrides.get(pid) or {}
            edits = ", ".join(f"{k}->{v}" for k, v in ov.items()
                              if v != next((l["qty"] for l in po["lines"] if l["sku"] == k), v))
            lines.append(f"- {pid} ({clean(po['supplier_name'])}): planner decision {d}"
                         + (f"; planner edited quantities {edits}" if edits else ""))
    if ss.promos:
        lines.append(f"Planner-added promotions: {ss.promos}")
    return "\n".join(lines)


def ask_ai(question: str, history: list[dict], focus: str = "") -> dict:
    snap, tables = assistant_context()
    return A.ask(get_llm(), question, snapshot=snap, tables=tables, run=ss.run,
                 history=[{"role": m["role"], "content": m["content"]} for m in history],
                 state=app_state(), focus=focus)


def chat_messages(msgs: list[dict]):
    for m in msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("cost") is not None:
                st.caption(f"{m['seconds']}s · ${m['cost']:.4f}")


def answer_into(thread: list, q: str, focus: str = "", where=None):
    where = where or st.container()
    with where:
        st.chat_message("user").markdown(q)
        with st.chat_message("assistant"), st.spinner("Thinking…"):
            r = ask_ai(q, thread, focus=focus)
    thread += [{"role": "user", "content": q},
               {"role": "assistant", "content": r["answer"], "cost": r["cost_usd"], "seconds": r["seconds"]}]


PANEL_W = 380   # px width of the AI strip on the right


def ai_panel():
    """The AI assistant as a strip down the right side of every page (or a button bottom-right when closed)."""
    ss.setdefault("ai_open", True)
    if ss.get("_page_title") == "Assistant":
        return  # the full-size Assistant page is the same chat
    if not ss.ai_open:
        st.markdown("""<style>
          .st-key-ai_fab {position: fixed; right: 24px; bottom: 24px; z-index: 1000; width: auto;}
          .st-key-ai_fab button {border-radius: 999px; padding: 10px 18px; box-shadow: 0 6px 20px rgba(0,0,0,.15);}
        </style>""", unsafe_allow_html=True)
        with st.container(key="ai_fab"):
            st.button("Ask AI", icon=":material/smart_toy:", type="primary", key="ai_open_btn",
                      on_click=lambda: ss.update(ai_open=True))
        return
    st.markdown(f"""<style>
      .st-key-ai_panel {{position: fixed; top: 0; right: 0; bottom: 0; width: {PANEL_W}px; z-index: 999990;
                         background: #fff; border-left: 1px solid #E5E7EB; padding: 16px 16px 12px;
                         box-shadow: -6px 0 18px rgba(0,0,0,.04); overflow: hidden; gap: 0.6rem;}}
      .st-key-ai_hist, .st-key-ai_panel div:has(> .st-key-ai_hist) {{height: calc(100vh - 150px) !important;
                         max-height: none !important; flex: 0 0 auto !important;}}
      [data-testid="stMain"] {{padding-right: {PANEL_W}px;}}
      header[data-testid="stHeader"] {{right: {PANEL_W}px; width: auto;}}
      @media (max-width: 1440px) {{
        .st-key-ai_panel {{width: 320px;}}
        [data-testid="stMain"] {{padding-right: 320px;}}
        header[data-testid="stHeader"] {{right: 320px;}}
      }}
      @media (max-width: 1180px) {{   /* smaller screens: a floating chat box bottom-right */
        .st-key-ai_panel {{top: auto; bottom: 16px; right: 16px; width: min(380px, calc(100vw - 32px));
                           height: min(560px, 75vh); border: 1px solid #E5E7EB; border-radius: 14px;
                           box-shadow: 0 12px 32px rgba(0,0,0,.18);}}
        .st-key-ai_hist, .st-key-ai_panel div:has(> .st-key-ai_hist) {{height: calc(min(560px, 75vh) - 150px) !important;}}
        [data-testid="stMain"] {{padding-right: 0;}}
        header[data-testid="stHeader"] {{right: 0;}}
      }}
    </style>""", unsafe_allow_html=True)
    with st.container(key="ai_panel"):
        a, b, c = st.columns([5, 1, 1], vertical_alignment="center", gap="small")
        a.markdown("**:material/smart_toy: Ask ReorderDesk AI**")
        if ss.chat:
            b.button("", icon=":material/delete_sweep:", key="ai_clear", type="tertiary", help="Clear chat",
                     on_click=lambda: ss.update(chat=[]))
        c.button("", icon=":material/close:", key="ai_close", type="tertiary", help="Hide (reopen from the "
                 "Ask AI button bottom-right)", on_click=lambda: ss.update(ai_open=False))
        if not get_llm().available:
            st.caption("AI is off. Connect Claude in Settings.")
            return
        box = st.container(height=480, border=False, key="ai_hist")
        with box:
            if not ss.chat:
                st.caption("Ask about any item, order, supplier or file. I can see this week's data, "
                           "every uploaded file and the page you're on.")
            chat_messages(ss.chat[-20:])
        q = st.chat_input("Ask anything…", key="side_q")
        if q:
            answer_into(ss.chat, q, where=box)
            st.rerun()


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].replace([np.inf, -np.inf], np.nan).round(1)
    return df


# ================================================================== pages
def page_home():
    run = ss.run
    page_header("This week's reorder",
                f"{STORE} · Week of {TODAY.strftime('%B %-d, %Y')}")
    progress_bar()

    if run is None:
        missing = missing_required()
        left, right = st.columns([3, 2], gap="large")
        with left:
            if missing:
                with st.container(border=True):
                    st.markdown("#### Step 1: add your store's files")
                    n_req = sum(k not in OPTIONAL for k in SCHEMA)
                    st.markdown(f"ReorderDesk needs **{n_req} files** before it can draft orders. "
                                f"{n_req - len(missing)} of {n_req} are in. Still needed:")
                    st.markdown("\n".join(f"- `{m}`" for m in missing))
                    c1, c2 = st.columns(2)
                    if c1.button("Upload my files", type="primary", icon=":material/upload:",
                                 use_container_width=True):
                        st.switch_page(PAGES["data"])
                    if c2.button("Use sample data", icon=":material/science:", use_container_width=True):
                        use_sample()
                        st.rerun()
                    st.caption("Not sure what the files look like? Data sources has blank templates to download.")
                with right:
                    with st.container(border=True):
                        st.markdown("#### Store promotions")
                        st.caption("Once your item file is in, you can add in-store deals here.")
                return
            last = sales_last_date() if ss.scenario == "Your files" else None
            if last and (TODAY - last).days > 7:
                gap = (TODAY - last).days
                st.warning(f"**Your sales file ends on {last:%b %-d, %Y}, {gap} days before {TODAY:%b %-d}.** "
                           f"The forecast averages the last {cfg['planning']['demand_window_days']} days, so those "
                           f"missing days would count as zero sales and the orders would come out too small. "
                           f"Upload newer sales, or plan as of the day after your last sale.",
                           icon=":material/event_busy:")
                if st.button(f"Plan as of {last + timedelta(days=1):%b %-d, %Y}", icon=":material/event:"):
                    save_settings({"date_mode": "after_last_sale"})
                    st.rerun()
            with st.container(border=True):
                st.markdown("#### Generate this week's purchase orders")
                st.markdown("ReorderDesk reads your inventory, sales and open orders, forecasts demand "
                            "(including holidays and promotions), and drafts one purchase order per supplier. "
                            "**Nothing is sent until you approve it.**")
                src = (f"{len(ss.uploads)} uploaded file(s)" if ss.scenario == "Your files"
                       else ss.scenario + (f" + {len(ss.uploads)} uploaded file(s)" if ss.uploads else ""))
                st.markdown(f"<span class='rd-muted'>Data source: <b>{src}</b></span>",
                            unsafe_allow_html=True)
                if ss.promos:
                    st.markdown(f"<span class='rd-muted'>{len(ss.promos)} store promotion(s) added</span>",
                                unsafe_allow_html=True)
                st.write("")
                if st.button("Generate orders", type="primary", icon=":material/bolt:",
                             use_container_width=True):
                    with st.spinner("Analyzing inventory, drafting orders and reviewing them…"):
                        generate()
                    st.rerun()
            if ss.run_error:
                st.error(f"**We couldn't use your data.** {ss.run_error}", icon=":material/error:")
                st.caption("No orders were created. Fix or replace the file under Data sources, then try again.")
                st.page_link(PAGES["data"], label="Open Data sources", icon=":material/database:")
        with right:
            with st.container(border=True):
                st.markdown("#### Store promotions")
                st.caption("Add in-store deals the system can't see, so it orders enough stock.")
                promo_form()
        return

    names = supplier_names()
    pos, plan, flags = run.pos, run.plan, run.flags
    total = sum(p["total_value"] for p in pos)
    sign_off = sum(p["needs_explicit_approval"] for p in pos)
    risk_skus = flags[flags["flag"].isin(["Out of stock", "Stockout before next delivery"])]["sku"].nunique()
    ordering = int((plan["order_qty"] > 0).sum())

    k = st.columns(4)
    k[0].metric("Order value", money(total))
    k[1].metric("Purchase orders", len(pos), f"{sign_off} need sign-off" if sign_off else "All within limits",
                delta_color="off" if not sign_off else "inverse")
    k[2].metric("Items to reorder", f"{ordering} of {len(plan)}")
    k[3].metric("Stockout risks", risk_skus)

    st.write("")
    if ss.stage == "ran":
        with st.container(border=True):
            c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
            c1.markdown(f"**{len(pos)} purchase orders are ready for your review.** "
                        f"{'Orders over limits are held until you approve them.' if sign_off else ''}")
            if c2.button("Review orders", type="primary", icon=":material/arrow_forward:",
                         use_container_width=True):
                st.switch_page(PAGES["approve"])
    else:
        approved = [p for p in pos if p["status"] == "APPROVED"]
        with st.container(border=True):
            c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
            c1.markdown(f"**{len(approved)} order(s) approved · {money(sum(p['total_value'] for p in approved))}.** "
                        "Supplier emails are drafted and ready to send.")
            if c2.button("Open emails", type="primary", icon=":material/arrow_forward:",
                         use_container_width=True):
                st.switch_page(PAGES["emails"])

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### Needs your attention")
        items = []
        for p in pos:
            if p["needs_explicit_approval"] and p["status"] in ("DRAFT", "PENDING"):
                items.append(("med", f"{clean(p['supplier_name'])} order needs sign-off",
                              "; ".join(p["flags"])))
        out = flags[flags["flag"] == "Out of stock"]
        if len(out):
            items.append(("high", f"{out['sku'].nunique()} items are out of stock",
                          ", ".join(out["name"].head(4)) + ("…" if len(out) > 4 else "")))
        soon = flags[flags["flag"] == "Stockout before next delivery"]
        if len(soon):
            items.append(("high", f"{soon['sku'].nunique()} items will run out before the next delivery",
                          ", ".join(soon["name"].head(4)) + ("…" if len(soon) > 4 else "")))
        exp = run.exceptions[run.exceptions["recommendation"] == "Expedite"] if len(run.exceptions) else []
        if len(exp):
            items.append(("med", f"{len(exp)} items should be expedited",
                          ", ".join(exp["name"].head(4)) + ("…" if len(exp) > 4 else "")))
        if len(run.issues):
            items.append(("med", f"{run.issues['sku'].nunique()} items held back for data problems",
                          "They won't be ordered until the data is fixed. See Inventory → Data quality."))
        if run.replies is not None:
            bad = run.replies[run.replies["status"].isin(
                ["SUSPICIOUS", "Date changed", "Quantity changed", "No reply", "Needs review"])]
            for _, r in bad.iterrows():
                sev = "high" if r["status"] == "SUSPICIOUS" else "med"
                items.append((sev, f"{r['po_id']} ({names.get(r['supplier_id'], r['supplier_id'])}): "
                                   f"{r['status'].lower() if r['status'] != 'SUSPICIOUS' else 'suspicious reply blocked'}",
                              r["detail"] or r["action"]))
        with st.container(border=True):
            if items:
                attention_rows(items)
            else:
                attention_rows([("ok", "All clear", "Nothing needs your attention right now.")])
        c1, c2 = st.columns(2)
        c1.page_link(PAGES["inventory"], label="See all inventory alerts", icon=":material/inventory_2:")
        if run.replies is not None:
            c2.page_link(PAGES["deliveries"], label="Track deliveries", icon=":material/local_shipping:")

    with right:
        st.markdown("### Purchase orders")
        rows = pd.DataFrame([{
            "Supplier": clean(p["supplier_name"]), "Delivery": nice_date(p["requested_delivery"]),
            "Items": len(p["lines"]), "Total": p["total_value"],
            "Recommended": REC_LABEL[run.reviews[p["po_id"]]["decision"]][0] if p["po_id"] in run.reviews else "",
            "Status": {"DRAFT": "Needs sign-off" if p["needs_explicit_approval"] else "Ready",
                       "APPROVED": "Approved", "REJECTED": "Rejected", "PENDING": "On hold"}[p["status"]],
        } for p in pos])
        st.dataframe(rows, hide_index=True, use_container_width=True,
                     column_config={"Total": st.column_config.NumberColumn(format="$%,.0f")})
        st.write("")
        with st.popover("Start a new cycle", icon=":material/restart_alt:"):
            st.markdown("This clears the current orders and starts over.")
            if st.button("Yes, start over", type="primary"):
                reset_cycle()
                st.rerun()


def promo_targets() -> dict:
    """Choices for 'Applies to': every category and every item in the current item file."""
    try:
        skus = read_table("skus", build_paths()["skus"])
    except Exception:  # noqa: BLE001
        return {}
    out = {f"Category: {c}": ("category", c) for c in sorted(skus["category"].str.strip().unique()) if c}
    out |= {f"{r.sku} · {clean(r.name)}": ("sku", r.sku) for r in skus.itertuples()}
    return out


def promo_form():
    p = cfg["planning"]
    if ss.promos:
        for i, pr in enumerate(ss.promos):
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(f"**{pr['name']}** · {pr.get('label', pr['scope_value'])} · +{pr['lift_pct']}%  \n"
                        f"<span class='rd-muted'>{nice_date(pr['start'])} – {nice_date(pr['end'])}</span>",
                        unsafe_allow_html=True)
            if c2.button("", icon=":material/close:", key=f"rm_promo_{i}", help="Remove"):
                ss.promos.pop(i)
                st.rerun()
    targets = promo_targets()
    if not targets:
        st.caption("Load an item file first (Data sources) to add promotions.")
        return
    with st.form("promo", clear_on_submit=True, border=False):
        name = st.text_input("Promotion name", placeholder="e.g. Weekend BOGO on pies")
        label = st.selectbox("Applies to", list(targets), index=None,
                             placeholder="Pick a category or search for an item…")
        c1, c2, c3 = st.columns(3)
        tomorrow = TODAY + timedelta(days=1)
        start = c1.date_input("Starts", tomorrow, min_value=tomorrow)
        end = c2.date_input("Ends", tomorrow + timedelta(days=p["review_period_days"] - 1), min_value=tomorrow)
        lift = c3.number_input("Sales lift %", 0, 1000, 50, step=10)
        if st.form_submit_button("Add promotion", icon=":material/add:"):
            if not name or not label:
                st.warning("Add a name and pick what it applies to.")
            elif end < start:
                st.warning("The end date is before the start date.")
            else:
                scope_type, scope_value = targets[label]
                ss.promos.append({"event_id": f"STORE{len(ss.promos) + 1}", "name": name,
                                  "start": start.isoformat(), "end": end.isoformat(),
                                  "scope_type": scope_type, "scope_value": scope_value,
                                  "lift_pct": int(lift), "label": label})
                st.rerun()
    st.caption("Promotions count toward this order for the days before the next order arrives. "
               "Later ones are picked up in a later week.")


REC_LABEL = {"approve": ("Approve", "green"), "approve_with_changes": ("Approve with changes", "blue"),
             "hold": ("Hold and check", "orange"), "reject": ("Reject", "red")}
REC_TO_DECISION = {"approve": "Approve", "approve_with_changes": "Approve", "hold": "Hold", "reject": "Reject"}


def _current_qty(po) -> dict:
    ov = ss.overrides.get(po["po_id"], {})
    return {l["sku"]: int(ov.get(l["sku"], l["qty"])) for l in po["lines"]}


def follow_recommendation(pid: str):
    rv = ss.run.reviews.get(pid)
    if not rv:
        return
    ov = ss.overrides.setdefault(pid, {})
    for ch in rv["changes"]:
        ov[ch["sku"]] = ch["suggested_qty"]
    ss.ed_ver[pid] = ss.ed_ver.get(pid, 0) + 1
    ss.decisions[pid] = REC_TO_DECISION[rv["decision"]]
    ss[f"_dec_{pid}"] = ss.decisions[pid]


def follow_all():
    for po in ss.run.pos:
        follow_recommendation(po["po_id"])


def review_panel(run, po):
    pid = po["po_id"]
    rv = run.reviews.get(pid)
    if not rv:
        return
    label, color = REC_LABEL[rv["decision"]]
    current = _current_qty(po)
    reviewed = rv.get("reviewed_qty")
    followed = {**(reviewed or {}), **{c["sku"]: c["suggested_qty"] for c in rv["changes"]}}
    stale = reviewed is not None and current not in (reviewed, followed)
    applied = (all(current.get(c["sku"]) == c["suggested_qty"] for c in rv["changes"])
               and ss.decisions.get(pid) == REC_TO_DECISION[rv["decision"]])
    with st.container(border=True):
        a, b = st.columns([3, 2], vertical_alignment="center")
        who = ":material/smart_toy: **AI review**" if rv["source"] == "AI" else ":material/rule: **Rule check**"
        a.markdown(f"{who} says :{color}-badge[{label}] "
                   f"<span class='rd-muted'>· {rv['confidence']} confidence</span>", unsafe_allow_html=True)
        st.markdown(rv["summary"])
        if rv["changes"]:
            st.caption(f"Suggested changes ({len(rv['changes'])}): click **Use AI's changes** to apply them.")
            st.dataframe(pd.DataFrame([{"Item": c["name"], "SKU": c["sku"], "Now": c["current_qty"],
                                        "Suggested": c["suggested_qty"], "Why": c["reason"]}
                                       for c in rv["changes"]]),
                         hide_index=True, use_container_width=True,
                         column_config={"Why": st.column_config.TextColumn(width="large")})
        if rv["risks"]:
            with st.expander(f"Why · {len(rv['risks'])} thing(s) it checked", icon=":material/info:"):
                st.markdown("\n".join(f"- <span class='rd-detail'>{r}</span>" for r in rv["risks"]),
                            unsafe_allow_html=True)
        if rv.get("note"):
            st.caption(f"Note: {rv['note']}.")
        if stale:
            st.caption(":orange[You changed quantities after this review. Re-check to review your version.]")
        c1, c2, _ = st.columns([1.7, 1.5, 1.4])
        if applied:
            c1.button("AI advice used", icon=":material/check:", key=f"fol_{pid}", disabled=True,
                      use_container_width=True)
        else:
            c1.button("Use AI's changes" if rv["changes"] else "Follow AI advice", icon=":material/done_all:",
                      key=f"fol_{pid}",
                      on_click=follow_recommendation, args=(pid,), use_container_width=True)
        recheck_label = "Re-check with AI" if run.llm.available else "Re-check"
        if c2.button(recheck_label, icon=":material/refresh:", key=f"rc_{pid}", use_container_width=True):
            with st.spinner("Reviewing your version of this order…"):
                run.reviews[pid] = R.review_po(run, po, overrides=ss.overrides.get(pid) or None)
            st.rerun()
        if run.llm.available:
            review_chat(run, po, rv)


def review_chat(run, po, rv):
    """Follow-up questions about one order's recommendation."""
    pid = po["po_id"]
    thread = ss.po_chat.setdefault(pid, [])
    with st.expander("Ask about this order", icon=":material/forum:", expanded=bool(thread)):
        chat_messages(thread)
        if not thread:
            # a suggested question is used once: the callback queues it and clears the pill, so it can't
            # re-fire (and swallow the planner's next click) if this run is interrupted
            def queue(k=f"pill_{pid}"):
                ss[f"_poq_pending_{pid}"] = ss.get(k)
                ss[k] = None
            st.pills("Suggested", ["Why this recommendation?", "What happens if I approve as-is?",
                                   "What's the biggest risk here?"],
                     key=f"pill_{pid}", label_visibility="collapsed", on_change=queue)
        q = st.chat_input("Ask a follow-up about this order…", key=f"poq_{pid}") or ss.pop(f"_poq_pending_{pid}", None)
        if q:
            facts, _ = R.po_facts(run, po, ss.overrides.get(pid) or None)
            ch = "; ".join(f"{c['sku']} {c['current_qty']}->{c['suggested_qty']} ({c['reason']})"
                           for c in rv["changes"]) or "none"
            focus = (f"The planner is asking about order {pid} to {clean(po['supplier_name'])}. "
                     f"Its review ({rv['source']}): {rv['decision']}, {rv['confidence']} confidence. "
                     f"{rv['summary']} Risks: {'; '.join(rv['risks']) or 'none'}. Suggested changes: {ch}.\n"
                     f"Order fact sheet (planner's current quantities):\n{facts}")
            answer_into(thread, q, focus=focus)
            st.rerun()


def page_approve():
    page_header("Review & approve", "Check the recommendation on each order, adjust if needed, then approve.")
    if needs_run("Generate this week's orders on the Dashboard first."):
        return
    run = ss.run
    locked = ss.stage == "approved"
    progress_bar()
    if not locked and not run.reviews:
        with st.spinner("Reviewing orders…"):
            R.review_all(run)
    if locked:
        n_ok = sum(po["status"] == "APPROVED" for po in run.pos)
        with st.container(border=True):
            c1, c2 = st.columns([3, 1.4], vertical_alignment="center")
            c1.markdown(f":green[:material/check_circle:] **Decisions submitted.** {n_ok} approved order(s) have a "
                        "supplier email ready.  \n<span class='rd-muted'>Next: send them from your own email.</span>",
                        unsafe_allow_html=True)
            if c2.button("Go to supplier emails", type="primary", icon=":material/arrow_forward:",
                         use_container_width=True):
                st.switch_page(PAGES["emails"])
            db_notice()

    if not locked and run.reviews:
        recs = [r["decision"] for r in run.reviews.values()]
        ai = sum(r["source"] == "AI" for r in run.reviews.values())
        parts = [f"{recs.count(k)} {REC_LABEL[k][0].lower()}" for k in REC_LABEL if recs.count(k)]
        with st.container(border=True):
            c1, c2 = st.columns([4, 1.6], vertical_alignment="center")
            n_sign = sum(po["needs_explicit_approval"] for po in run.pos)
            sign = f" **{n_sign} need your sign-off** (big or unusual): pick Approve, Hold or Reject on those." \
                if n_sign else ""
            if ai:
                c1.markdown(f":material/smart_toy: **AI reviewed {len(recs)} orders:** {', '.join(parts)}.{sign}  \n"
                            "<span class='rd-muted'>Recommendations only. You make the final call on each order."
                            "</span>", unsafe_allow_html=True)
            else:
                c1.markdown(f":material/rule: **Rule check on {len(recs)} orders:** {', '.join(parts)}.  \n"
                            "<span class='rd-muted'>Connect AI in Settings for a full AI review of every line."
                            "</span>", unsafe_allow_html=True)
            c2.button("Follow all AI advice", type="primary", icon=":material/done_all:",
                      on_click=follow_all, use_container_width=True)

    decisions, totals = {}, {}
    for po in run.pos:
        pid = po["po_id"]
        with st.container(border=True):
            h1, h2 = st.columns([3, 2], vertical_alignment="center")
            h1.markdown(f"#### {clean(po['supplier_name'])}")
            h1.markdown(f"<span class='rd-muted'>{pid} · {len(po['lines'])} items · delivery "
                        f"{nice_date(po['requested_delivery'])} · {po['supplier_email']}</span>", unsafe_allow_html=True)
            if locked:
                color = {"APPROVED": "green", "REJECTED": "red"}.get(po["status"], "gray")
                label = {"APPROVED": "Approved", "REJECTED": "Rejected"}.get(po["status"], "On hold")
                h2.badge(label, color=color)
            elif po["needs_explicit_approval"]:
                h2.badge("Needs sign-off", color="orange", icon=":material/warning:")
            for fl in po["flags"]:
                st.markdown(f":orange[:material/error: {fl}]")

            lines = pd.DataFrame(po["lines"])
            lines["Notes"] = lines["flags"].apply(lambda x: "; ".join(x))
            if not locked:
                cur = _current_qty(po)
                lines["qty"] = lines["sku"].map(cur)
            view = lines.rename(columns={"name": "Item", "sku": "SKU", "qty": "Order qty",
                                         "case_pack": "Case pack", "unit_cost": "Unit cost",
                                         "standard_order_qty": "Usual order"})
            view = view[["Item", "SKU", "Order qty", "Case pack", "Usual order", "Unit cost", "Notes"]]
            if locked:
                view["Line total"] = lines["line_value"]
                with st.expander(f"Items ({len(view)})", icon=":material/list:"):
                    st.dataframe(view, hide_index=True, use_container_width=True,
                                 column_config={"Unit cost": st.column_config.NumberColumn(format="$%.2f"),
                                                "Line total": st.column_config.NumberColumn(format="$%,.2f")})
                st.markdown(f"**Total {money(po['total_value'], True)}**")
                continue
            panel_slot = st.container()
            items_box = st.expander(f"Items ({len(view)}) · change any quantity here", icon=":material/edit:",
                                    expanded=bool(ss.overrides.get(pid)))
            edited = items_box.data_editor(
                view, hide_index=True, use_container_width=True, key=f"ed_{pid}_{ss.ed_ver.get(pid, 0)}",
                disabled=["Item", "SKU", "Case pack", "Usual order", "Unit cost", "Notes"],
                column_config={
                    "Order qty": st.column_config.NumberColumn(min_value=0, step=1, required=True,
                                                               help="Edit to change how much to order"),
                    "Unit cost": st.column_config.NumberColumn(format="$%.2f"),
                    "Notes": st.column_config.TextColumn(width="medium"),
                })
            edits = {r["SKU"]: int(r["Order qty"]) for _, r in edited.iterrows()}
            original = {l["sku"]: l["qty"] for l in po["lines"]}
            ss.overrides[pid] = {k: v for k, v in edits.items() if v != original[k]}
            with panel_slot:
                review_panel(run, po)
            total = float((edited["Order qty"] * edited["Unit cost"]).sum())
            changed = len(ss.overrides[pid])
            f1, f2 = st.columns([3, 2], vertical_alignment="center")
            note = f" · {changed} line(s) edited" if changed else ""
            over = total > cfg["guardrails"]["po_value_limit"]
            f1.markdown(f"**Total {money(total, True)}**"
                        + (f" <span style='color:#D97706'>· over {money(cfg['guardrails']['po_value_limit'])} limit</span>"
                           if over else "") + f"<span class='rd-muted'>{note}</span>", unsafe_allow_html=True)
            ss.decisions.setdefault(pid, None if po["needs_explicit_approval"] else "Approve")
            ss[f"_dec_{pid}"] = ss.decisions[pid]
            action = f2.segmented_control(
                "Decision", ["Approve", "Hold", "Reject"], key=f"_dec_{pid}", label_visibility="collapsed",
                on_change=lambda p=pid: ss.decisions.update({p: ss[f"_dec_{p}"]}))
            if action is None:
                st.caption(":orange[:material/touch_app: Your call: pick **Approve**, **Hold** or **Reject**.]")
            decisions[pid] = {"action": {"Approve": "approve", "Reject": "reject"}.get(action, "pending"),
                              "edits": edits, "undecided": action is None}
            totals[pid] = total

    if locked:
        return

    n_app = sum(d["action"] == "approve" for d in decisions.values())
    n_rej = sum(d["action"] == "reject" for d in decisions.values())
    n_open = sum(d.get("undecided", False) for d in decisions.values())
    n_hold = len(decisions) - n_app - n_rej - n_open
    value = sum(totals[p] for p, d in decisions.items() if d["action"] == "approve")
    with st.container(border=True):
        c1, c2 = st.columns([3, 1.4], vertical_alignment="center")
        undecided = f" · :orange[**{n_open} still need your decision**] (they stay on hold if you submit)" \
            if n_open else ""
        c1.markdown(f"**{n_app} to approve** ({money(value, True)}) · {n_hold} on hold · {n_rej} rejected{undecided}  \n"
                    "<span class='rd-muted'>Approved orders get a supplier email draft. Nothing is sent "
                    "automatically.</span>", unsafe_allow_html=True)
        if c2.button("Submit decisions", type="primary", icon=":material/task_alt:",
                     use_container_width=True, disabled=n_app + n_rej == 0):
            for pid, d in decisions.items():
                rv = run.reviews.get(pid)
                if rv:
                    rv["planner_action"] = d["action"]
                    rv["agreed"] = (REC_TO_DECISION[rv["decision"]].lower()
                                    == {"pending": "hold"}.get(d["action"], d["action"]))
                    run.log_tool("planner_vs_recommendation", {"po_id": pid},
                                 {"recommended": rv["decision"], "source": rv["source"],
                                  "planner": d["action"], "agreed": rv["agreed"]}, 0.0, source="planner")
            with st.status("Submitting decisions… please don't click anything until this finishes.",
                           expanded=True) as status:
                st.write(":material/check: Decisions recorded")
                P.approve(run, decisions, time.time() - ss.review_start)
                st.write(f":material/mail: Drafting {n_app} supplier email(s)…")
                P.draft_emails(run)
                st.write(":material/local_shipping: Checking supplier replies…")
                P.track_replies(run)
                st.write(":material/insights: Summarizing the cycle and saving…")
                P.review_cycle(run)
                ss.out_dir = P.save_run(run)
                ss.db_result = store.save_cycle(run)
                cur = saved_open_orders()
                if cur is not None and n_app:
                    write_open_orders(P.merge_open_orders(cur, P.approved_as_open_orders(run)))
                    st.write(f":material/inventory: Added {n_app} approved order(s) to your open orders, "
                             "so next week counts them as on the way")
                status.update(label="Submitted", state="complete")
            ss.stage, ss.review17_start = "approved", time.time()
            st.rerun()


def page_emails():
    page_header("Supplier emails", "Drafts for approved orders. Review, then send from your own email.")
    if needs_run("Generate and approve this week's orders first."):
        return
    run = ss.run
    if ss.stage != "approved":
        st.info("Emails are drafted once you approve orders.", icon=":material/info:")
        st.page_link(PAGES["approve"], label="Review & approve orders", icon=":material/arrow_forward:")
        return
    if not run.emails:
        st.info("No orders were approved this cycle, so there are no emails to send.")
        return

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for e in run.emails + run.followups:
            suffix = "" if e in run.emails else "_followup"
            z.writestr(f"{e['po_id']}{suffix}.txt", f"To: {e['to']}\n\n{clean(e['body'])}\n")
    st.download_button("Download all drafts (.zip)", buf.getvalue(), file_name="supplier_emails.zip",
                       icon=":material/download:")
    st.write("")
    for e in run.emails:
        email_card(e, f"em_{e['po_id']}")


def email_card(e: dict, key: str):
    body = clean(e["body"])
    subject = body.splitlines()[0].removeprefix("Subject:").strip() if body.startswith("Subject:") else e["po_id"]
    text = body.split("\n", 1)[1].lstrip() if body.startswith("Subject:") else body
    po = next((p for p in ss.run.pos if p["po_id"] == e["po_id"]), None)
    with st.container(border=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.markdown(f"**{subject}**  \n<span class='rd-muted'>To {e['to']}"
                    + (f" · {money(po['total_value'], True)}" if po else "") + "</span>",
                    unsafe_allow_html=True)
        c2.badge("Draft · not sent", color="gray")
        edited = st.text_area("Message", text, height=260, key=key, label_visibility="collapsed")
        b1, b2, _ = st.columns([1.3, 1.3, 3])
        b1.link_button("Open in mail app", f"mailto:{e['to']}?subject={quote(subject)}&body={quote(edited)}",
                       icon=":material/mail:", use_container_width=True)
        b2.download_button("Download", f"To: {e['to']}\nSubject: {subject}\n\n{edited}\n",
                           file_name=f"{e['po_id']}.txt", key=f"dl_{key}", icon=":material/download:",
                           use_container_width=True)


# ------------------------------------------------------------------ open orders (pipeline inventory)
def saved_open_orders() -> pd.DataFrame | None:
    """The company's saved open-orders file, or None (demo / practice data / nothing saved)."""
    if ss.scenario != "Your files" or "open_pos" not in ss.uploads:
        return None
    return pd.read_csv(io.BytesIO(ss.uploads["open_pos"][1]), dtype=str, keep_default_na=False)


def write_open_orders(df: pd.DataFrame):
    name = ss.uploads.get("open_pos", ("open_pos.csv", b""))[0]
    data = df.to_csv(index=False).encode()
    ss.uploads["open_pos"] = (name, data)
    if not is_demo():
        ss.company = CO.public(CO.save_file(company_slug(), "open_pos", data, name, len(df)))
    for k in ("_snap_key", "_last_sale"):
        ss.pop(k, None)


def app_added_orders() -> pd.DataFrame:
    """Open orders that ReorderDesk added on Submit (one row per PO) and that haven't been received yet."""
    df = saved_open_orders()
    if df is None or "added_by" not in df.columns:
        return pd.DataFrame()
    mine = df[df["added_by"] == "ReorderDesk"].copy()
    if mine.empty:
        return pd.DataFrame()
    mine["qty"] = pd.to_numeric(mine["qty"], errors="coerce").fillna(0)
    return (mine.groupby("po_id", sort=False)
            .agg(supplier_id=("supplier_id", "first"), order_date=("order_date", "first"),
                 expected_date=("expected_date", "first"), items=("sku", "nunique"), units=("qty", "sum"))
            .reset_index())


def mark_received(po_ids: list[str]):
    df = saved_open_orders()
    if df is None:
        return
    write_open_orders(df[~df["po_id"].isin(set(po_ids))])


def saved_supplier_names() -> dict:
    names = supplier_names()
    if names or "suppliers" not in ss.uploads:
        return names
    try:
        s = read_table("suppliers", io.BytesIO(ss.uploads["suppliers"][1]))
        return {r["supplier_id"]: clean(r["name"]) for _, r in s.iterrows()}
    except Exception:  # noqa: BLE001
        return {}


def due_orders() -> list[str]:
    """App-added orders whose delivery date has come (they may already be in a new inventory count)."""
    on_way = app_added_orders()
    if on_way.empty:
        return []
    due = pd.to_datetime(on_way["expected_date"], errors="coerce").dt.date <= TODAY
    return list(on_way.loc[due, "po_id"])


def ask_received_box():
    """After a new inventory file: were the orders that came due already counted in it?"""
    pending = [p for p in ss.get("_ask_received", []) if p in set(due_orders())]
    if not pending:
        ss.pop("_ask_received", None)
        return
    with st.container(border=True):
        st.markdown("#### Did these deliveries arrive?")
        st.caption("These orders were due by now. If their stock is already counted in the inventory file you "
                   "just uploaded, mark them received, so they aren't counted twice (on the shelf and on the way).")
        on_way = app_added_orders().set_index("po_id").loc[pending]
        names = saved_supplier_names()
        st.dataframe(pd.DataFrame({"PO": on_way.index,
                                   "Supplier": [names.get(s, s) for s in on_way["supplier_id"]],
                                   "Expected": [nice_date(d) for d in on_way["expected_date"]],
                                   "Units": on_way["units"].astype(int).values}),
                     hide_index=True, use_container_width=True)
        c1, c2, _ = st.columns([1.3, 1, 2])
        if c1.button("Yes, mark received", type="primary", icon=":material/inventory:", use_container_width=True):
            mark_received(pending)
            ss.pop("_ask_received", None)
            st.toast(f"Marked {len(pending)} order(s) received", icon=":material/check:")
            st.rerun()
        if c2.button("Not yet", use_container_width=True):
            ss.pop("_ask_received", None)
            st.rerun()


def on_the_way_section():
    """Deliveries page: orders ReorderDesk added to open orders, with Mark received."""
    on_way = app_added_orders()
    if on_way.empty:
        return
    names = saved_supplier_names()
    st.markdown("### On the way")
    st.caption("Orders you approved in ReorderDesk. They count as stock on the way (pipeline inventory) in "
               "every new cycle until you mark them received, so nothing is ordered twice.")
    for _, r in on_way.iterrows():
        exp = pd.to_datetime(r["expected_date"], errors="coerce")
        late = pd.notna(exp) and exp.date() < TODAY
        late_tag = " · <b style='color:#B45309'>past due</b>" if late else ""
        with st.container(border=True):
            c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
            c1.markdown(f"**{r['po_id']}** · {names.get(r['supplier_id'], r['supplier_id'])}  \n"
                        f"<span class='rd-muted'>{int(r['items'])} items · {int(r['units']):,} units · ordered "
                        f"{nice_date(r['order_date'])} · expected {nice_date(r['expected_date'])}{late_tag}</span>",
                        unsafe_allow_html=True)
            if c2.button("Mark received", key=f"recv_{r['po_id']}", icon=":material/check:",
                         use_container_width=True):
                mark_received([r["po_id"]])
                st.toast(f"{r['po_id']} marked received", icon=":material/check:")
                st.rerun()
    st.write("")


def page_deliveries():
    page_header("Deliveries", "Open purchase orders and what suppliers have told us.")
    on_the_way_section()
    if needs_run("Supplier confirmations are checked as part of this week's cycle."):
        return
    run = ss.run
    if run.replies is None:
        st.info("Supplier confirmations are checked when you submit this week's approvals.",
                icon=":material/info:")
        return
    names = supplier_names()
    r = run.replies.copy()
    k = st.columns(4)
    k[0].metric("Open orders", len(r))
    k[1].metric("Confirmed", int(r["status"].str.startswith("Confirmed").sum()))
    k[2].metric("Changed by supplier", int(r["status"].isin(["Date changed", "Quantity changed"]).sum()))
    k[3].metric("No reply / needs review", int(r["status"].isin(["No reply", "Needs review", "SUSPICIOUS", "Waiting"]).sum()))
    st.write("")
    r["Supplier"] = r["supplier_id"].map(names).fillna(r["supplier_id"])
    r["Status"] = r["status"].replace({"SUSPICIOUS": "Blocked: suspicious reply", "Confirmed earlier": "Confirmed"})
    r["Sent"] = r["sent"].map(nice_date)
    r["Expected"] = r["expected"].map(nice_date)
    st.dataframe(r[["po_id", "Supplier", "Sent", "Expected", "Status", "detail", "action"]].rename(
        columns={"po_id": "PO", "detail": "Details", "action": "Next step"}),
        hide_index=True, use_container_width=True)
    sus = r[r["status"] == "SUSPICIOUS"]
    for _, row in sus.iterrows():
        st.error(f"**{row['po_id']}**: the supplier's reply contained instructions to our system, so it was "
                 "ignored and nothing changed. Please call the supplier to confirm.", icon=":material/shield:")
    if run.followups:
        st.markdown("### Follow-up emails")
        st.caption("Drafted for orders with no confirmation.")
        for fu in run.followups:
            email_card(fu, f"fu_{fu['po_id']}")


FLAG_ORDER = ["Out of stock", "Stockout before next delivery", "Spoilage risk", "Overstock",
              "Upcoming event", "Sales outlier removed", "No recent sales"]


def page_inventory():
    page_header("Inventory", "Every item, its forecast and why it's being ordered.")
    if needs_run("Generate this week's orders to see inventory analysis."):
        return
    run = ss.run
    names = supplier_names()
    t_alerts, t_recs, t_plan, t_dq = st.tabs([
        f"Alerts ({len(run.flags)})", f"Recommendations ({len(run.exceptions)})", "Reorder plan",
        f"Data quality ({run.issues['sku'].nunique()})"])

    with t_alerts:
        counts = run.flags["flag"].value_counts()
        opts = [f for f in FLAG_ORDER if f in counts] + [f for f in counts.index if f not in FLAG_ORDER]
        pick = st.pills("Filter", opts, selection_mode="multi", format_func=lambda f: f"{f} ({counts[f]})",
                        label_visibility="collapsed")
        q = st.text_input("Search", placeholder="Search item or SKU", label_visibility="collapsed",
                          key="alert_q")
        f = run.flags
        if pick:
            f = f[f["flag"].isin(pick)]
        if q:
            f = f[f["name"].str.contains(q, case=False) | f["sku"].str.contains(q, case=False)]
        f = f.assign(Supplier=f["supplier_id"].map(names))
        st.dataframe(f[["name", "sku", "Supplier", "flag", "reason"]].rename(
            columns={"name": "Item", "sku": "SKU", "flag": "Alert", "reason": "Why"}),
            hide_index=True, use_container_width=True, height=520)

    with t_recs:
        st.caption("Suggestions for items that need more than a normal order. You decide.")
        e = run.exceptions.assign(Supplier=run.exceptions["supplier_id"].map(names))
        st.dataframe(e[["name", "sku", "Supplier", "recommendation", "reason"]].rename(
            columns={"name": "Item", "sku": "SKU", "recommendation": "Recommendation", "reason": "Why"}),
            hide_index=True, use_container_width=True, height=520)

    with t_plan:
        c1, c2, c3 = st.columns([2, 1.2, 1], vertical_alignment="bottom")
        q = c1.text_input("Search items", placeholder="Search item or SKU", key="plan_q")
        only = c2.toggle("Only items being ordered", value=True)
        p = run.plan.copy()
        if only:
            p = p[p["order_qty"] > 0]
        if q:
            p = p[p["name"].str.contains(q, case=False) | p["sku"].str.contains(q, case=False)]
        p["supplier"] = p["supplier_id"].map(names)
        cols = {"name": "Item", "sku": "SKU", "category": "Category", "supplier": "Supplier",
                "on_hand": "On hand", "on_order": "On order", "avg_daily_demand": "Daily demand",
                "weeks_of_supply": "Weeks of supply", "reorder_point": "Reorder point",
                "target_stock": "Target stock", "order_qty": "Order qty",
                "standard_order_qty": "Usual order", "order_value": "Order value", "event": "Event"}
        view = fmt(p[list(cols)].rename(columns=cols))
        c3.download_button("Export CSV", view.to_csv(index=False), file_name=f"reorder_plan_{TODAY}.csv",
                           icon=":material/download:", use_container_width=True)
        st.dataframe(view, hide_index=True, use_container_width=True, height=520,
                     column_config={"Order value": st.column_config.NumberColumn(format="$%,.2f")})
        st.caption(f"Ordering {int(run.plan['order_qty'].sum()):,} units this week vs "
                   f"{int(run.plan['standard_order_qty'].sum()):,} with the usual standing order.")

    with t_dq:
        if run.issues.empty:
            st.success("All data passed quality checks.", icon=":material/verified:")
        else:
            st.warning("These items are held back from ordering until the data is corrected.",
                       icon=":material/warning:")
            st.dataframe(run.issues.rename(columns=str.capitalize), hide_index=True, use_container_width=True)


def page_last_week():
    page_header("Last week's results", "How the previous standing order performed.")
    if needs_run("Last week's results are reviewed as part of this week's cycle."):
        return
    run = ss.run
    if run.review is None:
        st.info("Last week's review is prepared when you submit this week's approvals.", icon=":material/info:")
        return
    rv = run.review
    c = st.columns(4)
    c[0].metric("Items that ran out", rv["skus_with_stockouts"])
    c[1].metric("Lost sales", money(rv["lost_sales_value"]))
    c[2].metric("Items overstocked", rv["skus_with_excess"])
    c[3].metric("Excess stock value", money(rv["excess_value"]))
    st.write("")
    with st.container(border=True):
        st.markdown("#### Summary")
        st.markdown(clean(run.review_summary).replace("\nSuggestion:", "\n\n**Suggestion:**")
                    .replace("\nPlanner decision:", "\n**Planner decision:**"))
    l, r = st.columns(2, gap="large")
    with l:
        st.markdown("#### Biggest stockouts")
        st.dataframe(rv["top_stockouts"].rename(columns={
            "sku": "SKU", "name": "Item", "stockout_days": "Days out", "lost_sales_units": "Lost units",
            "lost_sales_value": "Lost sales"}), hide_index=True, use_container_width=True,
            column_config={"Lost sales": st.column_config.NumberColumn(format="$%,.2f")})
    with r:
        st.markdown("#### Biggest overstock")
        st.dataframe(rv["top_excess"].rename(columns={
            "sku": "SKU", "name": "Item", "excess_units": "Excess units", "excess_value": "Excess value"}),
            hide_index=True, use_container_width=True,
            column_config={"Excess value": st.column_config.NumberColumn(format="$%,.2f")})
    with st.container(border=True):
        st.markdown("#### Decision for next cycle")
        decision = st.text_area("What will you change?", label_visibility="collapsed",
                                placeholder="e.g. Raise salmon safety stock; drop saffron from the standing order.")
        if st.button("Save decision", type="primary") and decision:
            run.timings = [x for x in run.timings if not (x["step"] == 17 and x["actor"] == "human")]
            run.time_step(17, time.time() - ss.get("review17_start", time.time()), actor="human")
            run.review_summary += f"\n\nPlanner decision: {decision}"
            ss.out_dir = P.save_run(run)
            ss.db_result = store.save_cycle(run)
            st.toast("Decision saved", icon=":material/check:")
            db_notice()


def page_assistant():
    page_header("Assistant", "Ask about any item, supplier, order or uploaded file. Same chat as the sidebar.")
    if not get_llm().available:
        st.info("The assistant needs a Claude connection. See Settings to turn it on.",
                icon=":material/smart_toy:")
        st.page_link(PAGES["settings"], label="Open Settings", icon=":material/settings:")
        return
    if not ss.chat:
        st.caption("Try one of these:")
        cols = st.columns(3)
        sugg = (["Why are we ordering so many turkeys?", "Which items are out of stock?",
                 "Summarize the Ridgeline order"] if ss.run is not None else
                ["What files are loaded?", "Which items sold the most last week?",
                 "Are there any problems in the data?"])
        for c, sg in zip(cols, sugg):
            if c.button(sg, use_container_width=True):
                ss.pending_q = sg
                st.rerun()
    chat_messages(ss.chat)
    q = st.chat_input("Ask a question…", key="main_q") or ss.pop("pending_q", None)
    if q:
        answer_into(ss.chat, q)
        st.rerun()
    if ss.chat:
        st.button("Clear chat", icon=":material/delete_sweep:", type="tertiary",
                  on_click=lambda: ss.update(chat=[]))


def company_slug() -> str:
    return (ss.company or {}).get("slug") or "demo"


def is_demo() -> bool:
    return bool((ss.company or {}).get("demo"))


def save_upload(key: str, orig_name: str, df: pd.DataFrame, mapping: dict):
    """Validate a file already in our column names, keep it for this session and save it to the company."""
    if key == "open_pos":                       # keep orders placed through ReorderDesk that the export lacks
        mine = saved_open_orders()
        if mine is not None and "added_by" in mine.columns:
            mine = mine[(mine["added_by"] == "ReorderDesk") & ~mine["po_id"].isin(set(df["po_id"]))]
            if len(mine):
                df = pd.concat([df.astype(str), mine], ignore_index=True).fillna("")
                st.toast(f"Kept {mine['po_id'].nunique()} order(s) you placed in ReorderDesk", icon=":material/inventory:")
    data = COL.to_csv_bytes(df)
    read_table(key, io.BytesIO(data))           # raises DataError with a plain message if it's unusable
    ss.uploads[key] = (orig_name, data)
    if not is_demo():
        ss.company = CO.public(CO.save_file(company_slug(), key, data, orig_name, len(df), mapping))
    if key == "inventory" and due_orders():
        ss._ask_received = due_orders()
    for k in ("_snap_key", "_last_sale"):
        ss.pop(k, None)


def take_uploads(ups):
    """New uploads: save straight away when the columns are clear, otherwise queue them for matching."""
    seen = ss.setdefault("_seen_up", set())
    for up in ups or []:
        if up.file_id in seen:
            continue
        seen.add(up.file_id)
        data = up.getvalue()
        try:
            df = COL.read_any(data, up.name)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"{up.name} couldn't be read ({str(exc)[:120]}).")
            continue
        key = COL.guess_key(up.name, list(df.columns))
        if key:
            saved = ((ss.company or {}).get("column_maps") or {}).get(key)
            mapping = COL.guess_mapping(key, list(df.columns), saved)
            req = COL.wanted(key)[0]
            exact = all(mapping.get(c) == c for c in req)
            remembered = saved and all(mapping.get(c) == saved.get(c) for c in req)
            if exact or remembered:
                try:
                    save_upload(key, up.name, COL.apply_mapping(df, mapping), mapping)
                    st.toast(f"Saved {up.name} as {FILE_LABELS[key]}", icon=":material/check:")
                    continue
                except DataError:
                    pass                          # let the planner look at it in the matching step
        ss.setdefault("_pending", []).append({"id": up.file_id, "name": up.name, "data": data, "key": key})


def match_columns(pend: dict):
    """The 'match your columns' step for one uploaded file."""
    df = COL.read_any(pend["data"], pend["name"])
    cols = list(df.columns)
    pid = pend["id"]
    with st.container(border=True):
        st.markdown(f"#### Match your columns · {pend['name']}")
        st.caption("Your file uses its own column names. Pick which of your columns holds each piece of "
                   "information. We filled in our best guesses, and we'll remember your choices next time.")
        keys = list(SCHEMA)
        key = st.selectbox("What is this file?", keys, index=keys.index(pend["key"]) if pend["key"] in keys else None,
                           format_func=lambda k: f"{FILE_LABELS[k]}  ({SCHEMA[k][0]})", key=f"mk_{pid}",
                           placeholder="Pick the kind of data in this file…")
        if key is None:
            if st.button("Discard this file", key=f"md_{pid}"):
                ss._pending = [x for x in ss._pending if x["id"] != pid]
                st.rerun()
            return
        saved = ((ss.company or {}).get("column_maps") or {}).get(key)
        guess = COL.guess_mapping(key, cols, saved)
        req, extra = COL.wanted(key)
        none = "— not in my file —"
        opts = [none] + cols
        mapping = {}
        grid = st.columns(3)
        for i, ours in enumerate(req + extra):
            g = guess.get(ours)
            pick = grid[i % 3].selectbox(
                COL.DESCRIBE.get(ours, ours) + ("" if ours in req else " (optional)"), opts,
                index=opts.index(g) if g in opts else 0, key=f"mc_{pid}_{key}_{ours}", help=f"ReorderDesk name: {ours}")
            mapping[ours] = None if pick == none else pick
        missing = [COL.DESCRIBE.get(c, c) for c in req if not mapping[c]]
        picked = [v for v in mapping.values() if v]
        doubled = sorted({v for v in picked if picked.count(v) > 1})
        if any(mapping.values()):
            st.caption("Preview of the first rows, as ReorderDesk will read them:")
            st.dataframe(COL.apply_mapping(df, mapping).head(5), hide_index=True, use_container_width=True)
        if missing:
            st.warning("Still needed: " + "; ".join(missing), icon=":material/warning:")
        if doubled:
            st.warning("The same column is picked twice: " + ", ".join(doubled), icon=":material/warning:")
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Save this file", type="primary", icon=":material/save:", key=f"ms_{pid}",
                     disabled=bool(missing or doubled), use_container_width=True):
            try:
                save_upload(key, pend["name"], COL.apply_mapping(df, mapping), mapping)
                ss._pending = [x for x in ss._pending if x["id"] != pid]
                st.toast(f"Saved {pend['name']} as {FILE_LABELS[key]}", icon=":material/check:")
                st.rerun()
            except DataError as e:
                st.error(re.sub(r"^Step \d+:\s*", "", str(e)), icon=":material/error:")
        if b2.button("Discard", key=f"md_{pid}", use_container_width=True):
            ss._pending = [x for x in ss._pending if x["id"] != pid]
            st.rerun()


# ------------------------------------------------------------------ AI file converter
CONVERT_ORDER = ["inventory", "sales_history", "open_pos", "skus", "suppliers", "events"]


def convert_section():
    """Upload any exports; the AI writes a recipe from the headers + a few rows, the code builds the files."""
    with st.container(border=True):
        st.markdown("#### Convert your exports")
        st.caption("Upload what your system already gives you, in any layout: Excel or CSV exports from your point "
                   "of sale or inventory system (Square, Shopify, Clover, Lightspeed, QuickBooks…) or your own "
                   "spreadsheets. One file can feed several of ours, e.g. an item export gives inventory, items and "
                   "suppliers. **Only column names and the first few rows go to the AI**: it writes a recipe, and "
                   "the app applies it to every row, so your numbers aren't retyped. Nothing is saved until you "
                   "review it.")
        ups = st.file_uploader("Your exports", type=CONV.FORMATS, accept_multiple_files=True,
                               label_visibility="collapsed", key=f"conv_up_{ss.get('_conv_gen', 0)}")
        llm = get_llm()
        if not llm.available:
            st.info("AI is off, so files are matched by column names only (nothing combined or estimated). "
                    "Connect Claude in Settings for the full converter.", icon=":material/info:")
        if st.button("Convert", type="primary", icon=":material/auto_awesome:", disabled=not ups):
            with st.spinner("Reading your files and building ReorderDesk's files…"):
                try:
                    tables = CONV.read_sources([(u.name, u.getvalue()) for u in ups])
                    if not tables:
                        raise DataError("No tables with data were found in those files.")
                    recipe = CONV.reuse((ss.company or {}).get("convert_recipe"), tables)
                    used_ai = False
                    if recipe is None and llm.available:
                        recipe = CONV.ai_recipe(tables, llm, cfg.get("business_type", "store"))
                        used_ai = recipe is not None
                    recipe = recipe or CONV.rules_recipe(tables)
                    ss._conv = {"results": CONV.convert(tables, recipe), "summary": recipe.get("summary", ""),
                                "ai": used_ai, "keep": CONV.remember(recipe, tables) if used_ai else None}
                except DataError as exc:
                    ss._conv = None
                    st.error(str(exc), icon=":material/error:")
        res = (ss.get("_conv") or {}).get("results")
        if not res:
            return
        st.markdown("##### What it built")
        if ss._conv["summary"]:
            st.info(ss._conv["summary"], icon=":material/auto_awesome:" if ss._conv["ai"] else ":material/rule:")
        good = {}
        for key in CONVERT_ORDER:
            r = res.get(key)
            label = FILE_LABELS[key]
            if r is None or (r["df"] is not None and r["df"].empty and key not in ("open_pos",)):
                if key not in OPTIONAL and key != "events":
                    st.markdown(f":material/remove: **{label}**: not found in these files. Upload it separately.")
                continue
            if r["error"]:
                st.markdown(f":red[:material/error:] **{label}**: {r['error']}")
                continue
            good[key] = r
            n = len(r["df"])
            replaces = " · replaces your current file" if key in ss.uploads and ss.scenario == "Your files" else ""
            src = f"from {r['source']}" if n else "empty, nothing on order"
            with st.expander(f":material/check_circle: **{label}** · {n:,} rows · {src}{replaces}",
                             expanded=False):
                for note in r["notes"]:
                    st.markdown(f"- :orange[:material/warning:] {note}")
                if n:
                    st.dataframe(r["df"].head(50), hide_index=True, use_container_width=True, height=220)
                else:
                    st.caption("Empty file (allowed: nothing on order right now).")
        checks = sum(len(r["notes"]) for r in good.values())
        if checks:
            st.caption(f":orange[:material/warning:] {checks} assumption(s) above. Open each file to check them; you "
                       "can fix any value later by uploading a corrected file.")
        c1, c2, c3 = st.columns([1.3, 1.3, 1])
        if c1.button(f"Save {len(good)} file(s)", type="primary", icon=":material/save:", disabled=not good,
                     use_container_width=True):
            if ss.scenario != "Your files":
                ss.scenario = "Your files"
            saved, errors = 0, []
            for key, r in good.items():
                try:
                    save_upload(key, f"{SCHEMA[key][0]} (converted from {r['source']})", r["df"], {})
                    saved += 1
                except DataError as exc:
                    errors.append(str(exc))
            for e in errors:
                st.error(e)
            if ss._conv.get("keep") and not is_demo() and saved:
                ss.company = CO.public(CO.save_recipe(company_slug(), ss._conv["keep"]))
            ss._conv, ss._convert = None, False
            ss._conv_gen = ss.get("_conv_gen", 0) + 1
            ss.pop("_snap_key", None)
            st.toast(f"Saved {saved} converted file(s)", icon=":material/check:")
            if not errors:
                st.rerun()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for key, r in good.items():
                z.writestr(SCHEMA[key][0], r["df"].to_csv(index=False))
        c2.download_button("Download as CSVs (.zip)", buf.getvalue(), file_name="reorderdesk_converted.zip",
                           icon=":material/download:", use_container_width=True)
        if c3.button("Start over", use_container_width=True):
            ss._conv = None
            ss._conv_gen = ss.get("_conv_gen", 0) + 1
            st.rerun()


def page_data():
    page_header("Data sources", "The files ReorderDesk reads each cycle.")
    run = ss.run
    own = ss.scenario == "Your files"
    if not own:
        st.info(f"You're using **{ss.scenario}**. Your own saved files are kept and come back when you switch "
                "to “Your files” (under Practice data, at the bottom).", icon=":material/science:")
    if own and missing_required():
        c1, c2 = st.columns([4, 1.2], vertical_alignment="center")
        c1.info(f"**Start here:** drag your files into the box below. Still needed: "
                f"{', '.join(FILE_LABELS[k] for k in SCHEMA if SCHEMA[k][0] in missing_required())}.",
                icon=":material/arrow_downward:")
        if c2.button("Show me how", icon=":material/help:", use_container_width=True):
            ss.tour_step = 0
            st.rerun()
    with st.container(border=True):
        st.markdown("#### Upload your files")
        where = ("on this computer" if CO.backend() == "local" else "in your company account") if not is_demo() \
            else "for this visit only (demo store)"
        st.caption(f"Drop in your CSV exports, with any file and column names: you'll match the columns once and "
                   f"we remember it. Files are saved {where}, so you don't need to upload them again next week. "
                   f"Uploading a file again replaces it.")
        ups = st.file_uploader("CSV or Excel files", type=["csv", "xlsx", "xls", "tsv"], accept_multiple_files=True, label_visibility="collapsed",
                               key=f"up_{ss.get('_up_gen', 0)}")
        before = bool(missing_required())
        take_uploads(ups)
        if before and not missing_required() and not ss.get("_pending") and guide_step():
            st.rerun()                            # all files in: let the guide point to the next step
        b1, b2, _ = st.columns([1.25, 1.25, 1])
        if b1.button("Convert other files with AI", icon=":material/auto_awesome:", use_container_width=True,
                     type="secondary" if ss.get("_convert") else "primary",
                     help="Upload whatever your system exports (any layout, Excel or CSV) and the AI builds the "
                          "files for you."):
            ss._convert = not ss.get("_convert")
            st.rerun()
        b2.download_button("Download blank templates (.zip)", template_zip(), file_name="reorderdesk_templates.zip",
                           icon=":material/download:", use_container_width=True,
                           help="One CSV per file with ReorderDesk's column headers, ready to fill in.")
    if ss.get("_convert"):
        convert_section()
    for pend in list(ss.get("_pending", [])):
        match_columns(pend)
    ask_received_box()

    paths = build_paths(fill_optional=False)
    meta = (ss.company or {}).get("files") or {}
    rows = []
    for key, (fname, cols, _) in SCHEMA.items():
        optional = key in OPTIONAL
        m = meta.get(key, {})
        if own and key in ss.uploads:
            src = ss.uploads[key][0]
        elif key in paths:
            src = "Sample" if ss.scenario == SAMPLE else (
                "Test file" if (SCENARIOS[ss.scenario] / fname).exists() else "Sample")
        else:
            src = "—"
        if key not in paths:
            status, n = ("Optional" if optional else "Needed"), "—"
        else:
            try:
                df = read_table(key, paths[key])
                status, n = "OK", f"{len(df):,}"
            except DataError as e:
                status, n = "Problem: " + re.sub(r"^Step \d+:\s*", "", str(e)), "—"
        saved_at = m.get("uploaded_at") if own and key in ss.uploads else None
        rows.append({"Data": FILE_LABELS[key] + (" (optional)" if optional else ""), "Your file": src,
                     "Rows": n, "Status": status,
                     "Saved": pd.to_datetime(saved_at).strftime("%b %-d, %H:%M") if saved_at else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"Status": st.column_config.TextColumn(width="medium")})
    missing = missing_required()
    if missing:
        st.info(f"Still needed: {', '.join(FILE_LABELS[k] for k in SCHEMA if SCHEMA[k][0] in missing)}.",
                icon=":material/info:")
    elif run is None:
        st.success("All set. Go to the Dashboard to generate this week's orders.", icon=":material/check_circle:")
        st.page_link(PAGES["home"], label="Go to Dashboard", icon=":material/arrow_forward:")
    if run is not None:
        st.caption("Changes apply the next time you generate orders (Dashboard → Start a new cycle).")

    if own and ss.uploads:
        with st.container(border=True):
            st.markdown("#### Manage saved files")
            key = st.selectbox("File", list(ss.uploads), format_func=lambda k: f"{FILE_LABELS[k]} · {ss.uploads[k][0]}")
            c1, c2, c3, c4 = st.columns(4)
            c1.download_button("Download", ss.uploads[key][1], file_name=SCHEMA[key][0], icon=":material/download:",
                               use_container_width=True, help="The saved copy, in ReorderDesk's column names.")
            if c2.button("Remove", icon=":material/delete:", use_container_width=True, key="rm_one"):
                ss.uploads.pop(key, None)
                if not is_demo():
                    ss.company = CO.public(CO.delete_file(company_slug(), key))
                ss.pop("_snap_key", None)
                st.rerun()
            if c3.button("Re-match columns", icon=":material/table_edit:", use_container_width=True,
                         help="Open the column matching again for this file."):
                name, data = ss.uploads[key]
                ss.setdefault("_pending", []).append({"id": f"rematch_{key}_{time.time()}", "name": name,
                                                      "data": data, "key": key})
                st.rerun()
            with c4.popover("Remove all", icon=":material/delete_sweep:", use_container_width=True):
                st.markdown("Delete every saved file for this company? This can't be undone.")
                if st.button("Yes, remove all", type="primary"):
                    for k in list(ss.uploads):
                        if not is_demo():
                            ss.company = CO.public(CO.delete_file(company_slug(), k))
                    ss.uploads = {}
                    ss.pop("_snap_key", None)
                    ss._up_gen = ss.get("_up_gen", 0) + 1
                    st.rerun()
            if (ss.company or {}).get("column_maps") and not is_demo():
                if st.button("Forget remembered column matches", icon=":material/history:",
                             help="Next upload asks you to match columns again."):
                    prof = CO.load(company_slug())
                    prof["column_maps"] = {}
                    CO.save(prof)
                    ss.company = CO.public(prof)
                    st.toast("Column matches cleared", icon=":material/check:")

    with st.expander("Practice data and test files"):
        st.caption("Try the app with a made-up store, or swap in a broken file to see the safeguards. "
                   "Your saved files are not touched.")
        st.selectbox("Data set", list(SCENARIOS), index=list(SCENARIOS).index(ss.scenario), key="_scenario",
                     on_change=lambda: ss.update(scenario=ss._scenario),
                     help="\"Your files\" uses only what you saved. The sample store is demo data.")


def page_activity():
    page_header("Activity log", "Timing, AI usage and every safeguard that fired this cycle.")
    if needs_run("Run a cycle to see its activity."):
        return
    run = ss.run
    m = P.metrics(run)
    c = st.columns(4)
    c[0].metric(f"Planner time (manual: {m['baseline_human_minutes']} min)", f"{m['human_minutes']} min")
    c[1].metric("System time", f"{m['agent_seconds']} s")
    c[2].metric("AI calls", m["llm_calls"], help=f"{m['input_tokens']:,} tokens in / {m['output_tokens']:,} out")
    c[3].metric("Est. AI cost", f"${m['est_cost_usd']:.4f}")
    t1, t2, t3, t4 = st.tabs(["Safeguards", "Process timing", "AI calls", "System actions"])
    with t1:
        g = pd.DataFrame(run.guardrail_events)
        if g.empty:
            st.success("No safeguards were triggered.")
        else:
            st.dataframe(g.rename(columns=str.capitalize), hide_index=True, use_container_width=True)
    with t2:
        tm = pd.DataFrame(run.timings).sort_values("step")
        st.bar_chart(tm.groupby("name", sort=False)["seconds"].sum(), horizontal=True, color="#0F766E")
        st.dataframe(tm, hide_index=True, use_container_width=True)
    with t3:
        calls = pd.DataFrame(run.llm.calls)
        if calls.empty:
            st.info("No AI calls this cycle (AI is off; standard templates were used).")
        else:
            st.dataframe(calls, hide_index=True, use_container_width=True)
    with t4:
        st.dataframe(pd.DataFrame(run.tool_log), hide_index=True, use_container_width=True)
    if ss.get("out_dir"):
        st.caption(f"Cycle records saved to {ss.out_dir}")


def db_notice():
    res = ss.get("db_result")
    if not res:
        return
    ok, msg = res
    if ok:
        st.caption(":material/cloud_done: Saved to the database.")
    elif msg != "Supabase not configured":
        st.warning(msg, icon=":material/cloud_off:")


def page_history():
    page_header("History", "Past reorder cycles, what was approved, and how often you agreed with the AI.")
    if not store.configured():
        with st.container(border=True):
            st.markdown("#### Connect a database to keep history")
            st.markdown("History is stored in Supabase. Set it up once under Settings → Database.")
            st.page_link(PAGES["settings"], label="Open Settings", icon=":material/settings:")
        return
    try:
        cycles = store.list_cycles(company=company_slug())
    except Exception as exc:
        st.error(f"Couldn't load history: {str(exc)[:200]}", icon=":material/error:")
        return
    if not cycles:
        st.info("No cycles saved yet. Submit this week's approvals to create the first one.",
                icon=":material/info:")
        return
    agree = [c["agreement"] for c in cycles if c["agreement"] is not None]
    k = st.columns(4)
    k[0].metric("Cycles saved", len(cycles))
    k[1].metric("Orders approved", sum(c["approved"] for c in cycles))
    k[2].metric("Value approved", money(sum(c["approved_value"] for c in cycles)))
    k[3].metric("Agreed with AI", f"{100 * sum(agree) / len(agree):.0f}%" if agree else "—")
    table = pd.DataFrame([{
        "Cycle": nice_date(c["cycle_date"]), "Saved": pd.to_datetime(c["created_at"]).strftime("%b %-d, %H:%M"),
        "Orders": c["orders"], "Approved": c["approved"], "Approved value": c["approved_value"],
        "Agreed with AI": (f"{100 * c['agreement']:.0f}%" if c["agreement"] is not None else "—"),
        "AI model": c["ai_model"] or "Rules only", "id": c["id"]} for c in cycles])
    st.dataframe(table.drop(columns="id"), hide_index=True, use_container_width=True,
                 column_config={"Approved value": st.column_config.NumberColumn(format="$%,.2f")})
    labels = {f"{r['Cycle']} · saved {r['Saved']}": r["id"] for _, r in table.iterrows()}
    pick = st.selectbox("Open a cycle", list(labels))
    if pick:
        d = store.cycle_detail(labels[pick])
        revs = {r["po_id"]: r for r in d["ai_reviews"]}
        rows = [{"Supplier": clean(p["supplier_name"]), "PO": p["po_id"], "Total": float(p["total_value"]),
                 "Status": p["status"].title(),
                 "Recommended": REC_LABEL.get(revs.get(p["po_id"], {}).get("decision"), ("—",))[0],
                 "Reviewed by": revs.get(p["po_id"], {}).get("source", "—"),
                 "Agreed": {True: "Yes", False: "No"}.get(revs.get(p["po_id"], {}).get("agreed"), "—")}
                for p in d["purchase_orders"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={"Total": st.column_config.NumberColumn(format="$%,.2f")})
        c1, c2 = st.columns(2)
        c1.caption(f"{len(d['email_drafts'])} email draft(s) · {len(d['guardrail_events'])} safeguard event(s)")
        calls = d["ai_calls"]
        c2.caption(f"{len(calls)} AI call(s) · "
                   f"{sum((c['input_tokens'] or 0) + (c['output_tokens'] or 0) for c in calls):,} tokens")


def save_settings(changes: dict):
    """Save company settings (or keep them in the session for the demo store)."""
    if is_demo():
        cur = ss.company.setdefault("settings", {})
        for k, v in changes.items():
            if isinstance(v, dict):
                cur.setdefault(k, {}).update(v)
            else:
                cur[k] = v
    else:
        ss.company = CO.public(CO.update_settings(company_slug(), changes))


def default_service_pct() -> float:
    from statistics import NormalDist
    return round(100 * NormalDist().cdf(float(BASE_CFG["planning"]["service_level_z"])), 2)


def settings_business():
    with st.container(border=True):
        st.markdown("#### Business")
        with st.form("business", border=False):
            b1, b2 = st.columns(2)
            name = b1.text_input("Store name (shown in emails)", value=clean(cfg["store_name"]))
            btype = b2.text_input("Type of business", value=cfg.get("business_type", "retail store"),
                                  help="For example: hardware store, pharmacy, cafe, pet store. The AI uses this "
                                       "in its wording; the ordering math is the same for any business.")
            if st.form_submit_button("Save"):
                save_settings({"store_name": name.strip() or clean(cfg["store_name"]),
                               "business_type": btype.strip() or "retail store"})
                st.toast("Saved", icon=":material/check:")
                st.rerun()
        st.caption("Works for any business that buys stock from suppliers and resells it. For items that don't "
                   "expire, set the shelf life high (e.g. 3650 days).")


def settings_rules():
    with st.container(border=True):
        st.markdown("#### Ordering rules")
        st.caption("How the order quantities are worked out, and when an order needs your sign-off. "
                   "Changes apply the next time you generate orders.")
        s = (ss.company or {}).get("settings") or {}
        with st.form("rules", border=False):
            vals = {}
            cols = st.columns(3)
            for i, ((section, key), (label, lo, hi, step, help_)) in enumerate(CO.EDITABLE_RULES.items()):
                if key == "service_level_pct":
                    cur = (s.get(section) or {}).get(key, default_service_pct())
                else:
                    cur = cfg[section][key]
                as_int = isinstance(lo, int) and isinstance(step, int)
                cur = int(cur) if as_int else float(cur)
                vals[(section, key)] = cols[i % 3].number_input(label, min_value=lo, max_value=hi, value=cur,
                                                                step=step, help=help_)
            st.write("")
            mode = st.radio("Safety stock covers", list(CO.SAFETY_MODES), format_func=CO.SAFETY_MODES.get,
                            index=list(CO.SAFETY_MODES).index(cfg["planning"].get("safety_stock_mode",
                                                                                  "review_plus_lead")))
            dmode = st.radio("Plan as of", list(CO.DATE_MODES), format_func=CO.DATE_MODES.get,
                             index=list(CO.DATE_MODES).index(cfg["planning"].get("date_mode", "today")),
                             help="Use \"the day after the last date in my sales file\" when your files are "
                                  "a few days old (or for practice data).")
            c1, c2 = st.columns([1, 3])
            if c1.form_submit_button("Save rules", type="primary"):
                ch = {"planning": {}, "guardrails": {}, "safety_stock_mode": mode, "date_mode": dmode}
                for (section, key), v in vals.items():
                    ch[section][key] = v
                save_settings(ch)
                st.toast("Rules saved", icon=":material/check:")
                st.rerun()
        if st.button("Reset rules to defaults", icon=":material/restart_alt:"):
            keep = {k: v for k, v in s.items() if k in ("store_name", "business_type")}
            if is_demo():
                ss.company["settings"] = keep
            else:
                prof = CO.load(company_slug())
                prof["settings"] = keep
                CO.save(prof)
                ss.company = CO.public(prof)
            st.rerun()
        p = cfg["planning"]
        st.caption(f"Now: safety stock z = {p['service_level_z']} · formulas: target = forecast over (L + P) + "
                   f"safety stock; order = target − (on hand + on order), rounded up to whole cases and the "
                   f"supplier minimum.")


def settings_account():
    with st.container(border=True):
        st.markdown("#### Account")
        co = ss.company or {}
        if is_demo():
            st.markdown("You're in the **demo store**. Nothing you upload or change is kept after you leave.")
        else:
            where = "Supabase (cloud)" if CO.backend() == "supabase" else "this computer (outputs/companies/)"
            st.markdown(f"Signed in as **{co.get('name')}**. Files and settings are saved in {where}.")
            with st.expander("Change password"):
                with st.form("pw", border=False):
                    old = st.text_input("Current password", type="password")
                    new = st.text_input("New password", type="password")
                    new2 = st.text_input("New password again", type="password")
                    if st.form_submit_button("Change password"):
                        if new != new2:
                            st.error("The new passwords don't match.")
                        else:
                            try:
                                CO.change_password(company_slug(), old, new)
                                st.success("Password changed.")
                            except CO.CompanyError as e:
                                st.error(str(e))
        if st.button("Sign out", icon=":material/logout:"):
            sign_out()


def page_settings():
    page_header("Settings", STORE)
    with st.container(border=True):
        st.markdown("#### AI assistance · Claude")
        st.toggle("Use AI to write explanations and emails", value=ss.use_llm, key="_use_llm",
                  on_change=lambda: ss.update(use_llm=ss._use_llm))
        llm_probe = LLM(cfg, enabled=ss.use_llm, tier=ss.ai_tier)
        status = llm_probe.status
        if status.startswith("on"):
            st.success(f"Connected · {llm_probe.auth}", icon=":material/check_circle:")
            st.caption("AI reviews every purchase order before you approve it, writes the reasons behind "
                       "alerts, drafts supplier emails and powers the assistant on every page.")
            tiers = {"economy": "Economy", "balanced": "Balanced", "premium": "Premium"}
            ss._ai_tier = ss.ai_tier
            st.segmented_control("AI quality", list(tiers), format_func=tiers.get, key="_ai_tier",
                                 on_change=set_tier)
            st.markdown(
                "| | Chat, explanations, emails | Order reviews | Relative cost |\n|---|---|---|---|\n"
                "| **Economy** | Claude Haiku 5.5 | Claude Haiku 5.5 | lowest |\n"
                "| **Balanced** (default) | Claude Haiku 5.5 | Claude Sonnet 5.5 | low |\n"
                "| **Premium** | Claude Opus 5.5 | Claude Opus 5.5 | ~40× Economy |")
            asked = [m for m in ss.chat + sum(ss.po_chat.values(), []) if m.get("cost") is not None]
            if asked:
                avg = sum(m["cost"] for m in asked) / len(asked)
                st.caption(f"This session: {len(asked)} questions, average ${avg:.4f} per question.")
            st.caption("Chat reuses a cached copy of this week's data, so follow-up questions are billed at "
                       "about a tenth of the normal input price. Changes apply right away.")
        else:
            st.info("Not connected. Explanations and emails use standard templates; all calculations "
                    "and orders work the same, and orders get a rule-based check instead of an AI review. "
                    "To connect on this computer, install the Claude CLI and sign in once: "
                    "`brew install anthropics/tap/ant` then `ant auth login`, then restart the app. "
                    "(On a server, put a Claude Console API key in `.env` as `ANTHROPIC_API_KEY` instead.)",
                    icon=":material/info:")
    settings_business()
    settings_rules()
    with st.container(border=True):
        st.markdown("#### Database · Supabase")
        ok, msg = store.status()
        if ok:
            st.success("Connected. Every submitted cycle is saved: orders, AI reviews, your decisions, "
                       "emails, safeguards and AI usage.", icon=":material/check_circle:")
        elif store.configured():
            st.error(msg, icon=":material/error:")
            st.caption("Check SUPABASE_URL and SUPABASE_SECRET_KEY in .env, and that supabase/schema.sql "
                       "has been run in the SQL editor.")
        else:
            st.info("Not connected. Cycles are saved as files in outputs/runs/ on this computer only.  \n"
                    "To connect: create a Supabase project, run `supabase/schema.sql` in its SQL editor, then "
                    "add `SUPABASE_URL` and `SUPABASE_SECRET_KEY` (Project Settings → API keys → secret key) "
                    "to `.env` and restart.", icon=":material/info:")
    settings_account()


# ================================================================== navigation
PAGES = {
    "home": st.Page(page_home, title="Dashboard", icon=":material/space_dashboard:", url_path="home",
                    default=True),
    "approve": st.Page(page_approve, title="Review & approve", icon=":material/fact_check:", url_path="approve"),
    "emails": st.Page(page_emails, title="Supplier emails", icon=":material/mail:", url_path="emails"),
    "deliveries": st.Page(page_deliveries, title="Deliveries", icon=":material/local_shipping:",
                          url_path="deliveries"),
    "inventory": st.Page(page_inventory, title="Inventory", icon=":material/inventory_2:", url_path="inventory"),
    "last_week": st.Page(page_last_week, title="Last week", icon=":material/insights:", url_path="last-week"),
    "assistant": st.Page(page_assistant, title="Assistant", icon=":material/chat:", url_path="assistant"),
    "history": st.Page(page_history, title="History", icon=":material/calendar_month:", url_path="history"),
    "data": st.Page(page_data, title="Data sources", icon=":material/database:", url_path="data"),
    "activity": st.Page(page_activity, title="Activity log", icon=":material/history:", url_path="activity"),
    "settings": st.Page(page_settings, title="Settings", icon=":material/settings:", url_path="settings"),
}

st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))


def sign_in(profile: dict):
    """Start a session for a company: load its saved files and settings."""
    reset_cycle()
    ss.company = profile
    ss.scenario = "Your files"
    ss.uploads = {} if profile.get("demo") else CO.load_files(profile)
    ss.promos, ss.chat, ss._pending = [], [], []
    for k in ("_snap_key", "_last_sale", "_seen_up"):
        ss.pop(k, None)
    ss.welcomed = bool(ss.uploads)          # first visit (no files yet) gets the how-to popup
    ss.guide_on, ss.guide_seen = not ss.uploads, set()   # ...and the first-week guide
    if profile.get("demo"):
        ss.scenario, ss.welcomed = SAMPLE, False


def sign_out():
    for k in list(ss.keys()):
        del ss[k]
    st.rerun()


def company_gate():
    """Sign in to a company (or create one) before anything else. Each company sees only its own data."""
    import os
    if ss.get("company"):
        return
    code = os.getenv("APP_PASSWORD", "")      # if set, needed to create a company or open the demo
    st.markdown("<div style='height:7vh'></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid, st.container(border=True):
        st.image(str(ASSETS / "logo.svg"), width=180)
        st.markdown("<span class='rd-muted'>Weekly reordering for independent stores</span>", unsafe_allow_html=True)
        t_in, t_new = st.tabs(["Sign in", "New company"])
        with t_in, st.form("login", border=False):
            name = st.text_input("Company name")
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                try:
                    prof = CO.verify(name, pw)
                except Exception as exc:  # noqa: BLE001
                    prof = None
                    st.error(f"Couldn't reach the company store: {str(exc)[:160]}")
                if prof:
                    sign_in(CO.public(prof))
                    st.rerun()
                time.sleep(1)  # slow down guessing
                st.error("Company name or password is wrong.")
        with t_new, st.form("signup", border=False):
            n_name = st.text_input("Company name", help="This is also your sign-in name.")
            n_type = st.text_input("Type of business", placeholder="e.g. grocery store, hardware store, cafe")
            c1, c2 = st.columns(2)
            n_pw = c1.text_input("Password", type="password", help="At least 6 characters.")
            n_pw2 = c2.text_input("Password again", type="password")
            n_code = st.text_input("Access code", type="password",
                                   help="Ask whoever runs this ReorderDesk site.") if code else ""
            if st.form_submit_button("Create company", type="primary", use_container_width=True):
                if code and not hmac.compare_digest(n_code.encode(), code.encode()):
                    time.sleep(1)
                    st.error("Wrong access code.")
                elif n_pw != n_pw2:
                    st.error("The passwords don't match.")
                else:
                    try:
                        prof = CO.create(n_name, n_pw, {"business_type": n_type.strip() or "retail store"})
                        sign_in(CO.public(prof))
                        st.rerun()
                    except CO.CompanyError as e:
                        st.error(str(e))
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Couldn't save the company: {str(exc)[:160]}")
        st.divider()
        st.markdown("**Just looking?** Try a made-up grocery store. Nothing is saved.")
        d_code = st.text_input("Access code", type="password", key="demo_code") if code else ""
        if st.button("Open the demo store", icon=":material/science:", use_container_width=True):
            if code and not hmac.compare_digest(d_code.encode(), code.encode()):
                time.sleep(1)
                st.error("Wrong access code.")
            else:
                sign_in({"slug": "demo", "name": "Demo store", "demo": True, "settings": {},
                         "files": {}, "column_maps": {}})
                st.rerun()
    st.stop()


def sales_last_date() -> date | None:
    """Newest date in the sales file in use (cached until the files change)."""
    k = (ss.scenario, tuple((key, len(d)) for key, (_, d) in sorted(ss.uploads.items())))
    hit = ss.get("_last_sale")
    if hit and hit[0] == k:
        return hit[1]
    last = None
    paths = build_paths(fill_optional=False)
    if "sales_history" in paths:
        try:
            df = read_table("sales_history", paths["sales_history"])
            d = pd.to_datetime(df["date"], errors="coerce").max()
            last = None if pd.isna(d) else d.date()
        except Exception:  # noqa: BLE001
            last = None
    ss._last_sale = (k, last)
    return last


def plan_date() -> date:
    """The planning date: frozen for the practice data sets, the real date (or the company's choice) otherwise."""
    if ss.scenario != "Your files":
        return date.fromisoformat(str(BASE_CFG["sample_today"]))
    if cfg["planning"].get("date_mode") == "after_last_sale":
        last = sales_last_date()
        if last:
            return last + timedelta(days=1)
    return date.today()


WELCOME_STEPS = [
    (":material/upload_file:", "Add your files (once)",
     "In **Data sources**, drop in your CSV exports: inventory, sales, open orders, items and suppliers. "
     "Any layout works: match columns once, or let **Convert other files with AI** build them from your exports. "
     "Files are **saved to your company**, "
     "so next week you only upload what changed. No files yet? Download the blank templates, or try the sample store."),
    (":material/sell:", "Add promotions (optional)",
     "On the **Dashboard**, add in-store deals the files don't show, so it orders enough stock."),
    (":material/bolt:", "Generate orders",
     "Click **Generate orders**. It forecasts demand and drafts one order per supplier. If your sales file is "
     "old, the Dashboard offers to plan as of the day after your last sale."),
    (":material/fact_check:", "Review & approve",
     "An AI has checked every order. Read why, ask it follow-up questions, change any amount, then "
     "**Submit decisions**. Big or unusual orders need your sign-off."),
    (":material/mail:", "Send to suppliers",
     "Supplier emails are drafted for you. **Nothing is sent** until you send it from your own email."),
    (":material/local_shipping:", "Track deliveries",
     "Approved orders show under **Deliveries → On the way** and count as coming next week, so nothing is "
     "ordered twice. Click **Mark received** when they arrive."),
]
WELCOME_TIPS = [
    "**Ask the AI** anytime in the panel on the right: it sees your files and orders.",
    "**Settings → Ordering rules**: change the sign-off limit, service level, days between orders and more.",
    "**History** keeps every week you submit. **Help** in the sidebar reopens this guide.",
]


TOUR = [
    (":material/upload_file:", "Where your files go",
     "You're on **Data sources**. Behind this popup is the **Upload your files** box. Click its **Upload** button "
     "and pick your CSV files, or drag them onto the box. You can add them all at once."),
    (":material/checklist:", "The 5 files you need",
     "Export these from your store's system as CSV (Excel: **File → Save As → CSV**):\n\n"
     "1. **Inventory**: how many of each item are in the store now\n"
     "2. **Sales history**: units sold per item per day, the last 8 weeks or more\n"
     "3. **Open orders**: orders placed that haven't arrived yet\n"
     "4. **Item list**: each item's supplier, cost, case size, minimum order and shelf life\n"
     "5. **Supplier list**: each supplier's email, lead time and minimum order\n\n"
     "Optional: promotions, last week's results, supplier replies.\n\n"
     "**Your system's exports look different?** Click **Convert other files with AI** and upload them as they are "
     "(Excel or CSV, any layout). It builds these files for you to check. No files at all? **Download blank templates**."),
    (":material/compare_arrows:", "Match your columns (only once)",
     "Your columns don't need our names. If the app isn't sure what a column is, a **Match columns** box opens: "
     "pick which of your columns is the item ID, the quantity, and so on, then click **Save this file**. "
     "It remembers your choices, so next week's upload goes straight in."),
    (":material/task_alt:", "Check, then generate",
     "The table below the upload box shows each file as **Ready** or **Needed**. When all 5 are Ready, go to the "
     "**Dashboard** and click **Generate orders**. Your files stay saved, so next week just upload what changed."),
]


def end_tour():
    ss.tour_step, ss.toured = None, True
    ss.setdefault("guide_seen", set()).add("upload")


@st.dialog("How to upload your files", width="large", on_dismiss=end_tour)
def upload_tour():
    i = ss.tour_step
    icon, title, text = TOUR[i]
    if ss.get("guide_on"):
        _guide_header("upload")
    st.caption(f"Part {i + 1} of {len(TOUR)}")
    st.markdown(f"### {title}")
    st.markdown(text)
    st.write("")
    c1, c2, c3 = st.columns([1, 1, 1.3])
    if c1.button("Skip the guide", icon=":material/close:", use_container_width=True, key="tour_skip"):
        end_tour(); guide_off(); st.rerun()
    if i > 0 and c2.button("Back", icon=":material/arrow_back:", use_container_width=True, key="tour_back"):
        ss.tour_step = i - 1; st.rerun()
    last = i == len(TOUR) - 1
    if c3.button("Start uploading" if last else "Next", type="primary", use_container_width=True, key="tour_next",
                 icon=":material/upload:" if last else ":material/arrow_forward:"):
        if last:
            end_tour()
        else:
            ss.tour_step = i + 1
        st.rerun()


def start_tour():
    ss.tour_step, ss._goto = 0, "data"


# ------------------------------------------------------------------ first-week guide
# Walks a new user through one whole cycle: files -> generate -> review -> emails -> deliveries -> next week.
# Each step shows a popup once, on the page where it happens; a short "next step" popup points the way when
# the user is somewhere else. Skip turns it off; Help in the sidebar turns it back on.
GUIDE_STEPS = ["upload", "generate", "review", "emails", "deliveries", "done"]
GUIDE_TITLE = {"upload": "Add your files", "generate": "Generate orders", "review": "Review & approve",
               "emails": "Send to suppliers", "deliveries": "Track deliveries", "done": "Next week"}
GUIDE_PAGE = {"upload": "data", "generate": "home", "review": "approve", "emails": "emails",
              "deliveries": "deliveries", "done": None}
GUIDE_TEXT = {
    "generate": (
        "Your files are in. On the **Dashboard**:\n\n"
        "1. **Optional:** a sale the files don't show? Add it under **Store promotions** on the right, so it "
        "orders enough.\n"
        "2. Click **Generate orders**. In about a minute it forecasts every item and drafts one order per "
        "supplier.\n\n"
        "If your sales file ends more than a week ago, a yellow box offers to plan as of the day after your "
        "last sale. Click it, so the dates line up."),
    "review": (
        "Each card is one supplier's order. An AI has already checked it and tells you what to do:\n\n"
        "- :green-badge[Approve]: looks right. Leave it on **Approve**.\n"
        "- :blue-badge[Approve with changes]: click **Use AI's changes**, then Approve.\n"
        "- :orange-badge[Hold and check]: read why, ask the AI under **Ask about this order**, then decide.\n"
        "- **Needs sign-off** (big or unusual orders): you must pick **Approve**, **Hold** or **Reject** "
        "yourself.\n\n"
        "Want to change an amount? Open **Items** on the card and type a new quantity.\n\n"
        "**Fastest way:** click **Follow all AI advice** at the top, check the orders that need "
        "sign-off, then **Submit decisions** at the bottom."),
    "emails": (
        "Every approved order now has a supplier email, written for you.\n\n"
        "- **Open in mail app** opens it in your own email, ready to send. You can also copy the text or "
        "**Download** it.\n"
        "- You can edit the text in the box first.\n\n"
        "**ReorderDesk never sends anything by itself**: an order only goes out when you send it."),
    "deliveries": (
        "This page tracks orders until they arrive.\n\n"
        "- **On the way**: orders you approved. Next week they count as stock that's coming, so nothing is "
        "ordered twice.\n"
        "- Click **Mark received** when a delivery arrives. When you upload a new inventory count, the app "
        "also asks about deliveries that were due.\n"
        "- **Supplier replies** (if you upload them) are checked for changes. Orders with no reply after "
        "3 days get a follow-up email drafted."),
    "done": (
        "That's a whole week. **Every week after this:**\n\n"
        "1. **Data sources**: upload this week's inventory count and sales (or use **Convert other files "
        "with AI**). The other files stay saved.\n"
        "2. **Deliveries**: mark what arrived.\n"
        "3. **Dashboard**: Generate orders, then review, approve and send.\n\n"
        "**Also useful:** **Last week** shows what ran out or was overstocked. **History** keeps every week. "
        "**Settings → Ordering rules** changes limits and the service level. Ask the AI on the right anytime. "
        "**Help** in the sidebar brings this guide back."),
}


def guide_step() -> str | None:
    """Where the user is in their first week, from the app's own state."""
    if not ss.get("guide_on"):
        return None
    seen = ss.setdefault("guide_seen", set())
    if missing_required():
        return "upload"
    if ss.run is None:
        return "generate"
    if ss.stage != "approved":
        return "review"
    for k in ("emails", "deliveries", "done"):
        if k not in seen:
            return k
    return None


def guide_off():
    ss.guide_on, ss.tour_step = False, None


def guide_seen(key: str):
    ss.setdefault("guide_seen", set()).add(key)


def _guide_dismiss():
    k = ss.get("_guide_showing")
    if k:
        guide_seen(k)
        if k == "done":
            guide_off()


def _guide_header(step: str):
    n = GUIDE_STEPS.index(step) + 1
    st.progress(n / len(GUIDE_STEPS), text=f"Your first week · step {n} of {len(GUIDE_STEPS)}: {GUIDE_TITLE[step]}")


@st.dialog("Your first week", width="large", on_dismiss=_guide_dismiss)
def guide_popup(step: str, here: bool):
    _guide_header(step)
    if here or step == "done":
        st.markdown(GUIDE_TEXT[step])
    else:
        st.markdown(f"**Next: {GUIDE_TITLE[step]}.** " + {
            "upload": "Add your store's files first.",
            "generate": "All your files are in, so you're ready to make this week's orders.",
            "review": "Your orders are drafted. Check them and approve.",
            "emails": "Your decisions are in. Send the approved orders to your suppliers.",
            "deliveries": "See what's on the way and mark deliveries received.",
        }[step])
    st.write("")
    c1, c2 = st.columns([1, 1.6])
    if c1.button("Skip the guide", icon=":material/close:", use_container_width=True, key="guide_skip"):
        guide_off()
        st.rerun()
    if step == "done":
        label = "Finish"
    elif here:
        label = "Got it"
    else:
        label = f"Take me to {GUIDE_TITLE[step]}"
    if c2.button(label, type="primary", use_container_width=True, key="guide_go",
                 icon=":material/check:" if here or step == "done" else ":material/arrow_forward:"):
        if step == "done":
            guide_off()
        elif here:
            guide_seen(step)
        else:
            guide_seen(step + ":nudge")
            ss._goto = GUIDE_PAGE[step]
        st.rerun()


def show_guide(page_title: str):
    """At most one guide popup per run (Streamlit shows one dialog at a time)."""
    step = guide_step()
    if step is None:
        return
    seen = ss.guide_seen
    if step == "upload":
        if ss.get("tour_step") is None and "upload" not in seen and page_title == PAGES["data"].title:
            ss.tour_step = 0
        if ss.get("tour_step") is not None and page_title == PAGES["data"].title:
            upload_tour()
        return
    here = GUIDE_PAGE[step] is None or PAGES[GUIDE_PAGE[step]].title == page_title
    key = step if here else step + ":nudge"
    if key in seen or (not here and step in seen):
        return
    ss._guide_showing = key
    guide_popup(step, here)


def guide_sidebar():
    step = guide_step()
    if step is None:
        return
    n = GUIDE_STEPS.index(step) + 1
    with st.container(border=True):
        st.caption(f"**First-week guide** · step {n} of {len(GUIDE_STEPS)}  \nNext: {GUIDE_TITLE[step]}")
        c1, c2 = st.columns(2)
        if GUIDE_PAGE[step] and c1.button("Go", key="gd_go", use_container_width=True, icon=":material/arrow_forward:"):
            ss.guide_seen.discard(step)
            ss._goto = GUIDE_PAGE[step]
            if step == "upload":
                ss.tour_step = 0
            st.rerun()
        if c2.button("Skip", key="gd_skip", use_container_width=True):
            guide_off()
            st.rerun()


def _welcome_closed():
    ss.welcomed = True
    if missing_required():
        start_tour()


@st.dialog("Welcome to ReorderDesk", width="large", on_dismiss=_welcome_closed)
def welcome():
    st.markdown("Each week, ReorderDesk turns your store's files into purchase orders for you to approve. "
                "Here's how it works. A short guide then walks you through your first week, step by step "
                "(you can skip it anytime).")
    for i, (icon, title, text) in enumerate(WELCOME_STEPS, 1):
        c1, c2 = st.columns([0.07, 0.93], vertical_alignment="top")
        c1.markdown(f"<div style='width:28px;height:28px;border-radius:50%;background:#0F766E;color:#fff;"
                    f"display:flex;align-items:center;justify-content:center;font-weight:600'>{i}</div>",
                    unsafe_allow_html=True)
        c2.markdown(f"**{title}**  \n<span class='rd-muted'>{text}</span>", unsafe_allow_html=True)
    st.caption("**Good to know**\n" + "\n".join(f"- {t}" for t in WELCOME_TIPS))
    st.write("")
    c1, c2, c3 = st.columns(3)
    if c1.button("Upload my files", type="primary", icon=":material/upload:", use_container_width=True):
        ss.welcomed = True
        if ss.scenario != "Your files":
            ss.scenario = "Your files"
            ss.pop("_snap_key", None)
        start_tour()
        st.rerun()
    if c2.button("Try sample data", icon=":material/science:", use_container_width=True):
        use_sample()
        ss.welcomed, ss._goto = True, "home"
        st.rerun()
    if c3.button("Got it", use_container_width=True):
        ss.welcomed = True
        if not ss.get("toured") and missing_required():
            start_tour()
        st.rerun()


company_gate()
# This company's settings on top of config.yaml, and the real planning date
cfg = CO.effective_config(BASE_CFG, ss.company.get("settings"))
cfg["company"] = ss.company.get("slug")
TODAY = plan_date()
cfg["today"] = TODAY.isoformat()
STORE = clean(cfg["store_name"])
nav = st.navigation({
    "Weekly cycle": [PAGES[k] for k in ["home", "approve", "emails", "deliveries"]],
    "Insights": [PAGES[k] for k in ["inventory", "last_week", "history", "assistant"]],
    "Admin": [PAGES[k] for k in ["data", "activity", "settings"]],
})
ss._page_title = nav.title
with st.sidebar:
    st.caption(f"**{clean(ss.company.get('name', STORE))}**  \nPlanning as of {TODAY.strftime('%b %-d, %Y')}")
    guide_sidebar()
    c1, c2 = st.columns(2)
    if c1.button("Help", icon=":material/help:", use_container_width=True, help="How ReorderDesk works"):
        ss.welcomed, ss.guide_on, ss.guide_seen, ss.toured = False, True, set(), False
    if c2.button("Sign out", icon=":material/logout:", use_container_width=True, key="side_signout"):
        sign_out()
if (goto := ss.pop("_goto", None)) and PAGES[goto].title != nav.title:
    st.switch_page(PAGES[goto])
if not ss.get("welcomed"):
    welcome()
else:
    show_guide(nav.title)
nav.run()
ai_panel()
