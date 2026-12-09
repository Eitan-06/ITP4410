"""Streamlit demo app for the Grocery Reorder Agent.

Run:  streamlit run app.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from agent import pipeline as P
from agent.io import SCHEMA, DataError, default_paths, load_config
from agent.llm import LLM
from agent.tools import chat

ROOT = Path(__file__).resolve().parent
BAD_DIR = ROOT / "data" / "bad"

st.set_page_config(page_title="Grocery Reorder Agent", layout="wide")
cfg = load_config()
ss = st.session_state
ss.setdefault("run", None)
ss.setdefault("chat", [])
ss.setdefault("loaded_at", time.time())
ss.setdefault("stage", "start")   # start -> ran -> approved -> reviewed


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].replace([np.inf], np.nan).round(1)
    return df


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Steps 1-17")
    done = ss.run.done if ss.run else set()
    for n, (name, tag, who) in P.STEPS.items():
        mark = "✅" if n in done else "⬜"
        color = P.TAG_COLORS[tag]
        st.markdown(f"{mark} **{n}** {name} <span style='color:{color}'>● {tag}</span>"
                    f"<br><span style='font-size:0.75em;color:gray'>{who}</span>", unsafe_allow_html=True)
    st.divider()
    use_llm = st.toggle("Use AI (OpenAI)", value=True)
    st.caption(f"AI status: {LLM(cfg, enabled=use_llm).status}")

st.title("Grocery Reorder Agent")
st.caption(f"{cfg['store_name']} · weekly cycle for {cfg['today']} · all data is fictional · "
           "**nothing is ever sent to a supplier**")

# ------------------------------------------------------------------ load data (steps 1-5)
st.subheader("1. Load data")
c1, c2 = st.columns([1, 1])
with c1:
    cases = ["Sample data (clean)"] + sorted(p.name for p in BAD_DIR.iterdir() if p.is_dir())
    choice = st.selectbox("Data set", cases, help="Bad-data cases swap ONE file for a broken version.")
with c2:
    uploads = st.file_uploader("Or upload replacement CSVs (file name must match)", type="csv",
                               accept_multiple_files=True)
paths = default_paths()
if choice != "Sample data (clean)":
    for f in (BAD_DIR / choice).glob("*.csv"):
        key = next(k for k, v in SCHEMA.items() if v[0] == f.name)
        paths[key] = f
for up in uploads or []:
    key = next((k for k, v in SCHEMA.items() if v[0] == up.name), None)
    if key:
        paths[key] = up
    else:
        st.warning(f"{up.name} ignored: expected one of {', '.join(v[0] for v in SCHEMA.values())}")

with st.expander("Step 5: planner adds promos the agent can't know about (optional)"):
    st.caption("Example: a store-only promo. scope_type is 'sku' or 'category'.")
    extra = st.data_editor(pd.DataFrame(columns=["event_id", "name", "start", "end", "scope_type",
                                                 "scope_value", "lift_pct"]),
                           num_rows="dynamic", key="extra_events")

# ------------------------------------------------------------------ run steps 1-13
st.subheader("2. Run the agent (steps 1-13)")
if st.button("▶ Run agent", type="primary"):
    llm = LLM(cfg, enabled=use_llm)
    try:
        with st.spinner("Running steps 1-13..."):
            planner_s = time.time() - ss.loaded_at
            extra_clean = extra.dropna(how="all") if extra is not None else None
            run = P.run_agent(paths, cfg, llm, extra_events=extra_clean)
            if extra_clean is not None and len(extra_clean):
                run.time_step(5, planner_s, actor="human")
        ss.run, ss.stage, ss.chat = run, "ran", []
        ss.review_start = time.time()
        st.rerun()
    except DataError as e:
        st.error(f"Input rejected (guardrail: schema validation). {e}")
        st.info("Nothing was calculated or ordered. Fix the file and run again.")

run: P.Run | None = ss.run
if run is None:
    st.info("Choose a data set and click Run agent.")
    st.stop()

m = P.metrics(run)
k = st.columns(5)
k[0].metric("Agent time", f"{m['agent_seconds']} s")
k[1].metric("Draft POs", len(run.pos))
k[2].metric("Risk flags", len(run.flags))
k[3].metric("Quarantined SKUs", run.issues["sku"].nunique())
k[4].metric("AI calls", m["llm_calls"])

tabs = st.tabs(["10 Data issues", "9 Risk flags", "11-12 Orders", "14 Approve", "15 Emails",
                "16 Follow-ups", "17 Cycle review", "Metrics", "Trace", "Ask the agent"])

with tabs[0]:
    st.markdown("**Step 10 (Control).** Bad rows are quarantined: no order until the planner fixes them.")
    if run.issues.empty:
        st.success("No data problems found.")
    else:
        st.dataframe(run.issues, width="stretch", hide_index=True)

with tabs[1]:
    st.markdown("**Step 9 (Judge, agent flags for review).** Reason column is written by the AI "
                "(or a template if the AI is off), and checked so it can't invent numbers.")
    flag_types = ["All"] + sorted(run.flags["flag"].unique())
    pick = st.selectbox("Filter", flag_types)
    f = run.flags if pick == "All" else run.flags[run.flags["flag"] == pick]
    st.dataframe(f[["sku", "name", "supplier_id", "flag", "reason", "reason_source"]],
                 width="stretch", hide_index=True)

with tabs[2]:
    st.markdown("**Step 11 (Do).** Order qty = target stock minus (on hand + on order), rounded up to "
                "full cases, raised to MOQ, capped for shelf life. `standard_order_qty` is the old fixed order.")
    show = run.plan[run.plan["order_qty"] > 0][
        ["sku", "name", "supplier_id", "on_hand", "on_order", "avg_daily_demand", "lead_time_days",
         "safety_stock", "reorder_point", "target_stock", "weeks_of_supply", "case_pack", "moq_units",
         "order_qty", "standard_order_qty", "perishable_capped", "event"]]
    st.dataframe(fmt(show), width="stretch", hide_index=True)
    a, b = st.columns(2)
    a.metric("Units: agent order", int(run.plan["order_qty"].sum()))
    b.metric("Units: old fixed order", int(run.plan["standard_order_qty"].sum()))
    st.markdown("**Step 12 (Judge).** Exception recommendations. The planner accepts or ignores them at step 14.")
    st.dataframe(run.exceptions[["sku", "name", "recommendation", "reason", "reason_source"]],
                 width="stretch", hide_index=True)

with tabs[3]:
    st.markdown("**Step 14 (Human gate).** Nothing moves forward until you approve. "
                "Edit any quantity, then choose Approve or Reject for each PO.")
    decisions = {}
    for po in run.pos:
        label = f"{po['po_id']} · {po['supplier_name']} · {len(po['lines'])} lines · ${po['total_value']:,.2f} · {po['status']}"
        with st.expander(label, expanded=po["needs_explicit_approval"]):
            for fl in po["flags"]:
                st.warning(fl)
            lines = pd.DataFrame(po["lines"])
            lines["flags"] = lines["flags"].apply(lambda x: "; ".join(x))
            edited = st.data_editor(lines[["sku", "name", "qty", "case_pack", "unit_cost", "line_value",
                                           "standard_order_qty", "flags"]],
                                    disabled=["sku", "name", "case_pack", "unit_cost", "line_value",
                                              "standard_order_qty", "flags"],
                                    hide_index=True, key=f"ed_{po['po_id']}", width="stretch")
            action = st.radio("Decision", ["approve", "reject", "pending"], horizontal=True,
                              key=f"dec_{po['po_id']}",
                              index=2 if po["needs_explicit_approval"] else 0)
            edits = {r["sku"]: int(r["qty"]) for _, r in edited.iterrows()}
            decisions[po["po_id"]] = {"action": action, "edits": edits}
    if ss.stage == "ran":
        if st.button("Submit approvals (step 14)", type="primary"):
            human_s = time.time() - ss.review_start
            P.approve(run, decisions, human_s)
            P.draft_emails(run)
            P.track_replies(run)
            P.review_cycle(run)
            ss.out_dir = P.save_run(run)
            ss.stage, ss.review17_start = "approved", time.time()
            st.rerun()
    else:
        st.success(f"Approvals submitted. Human review time: "
                   f"{next(x['seconds'] for x in run.timings if x['step'] == 14)/60:.1f} min")

with tabs[4]:
    st.markdown("**Step 15 (Do, draft only).** Emails exist only for APPROVED POs. Saved as files, never sent.")
    if not run.emails:
        st.info("Approve at least one PO in step 14 first.")
    for e in run.emails:
        with st.expander(f"{e['po_id']} → {e['to']} · {e['source']} · {e['status']}"):
            st.text(e["body"])
            st.download_button("Download .txt", e["body"], file_name=f"{e['po_id']}.txt", key=f"dl_{e['po_id']}")

with tabs[5]:
    st.markdown("**Step 16 (Do).** Supplier replies are treated as data. Anything that looks like an "
                "instruction is blocked and flagged.")
    if run.replies is None:
        st.info("Runs after step 14.")
    else:
        st.dataframe(run.replies, width="stretch", hide_index=True)
        for fu in run.followups:
            with st.expander(f"Follow-up draft for {fu['po_id']} ({fu['source']})"):
                st.text(fu["body"])

with tabs[6]:
    st.markdown("**Step 17 (Control, agent reports, human decides).** How did last week's fixed order do?")
    if run.review is None:
        st.info("Runs after step 14.")
    else:
        rv = run.review
        c = st.columns(4)
        c[0].metric("SKUs that ran out", rv["skus_with_stockouts"])
        c[1].metric("Lost sales", f"${rv['lost_sales_value']:,.0f}")
        c[2].metric("SKUs overstocked", rv["skus_with_excess"])
        c[3].metric("Excess stock value", f"${rv['excess_value']:,.0f}")
        st.markdown(run.review_summary)
        st.dataframe(rv["top_stockouts"], hide_index=True, width="stretch")
        st.dataframe(rv["top_excess"], hide_index=True, width="stretch")
        decision = st.text_area("Planner decision for next cycle")
        if st.button("Save decision (step 17)") and decision:
            run.timings = [x for x in run.timings if not (x["step"] == 17 and x["actor"] == "human")]
            run.time_step(17, time.time() - ss.get("review17_start", time.time()), actor="human")
            run.review_summary += f"\n\nPlanner decision: {decision}"
            ss.out_dir = P.save_run(run)
            st.success("Saved.")

with tabs[7]:
    m = P.metrics(run)
    c = st.columns(4)
    c[0].metric("Human time", f"{m['human_minutes']} min", f"vs {m['baseline_human_minutes']} min today",
                delta_color="off")
    c[1].metric("Agent time", f"{m['agent_seconds']} s")
    c[2].metric("Tokens (in / out)", f"{m['input_tokens']:,} / {m['output_tokens']:,}")
    c[3].metric("Est. AI cost", f"${m['est_cost_usd']:.4f}")
    tm = pd.DataFrame(run.timings).sort_values("step")
    st.dataframe(tm, hide_index=True, width="stretch")
    st.bar_chart(tm.groupby("step")["seconds"].sum())
    if ss.get("out_dir"):
        st.caption(f"Saved to {ss.out_dir} (timings.csv, run.json, emails/)")

with tabs[8]:
    st.markdown("**Tool calls** (pipeline functions and AI chat tool calls)")
    st.dataframe(pd.DataFrame(run.tool_log), hide_index=True, width="stretch")
    st.markdown("**AI calls** (purpose, tokens, time, errors)")
    st.dataframe(pd.DataFrame(run.llm.calls), hide_index=True, width="stretch")
    st.markdown("**Guardrail events**")
    st.dataframe(pd.DataFrame(run.guardrail_events), hide_index=True, width="stretch")

with tabs[9]:
    st.markdown("Ask about any SKU or PO. The AI must call tools to get numbers (see the Trace tab).")
    for msg in ss.chat:
        st.chat_message(msg["role"]).write(msg["content"])
    q = st.chat_input("e.g. Why are we ordering so many turkeys?")
    if q:
        st.chat_message("user").write(q)
        answer = chat(run, run.llm, q, history=ss.chat[-6:])
        st.chat_message("assistant").write(answer)
        ss.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
