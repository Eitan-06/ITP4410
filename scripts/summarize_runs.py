"""Average step timings across saved runs -> the future-state VSM numbers.

Run:  python scripts/summarize_runs.py
Reads outputs/runs/*/timings.csv and prints one row per step with the
average agent seconds and average human minutes, plus totals.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
files = sorted((ROOT / "outputs" / "runs").glob("*/timings.csv"))
if not files:
    raise SystemExit("No runs yet. Run the app (and submit step 14) or python scripts/demo_run.py first.")

df = pd.concat([pd.read_csv(f).assign(run=f.parent.name) for f in files])
agent = df[df.actor == "agent"].groupby(["step", "name"])["seconds"].mean().rename("avg_agent_sec")
human = (df[df.actor == "human"].groupby(["step", "name"])["seconds"].mean() / 60).rename("avg_human_min")
table = pd.concat([agent, human], axis=1).reset_index().sort_values("step").round(2)
print(f"Runs averaged: {df['run'].nunique()}\n")
print(table.to_string(index=False))
print(f"\nTotal agent time per run: {table['avg_agent_sec'].sum():.1f} s")
print(f"Total human time per run: {table['avg_human_min'].sum():.1f} min (current state: 300 min)")
out = ROOT / "outputs" / "timing_summary.csv"
table.to_csv(out, index=False)
print(f"Saved {out}")
