"""Run steps 1-17 from the command line (auto-approves every PO) and save the run.

Run:  python scripts/demo_run.py
Useful for timing the agent without the UI. Human steps are recorded as 0 here;
use the app to measure real human review time.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent import pipeline as P  # noqa: E402
from agent.io import default_paths, load_config  # noqa: E402
from agent.llm import LLM  # noqa: E402

cfg = load_config()
llm = LLM(cfg)
print(f"AI: {llm.status}")
run = P.run_all(default_paths(), cfg, llm)
out = P.save_run(run)
m = P.metrics(run)
print(f"Draft POs: {len(run.pos)} | emails: {len(run.emails)} | flags: {len(run.flags)} | "
      f"guardrail events: {m['guardrail_events']}")
print(f"Agent time: {m['agent_seconds']} s | AI calls: {m['llm_calls']} | tokens in/out: "
      f"{m['input_tokens']}/{m['output_tokens']} | est cost ${m['est_cost_usd']}")
print(f"Saved to {out}")
