# Grocery Reorder Agent (ITP 4410 Semester Project)

An AI agent that runs a small grocery store's weekly reorder cycle. It reads the
inventory, sales, open POs and supplier sheet, does the math, flags problems,
drafts purchase orders and supplier emails, and stops for a **human approval
(step 14)** before anything goes out. All data is fictional. Nothing is ever sent.

It follows the team's 17-step process map. Each step is timed on every run so the
future-state value stream map can use measured numbers.

## Setup (once)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your Claude API key (and Supabase keys, optional)
python data/generate_data.py       # makes data/sample and data/bad (already included)
```

**Companies:** everyone signs in as a company (or creates one; an `APP_PASSWORD` access code, if set, is needed
to create one). Each company only sees its own saved files, settings and history. Files and settings are saved in
Supabase Storage (or `outputs/companies/` without Supabase), so nothing needs re-uploading. A **demo store** with
made-up data needs no account and saves nothing.

**First run:** a company starts empty. A *Welcome* popup walks a new user through the steps (reopen it from
**Help** in the sidebar). Upload CSVs under **Data sources** with *any* file and column names: a **Match your
columns** step maps e.g. "Qty On Hand" to `on_hand` and remembers the choice for next week. `inventory`,
`sales_history`, `open_pos`, `skus` and `suppliers` are required; `events`, `last_cycle` and `supplier_replies`
are optional. Blank templates can be downloaded there.

**Convert any export (AI):** on Data sources, **Convert other files with AI** takes whatever the store's
system exports (Excel or CSV from Square, Shopify, Clover, Lightspeed, QuickBooks or a spreadsheet; title rows,
`$` amounts and transaction-level sales are fine) and builds ReorderDesk's files. Only column names and a few
sample rows go to Claude, which returns a recipe (which table and column feeds each field, estimates for missing
ones such as shelf life by category). The code applies it to every row, lists each assumption for review, and
nothing is saved until the planner clicks Save. The recipe is remembered per company, so next week's identical
exports convert without an AI call. Example exports: `data/messy_exports/`.

**Orders on the way (pipeline inventory):** when you submit, approved orders are added to your saved open
orders, so next week's run counts them as already coming and doesn't order them twice. They stay there until you
click **Mark received** on Deliveries; after you upload a new inventory count, the app asks whether the orders that
were due have arrived. Uploading your own open-orders export keeps the orders you placed through ReorderDesk.

**Planning date:** the real date. If the sales file is more than a week old, the Dashboard offers to plan as of
the day after the last sale instead (also in Settings). The sample and test data sets always plan as of
`sample_today` in `config.yaml`.

**Rules:** each company can change the ordering rules in **Settings → Ordering rules** (days between orders,
sales history window, service level %, sign-off limits, and whether safety stock covers P+L (default, textbook
periodic review) or L only). `config.yaml` holds the defaults.

**Claude (AI):** on your own computer, sign in once with the Claude CLI, with no key to copy or leak:
`brew install anthropics/tap/ant` then `ant auth login`. The app picks up that sign-in automatically.
On a server, use a Claude Console API key in `.env` as `ANTHROPIC_API_KEY` instead (an API key, if set,
takes priority over the sign-in). Models are picked by the **AI quality** tier (Settings, or `tier` in
`config.yaml`): **Economy** = Claude Haiku 5.5 everywhere; **Balanced** (default) = Haiku 5.5 for chat,
explanations and emails, Claude Sonnet 5.5 for order reviews; **Premium** = Claude Opus 5.5 everywhere.
Chat uses prompt caching, so a follow-up question costs about a tenth of the first (typically
$0.001 to $0.005 per question on Balanced). Sonnet and Opus calls use the server-side refusal fallback
(`fallbacks: "default"`), so if Claude declines a request for policy reasons the API retries it on a
fallback model automatically. **Without a key the app still
works**: all math, flags, POs and guardrails run, the AI-written text falls back to templates, and
orders get a rule-based check instead of the AI review.

**Supabase (history, optional):** create a project, run `supabase/schema.sql` once in its SQL editor,
then put `SUPABASE_URL` and `SUPABASE_SECRET_KEY` (Project Settings → API keys → secret key) in `.env`.
Every submitted cycle is then saved: POs, AI reviews, the planner's decisions and whether they agreed
with the AI, email drafts, safeguard events and AI calls. Row Level Security is on with no public
policies, so only the app's server-side secret key can read or write. Without Supabase, runs are
saved to `outputs/runs/` only.

## Run

| What | Command |
|---|---|
| Web app (ReorderDesk) | `streamlit run app.py` |
| Original single-screen demo | `streamlit run app_classic.py` |
| Whole cycle from the terminal | `python scripts/demo_run.py` |
| Evaluation set (19 cases) | `python evals/run_evals.py` (add `--live` to use your real key) |
| Unit tests | `pytest` |
| Average timings across runs | `python scripts/summarize_runs.py` |

## Host it (not on your laptop)

See **docs/DEPLOY.md**: Streamlit Community Cloud runs the app for free, Supabase keeps the data,
and a Claude API key (with a monthly limit) runs the AI.

## Quick share from this laptop

`./scripts/share.sh` prints a temporary `https://….trycloudflare.com` link (needs `brew install cloudflared`).
It only works while the script runs and the laptop is awake; you get a new link each time.
`APP_PASSWORD` in `.env` is the access code for creating a company or opening the demo store.

## How a run works

1. **Steps 1-5 (Read, Lookup):** load 5 CSVs + the events calendar. Schema check first.
2. **Step 10 (Control):** data quality checks run **before** any math. Bad rows are quarantined.
3. **Steps 6-8, 11 (Do):** join, forecast, reorder point, order qty. Plain Python, unit tested.
4. **Steps 9 and 12 (Judge):** rules decide the flags and exception recommendations;
   the AI writes the plain-English reason. A number check rejects any reason with invented numbers.
5. **Step 13 (Do):** one DRAFT PO per supplier, with guardrail flags.
6. **Step 14 (Human, AI-assisted):** an AI reviewer double-checks every PO and recommends approve / approve with changes / hold / reject, with suggested line changes. The planner can follow it in one click, edit and re-check, then approves or rejects each PO. Timed.
7. **Step 15:** email drafts for approved POs only. Number checked. Saved as files, never sent.
8. **Step 16:** supplier replies parsed (AI or rules). Injection attempts blocked. Follow-ups drafted.
9. **Step 17:** last cycle's stockouts and excess; the AI summarizes, the planner decides.

See `docs/architecture.md` for the diagram and why each piece was chosen.

## Guardrails

| # | Guardrail | Where |
|---|---|---|
| 1 | Schema validation: missing columns or empty files stop the run with a clear message | `agent/io.py` |
| 2 | Bad data quarantined (duplicates, negatives, blanks, unknown SKU or supplier, bad dates) | `agent/checks.py` |
| 3 | Human approval gate: nothing moves past step 14 without Approve | `agent/pipeline.py`, `app.py` |
| 4 | Threshold flags: lines over 2x the usual order, POs over $2,500, below supplier minimum | `agent/calc.py` |
| 5 | The AI cannot change numbers: every number in AI text must exist in the data | `agent/checks.py` |
| 6 | Prompt-injection defense: supplier text is data; instruction-like replies are blocked | `config.yaml`, `agent/pipeline.py` |
| 7 | No sending: emails are drafts saved to `outputs/` | `agent/pipeline.py` |
| 8 | Fallbacks: if the AI is off or fails, math and POs still work and templates are used | `agent/llm.py` |
| 9 | Perishable cap: never order more than can sell within shelf life | `agent/calc.py` |
| 10 | AI order review is advice only: suggested quantities must be on the PO, are rounded to full cases/MOQ, capped for shelf life and at 1.5x the calculated qty; its text passes the number check; otherwise a rule-based check is shown | `agent/review.py` |

## Project layout

```
app.py                Streamlit demo
config.yaml           every setting and threshold
agent/io.py           steps 1-5: load + schema validation
agent/checks.py       step 10 + number check + injection check
agent/calc.py         steps 6-9, 11-13, 17: all math, unit tested
agent/llm.py          Claude (Anthropic API) wrapper: logging, tokens, cost, fallbacks
agent/store.py        Supabase storage for finished cycles (optional)
supabase/schema.sql   database tables (run once in the Supabase SQL editor)
agent/tools.py        function-calling tools for the planner chat
agent/assistant.py    AI assistant (sidebar on every page + per-order follow-up chat): data snapshot, file tools
agent/review.py       step 14 AI order reviewer + rule-based fallback
agent/pipeline.py     runs steps 1-17 in order, times each step, saves runs
agent/prompts/        every prompt as a plain .md file
data/generate_data.py fictional grocery data (seed 42) + bad-data cases
evals/                19 test cases, runner, results, fake Claude client, LOG.md
tests/                pytest unit tests
docs/                 architecture, demo script, Q&A cheat sheet
outputs/runs/         saved runs: timings.csv, plan.csv, run.json, emails/
```

## Known limitations (say these in Q&A)

- **Seasonal hangover:** Halloween Candy (G0130) still averages about 4.6 units a day
  over 8 weeks, but sold only 4 units last week, so the agent orders 48. The outlier
  filter removed only the most extreme days. A fix: weight recent weeks more, or tag
  seasonal items to drop their season from the average.
- **Simple forecast:** an 8-week average with event lifts. No day-of-week pattern or trend.
- **CSV in, files out:** no live ERP or email connection (on purpose, for safety and the class rules).
- **Lead times are treated as fixed**, though real suppliers vary (see the PO-1043 delay).
- **AI cost and speed depend on the tier**; check the Activity log (cost per call) and Settings (average cost
  per question). Prices per model are in `agent/llm.py` (`PRICES`).
