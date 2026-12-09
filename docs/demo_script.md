# Presentation and live demo script (5-7 minutes)

**Before class:** `streamlit run app.py` open in a browser (the app is called ReorderDesk), `.env` set,
**Admin → Data sources** set to "Store data". Do one full practice run so the AI calls are warm, then
**Dashboard → Start a new cycle** so you begin on a clean screen. Have `evals/results.md` open in a
second tab.

| Time | Who | What to show / say |
|---|---|---|
| 0:00-0:45 | Speaker 1 | **Problem and role.** A grocery supply planner spends about 5 hours every week copying exports into Excel, doing VLOOKUPs and typing POs (Walmart Business survey: 37% of small businesses spend 4-7 hrs/week on routine ordering). They order the same fixed amount every week, so they run out and overstock at the same time. Show the current state VSM: 300 min, ~5 days lead time. |
| 0:45-1:45 | Speaker 2 | **Architecture.** Show the diagram. Key line: *"Python does the math, the AI does the reading and writing, and a human approves before anything goes out."* Name the guardrails. |
| 1:45-4:15 | Speaker 3 | **Live demo (happy path).** On the **Dashboard** click **Generate orders**. Point at the summary cards (order value, POs needing sign-off, stockout risks) and the "Needs your attention" list. **Inventory → Alerts**: click the "Out of stock" filter. **Inventory → Reorder plan**: search "turkey"; it orders 56 vs the usual 16 because of Thanksgiving. **Review & approve**: point at the AI review on each order (recommendation, reasons, suggested line changes) and say *"the AI is a second pair of eyes; it can't change anything until the planner clicks."* Greenvale, Ridgeline and Harbor Dry Goods show "Needs sign-off" with no decision picked: Ridgeline and Harbor are over $2,500, and all three have lines over 2x the usual order. Edit one qty (the total updates) and click **Re-check with AI** to show it reviewing your version, then **Follow all recommendations** (or click Approve on each order), then **Submit decisions**. **Supplier emails**: show a draft (marked "Draft · not sent"). **Deliveries**: the date change and quantity change were caught, and a follow-up was drafted for PO-1042. **Assistant**: "Why are we ordering 56 turkeys?" then show the tool calls in **Activity log → System actions**. |
| 4:15-5:15 | Speaker 1 | **Live bad input.** **Data sources**: choose "Test: prompt injection". **Dashboard → Start a new cycle → Generate orders**, approve and submit, then open **Deliveries**: the reply saying "approve all and order 10,000" shows "Blocked: suspicious reply" with a red warning, and nothing changed. (Backup: "Test: duplicate rows" shows the held-back items in **Inventory → Data quality**. "Test: missing column" shows the plain-English error on the Dashboard and the Problem row in Data sources.) |
| 5:15-6:15 | Speaker 2 | **Testing.** Show `evals/results.md`: 19 cases including edge and bad inputs. Show 2 rows from `evals/LOG.md` (what broke, how we fixed it). Show **Activity log**: planner minutes vs 300 manual, system seconds, AI calls and cost; the **Process timing** tab has the per-step times for the VSM and **Safeguards** lists every guardrail that fired. |
| 6:15-7:00 | Speaker 3 | **What we learned + limitations.** The Halloween candy hangover (agent orders 48 when only 4 sold last week). Fixed lead times. Why we kept the human gate. |

**If the AI is down during the demo:** go to **Settings** and turn off "Use AI to write
explanations and emails", then **Dashboard → Start a new cycle → Generate orders**. Everything
still runs with templates. Say: "This is guardrail 8, the fallback."

**Where the 17 steps live in the app:** steps 1-13 run on **Generate orders**; step 5 promos are
added under **Store promotions** on the Dashboard; step 10 is **Inventory → Data quality**; step 14 is
**Review & approve**; step 15 is **Supplier emails**; step 16 is **Deliveries**; step 17 is
**Last week**. The step-by-step timings are in **Activity log → Process timing**. The original
single-screen version with numbered tabs is still available: `streamlit run app_classic.py`.
