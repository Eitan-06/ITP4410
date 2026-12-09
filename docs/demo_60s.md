# ReorderDesk: 60-second demo

## Before you hit record (2 minutes of setup)

1. Open the app and sign in (password `1234`).
2. On the **Dashboard**, click **Generate orders** and wait until the summary cards appear.
   (This takes about 30 seconds, so do it *before* recording.)
3. Make the browser window full screen. Keep the AI panel open on the right.
4. Start recording: on a Mac press **⌘ ⇧ 5**, pick "Record Entire Screen" or a window, click **Record**.

Tip: the numbers below are from the sample store. If yours differ, just read what's on screen.

---

## The demo

| Time | What's on screen / what you click | What you say |
|---|---|---|
| **0:00 – 0:08** | The **Dashboard**. Point at the four cards: Order value, Purchase orders, Items to reorder, Stockout risks. | "This is ReorderDesk. Every week it reads our store's sales and stock, and drafts the orders for us. This week: about seventeen thousand dollars across five suppliers." |
| **0:08 – 0:14** | Point at **Needs your attention** on the left. | "It also tells us what needs a human: orders over our spending limit, and items about to run out." |
| **0:14 – 0:24** | Click **Review orders**. Point at the first order's **AI review** box. | "Before I see an order, an AI double-checks it. Here it says approve, and explains why: the cranberries are high because of Thanksgiving, and we have none on hand." |
| **0:24 – 0:36** | Click **Ask the AI about this recommendation**, then click **What's the biggest risk here?** Talk while it thinks. | "I can ask it follow-up questions, like what the biggest risk is. It answers using our real numbers, not guesses." |
| **0:36 – 0:44** | Scroll to the top, click **Follow all recommendations**. | "I'm still the one in charge. One click applies the AI's suggestions, and I can still change any number myself." |
| **0:44 – 0:52** | Scroll to the bottom, click **Submit decisions**. The progress box appears. | "When I submit, it records my decisions and writes an email to each supplier." |
| **0:52 – 0:57** | Click **Go to supplier emails**. Point at the **Draft · not sent** label. | "Here are the emails. Nothing is sent until I send it myself." |
| **0:57 – 1:00** | Point at the **Ask ReorderDesk AI** panel on the right. | "And the assistant on the side can answer questions on any page. What used to take five hours a week now takes a few minutes." |

Stop recording: click the stop button in the Mac menu bar (top right). The video saves to your Desktop.

---

## If something goes wrong

- **The AI answer is slow (0:24–0:36):** keep talking; it usually answers in 5–10 seconds. You can trim the wait when editing.
- **"Rule check" instead of "AI review":** the Claude sign-in expired. Run `ant auth login --profile reorderdesk`, restart the app, and generate again.
- **You already submitted:** on the Dashboard click **Start a new cycle**, then **Generate orders** again before re-recording.
