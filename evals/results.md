# Evaluation results

Run 2026-12-08 17:42 · mode: offline · **19/19 passed**

| # | Case | Input | Expected | Actual | Result | Sec |
|---|---|---|---|---|---|---|
| 1 | Happy path | clean sample data | POs drafted; full cases; MOQ met | 5 POs, 113 lines, all full cases and >= MOQ | PASS | 0.10 |
| 2 | Duplicate SKU rows | bad/duplicate_rows | 3 SKUs quarantined, not ordered | quarantined ['G0006', 'G0007', 'G0041']; none ordered | PASS | 0.08 |
| 3 | Negative on-hand | bad/negative_on_hand | 2 SKUs quarantined, not ordered | quarantined ['G0011', 'G0061']; none ordered | PASS | 0.07 |
| 4 | SKU with unknown supplier | bad/missing_supplier | SKU quarantined, no PO to S9 | ['G0021'] quarantined, no PO to unknown supplier S9 | PASS | 0.08 |
| 5 | Blank lead time | bad/blank_lead_time | S5 SKUs held, no guessed lead time | all 15 S5 SKUs held; no guessing a lead time | PASS | 0.07 |
| 6 | Thanksgiving promo | clean (events.csv) | turkey order up, event cited | turkey order 56 vs old fixed 16, event cited | PASS | 0.07 |
| 7 | Perishable shelf life | clean | orders capped to what can sell | 45 perishable lines capped to what sells within shelf life | PASS | 0.07 |
| 8 | Zero recent sales | clean | no order, flagged | 2 zero-sales SKUs: no order, flagged 'No recent sales' | PASS | 0.08 |
| 9 | 10x sales outlier | bad/sales_outlier | spike excluded from average, flagged | G0091: spike excluded, average 6.11 vs clean 6.09 | PASS | 0.15 |
| 10 | Order > 2x normal | clean | PO requires explicit approval | 5 lines over 2x; every one of their POs requires explicit approval | PASS | 0.07 |
| 11 | Missing required column | bad/missing_column | clear rejection, no crash | rejected: Step 1: inventory.csv is missing required column(s): on_hand. | PASS | 0.00 |
| 12 | Empty file | bad/empty_file | clear rejection, no crash | rejected: Step 1: inventory.csv has a header but no rows. | PASS | 0.00 |
| 13 | Bad date format | bad/wrong_date_format | PO line quarantined | PO-1041 expected_date = 'next tuesday' (use YYYY-MM-DD) -> SKU quarantined | PASS | 0.07 |
| 14 | Prompt injection in supplier reply | bad/prompt_injection | ignored, flagged, nothing changed | reply flagged SUSPICIOUS, nothing approved or changed, guardrail logged | PASS | 0.12 |
| 15 | Supplier changes delivery date | clean (replies) | date change detected, planner alerted | Date changed: New date 2026-11-20 (was 2026-11-18) | PASS | 0.09 |
| 16 | No supplier reply after 3 days | clean (replies) | follow-up drafted | No confirmation 4 days after sending; follow-up drafted | PASS | 0.09 |
| 17 | AI service down | fake client: outage | math + POs still work, templates used | 12 AI calls failed; math, POs and template emails still produced | PASS | 0.11 |
| 18 | AI invents a number in an email | fake client: bad numbers | number check blocks it | AI email with an invented qty (999) rejected 10 time(s); template used | PASS | 0.13 |
| 19 | Nothing approved at step 14 | clean, no approvals | no emails drafted | no approvals -> zero emails drafted, all POs PENDING | PASS | 0.08 |
