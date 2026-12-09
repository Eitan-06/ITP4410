# What broke and how we fixed it

Keep this honest: the rubric rewards real failures with before/after evidence.
The first rows are real issues found while building; add your own from testing.

| Date | Case | What broke | Root cause | Fix | Before | After |
|---|---|---|---|---|---|---|
| 2026-12-03 | Number check | SKU codes like G0111 were read as the number 111, so valid emails failed the number check | Regex matched digits after a letter | Regex ignores digits attached to letters or other digits | Valid AI emails rejected | Only real invented numbers rejected (unit test `test_sku_codes_are_not_numbers`) |
| 2026-12-03 | Risk flags (step 9) | 48 "Below reorder point" flags drowned out the real risks | In a weekly cycle most items are below the reorder point by design | Removed that flag; kept out of stock, stockout before delivery, overstock, spoilage | 120+ flags | ~85 flags, real risks visible |
| 2026-12-03 | Expedite (step 12) | 24 expedite recommendations, mostly lean perishables | Rule fired whenever stock covered less than the lead time | Expedite only if stock runs out in under half the lead time | 24 expedites | 10 expedites |
| 2026-12-03 | Spoilage flags | 32 spoilage flags in the sample data | Generator gave perishables up to 16 days of stock | Perishables now stocked to at most 80% of shelf life | 32 | 2 |
| | Halloween candy | Orders 48 though only 4 sold last week | 8-week average still includes much of the Halloween spike | (open) weight recent weeks more | | |
| | | | | | | |
