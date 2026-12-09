"""A fake Anthropic (Claude) client for offline tests.

It lets the eval set exercise the AI code paths (JSON parsing, the number
check, retries, fallbacks) without an API key or network. It returns canned
answers shaped like the real `anthropic` Messages API responses.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace as NS


class FakeCompletions:
    def __init__(self, mode: str):
        self.mode = mode          # "good" | "bad_numbers" | "down"
        self.calls = 0

    def create(self, model, messages, tools=None, system=None, max_tokens=None, output_config=None,
               betas=None, fallbacks=None, **_):
        self.calls += 1
        if self.mode == "down":
            raise TimeoutError("Simulated API outage")
        user = messages[-1]["content"]
        if user.startswith("PURCHASE ORDER REVIEW"):
            # suggest one case less on the first line; "wild" suggests an absurd qty, "bad_numbers" invents a number
            sku, qty, cp = re.search(r"- (G\d+) \| .*? \| order (\d+) \(case pack (\d+)", user).groups()
            new = 999999 if self.mode == "wild" else max(int(qty) - int(cp), 0)
            summary = ("Approve, but trim the first line." if self.mode != "bad_numbers"
                       else "Approve; this saves 12345 dollars.")
            content = json.dumps({"decision": "approve_with_changes", "confidence": "medium",
                                  "summary": summary, "risks": ["Check the event lines."],
                                  "line_changes": [{"sku": sku, "suggested_qty": new,
                                                    "reason": "Plenty on hand already."},
                                                   {"sku": "NOT-ON-PO", "suggested_qty": 5, "reason": "x"}]})
        elif "Return ONLY a JSON object mapping" in user:
            ids = re.findall(r'"id": "(\d+)"', user)
            content = json.dumps({i: "Worth a look before you approve this week's order." for i in ids})
        elif "supplier reply" in user.lower():
            content = json.dumps({"status": "confirmed", "new_date": None, "sku": None, "new_qty": None,
                                  "summary": "Confirmed."})
        elif "purchase order email" in user.lower():
            po = re.search(r"PO number: (\S+)", user).group(1)
            qty = "999" if self.mode == "bad_numbers" else ""
            body = f"Subject: Order {po}\n\nHello, please confirm our order {po}."
            content = body + (f" We need {qty} units of everything." if qty else "")
        else:
            content = "Short summary for the planner."
        usage = NS(input_tokens=len(user) // 4, output_tokens=len(content) // 4)
        return NS(content=[NS(type="text", text=content)], stop_reason="end_turn", stop_details=None,
                  usage=usage)


def attach_fake(llm, mode: str = "good"):
    """Turn an LLM wrapper into one backed by the fake client."""
    fake = FakeCompletions(mode)
    llm.client = NS(messages=NS(create=fake.create), beta=NS(messages=NS(create=fake.create)))
    llm.model = "fake-model"
    llm.status = f"on (fake client: {mode})"
    return llm
