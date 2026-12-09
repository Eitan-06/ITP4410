"""Claude (Anthropic API) wrapper: prompts, token/cost tracking, and fallbacks.

Guardrail #8 (fallbacks): if there is no API key, or a call fails, times out or is
declined, every function here returns None and the pipeline uses a deterministic
template instead. The math never depends on the LLM, so the run still works.

Credentials: the `ant auth login` sign-in on this machine, or a Claude Console API key in .env.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "prompts"
DEFAULT_MODEL = "claude-haiku-5-5"
# Price per 1M tokens (input, output). Cache reads ~0.1x input (Opus 0.05x), cache writes 1.25x input.
PRICES = {"claude-haiku-5-5": (0.10, 0.50, 0.01), "claude-sonnet-5-5": (2.00, 10.00, 0.20),
          "claude-opus-5-5": (4.00, 20.00, 0.20)}
TIERS = {  # Settings -> AI quality. "model" = chat, explanations, emails; "review_model" = step 14 order review
    "economy": {"model": "claude-haiku-5-5", "review_model": "claude-haiku-5-5"},
    "balanced": {"model": "claude-haiku-5-5", "review_model": "claude-sonnet-5-5"},
    "premium": {"model": "claude-opus-5-5", "review_model": "claude-opus-5-5"},
}


def price_of(model: str, inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> float:
    pi, po, pc = PRICES.get(model, PRICES["claude-opus-5-5"])
    return (inp * pi + out * po + cache_read * pc + cache_write * pi * 1.25) / 1e6

try:  # loads ANTHROPIC_API_KEY / ANTHROPIC_MODEL from a .env file if present
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass


def business_type() -> str:
    """The kind of business from config.yaml (e.g. "grocery store"); used only in the AI's wording."""
    try:
        import yaml
        cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text())
        return str(cfg.get("business_type") or "retail store").strip()
    except Exception:
        return "retail store"


def prompt(name: str, **kw) -> str:
    text = (PROMPTS / f"{name}.md").read_text()
    kw.setdefault("business_type", business_type())
    for k, v in kw.items():
        text = text.replace("{" + k + "}", str(v))
    return text


class LLM:
    """Thin wrapper so every call is logged with tokens, time, and cost."""

    def __init__(self, cfg: dict, enabled: bool = True, force_fail: bool = False, tier: str | None = None):
        self.cfg = cfg["llm"]
        self.store = cfg["store_name"]
        self.business_type = str(cfg.get("business_type") or business_type())
        self.tier = tier if tier in TIERS else self.cfg.get("tier", "balanced")
        t = TIERS.get(self.tier, TIERS["balanced"])
        override = os.getenv("ANTHROPIC_MODEL", "").strip()   # .env override: one model for everything
        self.model = override or t["model"]
        self.review_model = override or t["review_model"]
        self.force_fail = force_fail          # used by the eval set to simulate an outage
        self.client = None
        self.status = "off"
        self.auth = ""
        self.calls: list[dict] = []           # every LLM call, for the trace and cost
        if not enabled:
            return
        try:
            import anthropic
            # The SDK finds credentials itself: ANTHROPIC_API_KEY (Claude Console key), or the
            # profile saved by `ant auth login` on this machine (no key in any file).
            client = anthropic.Anthropic(timeout=self.cfg["timeout_seconds"], max_retries=2)
        except Exception as exc:
            self.status = f"off (client error: {exc})"
            return
        if client.api_key:
            self.auth = "API key"
        elif client.auth_token or getattr(client, "credentials", None) is not None:
            self.auth = "Claude sign-in (ant CLI)"
        else:
            self.status = "off (no Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY)"
            return
        self.client = client
        self.status = f"on ({self.model})"

    def set_tier(self, tier: str):
        if tier not in TIERS:
            return
        self.tier = tier
        override = os.getenv("ANTHROPIC_MODEL", "").strip()
        self.model = override or TIERS[tier]["model"]
        self.review_model = override or TIERS[tier]["review_model"]
        if self.available:
            self.status = f"on ({self.model})"

    @property
    def available(self) -> bool:
        return self.client is not None

    def system(self) -> str:
        return prompt("system", store_name=self.store, business_type=self.business_type)

    # -------------------------------------------------------------- core call
    def chat(self, messages: list[dict], purpose: str, tools: list | None = None, step: int | None = None,
             system: str | list | None = None, schema: dict | None = None, effort: str | None = None,
             model: str | None = None, cache: bool = False):
        """One Messages API call. Returns the response message, or None on failure or refusal.

        cache=True turns on prompt caching: a repeated prefix (system prompt + data snapshot +
        earlier turns) is billed at ~10% of the normal input price on the next call.
        """
        if not self.available:
            return None
        model = model or self.model
        start = time.perf_counter()
        entry = {"purpose": purpose, "step": step, "ok": False, "input_tokens": 0, "output_tokens": 0,
                 "cached_tokens": 0, "cost_usd": 0.0, "seconds": 0.0, "error": "", "model": model}
        try:
            if self.force_fail:
                raise TimeoutError("Simulated API outage (eval case)")
            output_config = {"effort": effort or self.cfg.get("effort", "medium")}
            if schema:
                output_config["format"] = {"type": "json_schema", "schema": schema}
            kwargs = {"model": model, "max_tokens": self.cfg.get("max_tokens", 16000),
                      "system": system or self.system(), "messages": messages,
                      "output_config": output_config}
            if "haiku" not in model:  # Haiku has no server-side fallback
                # if the model declines for policy reasons, the API retries on its default fallback
                kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            if tools:
                kwargs["tools"] = tools
            if cache:
                kwargs["cache_control"] = {"type": "ephemeral"}   # caches the conversation so far
            resp = self.client.beta.messages.create(**kwargs)
            usage = getattr(resp, "usage", None)
            u = {k: getattr(usage, k, 0) or 0 for k in ("input_tokens", "output_tokens",
                 "cache_read_input_tokens", "cache_creation_input_tokens")}
            u = {k: v if isinstance(v, int) else 0 for k, v in u.items()}
            entry.update(input_tokens=u["input_tokens"] + u["cache_read_input_tokens"]
                         + u["cache_creation_input_tokens"],
                         output_tokens=u["output_tokens"], cached_tokens=u["cache_read_input_tokens"],
                         cost_usd=round(price_of(model, u["input_tokens"], u["output_tokens"],
                                                 u["cache_read_input_tokens"],
                                                 u["cache_creation_input_tokens"]), 6))
            if resp.stop_reason == "refusal":
                details = getattr(resp, "stop_details", None)
                entry["error"] = f"declined ({getattr(details, 'category', None) or 'refusal'})"
                return None
            if resp.stop_reason == "max_tokens":
                entry["error"] = "hit max_tokens"
                return None
            entry["ok"] = True
            return resp
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
            return None
        finally:
            entry["seconds"] = round(time.perf_counter() - start, 2)
            self.calls.append(entry)

    @staticmethod
    def text_of(resp) -> str:
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def text(self, user_prompt: str, purpose: str, step: int | None = None, effort: str | None = None,
             model: str | None = None) -> str | None:
        resp = self.chat([{"role": "user", "content": user_prompt}], purpose, step=step, effort=effort,
                         model=model)
        return self.text_of(resp) if resp is not None else None

    def json(self, user_prompt: str, purpose: str, step: int | None = None, schema: dict | None = None,
             effort: str | None = None, model: str | None = None) -> dict | None:
        """JSON reply. With a schema, structured outputs guarantee valid JSON matching it."""
        resp = self.chat([{"role": "user", "content": user_prompt}], purpose, step=step, schema=schema,
                         effort=effort, model=model)
        if resp is None:
            return None
        out = self.text_of(resp)
        m = re.search(r"\{.*\}", out, flags=re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

    # -------------------------------------------------------------- cost
    def usage_summary(self) -> dict:
        inp = sum(c["input_tokens"] for c in self.calls)
        out = sum(c["output_tokens"] for c in self.calls)
        cost = sum(c.get("cost_usd", 0.0) for c in self.calls)
        return {"llm_calls": len(self.calls), "failed_calls": sum(not c["ok"] for c in self.calls),
                "input_tokens": inp, "output_tokens": out, "est_cost_usd": round(cost, 4),
                "llm_seconds": round(sum(c["seconds"] for c in self.calls), 2)}
