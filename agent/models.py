"""
Model clients: the real OpenAI chat client and a free scripted fake model for
testing the loop without spending money.
"""
import os
import time


class OpenAIModel:
    """Thin wrapper over the OpenAI chat API with retry + token accounting."""

    def __init__(self, model, temperature=0.0, max_tokens=256,
                 max_retries=5, base_delay=2.0):
        from openai import OpenAI  # imported lazily so --fake-model needs no key
        self.client = OpenAI()  # reads OPENAI_API_KEY from env / .env
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def act(self, messages, goal=None):
        """messages: list of {role, content}. Returns the raw reply string.

        Raises the last exception if all retries fail; the caller logs the task
        as outcome='error' so infra failures are not scored as the model's.
        """
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    self.total_prompt_tokens += usage.prompt_tokens or 0
                    self.total_completion_tokens += usage.completion_tokens or 0
                return resp.choices[0].message.content or ""
            except Exception as e:  # noqa: BLE001 - retry any API/transport error
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.base_delay * (2 ** attempt))
        raise last_err

    @property
    def usage(self):
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
        }


class FakeModel:
    """
    Deterministic scripted policy for free end-to-end testing of the loop.
    Not a baseline -- it just drives a plausible search -> click -> buy path so
    you can exercise reset, stepping, scoring and logging without an API key.

    It inspects the available actions (passed in the last user message is not
    enough, so the runner passes `available` and `goal` via act()).
    """

    def __init__(self, *args, **kwargs):
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def act(self, messages, goal=None, available=None):
        available = available or {}
        clickables = [c for c in available.get("clickables", []) if c != "search"]
        lower = {c.lower(): c for c in clickables}

        # 1) If we can buy, and we've opened a product, buy it.
        if "buy now" in lower:
            # Click one unselected option first if any option buttons exist.
            # Option buttons are lowercased values that are not nav/sub-page/asin.
            nav = {"buy now", "next >", "< prev", "back to search",
                   "description", "features", "reviews", "attributes"}
            options = [c for c in clickables
                       if c.lower() not in nav and not _looks_like_asin(c)]
            if options:
                return f"click[{options[0]}]"
            return f"click[{lower['buy now']}]"

        # 2) On a results page, open the first product (an ASIN link).
        asins = [c for c in clickables if _looks_like_asin(c)]
        if asins:
            return f"click[{asins[0]}]"

        # 3) Otherwise search, using the goal's query/name if we have it.
        if available.get("has_search_bar"):
            kw = ""
            if goal is not None:
                kw = (goal.get("query") or goal.get("name") or "").strip()
            if not kw:
                kw = "product"
            return f"search[{kw}]"

        # 4) Fallback: click the first thing available.
        if clickables:
            return f"click[{clickables[0]}]"
        return "search[product]"

    @property
    def usage(self):
        return {"prompt_tokens": 0, "completion_tokens": 0}


def _looks_like_asin(value):
    """WebShop ASINs are 10-char alphanumerics, usually starting with B0."""
    v = value.strip()
    return len(v) == 10 and v.isalnum() and v.upper() == v or v.upper().startswith("B0")
