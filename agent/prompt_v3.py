"""
"compare-before-buy" agent (v3).

Diagnosis of the final v2 run (52 goals): in 17 of 24 misses the agent opened
ONE listing and bought it; in 10 the product it bought did not even offer an
option the instruction asked for, while the right product was in the results
it had seen. v3 attacks that, keeping model / temperature / seed / 15 steps.

Design rule: the MODEL makes every judgement and cites evidence; the CODE only
tracks state and checks the shape of the reply. No keyword lists in logic.

  1. Listing notebook: every product page the agent opens is recorded
     (ID, title, price, offered option groups, the agent's own verdict) and
     shown every turn, so it can compare and return to the best one.
  2. Evidence check: the first time the agent clicks Buy Now on a product,
     the click is held and the agent must list each requirement of the
     instruction with the exact page text that satisfies it (or MISSING) and a
     Verdict. That turn costs one step. Its next action is then executed as
     given; the model decides whether a near-miss is still the best buy.
  3. Prompt: shortlist up to 3 listings, open the best, move to the next
     candidate when something is MISSING.

v2's word-matching pre-buy guard is NOT used in v3 (replaced by 2).
"""
import re

from agent.prompt_v2 import (  # shared, unchanged helpers
    extract_action,
    option_groups,
    format_actions,
    loop_hint as _v2_loop_hint,
    _page_kind,
)

SYSTEM_PROMPT = """You are a careful shopping agent operating a text-based web store.

You are given an instruction describing ONE product to buy. You act by issuing
exactly ONE action per turn:

  search[keywords]   -- only on a page that has a search box.
  click[value]       -- click a button or link. `value` must be copied EXACTLY
                        from the list of available actions.

Each turn you see the current page, the available actions, how many steps you
have left, and a NOTEBOOK of every listing you have opened so far. The episode
ends when you click `Buy Now` or run out of steps. Running out of steps
without buying scores ZERO, so always buy something.

Procedure:
1. SEARCH with the product type plus its most specific requirements
   (color, flavor, size, material...). Leave out the price.
2. RESULTS PAGE: read every listing on the page. Pick a shortlist of up to 3
   whose titles are the right kind of product and fit the most specific
   requirements, and open the best one. Do not click `Next >` more than once
   in a row; search again with different words instead.
3. PRODUCT PAGE: check every requirement in the instruction:
   - TYPE: the title must BE the requested kind of product.
   - ATTRIBUTES: if one is not in the title, open `Features` or
     `Description` once and come back with `< Prev`, BEFORE selecting options
     (leaving the product page clears selected options).
   - PRICE: below the limit.
   - OPTIONS: for every option group (color, size, count, flavor, style...)
     click the button that matches the instruction, even if the title already
     matches: the purchase records ONLY clicked options. A [clicked button]
     is selected. Never select an option that contradicts the instruction.
   If a requested option or attribute is not offered here, do NOT settle:
   go back (`< Prev`) and open the next listing on your shortlist.
4. BUY: when you click `Buy Now` you may be asked to check the product
   first. Mark each requirement VERIFIED (quote the page), NOT STATED (a
   claim the page cannot prove, like "high quality": that is fine), or
   CONTRADICTED (the page shows something different, or a requested option
   is not offered). Only CONTRADICTED is a reason to switch listings, and
   only if you still have more than 5 steps. The notebook lists every listing
   you opened, so you can go back and buy the best one.
   With few steps left, buy the best listing you have found.
   To return to a notebook listing, its ID must be in the available
   actions: from a product page use `< Prev` to reach the results; from
   the search page you must search again.
   `Buy Now` exists only on the main product page (not Features/Description).

Reply format, exactly two lines:
Thought: <one or two short sentences>
Action: <search[...] or click[...]>
"""

USER_TEMPLATE = """Step {step} of {max_steps} ({left} left after this one).

Instruction:
{instruction}

Notebook (listings you have opened):
{notebook}

Page:
{observation}

Available actions:
{actions}
{hint}
What is your next action?"""

VERIFY_TEMPLATE = """Step {step} of {max_steps} ({left} left after this one).

You clicked Buy Now on {asin}. It has NOT been purchased yet.

Instruction:
{instruction}

Notebook (listings you have opened):
{notebook}

Page:
{observation}

Available actions:
{actions}

{unselected}Before buying, check this product against EVERY requirement in the
instruction: product type, each attribute, each option, price. Write ONE line
per requirement, using the instruction's own words (do not merge several).
Mark each one:
  VERIFIED "<text copied verbatim from this page>"
  NOT STATED      (the page neither confirms nor contradicts it; subjective
                   claims such as quality or comfort are usually this)
  CONTRADICTED: <what the page shows instead, or "option not offered">
A requested option counts as VERIFIED only if its button is [clicked button].

Reply in exactly this format:
Check:
- <requirement> -> VERIFIED "<quote>" | NOT STATED | CONTRADICTED: <reason>
...
Verdict: PASS (nothing contradicted) or FAIL (something contradicted)
Thought: <buy, select options, or try another listing>
Action: <click[...] or search[...]>"""


_VERDICT_RE = re.compile(r"^\s*verdict\s*:\s*(pass|fail)\b", re.IGNORECASE | re.MULTILINE)
_CHECK_LINE_RE = re.compile(r"^\s*-\s*(.+?)\s*->\s*(.+?)\s*$", re.MULTILINE)


def parse_check(text):
    """
    Structural parse of the evidence-check reply. Returns
    {"verdict": "PASS"|"FAIL"|None, "items": [(requirement, evidence)],
     "missing": [requirement, ...], "well_formed": bool}.
    """
    m = _VERDICT_RE.search(text or "")
    items = _CHECK_LINE_RE.findall(text or "")
    missing = [req for req, ev in items
               if ev.strip().upper().startswith(("CONTRADICTED", "MISSING"))]
    not_stated = [req for req, ev in items
                  if ev.strip().upper().startswith("NOT STATED")]
    verdict = m.group(1).upper() if m else None
    return {
        "verdict": verdict,
        "items": items,
        "missing": missing,
        "not_stated": not_stated,
        "well_formed": verdict is not None and len(items) > 0,
    }


class Notebook:
    """Listings the agent has opened, in order, with what the page showed."""

    MAX_VALUES = 8  # option values shown per group (pages can list 40+)

    def __init__(self):
        self.entries = {}  # asin -> dict

    def record(self, asin, product, observation):
        if not asin or asin in self.entries:
            return
        price = None
        m = re.search(r"^Price:\s*(.+)$", observation, re.MULTILINE)
        if m:
            price = m.group(1).strip()
        options = {k: list(v) for k, v in (product.get("options") or {}).items()}
        self.entries[asin] = dict(
            asin=asin,
            title=product.get("Title", "")[:140],
            price=price,
            options=options,
            verdict=None,
            missing=[],
        )

    def set_check(self, asin, check):
        e = self.entries.get(asin)
        if e is not None:
            e["verdict"] = check["verdict"]
            e["missing"] = check["missing"]

    def render(self):
        if not self.entries:
            return "  (none yet)"
        lines = []
        for i, e in enumerate(self.entries.values(), 1):
            lines.append(f"  {i}. {e['asin'].lower()} | {e['title']} | {e['price'] or '?'}")
            for g, vals in e["options"].items():
                shown = ", ".join(vals[: self.MAX_VALUES])
                more = f", ... (+{len(vals) - self.MAX_VALUES} more)" if len(vals) > self.MAX_VALUES else ""
                lines.append(f"       {g}: {shown}{more}")
            if e["verdict"]:
                miss = f"; contradicted: {', '.join(e['missing'])}" if e["missing"] else ""
                lines.append(f"       your check: {e['verdict']}{miss}")
        return "\n".join(lines)

    def as_log(self):
        return [
            {k: e[k] for k in ("asin", "title", "price", "verdict", "missing")}
            for e in self.entries.values()
        ]


def build_user_message(instruction, observation, available, step, max_steps,
                       notebook, hint=None):
    return USER_TEMPLATE.format(
        step=step, max_steps=max_steps, left=max_steps - step,
        instruction=instruction, notebook=notebook.render(),
        observation=observation.strip(), actions=format_actions(available),
        hint=f"\nNote: {hint}\n" if hint else "",
    )


_QUOTE_RE = re.compile(r'VERIFIED\s*"([^"]+)"', re.IGNORECASE)


def false_option_citations(check, observation):
    """
    Structural consistency check: VERIFIED quotes that are exactly the label
    of an option button that is NOT selected on this page. Compares strings
    with the page's own button labels only; no word lists.
    """
    unselected = {v.strip().lower(): v for buttons in option_groups(observation).values()
                  for v, clicked in buttons if not clicked}
    bad = []
    for req, ev in check["items"]:
        m = _QUOTE_RE.search(ev)
        if m and m.group(1).strip().lower() in unselected:
            bad.append(unselected[m.group(1).strip().lower()])
    return bad


def unselected_groups(observation):
    """Option groups on the page with no [clicked button]: pure markup, no words."""
    out = []
    for group, buttons in option_groups(observation).items():
        if not any(clicked for _, clicked in buttons):
            vals = [v for v, _ in buttons]
            shown = ", ".join(vals[:12]) + (f", ... (+{len(vals) - 12} more)" if len(vals) > 12 else "")
            out.append(f"  {group}: {shown}")
    return out


def build_verify_message(instruction, observation, available, step, max_steps,
                         notebook, asin):
    groups = unselected_groups(observation)
    unselected = ("These option groups have NOTHING selected; the purchase "
                  "records only clicked options. Unless you switch listings, "
                  "click the button in each group that fits the instruction "
                  "(or the closest one) before buying:\n" + "\n".join(groups)
                  + "\n\n") if groups else ""
    return VERIFY_TEMPLATE.format(
        unselected=unselected,
        step=step, max_steps=max_steps, left=max_steps - step, asin=asin.lower(),
        instruction=instruction, notebook=notebook.render(),
        observation=observation.strip(), actions=format_actions(available),
    )


def loop_hint(history, available, step, max_steps, notebook, last_invalid=None):
    left = max_steps - step
    if last_invalid:
        return (f"Your last action {last_invalid} was not one of the available "
                "actions, so nothing happened. Choose from the list below.")
    kind = _page_kind(available)
    if notebook.entries and kind != "product" and left <= 4:
        return (f"Only {left} steps left. Go to the best listing in your "
                "notebook now (click its ID) and buy it.")
    if notebook.entries and kind == "product" and left == 5:
        return ("5 steps left. Decide now: buy this product, or go back to "
                "the best listing in your notebook. Each page change costs a step.")
    return _v2_loop_hint(history, available, step, max_steps)
