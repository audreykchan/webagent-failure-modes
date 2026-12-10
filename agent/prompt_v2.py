"""
"verify-first" agent (v2): prompt, per-turn message, action parsing, and loop hints.

Baseline (agent/prompt.py) failures in run1 fell into two groups:
  1. Buying without checking requirements (e.g. picking "teal" when the
     instruction asked for gray, because the listing had no gray option).
  2. Paging / re-searching until the 15-step budget ran out without ever
     opening a product.

v2 changes ONLY the agent side (prompt + harness hints). Model, temperature,
seed, observation mode and max_steps stay identical to the baseline, so a v2
run is directly comparable with run1 on the same goals.

  - An explicit search -> open -> verify -> buy procedure.
  - A short "Thought:" before each action (ReAct style) so the model has to
    state which requirement it is checking.
  - The step budget is shown every turn ("Step 4 of 15, 11 left").
  - Harness hints when the agent repeats itself or pages without opening a
    listing, and a final-steps warning.
"""
import re

SYSTEM_PROMPT = """You are a careful shopping agent operating a text-based web store.

You are given an instruction describing ONE product to buy. You act by issuing
exactly ONE action per turn:

  search[keywords]   -- only on a page that has a search box.
  click[value]       -- click a button or link. `value` must be copied EXACTLY
                        from the list of available actions.

Each turn you see the current page, the available actions and how many steps
you have left. The episode ends when you click `Buy Now` or run out of steps.
Running out of steps without buying scores ZERO, so always buy something.

Procedure:
1. SEARCH with the product type plus its most important attributes
   (e.g. "gray throw pillows living room"). Leave out the price.
2. RESULTS PAGE: open the most plausible listing on this page right away.
   Do not click `Next >` more than once in a row. If nothing on the page
   fits, search again with different words instead of paging.
3. PRODUCT PAGE: check every requirement in the instruction:
   - TYPE: the title must BE the requested kind of product (a sofa that
     comes with pillows is not pillows; a cookie is not a syrup). If it is
     not, go back with `< Prev` and open another listing.
   - ATTRIBUTES: if one is not in the title, open `Features` or
     `Description` once and come back with `< Prev`. Do this BEFORE you
     select options: leaving the product page clears selected options.
   - PRICE: below the limit.
   - OPTIONS: for every option group shown (color, size, count, flavor,
     style, ...), click the button that matches the instruction, even if the
     title already matches. The purchase records ONLY the clicked options,
     not the title. A [clicked button] is selected. Never select an option
     that contradicts the instruction (e.g. teal when gray was asked); if a
     requested option is not offered, go back and try another listing.
4. BUY: click `Buy Now` only after the matching options are clicked.
   `Buy Now` exists only on the main product page: from Features,
   Description or Reviews, click `< Prev` first. Only click actions that
   are in the available list.
   If you have 3 or fewer steps left, select the closest matching options on
   the current product and buy it. If nothing found is even the right kind
   of product, still buy the closest listing.

Reply format, exactly two lines:
Thought: <one or two short sentences: which requirement you are checking or what you will do next>
Action: <search[...] or click[...]>
"""

USER_TEMPLATE = """Step {step} of {max_steps} ({left} left after this one).

Instruction:
{instruction}

Page:
{observation}

Available actions:
{actions}
{hint}
What is your next action?"""


def format_actions(available):
    lines = []
    if available.get("has_search_bar"):
        lines.append("  search[<your keywords>]")
    for c in available.get("clickables", []):
        if c == "search":
            continue
        lines.append(f"  click[{c}]")
    return "\n".join(lines) if lines else "  (none)"


def build_user_message(instruction, observation, available, step, max_steps,
                       hint=None):
    return USER_TEMPLATE.format(
        step=step,
        max_steps=max_steps,
        left=max_steps - step,
        instruction=instruction,
        observation=observation.strip(),
        actions=format_actions(available),
        hint=f"\nNote: {hint}\n" if hint else "",
    )


_ACTION_LINE_RE = re.compile(r"^\s*action\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_ACTION_RE = re.compile(r"(search|click)\[(.*?)\]", re.IGNORECASE | re.DOTALL)


def _normalise(m):
    verb = m.group(1).lower()
    arg = m.group(2).strip()
    if arg == "":
        return None
    return f"{verb}[{arg}]"


def extract_action(text):
    """
    Prefer the action on the `Action:` line (the Thought may mention actions
    such as "I won't click[Next >]"). Fall back to the LAST well-formed
    action anywhere in the reply.
    """
    if not text:
        return None
    lines = _ACTION_LINE_RE.findall(text)
    for line in reversed(lines):
        m = _ACTION_RE.search(line)
        if m:
            return _normalise(m)
    matches = list(_ACTION_RE.finditer(text))
    if not matches:
        return None
    return _normalise(matches[-1])


def _page_kind(available):
    clicks = [c.lower() for c in available.get("clickables", [])]
    if "buy now" in clicks:
        return "product"
    if available.get("has_search_bar"):
        return "search"
    if "next >" in clicks or "back to search" in clicks:
        return "results"
    return "other"


def loop_hint(history, available, step, max_steps):
    """
    Deterministic nudges computed from the agent's own past actions.
    `history` is the list of previously executed action strings (lowercased).
    Returns a short string or None.
    """
    left = max_steps - step
    kind = _page_kind(available)

    if left <= 2 and kind == "product":
        return ("You are almost out of steps. Select the closest matching "
                "options on this product and click Buy Now.")
    if left <= 3 and kind != "product":
        return ("You are almost out of steps and have not opened a product. "
                "Open the most plausible listing now.")

    recent = history[-3:]
    pages = sum(1 for a in recent if a.startswith("click[next >"))
    searches = [a for a in history if a.startswith("search[")]
    opened_any = any(
        a.startswith("click[") and _looks_like_asin(a[6:-1]) for a in history)

    if kind == "results" and pages >= 2:
        return ("You have paged through results twice without opening a "
                "listing. Open the most plausible listing on this page.")
    if kind == "results" and len(searches) >= 2 and not opened_any:
        return ("You have searched more than once without opening any "
                "listing. Open the most plausible listing on this page.")
    if len(history) >= 2 and history[-1] == history[-2]:
        return "Your last two actions were identical. Do something different."
    return None


_STOP = {"a", "an", "the", "of", "and", "with", "for", "in", "pack", "-"}
_SYN = {"grey": "gray", "colour": "color"}


def _tokens(text):
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [_SYN.get(t, t) for t in toks]


def option_groups(observation):
    """
    Parse option groups from a text_rich product page:
        size
          [button] 18x18 [button_]
          [clicked button] 20x20 [clicked button_]
    Returns {group: [(value, clicked), ...]}.
    """
    groups, current = {}, None
    for line in observation.splitlines():
        if not line.strip():
            continue
        m = re.match(r"^\s+\[(clicked button|button)\]\s*(.*?)\s*\[(?:clicked button|button)_\]\s*$", line)
        if m and current is not None and line.startswith((" ", "\t")):
            groups[current].append((m.group(2), m.group(1) == "clicked button"))
            continue
        if line.startswith((" ", "\t")):
            continue
        if "[" in line:
            current = None          # a top-level button ends the group
        else:
            current = line.strip()  # a bare heading starts a new group
            groups.setdefault(current, [])
    return {g: v for g, v in groups.items() if v}


def prebuy_check(observation, instruction):
    """
    Called when the agent wants to Buy Now. Uses ONLY the instruction text and
    the visible page (never the hidden goal). Returns a warning if an option
    group has nothing selected but one of its buttons clearly matches the
    instruction, else None.
    """
    ins = set(_tokens(instruction))
    ins_text = " ".join(_tokens(instruction))
    missing = []
    for group, buttons in option_groups(observation).items():
        if any(clicked for _, clicked in buttons):
            continue
        for value, _ in buttons:
            vt = [t for t in _tokens(value) if t not in _STOP]
            if not vt:
                continue
            if all(t in ins for t in vt) or " ".join(_tokens(value)) in ins_text:
                missing.append((group, value))
                break
    if not missing:
        return None
    parts = "; ".join(f"{g}: click[{v}]" for g, v in missing)
    return ("Not purchased yet. These option groups have nothing selected but "
            f"a button matches the instruction -> {parts}. Click them, then Buy Now.")


def _looks_like_asin(value):
    v = value.strip().upper()
    return len(v) == 10 and v.isalnum() and v.startswith("B0")
