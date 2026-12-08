"""
Prompt construction and action extraction for the WebShop LLM agent.

Kept separate from the run loop so the exact wording is easy to review and so
everyone shares one prompt. Changing anything here changes results: bump the
run_id and tell the team.
"""
import re

SYSTEM_PROMPT = """You are a shopping agent operating a text-based web store.

You are given an instruction describing a product to buy. You interact with the
store by issuing exactly ONE action per turn. There are two action types:

  search[keywords]   -- only on a page that has a search box. Searches the store.
  click[value]       -- click a button or link. `value` must be copied EXACTLY
                        (case and spacing) from the list of available actions.

Each turn you receive the current page text and the list of available actions.
Product options (e.g. size, color) are buttons: click each required option, then
click `Buy Now` to purchase and end the episode. You may open a product, read its
Description / Features / Reviews, go back with `< Prev`, or start over with
`Back to Search`.

Rules:
- Output ONLY the single action, on its own line, in the form search[...] or
  click[...]. No explanation, no quotes, no extra text.
- `click[...]` values must be one of the listed available actions, verbatim.
- Buy the product that best matches every part of the instruction (type,
  attributes, options, and price limit) before clicking Buy Now.
"""

USER_TEMPLATE = """Instruction:
{instruction}

Page:
{observation}

Available actions:
{actions}

What is your next action?"""


def format_actions(available):
    """`available` is the dict from env.get_available_actions()."""
    lines = []
    if available.get("has_search_bar"):
        lines.append("  search[<your keywords>]")
    for c in available.get("clickables", []):
        if c == "search":
            continue
        lines.append(f"  click[{c}]")
    return "\n".join(lines) if lines else "  (none)"


def build_user_message(instruction, observation, available):
    return USER_TEMPLATE.format(
        instruction=instruction,
        observation=observation.strip(),
        actions=format_actions(available),
    )


_ACTION_RE = re.compile(r"(search|click)\[(.*?)\]", re.IGNORECASE | re.DOTALL)


def extract_action(text):
    """
    Pull exactly ONE action out of the model's reply.

    The env's own regex is greedy and ignores trailing text, so a reply like
    `click[Buy Now] because ...` would still fire. We take the FIRST well-formed
    search[...]/click[...] and normalise the verb to lowercase. Returns the clean
    action string (e.g. 'click[Buy Now]') or None if nothing parses.
    """
    if not text:
        return None
    m = _ACTION_RE.search(text)
    if m is None:
        return None
    verb = m.group(1).lower()
    arg = m.group(2).strip()
    if arg == "":
        return None
    return f"{verb}[{arg}]"
