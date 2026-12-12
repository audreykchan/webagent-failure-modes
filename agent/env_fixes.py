"""
Opt-in fixes for WebShop text-env bugs, applied from the harness so that
web_agent_site/ itself stays an unmodified copy of upstream.

option-display
--------------
WebAgentTextEnv.convert_html_to_text marks an option as selected with

    if f'"{t}"' in self.state['url']:

but the URL stores the selected options as json.dumps(session["options"]).
JSON escapes a double quote as \\" and (ensure_ascii) non-ASCII characters
such as the inch sign ″ as \\u2033, so options like `xx-large | 37" inseam`,
`30"x72"` or `18″×18″` are never shown as [clicked button] even though the
click registered and is scored. The agent sees its click "fail" and repeats it.

The fix compares against json.dumps(t) (the exact encoding the URL uses).
For every option without a quote or non-ASCII character the result is
byte-identical to the original method, so only the buggy cases change.
"""
import json
import types

from web_agent_site.envs.web_agent_text_env import tag_visible

FIXES = ("option-display",)


def _convert_html_to_text_fixed(self, html, simple=False):
    texts = self._parse_html(html).findAll(text=True)
    visible_texts = filter(tag_visible, texts)
    if simple:
        return ' [SEP] '.join(t.strip() for t in visible_texts if t != '\n')
    observation = ''
    url = self.state['url']
    for t in visible_texts:
        if t == '\n':
            continue
        if t.parent.name == 'button':
            processed_t = f'[button] {t} [button_]'
        elif t.parent.name == 'label':  # options
            if json.dumps(str(t)) in url:  # FIX: was f'"{t}"' in url
                processed_t = f'  [clicked button] {t} [clicked button_]'
                observation = f'You have clicked {t}.\n' + observation
            else:
                processed_t = f'  [button] {t} [button_]'
        elif t.parent.get('class') == ["product-link"]:
            if f'{t}' in self.server.user_sessions[self.session]['asins']:
                processed_t = f'\n[clicked button] {t} [clicked button_]'
            else:
                processed_t = f'\n[button] {t} [button_]'
        else:
            processed_t = str(t)
        observation += processed_t + '\n'
    return observation


def apply(env, fixes):
    """Patch this env instance only. Returns the sorted list applied."""
    applied = []
    for name in fixes:
        if name == "option-display":
            env.convert_html_to_text = types.MethodType(
                _convert_html_to_text_fixed, env)
            applied.append(name)
        else:
            raise ValueError(f"unknown env fix {name!r}; known: {FIXES}")
    return sorted(applied)
