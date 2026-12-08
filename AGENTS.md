# webagent-failure-modes: spec for coding agents

Read this before changing anything. It is the central spec for this repo.
Items marked **PROPOSED** or **OPEN** are not team decisions yet: ask before relying on them.

## Goal

Investigate how LLM web agents fail. Run an LLM API as an agent on ~50 WebShop
shopping tasks, log our own trajectories, and find where accuracy drops as a
function of:

1. number of required attributes,
2. number of required clicks,
3. ambiguity of the request.

Deliverables: an agent loop, trajectory logs with goal metadata and decomposed
reward, and three plots (accuracy vs. attribute count, vs. required clicks,
vs. instruction ambiguity).

## Team plan

| # | Workstream | Owner | Status |
|---|---|---|---|
| 1 | Environment setup and data | everyone | done (search index still has to be built per machine) |
| 2 | Embed and label prompts | 1 person (`prompt_pipeline/`) | done (see the join problem under Ambiguity) |
| 3 | Task sampling and stratification | Khalid | |
| 4 | LLM agent harness | Audrey | |
| 5 | Run tasks, about 13 of 50 each | everyone | |
| 6 | Logging, scoring and analysis | Joseph | |

## Layout

| Path | What it is |
|---|---|
| `web_agent_site/` | Copied from [princeton-nlp/WebShop](https://github.com/princeton-nlp/WebShop) @ `64fa2a5` (MIT). The only local edit is the two data paths in `utils.py`. |
| `search_engine/` | WebShop's index-building scripts, plus `resources*/documents.jsonl` |
| `data/` | Product catalog, instructions, and WebShop baseline data |
| `prompt_pipeline/` | Our instruction embedding and ambiguity labeling. See its `README.md`. |
| `requirements.txt` | Environment and agent dependencies (Python 3.9) |

Not copied from WebShop: `app.py`, `static/`, `attributes/`, `chromedriver`,
baselines, tests, and the live-site `transfer/` code. We use the text
environment only. WebShop is a local simulation built from scraped Amazon
listings. Nothing contacts a real store.

## Data

| File | Used by | Notes |
|---|---|---|
| `items_shuffle_10000.json` | env | 10,000-product catalog |
| `items_ins_v2_10000.json` | env | product attributes |
| `items_human_ins.json` | env (goals) | ASIN to human instructions, with `instruction_attributes` and `instruction_options`. 12,251 instructions, 12,087 with at least one attribute. |
| `human_goals.json` | `prompt_pipeline/` only | 12,087 bare strings (11,563 unique). No ASIN. **The env never reads it.** |
| `documents_10000.jsonl` | nothing | third-party search text, not in WebShop's format. Do not index it. |
| `items_human_ins_10000.json` | nothing | `items_human_ins.json` filtered to the 10k products |

The `_10000` files come from an unofficial mirror
(`huggingface.co/datasets/YWZBrandon/webshop-data`, `subsets/10k/`), because
WebShop's Google Drive links stopped working. There are no official checksums
for the catalog. State this in any write-up. Our numbers are not directly
comparable to published WebShop results, which use a much larger catalog.

## Setup

- Python 3.9 virtualenv with `requirements.txt` for the environment and agent.
- `prompt_pipeline/` has its own `requirements.txt` and expects Python 3.12.
  Keep the two virtualenvs separate: their numpy pins conflict.
- Search needs **Java** (pyserini 0.17 / Lucene). WebShop specifies Java 11.
  Other versions are untested here.
- Build the index once per machine. With the default `num_products=None` the env
  reads `search_engine/indexes/`:

  ```bash
  cd search_engine && python -m pyserini.index.lucene --collection JsonCollection --input resources --index indexes --generator DefaultLuceneDocumentGenerator --threads 1 --storePositions --storeDocvectors --storeRaw
  ```

  Run only this block of `run_indexing.sh`. The other three indexes are not needed.
- API keys live in environment variables or `.env` (gitignored). Never print,
  log, or commit them.

## Using the environment

```python
import random
from web_agent_site.envs import WebAgentTextEnv

random.seed(SEED)  # must come immediately before construction, after all imports
env = WebAgentTextEnv(observation_mode="text_rich", human_goals=True)

env.server.user_sessions.pop(goal_idx, None)  # reused sessions keep old results
obs, _ = env.reset(session=goal_idx)          # int = index into env.server.goals
goal = env.server.user_sessions[env.session]["goal"]

obs, reward, done, _ = env.step("search[wireless headphones]")
```

- `human_goals=True` is required. Without it you get synthetic goals.
- Pass `session` as an `int`. A string gets a random goal.
- Actions are `search[keywords]` and `click[value]`, case-sensitive on the verb.
  `env.get_available_actions()` gives `{has_search_bar, clickables}`.
- **Invalid actions are silent no-ops.** Detect and log them.
- The action regex ignores trailing text. Extract exactly one action from the
  model's reply before calling `step`.
- Only `buy now` ends an episode. **There is no step limit**, so the harness must
  set one and record a timeout as reward 0.
- Use `text_rich`, not `text`: plain `text` does not show selected options.
  **PROPOSED** (confirm before the first real run, then never mix modes).
- Searching again or going back to results clears selected options.
- The done page shows the score. Do not carry it into another task's context.
- A 10k load gives **106 goals** with at least one attribute.

### Reproducibility across machines

Goal order is fixed inside the env (`random.seed(233)`), but hidden prices and
the price ceiling written into each instruction are drawn **before** that. If
`SEED` differs, instruction texts differ. Everyone must use the same `SEED`,
data files, and constructor arguments.

**PROPOSED:** task sampling commits a manifest (`goal_idx`, `asin`,
`instruction_text`, `price_upper`, strata) and the harness asserts that the live
goal matches it before each run.

## Scoring

`web_agent_site/engine/goal.py`, `get_reward`:

```
reward = r_type * (num_attr_matches + num_option_matches + r_price)
         / (len(attributes) + len(goal_options) + 1)
```

- `step()` returns only the scalar. After `buy now`, read the components from
  `env.server.user_sessions[env.session]["verbose_info"]`: `r_type`, `r_att`,
  `r_price`, `r_option` (only if the goal has options), and match details.
- Match **counts are not returned**. Compute
  `round(r_att * len(goal["attributes"]))`, and the same for options.
- Matching is fuzzy and lenient (for example `titanium` can match `tan`). Check
  surprising successes by hand.
- **PROPOSED** accuracy measures: success rate (`reward == 1.0`) and mean reward,
  reported together.

## The three measures

**Required attributes:** `len(goal["attributes"])`.

**Required clicks:** minimum is `len(goal["goal_options"]) + 2` (open product,
each option, Buy Now), plus one per `next >` if the target is not on page 1.
Searches are actions, not clicks. Log the actual actions separately from this
minimum.

**Ambiguity:** `prompt_pipeline/` labels each requirement `clear`,
`underspecified`, or `subjective` (rubric `ai-v4`), and sets `ambiguity_bin` from
the count of non-clear ones: 0 low, 1 medium, 2+ high.
**OPEN:** whether this is the final measure. The alternative discussed was text
similarity between instruction and target product title.

> **Join problem:** the pipeline samples from `human_goals.json` by default. Only
> 1 of its 50 seeded prompts (seed 4212) is a task the 10k env can run. Label the
> sampled env tasks instead: write them as
> `[{"prompt_id": ..., "instruction_text": ...}]` using the exact runtime
> instruction text, and pass the file with `--prompts`. Never join on
> `human_goals:<index>`: those are not env goal indices.

## Sampling limits

Distribution of the 106 runnable goals:

| Count | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Required attributes | | 74 | 25 | 6 | 1 | |
| Required options | 25 | 54 | 27 | | | |
| Attributes + options | | 16 | 46 | 33 | 8 | 3 |

There are too few tasks with 3+ attributes for a reliable attribute-count curve.
Stratify with this in mind, report the number of tasks per bin on every plot, and
do not draw conclusions from bins with a handful of tasks.
**OPEN:** accept this, bin as 1 / 2 / 3+, or move to a larger catalog.

## Trajectory log (PROPOSED interface between harness and analysis)

One JSON object per task per run:

```json
{
  "run_id": "", "runner": "", "model": "", "temperature": 0,
  "seed": 0, "observation_mode": "text_rich", "max_steps": 0,
  "goal_idx": 0, "asin": "", "instruction_text": "",
  "n_attributes": 0, "n_options": 0, "min_clicks": 0, "ambiguity_bin": "",
  "steps": [{"observation": "", "model_output": "", "action": "", "valid": true}],
  "outcome": "purchased | step_limit | error",
  "reward": 0.0, "reward_info": {}, "purchased_asin": null
}
```

Everyone must run the same model snapshot, prompt, and settings, or the 4
people's runs cannot be pooled. **OPEN:** which model, step limit, and repeats
per task.

## Rules for coding agents

- Do not edit `web_agent_site/` to change environment or scoring behavior without
  asking. Put our code in new folders.
- Do not overwrite files in `data/` or past run outputs.
- LLM API calls cost money: test on one or two tasks before any batch.
- Ask before installing system software, downloading data, or committing.
