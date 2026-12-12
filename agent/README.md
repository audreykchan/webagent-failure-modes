# Agent harness

Runs one LLM as a shopping agent over a slice of WebShop tasks and writes one
trajectory JSON per task. Does not touch `web_agent_site/`.

## One-time setup (per machine)

1. **Python env** (the env's 2022 pins want Python 3.9 — keep it separate from
   `prompt_pipeline/`):
   ```bash
   python3.9 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Java** for the search index (pyserini/Lucene). This repo was indexed/run
   with Homebrew `openjdk@21` (WebShop specifies Java 11; 21 works here). The
   harness auto-detects a JDK (`/usr/libexec/java_home`, Homebrew openjdk,
   `/Library/Java`). If pyserini can't find the JVM, set it by hand, e.g.:
   ```bash
   export JAVA_HOME=/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home
   export JVM_PATH="$JAVA_HOME/lib/server/libjvm.dylib"
   ```
3. **Build the index once** (see root `AGENTS.md` → Setup):
   ```bash
   cd search_engine && python -m pyserini.index.lucene --collection JsonCollection \
     --input resources --index indexes --generator DefaultLuceneDocumentGenerator \
     --threads 1 --storePositions --storeDocvectors --storeRaw
   ```
4. **API key**: put `OPENAI_API_KEY=...` in `.env` (gitignored) or export it.

## Shared settings — do not change alone

Everyone must use the same `agent/config.json` (model, temperature, seed,
`max_steps`, observation mode). Changing any of it means a new `run_id` and a
heads-up to the team, or the four people's runs can't be pooled.

## Test first (free, no API key)

```bash
python -m agent.run_harness --runner you --run-id smoke --fake-model --count 1
```
The fake model is a scripted search→click→buy policy just to exercise the loop.

## Your real run (each person does 13 tasks)

Pick your slice by `--start` (person 0/1/2/3 → 0/13/26/39):
```bash
python -m agent.run_harness --runner audrey --run-id run1 --start 0  --count 13
python -m agent.run_harness --runner joseph --run-id run1 --start 13 --count 13
python -m agent.run_harness --runner khalid --run-id run1 --start 26 --count 13
python -m agent.run_harness --runner <name>  --run-id run1 --start 39 --count 13
```

Other options:
- `--manifest tasks.json` — JSON list of `{"goal_idx": ..., "instruction_text": ..., "ambiguity_bin": ...}`
  defining the agreed task set/order. The harness asserts the live goal matches
  before running. Without it, the task universe is all goals (`0..N-1`).
- `--task-ids 3,7,12` — run exactly these goal_idx (overrides start/count).
- `--count -1` — all remaining from `--start`.
- `--model`, `--max-steps` — override config for a quick experiment (don't use
  for pooled runs).
- `--overwrite` — re-run tasks whose output already exists.

## Output

One file per task: `runs/<run_id>/<runner>/task_<goal_idx>.json`, matching the
trajectory schema in `AGENTS.md` (goal metadata, per-step
observation/output/action/valid, outcome, reward, decomposed `reward_info`).
Re-running **skips** existing files (safe resume; nothing is overwritten).

- `outcome`: `purchased` | `step_limit` | `error`. **`error` is infra failure
  (API/crash), not a model failure** — rerun those; don't score them as reward 0.
- `reward_info` includes recovered match counts (`num_attr_matches`,
  `num_option_matches`) since the env doesn't return them.
- `nav_next_clicks` / `n_invalid` are logged separately for the clicks analysis.

Analysis (Joseph) can glob `runs/<run_id>/**/task_*.json`.

## Agent variants (`--agent`)

`--agent baseline` (default) is the run1 prompt, unchanged. `--agent v2` is the
"verify-first" agent in `agent/prompt_v2.py`. It keeps the same model, temperature,
seed, observation mode and 15-step limit. Only the agent side changes:

1. **Procedure prompt**: search → open a plausible listing (don't page more than
   once in a row) → check type, attributes (Features/Description *before*
   selecting options), price, and click every matching option → Buy Now.
2. **Thought + Action** reply format. The parser reads the `Action:` line.
3. **Step budget shown every turn** ("Step 4 of 15, 11 left").
4. **Loop hints** from the agent's own history: repeated paging, repeated
   searching without opening a listing, identical actions, last-steps warning.
5. **Pre-buy option guard**: when the agent clicks Buy Now while an option group
   has nothing selected, and one of its buttons matches the instruction text
   (e.g. `set of 2`, `raspberry ice`), the click is held back once and the agent
   is told which button to click. The guard uses only the instruction and the
   visible page, never the hidden goal. It costs a step and is logged as
   `steps[i].blocked` / `n_prebuy_blocks`.

Always use a new run_id for v2 runs. Compare two runs per task with
`python analysis/compare_runs.py runs/<A>/<runner> runs/<B>/<runner>`.

## Env bug fix (`--env-fix option-display`)

WebShop's text env marks a selected option with `f'"{t}"' in url`, but the URL
stores selections as `json.dumps(...)`, which escapes `"` as `\"` and non-ASCII
(e.g. `″`) as `\uXXXX`. Options such as `xx-large | 37" inseam` or `30"x72"`
were therefore **never shown as selected**. The click itself registered and was
scored, but the agent saw it "fail" and clicked it again. `agent/env_fixes.py`
patches the env instance (the `web_agent_site/` files are left alone) to compare
against `json.dumps(t)`.

Verified by replaying all 104 logged trajectories with and without the fix:
every reward is identical, and only the 16 pages with such a selected option
change, each by a correct `[clicked button]` / `You have clicked` line. The
flag is off by default and is logged as `env_fixes` in each trajectory. Runs
with it are not pooled with runs without it.

## v3: compare before buying (`--agent v3`)

Built from the final v2 run: in 17 of 24 misses the agent opened ONE listing,
and 10 times it bought a product that did not offer a requested option. Design
rule: **the model judges, cites and decides. The code tracks state and checks
the shape of replies.** There are no keyword or synonym lists (v2's
word-matching guard is not used).

1. **Listing notebook.** Every product page opened (ID, title, price, offered
   options, the agent's own verdict) is shown every turn.
2. **Evidence check at Buy Now.** The purchase is held for one turn. The model
   marks each requirement VERIFIED "quote" / NOT STATED / CONTRADICTED and gives
   a Verdict. Only CONTRADICTED is a reason to switch listings. Its next action
   is executed as given. This happens at most 3 times per episode.
3. **Structural option check.** The check also lists option groups with no
   `[clicked button]`. If the model cites as VERIFIED the exact label of a
   button that is not selected, the purchase is held and it is told so.
4. **Invalid-action feedback.** If the last action was not in the available
   list (a silent no-op in the env), the next turn says so.

Logged per task: `notebook`, `evidence_checks`, `n_listings_opened`,
`held_for_check` / `blocked` on steps.

## Run the 30-step v2 configuration

The 52-task run in `runs/steps30-v2-fix/khalid` used the shared
`agent/config.json` model and seed, v2, the option-display fix, and a 30-step
limit. It earned full reward on 32 of 52 tasks and mean reward 0.820. These
tasks include examples used to develop the agent, so this is an exploratory
result.

```bash
python -m agent.run_harness --runner khalid --run-id v2-30-new \
  --agent v2 --env-fix option-display --max-steps 30 --start 0 --count 52
```

Use a fresh run ID for each experiment. The 15-step baseline and other
experimental trajectories are in their respective `runs/` directories.
