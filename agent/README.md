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
