# WebShop prompt pipeline

## Run embeddings and OpenAI labels together

Run the steps below in the **same PowerShell window** from the repository root,
the folder containing `prompt_pipeline/` and `data/`.

### 1. Create the Python environment and install dependencies

Use Python 3.12. This block reuses the virtual environment if you already have one.

```powershell
$venv = Join-Path $env:TEMP 'webshop-pipeline-venv'
$python = Join-Path $venv 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    py -3.12 -m venv $venv
}
& $python -m pip install -r prompt_pipeline/requirements.txt
```

### 2. Set the model folder and download MiniLM if needed

The model generates embeddings locally. The file-size checks skip downloads
when the pinned files are already present.

```powershell
$modelDir = Join-Path $env:TEMP 'webshop-minilm-l6-v2'
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
$base = 'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
$tokenizerFile = Join-Path $modelDir 'tokenizer.json'
$modelFile = Join-Path $modelDir 'model.onnx'
if ((Get-Item -LiteralPath $tokenizerFile -ErrorAction SilentlyContinue).Length -ne 466247) {
    Invoke-WebRequest "$base/tokenizer.json" -OutFile $tokenizerFile -ErrorAction Stop
}
if ((Get-Item -LiteralPath $modelFile -ErrorAction SilentlyContinue).Length -ne 90405214) {
    Invoke-WebRequest "$base/onnx/model.onnx" -OutFile $modelFile -ErrorAction Stop
}
```

### 3. Enter the API key in a masked prompt

```powershell
$key = Read-Host 'Paste your OpenAI API key' -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $key).Password
Remove-Variable key
```

The key is available to Python in this PowerShell window. Closing the window
clears the variable, and no file in the repo contains the key.

### 4. Generate embeddings and AI labels

```powershell
& $python -B -m prompt_pipeline.run_pipeline --limit 5 --model-dir $modelDir --openai
```

Start with five prompts to check the output. Change `--limit 5` to `--limit 50`
for the study run. The terminal reports when embeddings start and gives a
label count after each completed OpenAI batch of up to 10 prompts. The last
line prints the full output folder path.

The API schema restricts product types and requirement evidence to exact
phrases from the original prompt. Batch sizes may be smaller to fit the schema.
The pipeline retries a row once if it fails validation, and it stops with
the prompt ID if the correction fails. It saves only validated source spans.

The script samples unique prompts from `data/human_goals.json` with seed
**4212**. Increasing the limit preserves the existing selection as a prefix.
OpenAI receives the prompt IDs and original instruction text along with the
rubric. These API calls are billable. The default model is the pinned
`gpt-4.1-mini-2025-04-14` snapshot. Use `--llm-model` with `--openai` to
choose another model that supports Structured Outputs.

### Choose the exact prompts to run

Use one selection option: `--limit`, `--prompt-ids`, or `--prompts`.
Both file options process every entry in file order. They also work with
`prompt_pipeline.embed`.

**Existing WebShop prompts.** Save a JSON array of unique prompt IDs as
`selected_prompt_ids.json`. Use exact `human_goals:<index>` IDs from the
dataset version you used previously. The index is the zero-based row in
`data/human_goals.json`.

```json
["human_goals:522", "human_goals:7482", "human_goals:2411"]
```

```powershell
& $python -B -m prompt_pipeline.run_pipeline --prompt-ids selected_prompt_ids.json --model-dir $modelDir --openai
```

**Custom prompts.** Save a JSON array of objects as `custom_prompts.json`.
Give each entry a unique `prompt_id` string and the exact `instruction_text`
to embed and label. Use this format for runtime instructions with added price
constraints.

```json
[
  {"prompt_id": "custom:01", "instruction_text": "I need a twin sized espresso bed made of solid wood."},
  {"prompt_id": "custom:02", "instruction_text": "Find African wall art under $30."}
]
```

```powershell
& $python -B -m prompt_pipeline.run_pipeline --prompts custom_prompts.json --model-dir $modelDir --openai
```

### Find the results

New runs go under `prompt_pipeline/prompt_pipeline_runs/`. The folder name
includes the UTC timestamp, embedding model, prompt count, and seed or selection mode. To
append a description, optionally add `--run-name 'ambiguity baseline'`.

- `prompt_embeddings.jsonl` contains the selected instructions and vectors.
- `ai_annotations.json` contains the evidence and model provenance.
- `prompt_labels.jsonl` contains the AI labels, including `product_type`
  as a separate field from the requirement count. Join it to the embeddings
  on `prompt_id` and `text_sha256`.
- `run_manifest.json` records the source, selection, and model settings.

The rubric separates the base product from descriptors that narrow a match.
For example, `fortune cookies` is the product type in `Irish fortune cookies`,
and `Irish` counts as an attribute. The same applies to `African` in
`African art`.

In a new PowerShell window, return to the repo root and redefine `$python`
and `$modelDir` from steps 1 and 2. Enter the key again in step 3. The
environment and model files can be reused while they remain on disk.

## Label an existing embeddings file with OpenAI

After setting `$python` and the API key, replace the placeholder with the path
to your existing embeddings file:

```powershell
$embeddings = 'PASTE_RUN_FOLDER_HERE/prompt_embeddings.jsonl'
& $python -B -m prompt_pipeline.annotate_openai --embeddings $embeddings
```

This writes `ai_annotations.json` and `ai_labels.jsonl`
alongside the input file. Move existing AI label files aside before requesting
new AI labels for the same run. Use `--model` to select a different OpenAI model.

To finalize either kind of run, copy the annotation file to
`reviewed_annotations.json`, review its evidence and ambiguity judgments,
and change `annotation_source` to `human_reviewed`. Set `$embeddings` to the
same embedding file and run:

```powershell
$reviewed = Join-Path (Split-Path -Parent $embeddings) 'reviewed_annotations.json'
& $python -B -m prompt_pipeline.label --embeddings $embeddings --annotations $reviewed
```

This updates the run's `prompt_labels.jsonl` from the reviewed annotations.

## Run locally without OpenAI

Omit `--openai` to use the rule-based labeler. You can also generate
embeddings alone:

```powershell
& $python -B -m prompt_pipeline.run_pipeline --limit 5 --model-dir $modelDir
& $python -B -m prompt_pipeline.embed --limit 5 --model-dir $modelDir
```

The local rules cover a limited vocabulary. A row with zero matches has
`review_reason: "no_requirements_matched"` and a null ambiguity bin. Review
heuristic labels for omissions before using them in analysis.

The pipeline embeds raw dataset instructions. For experiments where WebShop
adds a price constraint at runtime, use the exact runtime instruction when
preparing the analysis inputs.

The `pilot/` folder contains the 10-prompt AI labeling example, its comparison with the
heuristics, and regression tests. Run the tests without an API key:

```powershell
py -3.12 -B -m unittest prompt_pipeline.pilot.test_pipeline
```
