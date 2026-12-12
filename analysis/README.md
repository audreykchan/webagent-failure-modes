# Scoring and Failure Mode Analysis (`analysis/`)

This folder contains the plug and play scoring, validation, and visualization pipeline for Workstream #6 (`AGENTS.md`).

## Files
- `load_data.py`: Loads any `runs/<run_id>/**/task_*.json` folder, runs config, duplicate, and error audits, decomposes failure modes from `outcome` and `reward_info`, and joins `prompt_pipeline` labels and 384D embeddings on `webshop:<goal_idx>` (with `text_sha256` fallback).
- `main_analysis.ipynb`: Main Jupyter notebook focused on the 52 task suite across all 5 core research questions (Q1 Attributes, Q2 Clicks and Horizon, Q3 Ambiguity, Q4 Failure Taxonomy, Q5 Embedding Clusters), Section 7 Deep Dives, and an Appendix verifying generalization on the 39 task unseen holdout.
- `build_case_studies.py`: Generates the standalone interactive HTML trajectory explorer (`outputs/trajectory_case_studies.html`).
- `compare_runs.py`: Lightweight CLI script for quick terminal diffs between two run folders.
- `outputs/`: Exported high resolution PNG charts, CSV summary tables, and interactive HTML case studies ready for the final presentation.

## One Time Environment Setup (Separate from `webshop` Python 3.9)
Keep analysis in a modern **Python 3.12** Conda environment so `pandas`, `scikit-learn`, and `prompt_pipeline` never clash with WebShop's 2022 packages:

```bash
conda create -n analysis python=3.12 pandas numpy matplotlib seaborn scikit-learn scipy ipykernel -y
conda activate analysis
python -m ipykernel install --user --name analysis --display-name "Python 3.12 (Analysis)"
```

## Unlocking Q3 (Ambiguity) and Q5 (Embedding Clusters)
Run `prompt_pipeline` once on the 52 documented tasks (`sampling/exports/documented-tasks.json`):

```bash
conda activate analysis
pip install -r prompt_pipeline/requirements.txt

python -m prompt_pipeline.run_pipeline \
  --prompts sampling/exports/documented-tasks.json \
  --model-dir /tmp/webshop-minilm-l6-v2 \
  --openai \
  --run-name documented-52
```

Then open `analysis/main_analysis.ipynb` in Jupyter Notebook, select the **`Python 3.12 (Analysis)`** kernel, and click **Run All** (Cell 1 auto detects the 52 prompt pipeline run).
