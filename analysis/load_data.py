"""Plug-and-play loader, validator, and feature builder for WebShop trajectory logs.

Designed for Workstream #6 (Scoring & Analysis) per AGENTS.md:
  - Reads per-task JSON files from `runs/<run_id>/**/task_<goal_idx>.json`
  - Verifies shared run settings (model, seed, temperature, observation_mode, max_steps)
  - Flags infrastructure errors (`outcome == "error"`) separately from model failures
  - Decomposes failures into interpretable categories from `outcome` and `reward_info`
  - Joins `prompt_pipeline` labels (`prompt_labels.jsonl`) and 384-D embeddings
    (`prompt_embeddings.jsonl`) via `webshop:<goal_idx>` or exact `sha256(instruction_text)`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = REPO_ROOT / "runs"
TASK_FILE_RE = re.compile(r"^task_(\d+)\.json$")

# The 13-task dev/tuning slice (`run1`..`run4-v2final`) used while iterating on v2.
# The remaining 39 tasks out of 0..51 form the unbiased holdout split.
DEV_GOAL_INDICES = set(range(26, 39))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _count_step_actions(steps: list[dict]) -> tuple[int, int]:
    """Count total search[...] actions and click[...] actions taken in a trajectory."""
    n_searches = 0
    n_clicks = 0
    for step in steps or []:
        action = (step.get("action") or "").strip().lower()
        if action.startswith("search["):
            n_searches += 1
        elif action.startswith("click["):
            n_clicks += 1
    return n_searches, n_clicks


def _classify_failure(record: dict) -> dict:
    """Return granular boolean failure flags and a single mutually exclusive primary cause."""
    outcome = record.get("outcome")
    reward = float(record.get("reward") or 0.0)
    info = record.get("reward_info") or {}
    n_options = int(record.get("n_options") or 0)
    n_attributes = int(record.get("n_attributes") or 0)

    is_error = outcome == "error"
    is_timeout = outcome == "step_limit"
    is_success = (outcome == "purchased") and (reward == 1.0)

    # Decomposed reward components (only present when the agent clicked Buy Now)
    r_type = info.get("r_type")
    r_att = info.get("r_att")
    r_option = info.get("r_option")
    r_price = info.get("r_price")

    fail_type = (outcome == "purchased") and (r_type is not None) and (float(r_type) < 1.0)
    fail_price = (outcome == "purchased") and (r_price is False or r_price == 0)
    fail_option = (
        (outcome == "purchased")
        and (n_options > 0)
        and (r_option is not None)
        and (float(r_option) < 1.0)
    )
    fail_attr = (
        (outcome == "purchased")
        and (n_attributes > 0)
        and (r_att is not None)
        and (float(r_att) < 1.0)
    )

    # Primary failure cause (ordered from coarsest/most fatal to finest)
    if is_error:
        primary = "Infra Error"
    elif is_success:
        primary = "Success"
    elif is_timeout:
        primary = "Timeout (step_limit)"
    elif fail_type:
        primary = "Wrong Product Type"
    elif fail_price:
        primary = "Over Budget"
    elif fail_option:
        primary = "Missed/Wrong Option"
    elif fail_attr:
        primary = "Missed Attribute"
    else:
        primary = "Other Partial Failure"

    return {
        "success": is_success,
        "fail_timeout": is_timeout,
        "fail_type": fail_type,
        "fail_price": fail_price,
        "fail_option": fail_option,
        "fail_attr": fail_attr,
        "primary_failure_mode": primary,
        "r_type": float(r_type) if r_type is not None else np.nan,
        "r_att": float(r_att) if r_att is not None else np.nan,
        "r_option": float(r_option) if r_option is not None else np.nan,
        "r_price": float(r_price) if r_price is not None else np.nan,
        "num_attr_matches": info.get("num_attr_matches", np.nan),
        "num_option_matches": info.get("num_option_matches", np.nan),
    }


def load_run(run_id: str, runs_root: Path = RUNS_ROOT) -> tuple[pd.DataFrame, dict]:
    """Load all `task_<goal_idx>.json` files under `runs/<run_id>/` into a DataFrame.

    Returns:
        df: One row per task JSON with cleaned metrics and decomposed failure flags.
        audit: Validation dictionary (file count, duplicate goal IDs, error count,
               and whether shared run settings match across all files).
    """
    run_dir = Path(runs_root) / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    task_files = sorted(
        p
        for p in run_dir.rglob("task_*.json")
        if ".ipynb_checkpoints" not in p.parts and TASK_FILE_RE.match(p.name)
    )
    if not task_files:
        raise FileNotFoundError(f"No task_<id>.json files found under {run_dir}")

    rows = []
    for path in task_files:
        rec = json.loads(path.read_text(encoding="utf-8"))
        goal_idx = int(rec["goal_idx"])
        instruction = rec.get("instruction_text") or ""
        n_attributes = int(rec.get("n_attributes") or 0)
        n_options = int(rec.get("n_options") or 0)
        steps = rec.get("steps") or []
        n_searches, n_clicks = _count_step_actions(steps)
        failure_fields = _classify_failure(rec)

        env_fixes = rec.get("env_fixes")
        env_fixes_str = ",".join(sorted(env_fixes)) if env_fixes else "none"

        row = {
            "run_id": rec.get("run_id", run_id),
            "run_folder": run_id,
            "runner": rec.get("runner", path.parent.name),
            "agent": rec.get("agent") or "baseline",
            "env_fixes": env_fixes_str,
            "model": rec.get("model"),
            "temperature": rec.get("temperature"),
            "seed": rec.get("seed"),
            "observation_mode": rec.get("observation_mode"),
            "max_steps": rec.get("max_steps"),
            "goal_idx": goal_idx,
            "prompt_id": f"webshop:{goal_idx}",
            "split": "dev_13" if goal_idx in DEV_GOAL_INDICES else "holdout_39",
            "asin": rec.get("asin"),
            "purchased_asin": rec.get("purchased_asin"),
            "instruction_text": instruction,
            "text_sha256": _sha256_text(instruction) if instruction else None,
            "n_attributes": n_attributes,
            "attribute_bin": str(n_attributes) if n_attributes < 3 else "3+",
            "n_options": n_options,
            "total_requirements": n_attributes + n_options,
            "min_clicks": int(rec.get("min_clicks") or (n_options + 2)),
            "outcome": rec.get("outcome"),
            "reward": float(rec.get("reward") or 0.0),
            "n_steps": int(rec.get("n_steps") if rec.get("n_steps") is not None else len(steps)),
            "n_searches": n_searches,
            "n_clicks": n_clicks,
            "nav_next_clicks": int(rec.get("nav_next_clicks") or 0),
            "n_invalid": int(rec.get("n_invalid") or 0),
            "n_prebuy_blocks": int(rec.get("n_prebuy_blocks") or 0),
            "n_listings_opened": rec.get("n_listings_opened", np.nan),
            "elapsed_s": rec.get("elapsed_s", np.nan),
            "source_file": str(path.relative_to(REPO_ROOT)),
            **failure_fields,
        }
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("goal_idx").reset_index(drop=True)

    # Integrity checks (per AGENTS.md)
    config_cols = ["model", "temperature", "seed", "observation_mode", "max_steps", "agent", "env_fixes"]
    inconsistent_cols = {
        col: df[col].dropna().unique().tolist()
        for col in config_cols
        if df[col].dropna().nunique() > 1
    }
    duplicate_goals = df[df.duplicated("goal_idx", keep=False)]["goal_idx"].unique().tolist()
    n_errors = int((df["outcome"] == "error").sum())

    audit = {
        "run_folder": run_id,
        "n_files": len(df),
        "n_scored": int((df["outcome"] != "error").sum()),
        "n_errors": n_errors,
        "duplicate_goal_ids": duplicate_goals,
        "config_inconsistencies": inconsistent_cols,
        "agent": df["agent"].iloc[0],
        "env_fixes": df["env_fixes"].iloc[0],
        "model": df["model"].iloc[0],
        "max_steps": int(df["max_steps"].iloc[0]) if pd.notna(df["max_steps"].iloc[0]) else None,
        "seed": int(df["seed"].iloc[0]) if pd.notna(df["seed"].iloc[0]) else None,
        "runners": sorted(df["runner"].dropna().unique().tolist()),
    }
    return df, audit


def load_multiple_runs(
    run_ids: Iterable[str],
    runs_root: Path = RUNS_ROOT,
    exclude_errors: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and stack multiple runs for side-by-side comparison.

    Returns:
        combined_df: Concatenated DataFrame across all requested `run_ids`.
        audit_df: One-row-per-run validation & summary audit table.
    """
    dfs = []
    audits = []
    for run_id in run_ids:
        df, audit = load_run(run_id, runs_root=runs_root)
        if exclude_errors:
            df = df[df["outcome"] != "error"].copy()
        dfs.append(df)
        audits.append(audit)
    combined_df = pd.concat(dfs, ignore_index=True)
    audit_df = pd.DataFrame(audits)
    return combined_df, audit_df


def attach_prompt_pipeline(
    df: pd.DataFrame,
    pipeline_run_dir: str | Path | None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """Join `prompt_labels.jsonl` and `prompt_embeddings.jsonl` onto a run DataFrame.

    Matches primarily on `prompt_id` (`webshop:<goal_idx>`), falling back to exact
    `text_sha256` if prompt IDs differ.

    Returns:
        merged_df: Copy of `df` with prompt_pipeline linguistic & ambiguity columns added.
        embeddings_by_pid: Dict mapping `prompt_id` -> 384-D numpy array.
        join_report: Dict reporting matched/unmatched counts so silent drops never happen.
    """
    if pipeline_run_dir is None:
        return df.copy(), {}, {"attached": False, "reason": "pipeline_run_dir is None"}

    run_path = Path(pipeline_run_dir)
    if not run_path.is_absolute():
        run_path = REPO_ROOT / run_path

    labels_path = run_path / "prompt_labels.jsonl"
    emb_path = run_path / "prompt_embeddings.jsonl"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing {labels_path}")

    # 1. Load linguistic & ambiguity labels
    label_rows = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        amb_counts = item.get("ambiguity_counts") or {}
        req_counts = item.get("requirement_type_counts") or {}
        flags = item.get("flags") or {}
        reqs = item.get("requirements") or []
        amb_phrases = [
            req.get("evidence", "")
            for req in reqs
            if isinstance(req, dict) and req.get("ambiguity") in ("underspecified", "subjective")
        ]
        label_rows.append(
            {
                "pp_prompt_id": item.get("prompt_id"),
                "pp_text_sha256": item.get("text_sha256"),
                "product_type": item.get("product_type"),
                "word_count": item.get("word_count"),
                "identification_term_count": item.get("identification_term_count"),
                "ambiguity_bin": item.get("ambiguity_bin"),
                "n_clear_terms": amb_counts.get("clear", 0),
                "n_underspecified_terms": amb_counts.get("underspecified", 0),
                "n_subjective_terms": amb_counts.get("subjective", 0),
                "n_ambiguous_terms": amb_counts.get("underspecified", 0)
                + amb_counts.get("subjective", 0),
                "ambiguous_phrases": "; ".join(p for p in amb_phrases if p),
                "req_type_attribute": req_counts.get("attribute", 0),
                "req_type_option": req_counts.get("option", 0),
                "req_type_budget": req_counts.get("budget", 0),
                "req_type_brand_model": req_counts.get("brand_model", 0),
                "flag_alternative": bool(flags.get("alternative", False)),
                "flag_negation": bool(flags.get("negation", False)),
                "flag_numeric_threshold": bool(flags.get("numeric_threshold", False)),
                "flag_brand_or_model": bool(flags.get("brand_or_model", False)),
                "annotation_source": item.get("annotation_source") or item.get("labeling_mode"),
                "rubric_version": item.get("rubric_version"),
            }
        )
    labels_df = pd.DataFrame(label_rows)

    # Prefer joining on `prompt_id` (`webshop:<goal_idx>`), fallback to `text_sha256`
    by_pid = df["prompt_id"].isin(set(labels_df["pp_prompt_id"])).sum()
    if by_pid > 0:
        merged = df.merge(
            labels_df.drop_duplicates("pp_prompt_id"),
            left_on="prompt_id",
            right_on="pp_prompt_id",
            how="left",
        )
        join_key = "prompt_id"
    else:
        merged = df.merge(
            labels_df.drop_duplicates("pp_text_sha256"),
            left_on="text_sha256",
            right_on="pp_text_sha256",
            how="left",
        )
        join_key = "text_sha256"

    # 2. Load 384-D embeddings (if present)
    embeddings_by_pid: dict[str, np.ndarray] = {}
    if emb_path.exists():
        sha_to_pid = dict(zip(df["text_sha256"], df["prompt_id"]))
        for line in emb_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            vec = np.asarray(item["embedding"], dtype=np.float32)
            pid = item.get("prompt_id")
            if pid in set(df["prompt_id"]):
                embeddings_by_pid[pid] = vec
            elif item.get("text_sha256") in sha_to_pid:
                embeddings_by_pid[sha_to_pid[item["text_sha256"]]] = vec

    matched = int(merged["ambiguity_bin"].notna().sum())
    try:
        rel_pipeline_dir = str(run_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        rel_pipeline_dir = run_path.name
    report = {
        "attached": True,
        "pipeline_run_dir": rel_pipeline_dir,
        "join_key": join_key,
        "rows_total": len(merged),
        "rows_matched_labels": matched,
        "unique_prompts_with_embeddings": len(embeddings_by_pid),
    }
    return merged, embeddings_by_pid, report


def summarize_by_group(df: pd.DataFrame, group_col: str, order: list | None = None) -> pd.DataFrame:
    """Compute exact success rate, mean reward, timeout rate, and mean steps per bin."""
    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            n=("reward", "size"),
            successes=("success", "sum"),
            success_rate=("success", "mean"),
            mean_reward=("reward", "mean"),
            std_reward=("reward", "std"),
            timeout_rate=("fail_timeout", "mean"),
            mean_steps=("n_steps", "mean"),
            mean_clicks=("n_clicks", "mean"),
        )
        .reset_index()
    )
    if order is not None:
        cat_order = [x for x in order if x in set(grouped[group_col])]
        grouped[group_col] = pd.Categorical(grouped[group_col], categories=cat_order, ordered=True)
        grouped = grouped.sort_values(group_col).reset_index(drop=True)
    return grouped
