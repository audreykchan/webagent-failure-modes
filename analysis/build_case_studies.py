"""Generate a self-contained, presentation-ready interactive HTML Case-Study Explorer.

Reads real logged trajectories from `runs/` (`steps30-baseline`, `steps30-v2-fix`,
`steps30-v3`) and matching `prompt_pipeline` labels (`prompt_labels.jsonl`), and
exports `analysis/outputs/trajectory_case_studies.html`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.load_data import _classify_failure  # noqa: E402

RUNS = ["steps30-baseline", "steps30-v2-fix", "steps30-v3"]
OUT_HTML = REPO_ROOT / "analysis" / "outputs" / "trajectory_case_studies.html"

CASE_SPECS = [
    {
        "id": "case_loop",
        "goal_idx": 41,
        "badge": "Case 1 · Mechanical Loop Fixed",
        "title": "Infinite Pagination Loop Eliminated by v2-fix",
        "subtitle": "Baseline loops 30 steps without opening a listing (0.00), while v2-fix resolves cleanly in 8 steps (1.00).",
        "default_left": "steps30-baseline",
        "default_right": "steps30-v2-fix",
        "takeaway": (
            "Without loop detection and a visible step budget, an LLM agent repeats the exact same search and "
            "next/prev clicks until timeout (burning ~10× the tokens). Lightweight state tracking and loop hints "
            "break the cycle immediately, which is essential for responsive personal shopping agents like Muse, Instinct, and Poke."
        ),
    },
    {
        "id": "case_v3_unlock",
        "goal_idx": 50,
        "badge": "Case 2 · Multi-Listing Unlock",
        "title": "v3 Evidence Check Catches Wrong Pattern & Finds Exact SKU",
        "subtitle": "v2-fix settles for listing #1 (0.50), while v3 rejects the mismatched pattern code, opens listing #2, and hits 1.00.",
        "default_left": "steps30-v2-fix",
        "default_right": "steps30-v3",
        "takeaway": (
            "Single-listing lock-in hurts variant-heavy categories (decor, curtains, dimensions). Holding checkout "
            "for a structured evidence audit forces the agent to spot exact code mismatches (skulllop6841 vs. skulllop3455) "
            "and compare alternatives, unlocking 6 tasks that v2-fix missed."
        ),
    },
    {
        "id": "case_guard_regression",
        "goal_idx": 27,
        "badge": "Case 3 · Pre-Buy Option Guard Tradeoff",
        "title": "Why Dropping v2's Pre-Buy Option Guard Regressed v3",
        "subtitle": "v2-fix's pre-buy guard intercepts Buy Now and forces the missing 'set of 2' click (1.00), while v3 skips it (0.67).",
        "default_left": "steps30-v2-fix",
        "default_right": "steps30-v3",
        "takeaway": (
            "Free-form LLM self-verification can rationalize away an unclicked UI button (v3 assumed '2pcs' in the "
            "color label covered 'set of 2'). Deterministic pre-checkout option guards catch what LLM self-critique misses, and "
            "combining v2's guard with v3's listing comparison reaches a 73.1% oracle ceiling."
        ),
    },
    {
        "id": "case_unsolved_core",
        "goal_idx": 37,
        "badge": "Case 4 · The Unsolved Core (High Ambiguity)",
        "title": "Where Every Autonomous Variant Still Hits a Precision Ceiling",
        "subtitle": "High-ambiguity request ('easy use' and 'high quality'): all 3 agents buy a plausible near-miss (0.50).",
        "default_left": "steps30-v2-fix",
        "default_right": "steps30-v3",
        "takeaway": (
            "Even with checklists, option guards, and evidence checks, all three variants select the same pink skincare "
            "tool and fail on underspecified attributes ('easy use' and 'high quality'). In this ~27% unsolved core, personal "
            "agents should stop short of autonomous checkout and surface a 1-tap human confirmation card."
        ),
    },
]


def _find_latest_pipeline_labels() -> dict[str, dict]:
    pp_root = REPO_ROOT / "prompt_pipeline" / "prompt_pipeline_runs"
    if not pp_root.exists():
        return {}
    for candidate in sorted(pp_root.iterdir(), reverse=True):
        lbl = candidate / "prompt_labels.jsonl"
        if lbl.exists() and len(lbl.read_text(encoding="utf-8").splitlines()) >= 50:
            out = {}
            for line in lbl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    out[item["prompt_id"]] = item
            return out
    return {}


def _load_task_record(run_id: str, goal_idx: int) -> dict:
    run_dir = REPO_ROOT / "runs" / run_id
    matches = [
        p for p in run_dir.rglob(f"task_{goal_idx}.json")
        if ".ipynb_checkpoints" not in p.parts
    ]
    if not matches:
        raise FileNotFoundError(f"Missing task_{goal_idx}.json in {run_dir}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _clean_step(idx: int, step: dict) -> dict:
    action = (step.get("action") or "").strip()
    model_out = (step.get("model_output") or "").strip()
    obs = (step.get("observation") or "").strip()
    # Extract readable Thought vs Action if present
    thought = ""
    if "Thought:" in model_out:
        thought = model_out.split("Thought:", 1)[1].split("Action:", 1)[0].strip()
    elif model_out and model_out.lower() != action.lower():
        thought = model_out

    badges = []
    if step.get("blocked"):
        badges.append({"label": "Pre-Buy Guard Blocked", "kind": "warn"})
    if step.get("held_for_check"):
        badges.append({"label": "v3 Evidence Check Hold", "kind": "purple"})
    if step.get("valid") is False:
        badges.append({"label": "Invalid Action (No-Op)", "kind": "err"})
    if action.lower() == "click[buy now]" and not step.get("blocked") and not step.get("held_for_check"):
        badges.append({"label": "Final Purchase", "kind": "buy"})

    # Keep observation compact yet informative
    obs_lines = [ln.strip() for ln in obs.splitlines() if ln.strip()]
    obs_preview = "\n".join(obs_lines[:14])
    if len(obs_lines) > 14:
        obs_preview += f"\n... ({len(obs_lines) - 14} more lines)"

    return {
        "step_num": idx + 1,
        "action": action,
        "thought": thought[:600] + ("..." if len(thought) > 600 else ""),
        "obs_preview": obs_preview,
        "badges": badges,
    }


def _build_payload() -> list[dict]:
    pp_labels = _find_latest_pipeline_labels()
    cases = []
    for spec in CASE_SPECS:
        gid = spec["goal_idx"]
        pid = f"webshop:{gid}"
        lbl = pp_labels.get(pid, {})
        amb_reqs = [
            f"{r.get('evidence')} ({r.get('ambiguity')})"
            for r in (lbl.get("requirements") or [])
            if r.get("ambiguity") in ("underspecified", "subjective")
        ]

        runs_data = {}
        instruction = ""
        n_attributes = 0
        n_options = 0
        min_clicks = 0
        for run_id in RUNS:
            rec = _load_task_record(run_id, gid)
            instruction = rec.get("instruction_text") or instruction
            n_attributes = int(rec.get("n_attributes") or 0)
            n_options = int(rec.get("n_options") or 0)
            min_clicks = int(rec.get("min_clicks") or (n_options + 2))
            fail_meta = _classify_failure(rec)
            info = rec.get("reward_info") or {}
            runs_data[run_id] = {
                "run_id": run_id,
                "outcome": rec.get("outcome"),
                "reward": round(float(rec.get("reward") or 0.0), 3),
                "n_steps": int(rec.get("n_steps") or len(rec.get("steps") or [])),
                "primary_failure_mode": fail_meta["primary_failure_mode"],
                "success": bool(fail_meta["success"]),
                "purchased_asin": rec.get("purchased_asin"),
                "target_asin": rec.get("asin"),
                "r_type": info.get("r_type"),
                "r_att": info.get("r_att"),
                "r_option": info.get("r_option"),
                "r_price": info.get("r_price"),
                "n_prebuy_blocks": int(rec.get("n_prebuy_blocks") or 0),
                "evidence_checks": rec.get("evidence_checks") or [],
                "steps": [_clean_step(i, st) for i, st in enumerate(rec.get("steps") or [])],
            }

        cases.append({
            **spec,
            "prompt_id": pid,
            "instruction_text": instruction,
            "n_attributes": n_attributes,
            "n_options": n_options,
            "min_clicks": min_clicks,
            "product_type": lbl.get("product_type") or "—",
            "ambiguity_bin": lbl.get("ambiguity_bin") or "—",
            "ambiguous_phrases": amb_reqs,
            "runs": runs_data,
        })
    return cases


HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>WebShop Agent Failure Modes: Interactive Trajectory Case Studies</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --navy: #1e3a8a;
    --green: #15803d;
    --green-bg: #dcfce7;
    --amber: #b45309;
    --amber-bg: #fef3c7;
    --red: #b91c1c;
    --red-bg: #fee2e2;
    --purple: #6d28d9;
    --purple-bg: #ede9fe;
    --blue-bg: #eff6ff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.48;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #fff;
    padding: 26px 32px 22px;
  }
  header h1 { margin: 0 0 6px; font-size: 23px; font-weight: 700; letter-spacing: -0.02em; }
  header p { margin: 0; color: #cbd5e1; font-size: 14px; max-width: 860px; }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 20px 24px 48px; }
  .tabs {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 10px;
    margin-bottom: 18px;
  }
  .tab {
    background: var(--card);
    border: 1.5px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    cursor: pointer;
    text-align: left;
    transition: all 0.15s ease;
  }
  .tab:hover { border-color: #94a3b8; transform: translateY(-1px); }
  .tab.active {
    border-color: var(--navy);
    background: var(--blue-bg);
    box-shadow: 0 2px 10px rgba(30, 58, 138, 0.10);
  }
  .tab-badge { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--navy); }
  .tab-title { font-size: 14px; font-weight: 700; margin-top: 3px; color: var(--text); }
  .case-banner {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 16px;
  }
  .prompt-box {
    background: #f1f5f9;
    border-left: 4px solid var(--navy);
    padding: 11px 14px;
    border-radius: 0 8px 8px 0;
    font-size: 15px;
    font-weight: 600;
    margin: 10px 0 12px;
  }
  .meta-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: #e2e8f0; color: #1e293b;
  }
  .pill.green { background: var(--green-bg); color: var(--green); }
  .pill.amber { background: var(--amber-bg); color: var(--amber); }
  .pill.red { background: var(--red-bg); color: var(--red); }
  .pill.purple { background: var(--purple-bg); color: var(--purple); }
  .controls {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 14px;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px;
  }
  .controls-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, button {
    font-family: inherit; font-size: 13px; font-weight: 600;
    border: 1px solid #cbd5e1; border-radius: 7px; padding: 6px 11px;
    background: #fff; color: var(--text); cursor: pointer;
  }
  button.primary { background: var(--navy); color: #fff; border-color: var(--navy); }
  button:hover { opacity: 0.92; }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }
  @media (max-width: 920px) { .grid-2 { grid-template-columns: 1fr; } }
  .agent-col {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .agent-head {
    padding: 14px 16px;
    border-bottom: 1px solid var(--border);
    background: #f8fafc;
  }
  .agent-head-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .agent-name { font-size: 16px; font-weight: 800; }
  .scorecard {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-top: 10px;
  }
  .score-item {
    background: #fff; border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 8px; text-align: center;
  }
  .score-lbl { font-size: 10.5px; color: var(--muted); text-transform: uppercase; font-weight: 700; }
  .score-val { font-size: 13.5px; font-weight: 800; margin-top: 2px; }
  .steps-list { padding: 12px 14px; max-height: 540px; overflow-y: auto; }
  .step-card {
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
    margin-bottom: 9px;
    background: #fff;
    transition: border-color 0.15s;
  }
  .step-card.current { border-color: var(--navy); box-shadow: 0 0 0 2px rgba(30, 58, 138, 0.14); }
  .step-card.dim { opacity: 0.42; }
  .step-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .step-num { font-size: 11.5px; font-weight: 800; color: var(--muted); text-transform: uppercase; }
  .step-action {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; font-weight: 700;
    background: #0f172a; color: #f8fafc;
    padding: 3px 8px; border-radius: 5px;
    display: inline-block; margin-top: 5px; word-break: break-word;
  }
  .step-thought {
    margin-top: 7px; font-size: 12.5px; color: #334155;
    background: #f8fafc; padding: 7px 9px; border-radius: 6px; border: 1px solid #e2e8f0;
  }
  details { margin-top: 6px; }
  summary { font-size: 11.5px; color: var(--navy); font-weight: 600; cursor: pointer; }
  pre.obs {
    margin: 6px 0 0; padding: 8px; background: #f1f5f9; border-radius: 6px;
    font-size: 11px; overflow-x: auto; white-space: pre-wrap; color: #334155;
  }
  .takeaway {
    margin-top: 16px;
    background: linear-gradient(90deg, #eff6ff 0%, #f8fafc 100%);
    border: 1.5px solid #bfdbfe;
    border-radius: 12px;
    padding: 15px 18px;
  }
  .takeaway h3 { margin: 0 0 5px; font-size: 14px; color: var(--navy); text-transform: uppercase; letter-spacing: 0.04em; }
  .takeaway p { margin: 0; font-size: 14px; color: #1e293b; }
</style>
</head>
<body>
<header>
  <h1>Failure Modes of Long Horizon Web Agents: Interactive Trajectory Case Studies</h1>
  <p>Real logged <code>gpt-4o-2024-08-06</code> WebShop trajectories (30-step horizon) illustrating how guardrails fix loops, why multi-listing comparison and pre-buy option guards are complementary, and where personal shopping agents (Muse, Instinct, Poke) still need human-in-the-loop checkout cards.</p>
</header>

<div class="wrap">
  <div id="tabs" class="tabs"></div>
  <div id="case-banner" class="case-banner"></div>

  <div class="controls">
    <div class="controls-group">
      <label style="font-size:12.5px;font-weight:700;color:#475569;">Left Agent:</label>
      <select id="sel-left"></select>
      <label style="font-size:12.5px;font-weight:700;color:#475569;margin-left:8px;">Right Agent:</label>
      <select id="sel-right"></select>
    </div>
    <div class="controls-group">
      <button id="btn-prev">← Prev Step</button>
      <button id="btn-next" class="primary">Next Step →</button>
      <button id="btn-all">Show All Steps</button>
      <span id="step-indicator" style="font-size:12.5px;font-weight:700;color:#1e3a8a;margin-left:4px;"></span>
    </div>
  </div>

  <div id="columns" class="grid-2"></div>
  <div id="takeaway" class="takeaway"></div>
</div>

<script>
const CASES = __CASES_JSON__;
const RUN_LIST = ["steps30-baseline", "steps30-v2-fix", "steps30-v3"];

let activeIdx = 0;
let leftRun = CASES[0].default_left;
let rightRun = CASES[0].default_right;
let stepCursor = null; // null = show all

function fmtComp(v) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "1.00" : "0.00";
  return Number(v).toFixed(2);
}

function outcomePill(runObj) {
  if (runObj.success) return `<span class="pill green">Exact Success · 1.00 (${runObj.n_steps} steps)</span>`;
  if (runObj.reward === 0) return `<span class="pill red">${runObj.primary_failure_mode} · 0.00 (${runObj.n_steps} steps)</span>`;
  return `<span class="pill amber">${runObj.primary_failure_mode} · ${runObj.reward.toFixed(2)} (${runObj.n_steps} steps)</span>`;
}

function renderTabs() {
  const el = document.getElementById("tabs");
  el.innerHTML = CASES.map((c, i) => `
    <div class="tab ${i === activeIdx ? 'active' : ''}" onclick="selectCase(${i})">
      <div class="tab-badge">${c.badge}</div>
      <div class="tab-title">${c.title}</div>
    </div>
  `).join("");
}

function selectCase(idx) {
  activeIdx = idx;
  leftRun = CASES[idx].default_left;
  rightRun = CASES[idx].default_right;
  stepCursor = null;
  syncSelectors();
  renderAll();
}

function syncSelectors() {
  const sl = document.getElementById("sel-left");
  const sr = document.getElementById("sel-right");
  sl.innerHTML = RUN_LIST.map(r => `<option value="${r}" ${r === leftRun ? 'selected' : ''}>${r}</option>`).join("");
  sr.innerHTML = RUN_LIST.map(r => `<option value="${r}" ${r === rightRun ? 'selected' : ''}>${r}</option>`).join("");
}

function renderAgentColumn(runObj) {
  const maxShow = stepCursor === null ? runObj.steps.length : stepCursor;
  const stepsHtml = runObj.steps.map(st => {
    const isCur = stepCursor !== null && st.step_num === stepCursor;
    const isDim = stepCursor !== null && st.step_num > stepCursor;
    const badgesHtml = st.badges.map(b => {
      const cls = b.kind === "warn" ? "amber" : b.kind === "purple" ? "purple" : b.kind === "err" ? "red" : "green";
      return `<span class="pill ${cls}">${b.label}</span>`;
    }).join(" ");
    const thoughtHtml = st.thought
      ? `<div class="step-thought"><strong>Thought:</strong> ${escapeHtml(st.thought)}</div>`
      : "";
    return `
      <div class="step-card ${isCur ? 'current' : ''} ${isDim ? 'dim' : ''}">
        <div class="step-top">
          <span class="step-num">Step ${st.step_num} / ${runObj.n_steps}</span>
          <div>${badgesHtml}</div>
        </div>
        <div class="step-action">${escapeHtml(st.action)}</div>
        ${thoughtHtml}
        <details>
          <summary>View Environment Observation</summary>
          <pre class="obs">${escapeHtml(st.obs_preview)}</pre>
        </details>
      </div>
    `;
  }).join("");

  return `
    <div class="agent-col">
      <div class="agent-head">
        <div class="agent-head-top">
          <span class="agent-name">${runObj.run_id}</span>
          ${outcomePill(runObj)}
        </div>
        <div class="scorecard">
          <div class="score-item"><div class="score-lbl">r_type</div><div class="score-val">${fmtComp(runObj.r_type)}</div></div>
          <div class="score-item"><div class="score-lbl">r_attr</div><div class="score-val">${fmtComp(runObj.r_att)}</div></div>
          <div class="score-item"><div class="score-lbl">r_option</div><div class="score-val">${fmtComp(runObj.r_option)}</div></div>
          <div class="score-item"><div class="score-lbl">r_price</div><div class="score-val">${fmtComp(runObj.r_price)}</div></div>
        </div>
      </div>
      <div class="steps-list">${stepsHtml}</div>
    </div>
  `;
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderAll() {
  renderTabs();
  const c = CASES[activeIdx];
  const ambClass = c.ambiguity_bin === "high" ? "red" : c.ambiguity_bin === "medium" ? "amber" : "green";
  const ambExtra = c.ambiguous_phrases.length
    ? `<span class="pill purple">Ambiguous phrases: ${escapeHtml(c.ambiguous_phrases.join(", "))}</span>`
    : "";

  document.getElementById("case-banner").innerHTML = `
    <div style="font-size:12px;font-weight:700;color:#1e3a8a;text-transform:uppercase;letter-spacing:0.04em;">
      ${c.badge} · Task #${c.goal_idx} (${c.prompt_id})
    </div>
    <h2 style="margin:4px 0 4px;font-size:19px;">${c.title}</h2>
    <div style="color:#475569;font-size:13.5px;">${c.subtitle}</div>
    <div class="prompt-box">“${escapeHtml(c.instruction_text)}”</div>
    <div class="meta-row">
      <span class="pill">Product: ${escapeHtml(c.product_type)}</span>
      <span class="pill">Attributes: ${c.n_attributes}</span>
      <span class="pill">Options: ${c.n_options} (min ${c.min_clicks} clicks)</span>
      <span class="pill ${ambClass}">Ambiguity: ${c.ambiguity_bin}</span>
      ${ambExtra}
    </div>
  `;

  const rL = c.runs[leftRun];
  const rR = c.runs[rightRun];
  const maxSteps = Math.max(rL.n_steps, rR.n_steps);
  document.getElementById("step-indicator").textContent =
    stepCursor === null ? `Showing all steps (max ${maxSteps})` : `Step ${stepCursor} of ${maxSteps}`;

  document.getElementById("columns").innerHTML = renderAgentColumn(rL) + renderAgentColumn(rR);
  document.getElementById("takeaway").innerHTML = `
    <h3>Personal-Agent Design Takeaway (Muse / Instinct / Poke)</h3>
    <p>${c.takeaway}</p>
  `;
}

document.getElementById("sel-left").addEventListener("change", e => { leftRun = e.target.value; renderAll(); });
document.getElementById("sel-right").addEventListener("change", e => { rightRun = e.target.value; renderAll(); });
document.getElementById("btn-prev").addEventListener("click", () => {
  const c = CASES[activeIdx];
  const maxS = Math.max(c.runs[leftRun].n_steps, c.runs[rightRun].n_steps);
  stepCursor = stepCursor === null ? maxS : Math.max(1, stepCursor - 1);
  renderAll();
});
document.getElementById("btn-next").addEventListener("click", () => {
  const c = CASES[activeIdx];
  const maxS = Math.max(c.runs[leftRun].n_steps, c.runs[rightRun].n_steps);
  stepCursor = stepCursor === null ? 1 : Math.min(maxS, stepCursor + 1);
  renderAll();
});
document.getElementById("btn-all").addEventListener("click", () => { stepCursor = null; renderAll(); });

syncSelectors();
renderAll();
</script>
</body>
</html>
'''


def main() -> None:
    cases = _build_payload()
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__CASES_JSON__", json.dumps(cases, ensure_ascii=False))
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote interactive case-study explorer ({len(cases)} cases, {len(html):,} bytes) to {OUT_HTML.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
