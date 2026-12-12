#!/usr/bin/env python3
"""
LLM agent harness for the WebShop text environment.

Runs one LLM as a shopping agent over a slice of WebShop tasks and writes one
trajectory JSON per task (schema per AGENTS.md). See agent/README.md for usage.

This file does NOT edit web_agent_site/; it only drives it.
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)  # so `web_agent_site` imports work from anywhere

from agent.prompt import (  # noqa: E402
    SYSTEM_PROMPT,
    build_user_message,
    extract_action,
    format_actions,
)
from agent import prompt_v2  # noqa: E402
from agent import prompt_v3  # noqa: E402
from agent.models import OpenAIModel, FakeModel  # noqa: E402

AGENTS = ("baseline", "v2", "v3")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    return cfg


def ensure_java():
    """
    pyserini (pyjnius) needs JAVA_HOME + JVM_PATH pointing at a real libjvm.
    If the caller hasn't set them, try to locate a JDK so runs work without
    every person exporting paths by hand. No-op if JVM_PATH is already set.
    """
    import glob
    import subprocess

    if os.environ.get("JVM_PATH"):
        return

    homes = []
    jh = os.environ.get("JAVA_HOME")
    if jh:
        homes.append(jh)
    try:
        out = subprocess.run(["/usr/libexec/java_home"], capture_output=True,
                             text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            homes.append(out.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    homes += glob.glob("/opt/homebrew/opt/openjdk*/libexec/openjdk.jdk/Contents/Home")
    homes += glob.glob("/usr/local/opt/openjdk*/libexec/openjdk.jdk/Contents/Home")
    homes += glob.glob("/Library/Java/JavaVirtualMachines/*/Contents/Home")

    for home in homes:
        for lib in (os.path.join(home, "lib", "server", "libjvm.dylib"),
                    os.path.join(home, "lib", "server", "libjvm.so")):
            if os.path.exists(lib):
                os.environ["JAVA_HOME"] = home
                os.environ["JVM_PATH"] = lib
                return


# --------------------------------------------------------------------------- #
# Task list resolution
# --------------------------------------------------------------------------- #
def resolve_task_ids(env, args):
    """Return the ordered list of goal_idx this process should run."""
    if args.task_ids:
        ids = [int(x) for x in args.task_ids.split(",")]
    elif args.manifest:
        with open(args.manifest) as f:
            manifest = json.load(f)
        ids = [int(entry["goal_idx"]) for entry in manifest]
    else:
        ids = list(range(len(env.server.goals)))

    start = args.start
    end = len(ids) if args.count is None else start + args.count
    return ids[start:end]


def load_manifest_map(path):
    if not path:
        return {}
    with open(path) as f:
        manifest = json.load(f)
    return {int(e["goal_idx"]): e for e in manifest}


# --------------------------------------------------------------------------- #
# Reward / metadata extraction
# --------------------------------------------------------------------------- #
def reward_components(env):
    """Read the decomposed reward written on the done page."""
    sess = env.server.user_sessions[env.session]
    goal = sess["goal"]
    info = sess.get("verbose_info", {}) or {}

    n_attr = len(goal["attributes"])
    n_opt = len(goal["goal_options"])

    out = dict(info)
    # Match COUNTS are not returned by the env; recover them (see AGENTS.md).
    if "r_att" in info and n_attr:
        out["num_attr_matches"] = round(info["r_att"] * n_attr)
    if "r_option" in info and n_opt:
        out["num_option_matches"] = round(info["r_option"] * n_opt)
    return out


def goal_metadata(goal):
    n_attr = len(goal["attributes"])
    n_opt = len(goal["goal_options"])
    return dict(
        asin=goal["asin"],
        instruction_text=goal["instruction_text"],
        n_attributes=n_attr,
        n_options=n_opt,
        # Base minimum: open product + each option + Buy Now. +1 per `next >`
        # if the target is past page 1 (not known here; actual nav is logged).
        min_clicks=n_opt + 2,
    )


# --------------------------------------------------------------------------- #
# Action validity (mirrors WebAgentTextEnv.step so `valid` means "env acted")
# --------------------------------------------------------------------------- #
def is_valid(action, available):
    if action is None:
        return False
    name, _, rest = action.partition("[")
    arg = rest[:-1].lower() if rest.endswith("]") else rest.lower()
    if name == "search":
        return arg != ""
    if name == "click":
        return arg != "search" and arg in [c for c in available["clickables"]]
    return False


# --------------------------------------------------------------------------- #
# One episode
# --------------------------------------------------------------------------- #
def run_episode(env, model, goal_idx, max_steps, is_fake, agent="baseline"):
    # Reused sessions keep old results; clear before reset. Keys are strings
    # internally, but pop both to be safe.
    for k in (goal_idx, str(goal_idx)):
        env.server.user_sessions.pop(k, None)

    obs, _ = env.reset(session=goal_idx)
    goal = env.server.user_sessions[env.session]["goal"]
    instruction = goal["instruction_text"]

    v2 = agent == "v2"
    v3 = agent == "v3"
    system = (prompt_v3.SYSTEM_PROMPT if v3 else
              prompt_v2.SYSTEM_PROMPT if v2 else SYSTEM_PROMPT)
    parse = prompt_v2.extract_action if (v2 or v3) else extract_action
    notebook = prompt_v3.Notebook()
    verify_asin = None   # v3: product whose Buy Now is held for an evidence check
    verified = set()     # v3: products already checked once (never twice)
    checks = []          # v3: parsed evidence checks, for the log
    messages = [{"role": "system", "content": system}]
    history = []  # executed actions, lowercased (v2 loop hints)
    pending_hint = None  # v2: pre-buy guard message for the next turn
    guarded = set()      # v2: pages already guarded once (never block twice)
    n_blocked = 0
    steps = []
    outcome = "step_limit"
    reward = 0.0
    purchased_asin = None
    nav_next = 0  # count of `next >` clicks actually used

    for step_no in range(1, max_steps + 1):
        available = env.get_available_actions()
        hint = None
        if v3 and verify_asin:
            user_msg = prompt_v3.build_verify_message(
                instruction, obs, available, step_no, max_steps, notebook,
                verify_asin)
        elif v3:
            last = steps[-1] if steps else None
            last_invalid = (last["action"] or "(unparseable reply)") if (
                last and not last["valid"] and not last.get("held_for_check")
                and not last.get("evidence_check") and not last.get("blocked")) else None
            hint = pending_hint or prompt_v3.loop_hint(
                history, available, step_no, max_steps, notebook, last_invalid)
            pending_hint = None
            user_msg = prompt_v3.build_user_message(
                instruction, obs, available, step_no, max_steps, notebook, hint)
        elif v2:
            hint = pending_hint or prompt_v2.loop_hint(
                history, available, step_no, max_steps)
            pending_hint = None
            user_msg = prompt_v2.build_user_message(
                instruction, obs, available, step_no, max_steps, hint)
        else:
            user_msg = build_user_message(instruction, obs, available)
        messages.append({"role": "user", "content": user_msg})

        if is_fake:
            raw = model.act(messages, goal=goal, available=available)
        else:
            raw = model.act(messages, goal=goal)
        messages.append({"role": "assistant", "content": raw})

        action = parse(raw)
        valid = is_valid(action, available)
        if action and action.lower().startswith("click[next >"):
            nav_next += 1

        steps.append({
            "observation": obs,
            "model_output": raw,
            "action": action,
            "valid": valid,
            **({"hint": hint} if hint else {}),
        })

        if v3 and verify_asin:
            check = prompt_v3.parse_check(raw)
            notebook.set_check(verify_asin, check)
            steps[-1]["evidence_check"] = check
            checks.append({"asin": verify_asin, **check})
            verify_asin = None
            bad = prompt_v3.false_option_citations(check, obs)
            if bad and action and action.lower() == "click[buy now]":
                note = ("Not purchased: you marked " + ", ".join(f'"{b}"' for b in bad)
                        + " as VERIFIED, but that option button is not selected "
                        "([button], not [clicked button]). Click it first, then Buy Now.")
                steps[-1]["blocked"] = note
                pending_hint = note
                n_blocked += 1
                continue

        if action is None:
            # Nothing parseable; still advance a step so we don't loop forever.
            # Feed an unchanged observation on the next turn.
            continue

        if v2 and action.lower() == "click[buy now]" and obs not in guarded:
            warn = prompt_v2.prebuy_check(obs, instruction)
            if warn:
                # Not sent to the env: costs one step, page stays the same.
                guarded.add(obs)
                steps[-1]["blocked"] = warn
                pending_hint = warn
                n_blocked += 1
                continue

        if v3 and action.lower() == "click[buy now]":
            cur = env.server.user_sessions[env.session].get("asin")
            needs = cur and valid and max_steps - step_no > 2 and len(checks) < 3 and (
                cur not in verified
                or (prompt_v3.unselected_groups(obs) and (cur, obs) not in verified))
            if needs:
                verified.add((cur, obs))
                # Hold the purchase: next turn is the evidence check.
                verified.add(cur)
                verify_asin = cur
                steps[-1]["held_for_check"] = cur
                continue

        history.append(action.lower())
        obs, reward, done, _ = env.step(action)
        if v3 and not done and "buy now" in [
                c.lower() for c in env.get_available_actions()["clickables"]]:
            cur = env.server.user_sessions[env.session].get("asin")
            prod = env.server.product_item_dict.get(cur, {}) if cur else {}
            notebook.record(cur, prod, obs)
        if done:
            outcome = "purchased"
            purchased_asin = env.server.user_sessions[env.session].get("asin")
            break

    record = {
        **goal_metadata(goal),
        "goal_idx": goal_idx,
        "steps": steps,
        "n_steps": len(steps),
        "n_invalid": sum(1 for s in steps if not s["valid"]),
        "nav_next_clicks": nav_next,
        "n_prebuy_blocks": n_blocked,
        **({"notebook": notebook.as_log(), "evidence_checks": checks,
            "n_listings_opened": len(notebook.entries)} if v3 else {}),
        "outcome": outcome,
        "reward": reward,
        "reward_info": reward_components(env) if outcome == "purchased" else {},
        "purchased_asin": purchased_asin,
    }
    return record


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runner", required=True,
                    help="Your name/handle; goes in the log and output path.")
    ap.add_argument("--run-id", required=True,
                    help="Shared id for this batch of runs across the team.")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--out", default=os.path.join(REPO, "runs"),
                    help="Output root. Logs go to <out>/<run_id>/<runner>/.")

    # Task slice
    ap.add_argument("--start", type=int, default=0,
                    help="Index into the task list to start at.")
    ap.add_argument("--count", type=int, default=13,
                    help="How many tasks to run (your share). Use --count -1 "
                         "to mean 'all remaining'.")
    ap.add_argument("--task-ids", default=None,
                    help="Comma-separated goal_idx list; overrides start/count.")
    ap.add_argument("--manifest", default=None,
                    help="JSON list of {goal_idx,...} defining the agreed task "
                         "set (and order). Falls back to all goals if omitted.")

    # Overrides (otherwise taken from config)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--agent", choices=AGENTS, default="baseline",
                    help="Agent variant. 'baseline' = run1 prompt; 'v2' = "
                         "verify-first prompt with step budget + loop hints "
                         "(agent/prompt_v2.py); 'v3' = compare-before-buy with "
                         "listing notebook + evidence check (agent/prompt_v3.py). "
                         "Use a new run_id per variant.")
    ap.add_argument("--env-fix", action="append", default=[],
                    help="Opt-in env bug fix (repeatable). 'option-display': "
                         "show selected options whose names contain \" or "
                         "non-ASCII as [clicked button] (agent/env_fixes.py). "
                         "Changes observations: use a new run_id.")
    ap.add_argument("--fake-model", action="store_true",
                    help="Use the free scripted policy (no API key, no cost).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-run tasks even if an output file already exists.")
    args = ap.parse_args()

    if args.count is not None and args.count < 0:
        args.count = None

    cfg = load_config(args.config)
    model_name = args.model or cfg["model"]
    max_steps = args.max_steps if args.max_steps is not None else cfg["max_steps"]
    seed = cfg["seed"]

    # --- Build env. Seed IMMEDIATELY before construction, after all imports. ---
    ensure_java()  # set JAVA_HOME/JVM_PATH for pyserini if not already set
    from web_agent_site.envs import WebAgentTextEnv
    random.seed(seed)
    env = WebAgentTextEnv(
        observation_mode=cfg["observation_mode"],
        human_goals=cfg["human_goals"],
        num_products=cfg["num_products"],
    )
    from agent import env_fixes
    applied_fixes = env_fixes.apply(env, args.env_fix)

    task_ids = resolve_task_ids(env, args)
    manifest_map = load_manifest_map(args.manifest)

    # --- Model ---
    if args.fake_model:
        model = FakeModel()
    else:
        model = OpenAIModel(
            model=model_name,
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            max_retries=cfg.get("max_api_retries", 5),
            base_delay=cfg.get("retry_base_delay", 2.0),
        )

    out_dir = os.path.join(args.out, args.run_id, args.runner)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[{args.runner}] run_id={args.run_id} model="
          f"{'FAKE' if args.fake_model else model_name} "
          f"agent={args.agent} env_fixes={applied_fixes} tasks={task_ids} max_steps={max_steps} out={out_dir}")

    for goal_idx in task_ids:
        out_path = os.path.join(out_dir, f"task_{goal_idx}.json")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"  task {goal_idx}: skip (exists)")
            continue

        # Assert the live goal matches the manifest before running.
        entry = manifest_map.get(goal_idx)

        base = dict(
            run_id=args.run_id,
            runner=args.runner,
            model="FAKE" if args.fake_model else model_name,
            temperature=cfg["temperature"],
            seed=seed,
            observation_mode=cfg["observation_mode"],
            max_steps=max_steps,
            agent=args.agent,
            env_fixes=applied_fixes,
            ambiguity_bin=(entry or {}).get("ambiguity_bin"),
            started_at=datetime.now(timezone.utc).isoformat(),
        )

        t0 = time.time()
        try:
            record = run_episode(env, model, goal_idx, max_steps,
                                 args.fake_model, args.agent)
            if entry and "instruction_text" in entry:
                if record["instruction_text"] != entry["instruction_text"]:
                    raise RuntimeError(
                        f"Live goal {goal_idx} does not match manifest "
                        f"(seed/data mismatch). Live: "
                        f"{record['instruction_text']!r} != manifest: "
                        f"{entry['instruction_text']!r}")
        except Exception as e:  # noqa: BLE001
            record = {
                "goal_idx": goal_idx,
                "outcome": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
                "steps": [],
                "reward": 0.0,
                "reward_info": {},
                "purchased_asin": None,
            }
            print(f"  task {goal_idx}: ERROR {type(e).__name__}: {e}")

        record = {**base, **record, "elapsed_s": round(time.time() - t0, 2)}
        if not args.fake_model:
            record["token_usage"] = model.usage

        with open(out_path, "w") as f:
            json.dump(record, f, indent=2)

        print(f"  task {goal_idx}: {record['outcome']} "
              f"reward={record.get('reward')} "
              f"steps={len(record.get('steps', []))} "
              f"({record['elapsed_s']}s) -> {out_path}")

    print("done.")


if __name__ == "__main__":
    main()
