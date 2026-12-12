"""Export WebShop task metadata and propose a stratified study sample."""

import argparse
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path

from agent.run_harness import ensure_java, load_config

ROOT = Path(__file__).resolve().parents[1]


def task_rows(goals):
    for goal_idx, goal in enumerate(goals):
        n_attributes = len(goal["attributes"])
        n_options = len(goal["goal_options"])
        yield {
            "goal_idx": goal_idx,
            "prompt_id": f"webshop:{goal_idx}",
            "asin": goal["asin"],
            "instruction_text": goal["instruction_text"],
            "price_upper": goal["price_upper"],
            "n_attributes": n_attributes,
            "attribute_bin": str(n_attributes) if n_attributes < 3 else "3+",
            "n_options": n_options,
            "min_clicks": n_options + 2,
        }


def stratum(row):
    return row["attribute_bin"], row["n_options"]


def stratified_sample(rows, count, seed):
    """Take one goal per active stratum per round, then shuffle run positions."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in rows:
        buckets[stratum(row)].append(row)

    active = deque()
    for key in sorted(buckets):
        bucket = buckets[key]
        rng.shuffle(bucket)
        active.append(bucket)

    chosen = []
    while len(chosen) < count:
        if len(active) > count - len(chosen):
            chosen.extend(bucket.pop() for bucket in rng.sample(
                list(active), count - len(chosen)
            ))
            break
        for _ in range(len(active)):
            bucket = active.popleft()
            chosen.append(bucket.pop())
            if bucket:
                active.append(bucket)

    rng.shuffle(chosen)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "agent/config.json")
    parser.add_argument("--count", type=int, default=52)
    parser.add_argument("--sample-seed", type=int, default=4212)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_java()
    from web_agent_site.envs import WebAgentTextEnv

    random.seed(cfg["seed"])
    env = WebAgentTextEnv(
        observation_mode=cfg["observation_mode"],
        human_goals=cfg["human_goals"],
        num_products=cfg["num_products"],
    )
    rows = list(task_rows(env.server.goals))
    if not 0 < args.count <= len(rows):
        parser.error(f"--count must be between 1 and {len(rows)}")

    args.out.mkdir(parents=True, exist_ok=False)
    selections = {
        "documented-tasks": rows[:args.count],
        "candidate-stratified-tasks": stratified_sample(
            rows, args.count, args.sample_seed
        ),
    }
    for name, selection in selections.items():
        with (args.out / f"{name}.json").open("x") as file:
            json.dump(selection, file, indent=2)
            file.write("\n")
    with (args.out / "strata.csv").open("x") as file:
        counts = [Counter(map(stratum, selection)) for selection in selections.values()]
        sampled, proposed = counts
        population = Counter(map(stratum, rows))
        file.write("attribute_bin,n_options,min_clicks,population,documented,candidate\n")
        for attribute_bin, n_options in sorted(population):
            key = attribute_bin, n_options
            file.write(
                f"{attribute_bin},{n_options},{n_options + 2},{population[key]},"
                f"{sampled[key]},{proposed[key]}\n"
            )


if __name__ == "__main__":
    main()
