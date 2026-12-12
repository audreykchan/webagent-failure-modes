#!/usr/bin/env python3
"""Per-task comparison of two runs, e.g.:
python analysis/compare_runs.py runs/run1/khalid runs/run2-v2/khalid
"""
import glob, json, os, sys

def load(d):
    out = {}
    for p in glob.glob(os.path.join(d, "task_*.json")):
        r = json.load(open(p))
        out[r["goal_idx"]] = r
    return out

def summary(rs):
    ok = [r for r in rs if r["outcome"] != "error"]
    n = len(ok) or 1
    return dict(n=len(ok),
                success=sum(r["reward"] == 1.0 for r in ok),
                mean_reward=round(sum(r["reward"] for r in ok) / n, 3),
                step_limit=sum(r["outcome"] == "step_limit" for r in ok),
                mean_steps=round(sum(len(r["steps"]) for r in ok) / n, 1))

a_dir, b_dir = sys.argv[1], sys.argv[2]
a, b = load(a_dir), load(b_dir)
ids = sorted(set(a) & set(b))
print(f"{'goal':>4}  {'A reward':>8} {'B reward':>8}  {'A out':<10} {'B out':<10} instruction")
for i in ids:
    ra, rb = a[i], b[i]
    mark = "+" if rb["reward"] > ra["reward"] else "-" if rb["reward"] < ra["reward"] else " "
    print(f"{i:>4}{mark} {ra['reward']:>8.3f} {rb['reward']:>8.3f}  {ra['outcome']:<10} {rb['outcome']:<10} {ra.get('instruction_text','')[:70]}")
print("A", a_dir, summary([a[i] for i in ids]))
print("B", b_dir, summary([b[i] for i in ids]))
