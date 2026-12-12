# WebShop task sampling

From the repository root, with the harness environment and search index ready:

```bash
python -B -m sampling.sample_tasks --out sampling/exports
```

The script reads the goals from the live 10,000-product WebShop environment
using the seed and environment settings in `agent/config.json`. The default
count of 52 matches four slices of 13. It produces the following files.

- `documented-tasks.json` contains the original goal IDs 0–51 in run order.
  Use this file for prompt labeling or embeddings for the documented run.
- `candidate-stratified-tasks.json` proposes a sample for team review or a
  future run. It draws without replacement across attribute bins (1, 2, 3+)
  crossed with required option counts. Each eligible stratum contributes one
  task per round until its goals are exhausted. The script shuffles the sample
  before assigning run positions. If the team adopts this sample, use a new
  run ID so results from the two selections stay identifiable.
- `strata.csv` shows population and sample sizes for both selections. The
  higher-attribute cells are sparse. Show cell sizes with pooled results.
  Accuracy on the candidate is an estimate for that sample. A catalog-level
  estimate would require weighting the strata by their population shares.

Pass the appropriate JSON file to `prompt_pipeline.run_pipeline --prompts`
alongside its usual model options. The `webshop:<goal_idx>` prompt ID links the
exact runtime instruction to the trajectory. Ambiguity labels come from that
pipeline. The sampling script leaves them unset. The minimum click count is
the product click, the option clicks, and the purchase click. Search and
additional pagination are recorded by the harness.
