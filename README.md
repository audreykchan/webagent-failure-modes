# How do LLM web agents fail?

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-21-ED8B00?logo=openjdk&logoColor=white)
![Model](https://img.shields.io/badge/Model-GPT--4o-412991)
[![WebShop](https://img.shields.io/badge/Environment-WebShop-2ea44f)](https://arxiv.org/abs/2207.01206)

We run an LLM as a shopping agent, log every step, and study where and why it fails.

```mermaid
flowchart LR
    T[Shopping instruction] --> A[LLM agent]
    A -->|"search[...] / click[...]"| E[WebShop text env]
    E -->|page text| A
    E --> R[Decomposed reward]
    A --> L[Trajectory log]
    R --> L
    L --> N[Failure analysis]
```

## Overview

Bots made [over 57% of webpage requests](https://searchengineland.com/cloudflare-bots-webpage-requests-479608) seen by Cloudflare in June 2026, with AI agents a major driver of the growth. As agents start shopping for people, we need to know when they buy the wrong thing.

We build on [WebShop](https://arxiv.org/abs/2207.01206) (Princeton, NeurIPS 2022), a simulated store built from real Amazon listings, and ask how accuracy changes with:

1. the number of required product attributes,
2. the number of required clicks,
3. how ambiguous the request is.

It is meant for teams that want to test multi-step e-commerce agents offline and see *why* a task failed, not just that it did.

## Results

On 39 tasks not used during development (GPT-4o, 15-step limit):

| Agent | Full success | Mean reward | Hit step limit |
|---|---|---|---|
| Baseline | 35.9% | 0.57 | 23.1% |
| v2 (verify before buying) | **53.8%** | **0.78** | **0%** |

![Outcomes on the 39 held-out tasks](analysis/outputs/fig_appendix_holdout_39.png)

The findings below are exploratory: they use all 52 tasks, including development tasks, with a 30-step limit.

### More required clicks, lower success

With the v2 agent, success fell from 82% at 2 clicks (no options to select) to 59% at 3 and 50% at 4.

![Success and trajectory length by required clicks](analysis/outputs/fig3_q2_clicks_and_horizon.png)

### Options are the most common failure

A missed or wrong option, such as size or color, caused 10 of v2's 20 failures.

![Failure types by agent](analysis/outputs/fig5_q4_failure_taxonomy.png)

### Attributes: no clear effect

The baseline got worse with more attributes, but the trend is not significant and v2 does not show it. Only 2 tasks need 3 or more.

![Reward by number of required attributes](analysis/outputs/fig2_q1_accuracy_vs_attributes.png)

### Ambiguity: no clear effect

Low and medium ambiguity scored similarly. Only 2 tasks are highly ambiguous.

![Reward by ambiguity level](analysis/outputs/fig4_q3_accuracy_vs_ambiguity.png)

More charts and tables are in [`analysis/`](analysis/).

## Technical decisions

- **Text environment.** Separates agent reasoning errors from page rendering problems.
- **Decomposed reward.** We log product type, attribute, option and price scores separately, so each failure has a cause.
- **Step limit and invalid-action logging.** WebShop has no step limit and silently ignores invalid actions.
- **Reproducibility.** Seed, model snapshot and temperature are fixed in [`agent/config.json`](agent/config.json). Seeds matter because they change the prices written into instructions.
- **Held-out evaluation.** Agent changes were developed on 13 tasks and compared on the other 39.
- **Ambiguity as a variable.** An LLM labels each requirement as clear, underspecified or subjective ([`prompt_pipeline/`](prompt_pipeline/)).
- **Honest environment fixes.** A WebShop bug hid some selected options from the agent. We [patch it at runtime](agent/env_fixes.py) behind a logged flag and leave the original code untouched.

## Setup

Requires Python 3.9, Java (WebShop specifies 11, we used 21) and an OpenAI API key.

```bash
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Build the search index once:

```bash
cd search_engine && python -m pyserini.index.lucene --collection JsonCollection --input resources --index indexes --generator DefaultLuceneDocumentGenerator --threads 1 --storePositions --storeDocvectors --storeRaw && cd ..
```

Check the setup without an API key:

```bash
python -m agent.run_harness --runner me --run-id smoke-local --fake-model --count 1
```

Then add `OPENAI_API_KEY=...` to `.env` and run one real task (this costs money):

```bash
python -m agent.run_harness --runner me --run-id test --agent v2 --count 1
```

See [`agent/README.md`](agent/README.md) for all options.

## Limitations

- Small scale: 52 tasks, one model, one run per task.
- Few tasks need 3 or more attributes.
- We use a 10,000-product catalog from an [unofficial mirror](https://huggingface.co/datasets/YWZBrandon/webshop-data) without official checksums, so scores are not comparable to published WebShop results.
- WebShop's fuzzy matching can be lenient.

## Citation

`web_agent_site/` is adapted from [princeton-nlp/WebShop](https://github.com/princeton-nlp/WebShop) (MIT).

```bibtex
@inproceedings{yao2022webshop,
  title     = {WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents},
  author    = {Yao, Shunyu and Chen, Howard and Yang, John and Narasimhan, Karthik},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022},
  url       = {https://arxiv.org/abs/2207.01206}
}
```
