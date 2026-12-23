# LGCR · LLM-Guided Collaborative Reasoning

In LGCR, a large language model plans a math task and judges the result. Four student agents extract constraints, propose two solutions and locate errors. Error-aware process direct preference optimization (EP-DPO) uses the error labels to weight individual reasoning steps.

This project reimplements Chapter 4. [PD-CoTD](https://github.com/gameking2159/PD-CoTD) covers single-model distillation.

**Scope.** The CPU demo checks the training objectives on two toy questions. Reproducing the thesis scores requires the original teacher traces, checkpoints and evaluation scripts, which are unavailable.

## 1. Set up the working directory

Run all commands from the folder containing `train.py`.

| File | Purpose |
| --- | --- |
| `lgcr.py` | Runs the six roles and records each prompt and response |
| `train.py` | Trains one role at a time with SFT, DPO or EP-DPO |
| `pairs.jsonl` | Two verified examples for the CPU check |
| `requirements.txt` | GPU training dependencies |
| `LGCR-datasets.zip` | Download scripts for the public benchmarks |

If you have `LGCR.zip`, extract it separately. Copy any missing `.py`, `.jsonl` and `.txt` files from `王喆想法/github/LGCR/` next to this README. Leave `LGCR-datasets.zip` here too.

## 2. Run a CPU check

Use Python 3.12 in a fresh environment. This example trains a byte-level bigram model.

```bash
python -m pip install numpy==2.3.5
python train.py cpu pairs.jsonl ep toy
```

The final two losses should be approximately `0.693147` and `0.692836`. The script saves `toy-sft.npy` after supervised fine-tuning and `toy.npy` after EP-DPO. Use a different output prefix for each run.

## 3. Download the benchmarks

Skip the first command if `datasets/get_datasets.py` already exists.

```bash
python -m zipfile -e LGCR-datasets.zip .
python -m pip install -r datasets/requirements.txt
python datasets/get_datasets.py lgcr --out data
```

| Selection | Datasets |
| --- | --- |
| `lgcr` | GSM8K, MATH, AQuA-RAT and Date Understanding |
| `pd` | GSM8K, SVAMP, ASDiv, MultiArith, CommonsenseQA and StrategyQA |
| `all` | All nine datasets, with GSM8K downloaded once |

Each folder under `data/` contains JSONL files and a `manifest.json` with source URLs, record counts and SHA-256 hashes. Date Understanding uses `all.jsonl`. Reserve evaluation questions before generating training traces.

## 4. Collect role-specific training examples

Call `lgcr.solve(question, ask)` with your own `ask(role, prompt)` function that returns a string. The return value is `(answer, log)`. Each `log[role]` contains the prompt and response for that role.

| Role | Responsibility |
| --- | --- |
| Plan | Select a strategy and define the task |
| Extract | Identify quantities, constraints and the goal |
| Solve | Generate the main solution |
| Alternative | Read the main solution and try another method |
| Verify | Check both paths against the question and locate errors |
| Judge | Select or correct the final answer |

Keep Plan and Judge fixed. Check each response before using it as a training target. Raw benchmarks need teacher responses and error labels before training.

Use one JSONL file per solver. Each row is `[prompt, chosen, rejected, tags]`. Both paths answer the same prompt and end with a final answer.

```json
["2+3?",["2+3=5","5"],["2+3=6","6"],["2"]]
```

The fourth field contains one tag string per rejected reasoning step, excluding the final answer. Use `""` for a clean step and `"23"` for two errors on one step. For an omission, tag the first affected step.

| Tag | Error | Severity |
| --- | --- | --- |
| 0 | Semantic misunderstanding | 1.0 |
| 1 | Missing step | 0.9 |
| 2 | Calculation | 0.8 |
| 3 | Symbol | 0.7 |
| 4 | Coherence | 0.5 |

For Extract and Verify, use `[prompt, [verified_output], [], []]` with `sft`.

## 5. Train with QLoRA

Use a separate Linux environment with a BF16-capable CUDA GPU. Replace `pairs.jsonl` with your role-specific training file for a real run.

```bash
python -m pip install -r requirements.txt
python train.py Qwen/Qwen2.5-Math-7B-Instruct pairs.jsonl ep run
```

- `sft` trains on chosen responses. Solver weights are 0.6 for reasoning and 0.4 for the answer.
- `dpo` adds a preference pass with unit weights.
- `ep` weights each rejected step by `1 + min(1, sum of distinct error severities)`. Chosen responses and final answers retain unit weight.

Each preference run first trains SFT, then caches reference scores before updating the policy. The example saves adapters in `run-sft/` and `run/`. Defaults are one pass per stage, batch size 1, seed 42 and beta 0.1.
