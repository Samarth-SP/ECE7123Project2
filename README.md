# ECE-GY 7123 Project 2: LoRA + GRPO for Arithmetic Reasoning

Adapt Qwen2.5-0.5B-Instruct with LoRA (<= 1M trainable parameters) and GRPO so that it answers integer arithmetic questions.
Scoring is exact match on Kaggle, using a single greedy completion of at most 128 new tokens.

## Contents

```
proj.ipynb    full pipeline: base eval, supplied GRPO baseline, SFT warm start, SFT -> GRPO, variation, plots, submission
run.py        sft / grpo / predict commands (extends the course starter baseline.py; CUDA or Apple-silicon MPS)
reward.py     course starter answer parser, reward, and prompt (unchanged)
runs/         per-run adapters, logs, predictions (only runs/final/ is tracked)
```

## Method

1. **SFT warm start**: LoRA is trained on the 1,800 training questions. Each target is a step-by-step trace built from the question, one operation per line, followed by `FINAL:`. Every target is checked against its provided label.
2. **GRPO**: training continues on the same adapter with TRL's `GRPOTrainer`, using the starter reward (1.0 correct / 0.1 well-formatted but wrong / 0).

## Setup

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv torch -r requirements.txt matplotlib pandas ipykernel
```

Put the competition CSVs (`train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`) in `data/`.

## Reproducing

Run `proj.ipynb` top to bottom. Every stage is a `run.py` subprocess; runs whose output already exists are skipped.
Individual commands:

```bash
python run.py sft     --output runs/sft_qv_r8 --targets q_proj,v_proj --rank 8
python run.py grpo    --init runs/sft_qv_r8/adapter --output runs/sft_grpo --num-gen 8 --max-len 128
python run.py predict --adapter runs/sft_grpo/adapter --data data/test.csv --output submission.csv
```

Starter code (`reward.py`, and `baseline.py`, which `run.py` extends) is from the ECE-GY 7123 Fall 2026 Project 2 starter kit.
The SFT loop is adapted from my HW3. `run.py` and `proj.ipynb` were written with Claude Code.
