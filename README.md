# ECE-GY 7123 Project 2: LoRA SFT Warm Start + GRPO for Arithmetic Reasoning

## Contents

```
proj.ipynb       full pipeline with outputs: baselines, SFT + LoRA shape comparison, GRPO experiments, results, submission
run.py           sft / grpo / passrate / predict commands (extends the course starter baseline.py; CUDA or Apple-silicon MPS)
reward.py        starter answer parser, reward and prompt, plus partial_reward
runs/final/      final LoRA adapter (SFT -> GRPO), 549,888 trainable parameters
submission.csv   Kaggle test predictions from runs/final/adapter
report/          AAAI-format report (report.tex, report.pdf, figure, bibliography)
```

## Method

LoRA rank 1 on q/k/v/o/gate/up/down in all 24 layers (alpha 2, 549,888 trainable parameters).
SFT warm start: 2 epochs on step-by-step traces of the training questions.
GRPO: 300 steps on the 169 hard training questions the SFT model solves only sometimes (G=8, T=1.0, beta=0, lr 5e-5, starter reward).
Training takes about 22 minutes on an Apple M3 Max. See `report/report.pdf` for details.

## Results

Validation (300 questions):

| Method | All | Easy | Medium | Hard |
|---|---|---|---|---|
| Frozen base model | 46.0 | 95 | 40 | 3 |
| Supplied GRPO baseline | 48.0 | 97 | 44 | 3 |
| GRPO only (from base) | 54.0 | 100 | 57 | 5 |
| SFT only | 94.7 | 100 | 100 | 84 |
| **SFT + GRPO (final)** | **95.3** | **100** | **100** | **86** |

Public leaderboard (final model): 93.3%.

## Reproducing

1. Download the competition CSVs into `data/`:
   ```
   data/train.csv  data/validation.csv  data/test.csv  data/sample_submission.csv
   ```
2. Install the dependencies:
   ```bash
   uv venv -p 3.12 .venv
   uv pip install -p .venv torch -r requirements.txt matplotlib pandas ipykernel nbconvert
   ```
3. Run `proj.ipynb` top to bottom.
   - Each stage is a `run.py` subprocess, and stages whose output already exists in `runs/` are skipped.
   - The final model on its own (seed 42 throughout):
     ```bash
     ALL=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
     python run.py sft      --output runs/sft_all_r1 --targets $ALL --rank 1
     python run.py passrate --adapter runs/sft_all_r1/adapter --difficulty hard --output runs/passrate/sft_all_r1_hard.json
     python run.py grpo     --init runs/sft_all_r1/adapter --output runs/grpo_filtered --difficulty hard \
                            --mixed-only runs/passrate/sft_all_r1_hard.json --steps 300 --num-gen 8 --prompts 2 \
                            --max-len 128 --temp 1.0 --beta 0 --lr 5e-5
     ```

Exact inference used for the submission (one greedy completion per question, at most 128 new tokens, starter prompt and parser):

```bash
python run.py predict --adapter runs/final/adapter --data data/test.csv --output submission.csv
python run.py predict --adapter runs/final/adapter --data data/validation.csv --output runs/eval/final_validation.csv  # prints accuracy by difficulty
```

## Notes

- SFT targets are built from the training expressions: one operation per line, then `FINAL:`. Each target is checked against the provided label. No validation or test questions are trained on, and nothing outside the model computes answers at inference time.
- Starter code (`reward.py`, and `baseline.py`, which `run.py` extends) is from the ECE-GY 7123 Fall 2026 Project 2 starter kit. The SFT loop is adapted from my HW3.
