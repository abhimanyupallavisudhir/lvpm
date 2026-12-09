# GRPO essay arena (essays-plan §5, fifth result)

- `train/<reward>-s0/`: per-step metrics (`steps.jsonl`), trainer log (`log_history.json`), run config, and every
  report sampled during training with its latent, oracle and judge scores and the reader's P(yes) matrix
  (`completions.jsonl.gz`). From the Modal volume `lvpm-grpo-runs` (LoRA checkpoints stay there).
- `eval/<run>-<step>.json`: reports written by each checkpoint (and `base-0`, the untrained writer; `truth`, the
  true theory of each world) for held-out worlds 0..7, with every evaluation (`experiments/arena_rl_eval.py`).
- `summary.md`: change from the untrained writer per run and step (`experiments/arena_rl_report.py`).
- `pilot/`: the 2-step pilot of 2026-10-31.
