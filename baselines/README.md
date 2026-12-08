# Baselines: getting more from repeated text

Score on this pack's test: validation loss at 8 and 12 epochs over the same text (windows of 64 tokens, 0.13M parameters, 126k training tokens), each at its best learning rate. Lower is better. Fresh text (1 epoch) gives 4.767.

| # | Method or rule | Source | What it predicts | How to score it here | Score (8 / 12 epochs) |
|---|---|---|---|---|---|
| 1 | Same windows every epoch | Muennighoff et al. 2023 (arXiv:2305.16264) | Repeats lose value after about 4 epochs | `--repeat_shift 0` | 5.549 / 5.796 |
| 2 | Retune the learning rate for the epoch count | Baron et al. 2026 (arXiv:2610.37842) | Best lr changes with repetition | lr sweep per cell; every score in this table already uses it | included in every row |
| 3 | Heavy weight decay | Kim et al. 2025 (arXiv:2509.14786) | Weight decay about 30x larger makes repeats go further | `--repeat_shift 0 --wd 30` (swept 0-100) | 5.482 / 5.690 |
| 4 | Dropout | Xue et al. 2023 (arXiv:2305.13230) | Dropout reduces repetition damage | not in this testbed (open question 5) | not run |
| 5 | Token noise and tokenization variants | Chen et al. 2026 (arXiv:2606.16246); Cosma et al. 2026 (arXiv:2601.02867) | Changing the token sequence delays overfitting | not in this testbed (open question 5) | not run |
| | New cut each epoch (this starter) | `--repeat_shift 1` | | runs/summary.json | 5.473 / 5.689 |
| | New cut each epoch plus weight decay 10 | `--repeat_shift 1 --wd 10` | | runs/summary.json | 5.468 / 5.687 |
| | Two alternating cuts (control) | `--repeat_shift 2` | | runs/summary.json | 5.475 / 5.701 |
