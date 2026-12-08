# Research direction

- Question (one sentence): When training repeats data for several epochs, how many extra useful epochs does cutting the repeated text at a new window start each epoch buy, compared with repeating identical windows?
- One-sentence result: A new window cut each epoch buys little below 4 epochs and more the more the text repeats: at 16 epochs over 1M training tokens it costs what 10.0-10.5 epochs of identical windows cost.
- Findings (numbers, runs, how they were checked):
  - 495 runs (337 reused from repeated-data-lr-starter, 158 new), 5 settings, 0.13M-0.29M parameters, each point at its best learning rate (`runs/summary.json`, `analysis/shift_analysis.py`).
  - Epochs gained: at most 0.6 at 2-4 epochs; 2.0-2.3 at 8 epochs and 5.5-6.0 at 16 epochs over 1M tokens; 1.9-2.2 at 12 epochs and 3.4 at 16 epochs over 126k tokens.
  - Window length 32, 64 or 128 tokens: same gain within 0.3 epochs (126k tokens, 0.13M parameters).
  - Control: two alternating cuts (offset 0 and half a window) give the same gain as a new random cut every epoch (6.9 vs 6.9 epochs at 8, 10.3 vs 10.1 at 12).
  - Baseline: tuned Muon weight decay (30) gives identical windows the same loss as a new cut (5.482 vs 5.473 at 8 epochs, 5.690 vs 5.689 at 12); together at most 0.014 better (126k tokens only).
  - `./reproduce.sh` reruns 12 cells and matched 12/12 to 0.0000.
- Who it is for (one sentence): anyone who trains on a fixed corpus that has to be repeated and wants a free data-loader change before tuning regularization.
- What is not shown yet: models above 0.3M parameters and runs above 1M tokens; which of size, depth or token count makes the gain grow; weight decay at 1M tokens; dropout, token noise and tokenization variants on this testbed; no GPU check.
