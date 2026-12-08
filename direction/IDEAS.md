# Open questions

Each runs on a laptop CPU with `testbed/train.py`. Shared flags for the window-64 setting:
`--d 40 --layers 2 --heads 2 --seq 64 --batch 8 --steps 246 --eval_tokens 8192` (126k training tokens). Sweep `--lr` 1.4x apart around the values in `runs/summary.json`.

1. **Does the gain keep growing with size?** Run the 1M-token setting at width 96 and 128 (`--layers 3 --seq 128 --batch 16 --steps 488`, `--unique_tokens 62464`, `--repeat_shift 0` and `1`). Pass bar: epochs gained at 16 epochs above 6.0 at width 128.
2. **Size or token count?** Hold width 40 and raise only `--steps` to 984 (504k tokens) at 8 and 16 epochs. If the gain rises to 5 epochs at 16, token count drives it, not model size.
3. **Weight decay at 1M tokens.** Sweep `--wd 0,10,30,100` with both cut modes at width 64, 16 epochs. If new cuts plus weight decay beat the best of either by more than 0.05 nats, the two add up at larger scale.
4. **Two cuts at 1M tokens.** Add `--repeat_shift 2` at width 64, 16 epochs. If two cuts fall short of a new cut every epoch there, the number of distinct cuts starts to matter once memorization is larger.
5. **Token noise and dropout on the same test.** Add a random-token replacement rate (Chen et al. 2026) and attention/MLP dropout (Xue et al. 2023) to `testbed/train.py`, then score them at 8 and 12 epochs against `runs/summary.json`. Pass bar: either beats a new cut by 0.02 nats.
6. **Muennighoff's decay constant.** Fit the effective-data form of Muennighoff et al. (2023) to both cut modes and report R* for each. Pass bar: R* with new cuts at least 1.5x R* with identical windows at 1M tokens.
7. **Learning rate.** New cuts raise the best learning rate (sister starter). Check whether keeping the identical-window best lr loses most of the gain: rerun the new-cut cells at the same-window best lr.
