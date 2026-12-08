<!-- starter-top:start -->
# Shift the Window Start Each Epoch, and 16 Epochs Cost Like 10

**Paper starter** · Training data: repeated text, tokens per parameter · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** When training repeats data for several epochs, how many extra useful epochs does cutting the repeated text at a new window start each epoch buy, compared with repeating identical windows?

**Result:** A new window cut each epoch buys little below 4 epochs and more the more the text repeats: at 16 epochs over 1M training tokens it costs what 10.0-10.5 epochs of identical windows cost.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/window-shift-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/window-shift-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/window-shift-conf-starter
cd window-shift-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each runs on a laptop CPU with `testbed/train.py`. Shared flags for the window-64 setting:
`--d 40 --layers 2 --heads 2 --seq 64 --batch 8 --steps 246 --eval_tokens 8192` (126k training tokens). Sweep `--lr` 1.4x apart around the values in `runs/summary.json`.

**Does the gain keep growing with size?** Run the 1M-token setting at width 96 and 128 (`--layers 3 --seq 128 --batch 16 --steps 488`, `--unique_tokens 62464`, `--repeat_shift 0` and `1`). Pass bar: epochs gained at 16 epochs above 6.0 at width 128.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Shift the Window Start Each Epoch, and 16 Epochs Cost Like 10".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
A small-scale research setup for one paper. When a model reads the same text many times, cutting the text into training windows at a new starting point each epoch makes the repeats hurt less, and the saving grows with the number of epochs.

## Main result

- At 16 epochs over 1M training tokens, a new window cut each epoch costs what 10.0-10.5 epochs of identical windows cost (0.18M and 0.29M parameters). Below 4 epochs it buys at most 0.6 epochs.
- Two alternating cuts give the same gain as a new random cut every epoch.
- Windows of 32, 64 and 128 tokens give the same gain.
- In the smallest setting, tuned weight decay closes the same gap, and the two do not add up.
- 495 runs (337 reused, 158 new), 0.13M-0.29M parameters, each point at its best learning rate. No GPU check.

| Path | What it is |
|---|---|
| `PAPER.pdf` | The paper: two-column ICML preprint, ready for arXiv. Source `PAPER.md`; arXiv upload package `paper-conf/arxiv-source.tar.gz`. |
| `direction/` | The question and findings (`DIRECTION.md`), closest papers and the gap (`LITERATURE.md`), open questions (`IDEAS.md`). |
| `baselines/` | 5 published methods for repeated data and their scores on this test. |
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices and Adam on embeddings, norms and head. Repetition flags: `--unique_tokens` (how much text), `--repeat_shift 0/1/2` (same windows, new cut each epoch, two alternating cuts), `--wd`. |
| `runs/` | `reused/rows.jsonl` (337 runs from the repeated-data learning-rate starter), `new.jsonl` (158 new runs), `grids/` (what was run), `summary.json` (best loss per cell and epochs gained). |
| `analysis/` | `shift_analysis.py` (summary and both figures), `run_grid.py`, `check_repro.py`. |
| `figs/` | Paper figures. |
| `grid.jsonl`, `reproduce.sh` | The main protocol: 12 runs of about 2 s each on a laptop CPU. |

## Quick start

```bash
pip install -r requirements-train.txt
./reproduce.sh                          # builds data/fineweb_v1024 on first run, then 12 runs, each checked against its expected loss
python3 analysis/shift_analysis.py      # runs/summary.json, figs/fig1_main.png, figs/fig2_control.png
python3 testbed/train.py --data data/fineweb_v1024 --d 40 --layers 2 --heads 2 --seq 64 --batch 8 --steps 246 \
  --unique_tokens 15744 --repeat_shift 1 --lr 0.003138 --eval_tokens 8192 --tag shift8
```

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"   # PAPER.md -> PAPER.pdf + paper-conf/arxiv-source.tar.gz
```

Contact: vukrosic1@gmail.com, Discord: jensen404.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
