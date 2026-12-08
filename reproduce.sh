#!/bin/sh
# Main protocol: grid.jsonl (12 runs of about 2-5 s each on a laptop CPU): best-lr cells at 1, 4, 8 and 12 epochs over the same text, same windows vs a new window cut each epoch vs two cuts (window 64), and window 128 at 8 epochs.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
