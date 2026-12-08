#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python main_test.py --dataset_name iu_xray --save_dir results/iu_xray --scores results/iu_xray/scores.json "$@"
