#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python main_test.py --dataset_name mimic_cxr --save_dir results/mimic_cxr --scores results/mimic_cxr/scores.json "$@"
