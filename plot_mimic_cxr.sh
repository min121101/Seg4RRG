#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python main_plot.py --dataset_name mimic_cxr --save_dir results/mimic_cxr "$@"
