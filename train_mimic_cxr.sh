#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python main_train.py --dataset_name mimic_cxr --save_dir results/mimic_cxr --epochs 30 --mask_dir data/mimic_cxr/masks "$@"
