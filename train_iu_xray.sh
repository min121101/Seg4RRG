#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python main_train.py --dataset_name iu_xray --save_dir results/iu_xray --epochs 60 --mask_dir data/iu_xray/masks "$@"
