"""Shared arguments for the R2GenCMN-style experiment entry points."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch


def experiment_args(action):
    parser = argparse.ArgumentParser(description=f"Seg4RRG {action}")
    parser.add_argument("--image_dir", "--images", dest="images")
    parser.add_argument("--ann_path", "--annotations", dest="ann_path")
    parser.add_argument("--dataset_name", "--dataset-name", choices=("iu_xray", "mimic_cxr"))
    parser.add_argument("--mask_dir", "--masks", dest="masks")
    parser.add_argument("--embeddings")
    parser.add_argument("--probabilities")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=4)
    parser.add_argument("--num_workers", "--workers", dest="workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7580)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--checkpoint", "--load", dest="checkpoint")
    if action == "train":
        parser.add_argument("--epochs", type=int, default=1)
        parser.add_argument("--max_seq_length", "--max-length", dest="max_length", type=int, default=60)
        parser.add_argument("--threshold", type=int, default=3)
        parser.add_argument("--image_size", "--image-size", type=int, default=224)
        parser.add_argument("--visual_weights", "--visual-weights")
        parser.add_argument("--momentum", type=float, default=0.9)
        parser.add_argument("--small", action="store_true")
        parser.set_defaults(optim="Adam", adam_betas=(0.9, 0.999), adam_eps=1e-8,
                            weight_decay=0.0, amsgrad=False)
    else:
        parser.add_argument("--split", choices=("val", "test"), default="test")
        if action == "test":
            parser.add_argument("--output")
            parser.add_argument("--scores", help="Optional JSON for R2GenCMN text metrics")
            parser.add_argument("--segmentation_scores", "--segmentation-scores")
        else:
            parser.add_argument("--limit", type=int, default=10, help="Maximum number of studies to plot")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Expected positive batch_size and nonnegative num_workers")
    if action == "train" and (args.epochs < 1 or args.image_size < 32):
        parser.error("Expected epochs >= 1 and image_size >= 32")
    if action == "plot" and args.limit < 1:
        parser.error("Expected a positive plot limit")
    if args.checkpoint is None:
        directory = args.save_dir or str(Path("results") / (args.dataset_name or "iu_xray"))
        args.checkpoint = str(Path(directory) / "model_best.pth")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    return args


def dataset_paths(args):
    root = Path("data") / args.dataset_name
    args.images = args.images or str(root / "images")
    args.ann_path = args.ann_path or str(root / "annotation.json")
    args.save_dir = args.save_dir or str(Path("results") / args.dataset_name)
