"""Generate reports and optionally compute text and segmentation metrics."""
from pathlib import Path

from modules.settings import experiment_args
from modules.tester import load_for_inference


def main():
    args = experiment_args("test")
    tester = load_for_inference(args, require_masks=bool(args.segmentation_scores))
    args.output = args.output or str(Path(args.save_dir) / (args.split + "_reports.jsonl"))
    tester.test()


if __name__ == "__main__":
    main()
