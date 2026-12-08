"""Plot per-token visual cross-attention for generated radiology reports."""
from modules.settings import experiment_args
from modules.tester import load_for_inference


def main():
    args = experiment_args("plot")
    load_for_inference(args).plot()


if __name__ == "__main__":
    main()
