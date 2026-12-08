"""Report and segmentation metrics. Run python compute_ce.py --help."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import torch


class MeanDice:
    """Macro-average the four foreground Dice coefficients over the selected split."""
    anatomy = ("bone", "lung", "heart", "mediastinum")

    def __init__(self):
        self.intersection = torch.zeros(4, dtype=torch.int64)
        self.volume = torch.zeros_like(self.intersection)
        self.count = 0

    @torch.no_grad()
    def update(self, logits, reference):
        if logits.shape != reference.shape or logits.ndim != 4 or logits.size(1) != 4:
            raise ValueError("Dice requires matching (batch, 4, height, width) tensors")
        pred, ref = logits.ge(0), reference.bool()
        axes = (0, 2, 3)
        self.intersection += (pred & ref).sum(axes).cpu()
        self.volume += pred.sum(axes).cpu() + ref.sum(axes).cpu()
        self.count += logits.size(0)

    def result(self):
        if self.count == 0:
            raise ValueError("Empty segmentation split")
        scores = torch.where(self.volume > 0, 2 * self.intersection.double() / self.volume, 1.)
        return dict(images=self.count, per_class_dice=dict(zip(self.anatomy, scores.tolist())),
                    mDice=scores.mean().item(), combined_foreground_pixels=self.volume.tolist())


def write_scores(path, scores):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def meteor_score(references, predictions):
    """Use the R2GenCMN METEOR 1.5 SCORE/EVAL protocol with deterministic cleanup."""
    directory = Path(__file__).resolve().parents[1] / "pycocoevalcap" / "meteor"
    cmd = ["java", "-Xmx2G", "-jar", "meteor-1.5.jar", "-", "-", "-stdio", "-l", "en", "-norm"]
    def line(text):
        return " ".join(text.replace("|||", "").splitlines()).replace("  ", " ")
    with subprocess.Popen(cmd, cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", bufsize=1) as process:
        def read():
            value = process.stdout.readline().strip()
            if not value:
                raise RuntimeError("METEOR returned no output. Check Java and meteor/data/paraphrase-en.gz.")
            return value
        try:
            stats = []
            for ref, pred in zip(references, predictions):
                process.stdin.write(f"SCORE ||| {line(ref)} ||| {line(pred)}\n")
                process.stdin.flush()
                stats.append(read())
            process.stdin.write("EVAL ||| " + " ||| ".join(stats) + "\n")
            process.stdin.flush()
            for _ in stats:
                float(read())
            return float(read())
        finally:
            process.kill()


def read_reports(path):
    with open(path, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len({row["study_id"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty JSONL with unique record IDs")
    if any("reference_decoded" not in row for row in rows):
        raise ValueError("Regenerate predictions to include token-decoded references for R2GenCMN evaluation")
    return rows


def report_scores(rows):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    refs = {i: [row["reference_decoded"]] for i, row in enumerate(rows)}
    preds = {i: [row["prediction"]] for i, row in enumerate(rows)}
    bleu, _ = Bleu(4).compute_score(refs, preds, verbose=0)
    rouge, _ = Rouge().compute_score(refs, preds)
    meteor = meteor_score([v[0] for v in refs.values()], [v[0] for v in preds.values()])
    return dict(**{f"BLEU_{i}": float(s) for i, s in enumerate(bleu, 1)}, ROUGE_L=float(rouge), METEOR=meteor)


# Order and names used by CheXbert save_preds.
FINDINGS = ("Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
            "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
            "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding")


def export_for_labeler(rows, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, field in (("predictions", "prediction"), ("references", "reference_decoded")):
        with (directory / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Report Impression"])
            writer.writerows([[row[field]] for row in rows])


def read_labels(path, expected):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not set(FINDINGS).issubset(fields) or "Report Impression" not in fields:
            raise ValueError(f"{path}: expected a CheXbert labeled_reports.csv")
        rows = list(reader)
    if len(rows) != len(expected):
        raise ValueError(f"{path}: label/report count mismatch")
    labels = []
    for index, (row, report) in enumerate(zip(rows, expected)):
        if row["Report Impression"] != report:
            raise ValueError(f"{path}: text mismatch in row {index + 1}")
        values = []
        for name in FINDINGS:
            raw = row[name].strip().lower()
            value = 0 if raw in ("", "nan") else float(raw)
            if value not in (-1, 0, 1):
                raise ValueError(f"{path}: invalid label {raw!r} for {name}")
            values.append(int(value == 1))
        labels.append(values)
    return np.asarray(labels)


def clinical_scores(rows, ref_file, pred_file):
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
    ref = read_labels(ref_file, [row["reference_decoded"] for row in rows])
    pred = read_labels(pred_file, [row["prediction"] for row in rows])
    scores = {name + "_" + average.upper(): float(function(ref, pred, average=average, zero_division=0))
            for average in ("macro", "micro")
            for name, function in (("PRECISION", precision_score), ("RECALL", recall_score), ("F1", f1_score))}
    auc_values = []
    for column, finding in enumerate(FINDINGS):
        value = None
        if np.unique(ref[:, column]).size == 2:
            value = float(roc_auc_score(ref[:, column], pred[:, column]))
        scores["AUCROC_" + finding] = value
        auc_values.append(value)
    scores["AVG_AUCROC"] = float(np.mean(auc_values)) if None not in auc_values else None
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--export-label-inputs")
    parser.add_argument("--reference-labels")
    parser.add_argument("--prediction-labels")
    args = parser.parse_args()
    if bool(args.reference_labels) != bool(args.prediction_labels):
        parser.error("Provide both labeled CSV files")
    rows = read_reports(args.reports)
    if args.export_label_inputs:
        export_for_labeler(rows, args.export_label_inputs)
    scores = report_scores(rows)
    if args.reference_labels:
        scores.update(clinical_scores(rows, args.reference_labels, args.prediction_labels))
    write_scores(args.output, scores)
    print(json.dumps(scores, ensure_ascii=False))


if __name__ == "__main__":
    main()
