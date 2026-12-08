# Seg4RRG

Seg4RRG generates radiology reports from chest X-rays. A segmentation network (the *Segmentor*) supplies anatomical features to the visual encoder. A symptom graph supplies clinical features to the report decoder. On IU-Xray, the decoder uses both frontal and lateral views, while segmentation operates on the frontal view alone.

[![Seg4RRG architecture showing the Segmentor, visual encoder, symptom graph, and report decoder](docs/figures/seg4rrg_model_v2.png)](docs/figures/seg4rrg_model_v2.pdf)

## Setup

Install the Python dependencies from the repository root. The METEOR scorer also requires Java on the system path.

```shell
pip install -r requirement.txt
```

## Input data

Place `annotation.json` and `images/` under `data/iu_xray/` or `data/mimic_cxr/`. The annotation file has three splits (`train`, `val`, and `test`). Each record contains a study `id`, an ordered list of image paths in `image_path`, and the reference `report`. Use `--ann_path`, `--image_dir`, or `--mask_dir` to override the default locations.

| Dataset | Images used for report generation | Reference masks used for training and segmentation evaluation |
| --- | --- | --- |
| IU-Xray | Supply the frontal image first and the lateral image second. The frontal view passes through the Segmentor and visual encoder. The lateral view passes through the shared visual encoder. The decoder receives tokens from both. | Supply masks for the frontal view as `<mask_dir>/<study_id>.npy` or the four legacy files under `<study_id>/0_mask/`. |
| MIMIC-CXR | The loader selects the first image in the study record and passes it through the Segmentor and visual encoder. | Supply masks for the selected image, including when it is a lateral view. Use `<mask_dir>/<image_stem>.npy` or set `mask_key` in the record. |

The four mask channels are bone, lung, heart, and mediastinum, in that order. Report generation requires symptom probabilities for the input study or image, including new cases. The repository includes the shared symptom embeddings and the IU-Xray probability file. For MIMIC-CXR, provide the per-image probability file locally under the dataset access agreement. The file layout and path overrides are described in the [feature guide](data/kiut/README.md).

## Training

```shell
python main_train.py --dataset_name iu_xray --mask_dir data/iu_xray/masks --save_dir results/iu_xray --epochs 60
python main_train.py --dataset_name mimic_cxr --mask_dir data/mimic_cxr/masks --save_dir results/mimic_cxr --epochs 30
```

The default Segmentor uses ResNet-50, and the visual encoder uses ResNet-101. Use `--visual_weights` to initialize the visual encoder from local torchvision weights, or `--small` for a smaller debugging model. The dataset scripts also accept extra arguments, for example `bash train_iu_xray.sh --device cuda --batch_size 8`.

The training objective weights report generation by 0.6 and segmentation by 0.4. The segmentation objective gives equal weight to binary cross-entropy and the pixel imbalance loss. The latter averages foreground overlap across the four anatomical channels, with smoothing of 0.1 and zero contribution from channels with empty reference masks. The false-negative and false-positive penalties start at 0.5 each and track the relative soft error counts with an exponential moving average (default momentum 0.9). Validation uses the current penalties without updating them.

## Inference and evaluation

**Checkpoint availability.** This release contains training and inference code. To run the examples below, supply a full Seg4RRG checkpoint for the selected dataset. Training writes `<save_dir>/model_best.pth` when the joint validation loss improves. The checkpoint stores the model parameters, configuration, and report vocabulary. Use the same training annotation vocabulary at inference.

```shell
python main_test.py --dataset_name iu_xray --load results/iu_xray/model_best.pth --save_dir results/iu_xray --scores results/iu_xray/scores.json
python main_plot.py --dataset_name mimic_cxr --load results/mimic_cxr/model_best.pth --save_dir results/mimic_cxr --limit 5
```

- **Report generation.** Greedy decoding produces `test_reports.jsonl` in the output directory. The optional `--scores` file records BLEU-1 through BLEU-4, METEOR, and ROUGE-L.
- **Segmentation.** Add `--mask_dir data/iu_xray/masks --segmentation_scores results/iu_xray/dice.json` to the IU-Xray test command to evaluate the masks. Predictions are thresholded at 0.5. Dice is calculated per class from pixel counts pooled across the evaluation set, then averaged equally across the four classes (mDice). A class with empty predictions and references across the entire set receives a score of 1.
- **Clinical labels.** Export the paired reports with the command below. After labeling both sets with CheXbert, pass the CSV files to `compute_ce.py` using `--reference-labels` and `--prediction-labels`. The script computes micro- and macro-averaged precision, recall, and F1 across 14 labels. Negative, uncertain, and unmentioned labels are encoded as zero.
- **Visualization.** `main_plot.py` overlays the final visual cross-attention for generated tokens on the input images under `<save_dir>/attentions/`. For IU-Xray, the plots display the frontal and lateral views side by side.

```shell
python compute_ce.py --reports results/iu_xray/test_reports.jsonl --output results/iu_xray/metrics.json --export-label-inputs results/iu_xray/chexbert
```

## Code layout

| Path | Contents |
| --- | --- |
| `models/models.py` | Seg4RRG model assembly and dataset-specific image encoding |
| `modules/visual_extractor.py` | Anatomical Segmentor and shared visual encoder |
| `modules/prior_knowledge.py` | Symptom graph and knowledge distillation attention |
| `modules/base_cmn.py`, `modules/report_decoder.py` | Cross-modal memory and report generation |
| `modules/datasets.py`, `modules/dataloaders.py` | Study records, views, masks, symptom features, and batching |
| `modules/loss.py`, `modules/trainer.py` | Training objectives and checkpoint selection |
| `modules/tester.py`, `modules/metrics.py`, `pycocoevalcap/` | Inference, visualization, and evaluation |

Run the unit tests with `python -m unittest discover -s tests -v`.

See the [project license](LICENSE) and the [report scorer license](pycocoevalcap/license.txt).
