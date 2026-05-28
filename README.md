# PBF-EB Defect Detection

A reproducible, two-model defect detection pipeline for **Powder Bed Fusion -
Electron Beam (PBF-EB)** reconstructed images. The project trains and compares
a one-stage detector (**YOLO**) and a two-stage detector (**Faster R-CNN**) on
the same annotated export, using **consistent class definitions**,
**modality-aware dataset auditing**, and **standardised evaluation artifacts**
across both model families.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-009688.svg)](https://docs.ultralytics.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-Google%20Drive-4285F4.svg?logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1zwwB6Gr6JMQwG8SZkbcAGk3SVGSoHWW9/view?usp=sharing)

---

## Table of contents

- [Highlights](#highlights)
- [Results](#results)
  - [Sample predictions](#sample-predictions)
  - [Quantitative evaluation](#quantitative-evaluation)
- [Project layout](#project-layout)
- [Installation](#installation)
- [Dataset layout](#dataset-layout)
- [Quick start](#quick-start)
- [Detailed workflow](#detailed-workflow)
  - [1. Audit the dataset](#1-audit-the-dataset)
  - [2. Train YOLO](#2-train-yolo)
  - [3. Train Faster R-CNN](#3-train-faster-r-cnn)
  - [4. Bayesian hyperparameter search](#4-bayesian-hyperparameter-search-faster-r-cnn)
  - [5. Regenerate training charts](#5-regenerate-training-charts)
- [Configuration files](#configuration-files)
- [Design decisions](#design-decisions)
- [Outputs and reports](#outputs-and-reports)
- [Suggested first runs](#suggested-first-runs)
- [Thesis / write-up notes](#thesis--write-up-notes)
- [License](#license)

---

## Highlights

- **Two detector families on the same dataset.** Run YOLO and Faster R-CNN
  through nearly identical CLIs, then compare them with comparable plots and
  metric tables.
- **Strict class handling.** The COCO loader filters to the two real target
  classes (`pore`, `swelling`) and remaps them to contiguous label IDs that
  TorchVision Faster R-CNN expects, while keeping the original COCO IDs
  available for COCOeval.
- **Modality-aware audit.** A dedicated dataset auditor reports class counts
  per split, leakage at both the image-name and physical-layer level, and the
  bias between modalities (`sum` vs topology reconstructions).
- **Reproducible training.** Seeds are set across Python, NumPy, and PyTorch.
  Each run dumps a resolved-config JSON, an epoch-level CSV, separate training
  charts, and best/last checkpoints.
- **Standardised evaluation artifacts.** Both YOLO and Faster R-CNN produce
  precision / recall / F1 curves, a confusion matrix (raw + normalised), and a
  metrics JSON file.
- **Bayesian hyperparameter search** for Faster R-CNN using a small
  Gaussian-process optimiser with Expected Improvement.
- **Conservative augmentation.** Augmentation defaults are intentionally mild
  because the images are physically meaningful reconstructions rather than
  natural photographs.

## Results

The reference YOLO baseline trained with this pipeline reaches the following
metrics on the held-out **test** split (full numbers in
[`result/yolo/evaluation/test_metrics.json`](result/yolo/evaluation/test_metrics.json)):

| Metric            | Value     |
| ----------------- | --------: |
| `mAP@0.5`         | **0.845** |
| `mAP@0.5:0.95`    | **0.587** |
| `Precision`       | **0.868** |
| `Recall`          | **0.763** |

Per-class average precision at IoU = 0.5: `pore = 0.792`, `swelling = 0.898`.

### Sample predictions

Predictions below were generated with `scripts/predict_yolo.py` on the
unmodified test set at the default confidence threshold of 0.50.  Red boxes
denote **`pore`** detections, blue boxes denote **`swelling`** detections.
Numbers next to a box are the confidence score.

<table>
  <tr>
    <td align="center">
      <a href="result/yolo/yolo_predictions/predictions/ABC-capture-20260209-182038-106_sum_png.rf.13fcb285553d57cb8ae22ffc7b0d4a23.png">
        <img src="result/yolo/yolo_predictions/predictions/ABC-capture-20260209-182038-106_sum_png.rf.13fcb285553d57cb8ae22ffc7b0d4a23.png" width="380" alt="Multiple pore detections on diamond specimens (sum modality)">
      </a><br/>
      <sub><b>Multiple pores</b> on diamond specimens (<code>sum</code> modality).</sub>
    </td>
    <td align="center">
      <a href="result/yolo/yolo_predictions/predictions/ABC-capture-20260213-145525-462_topo02_13_png.rf.54b0b10c40e42d294f2ea81fff8984de.png">
        <img src="result/yolo/yolo_predictions/predictions/ABC-capture-20260213-145525-462_topo02_13_png.rf.54b0b10c40e42d294f2ea81fff8984de.png" width="380" alt="Cluster of swelling detections on a round specimen (topology modality)">
      </a><br/>
      <sub><b>Cluster of swelling</b> on a round specimen (<code>topo02_13</code> modality).</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="result/yolo/yolo_predictions/predictions/ABC-capture-20260213-210934-943_sum_png.rf.461355c52d873c1cc62ce628847c7853.png">
        <img src="result/yolo/yolo_predictions/predictions/ABC-capture-20260213-210934-943_sum_png.rf.461355c52d873c1cc62ce628847c7853.png" width="380" alt="Single pore detection on round specimen (sum modality)">
      </a><br/>
      <sub><b>Pore detection</b> on a round specimen (<code>sum</code> modality).</sub>
    </td>
    <td align="center">
      <a href="result/yolo/yolo_predictions/predictions/ABC-capture-20260209-211631-942_topo01_23_png.rf.5a0305ced5ec132eaaeb1dd4720259dd.png">
        <img src="result/yolo/yolo_predictions/predictions/ABC-capture-20260209-211631-942_topo01_23_png.rf.5a0305ced5ec132eaaeb1dd4720259dd.png" width="380" alt="Swelling detection on diamond specimens (topology modality)">
      </a><br/>
      <sub><b>Swelling detection</b> on diamond specimens (<code>topo01_23</code> modality).</sub>
    </td>
  </tr>
</table>

> The full set of test predictions is available under
> [`result/yolo/yolo_predictions/predictions/`](result/yolo/yolo_predictions/predictions).

### Quantitative evaluation

<table>
  <tr>
    <td align="center">
      <a href="result/yolo/evaluation/BoxPR_curve.png">
        <img src="result/yolo/evaluation/BoxPR_curve.png" width="380" alt="Precision-recall curve on the test split">
      </a><br/>
      <sub><b>Precision-recall curve</b> on the test split (per-class plus aggregate).</sub>
    </td>
    <td align="center">
      <a href="result/yolo/evaluation/confusion_matrix_normalized.png">
        <img src="result/yolo/evaluation/confusion_matrix_normalized.png" width="380" alt="Normalised confusion matrix on the test split">
      </a><br/>
      <sub><b>Normalised confusion matrix</b> on the test split.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <a href="result/yolo/training/pbfeb_yolo/training_charts/validation_metrics.png">
        <img src="result/yolo/training/pbfeb_yolo/training_charts/validation_metrics.png" width="780" alt="Validation metrics over the YOLO training run">
      </a><br/>
      <sub><b>Validation Precision / Recall / mAP50 / mAP50-95</b> across the YOLO training run.</sub>
    </td>
  </tr>
</table>

## Project layout

```text
pbfeb-defect-detection/
├── configs/
│   ├── fasterrcnn.yaml          # Default Faster R-CNN training config.
│   ├── fasterrcnn_opt.yaml      # Faster R-CNN config + Bayesian search space.
│   └── yolo.yaml                # Default YOLO training config.
├── scripts/
│   ├── audit_dataset.py         # COCO dataset audit (splits / classes / modality / leakage).
│   ├── train_yolo.py            # Train YOLO via Ultralytics.
│   ├── validate_yolo.py         # YOLO validation on a chosen split.
│   ├── predict_yolo.py          # YOLO inference + overlay images.
│   ├── train_fasterrcnn.py      # Train Faster R-CNN with checkpointing & charts.
│   ├── evaluate_fasterrcnn.py   # Evaluate a Faster R-CNN checkpoint on a split.
│   ├── predict_fasterrcnn.py    # Faster R-CNN inference + overlay images.
│   ├── tune_fasterrcnn_bayes.py # Bayesian hyperparameter optimisation.
│   └── visualize_training.py    # Recreate training charts from a CSV history.
├── src/
│   └── pbfeb_defect_detection/
│       ├── __init__.py
│       ├── constants.py         # Shared constants (class names, modality tokens, colors).
│       ├── utils.py             # IO + path / seed helpers.
│       ├── coco_dataset.py      # COCO PyTorch dataset with safe class remapping.
│       ├── fasterrcnn_model.py  # Faster R-CNN builder (V2 with V1 fallback).
│       ├── fasterrcnn_engine.py # Train / eval loops, COCO metrics, plots.
│       └── visualization.py     # Prediction overlays, curves, training charts.
├── result/                      # Reference runs (kept under version control).
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

## Installation

The project targets **Python 3.9+** and is tested on Windows, Linux, and macOS.
PyTorch / TorchVision must be installed first from the official wheel index
that matches your CUDA or CPU setup.

```bash
# 1. Create and activate a virtual environment.
python -m venv .venv
source .venv/bin/activate            # Linux / macOS
# .venv\Scripts\Activate.ps1         # Windows PowerShell

# 2. Upgrade pip.
pip install --upgrade pip

# 3. Install PyTorch / TorchVision for your hardware.
#    See https://pytorch.org/get-started/locally/ and pick the right index URL.
#    Example (CPU only):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#    Example (CUDA 12.1):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. Install the remaining project dependencies.
pip install -r requirements.txt

# 5. (Optional) Install the local package in editable mode for development.
pip install -e .
```

> **Tip.** If you only want to run the YOLO scripts, the PyTorch install in
> step 3 is still required because `ultralytics` depends on it.

## Dataset layout

> **Download the dataset:**
> [Image Dataset.zip on Google Drive](https://drive.google.com/file/d/1V1HY3RmfeQimHNnG6YvT8X6kNhSa9jB_/view?usp=sharing)
>
> The archive contains the YOLO and COCO Roboflow exports used throughout this
> project. Unzip it next to (or anywhere outside) the repository and point the
> CLI flags ``--data-yaml`` and ``--coco-root`` at the resulting folders.

The scripts expect two dataset roots (typically Roboflow exports):

```text
pbfeb_yolo/
└── data.yaml                          # Ultralytics-compatible YOLO data file.

pbfeb_coco/
├── train/
│   ├── <image>.jpg
│   └── _annotations.coco.json
├── valid/
│   ├── <image>.jpg
│   └── _annotations.coco.json
└── test/
    ├── <image>.jpg
    └── _annotations.coco.json
```

The COCO export typically contains three categories (`defect`, `pore`,
`swelling`) but only `pore` and `swelling` are used as training targets.
The dataset loader transparently filters the rest and remaps IDs:

| Contiguous label | Class name |
| ---------------: | ---------- |
| 0                | background |
| 1                | pore       |
| 2                | swelling   |

## Quick start

```bash
# 1. Audit the dataset first (writes a markdown report).
python scripts/audit_dataset.py \
  --coco-root /path/to/pbfeb_coco \
  --output reports/dataset_audit.md

# 2. Train YOLO.
python scripts/train_yolo.py \
  --data-yaml /path/to/pbfeb_yolo/data.yaml \
  --config configs/yolo.yaml \
  --output-dir result/yolo

# 3. Train Faster R-CNN.
python scripts/train_fasterrcnn.py \
  --coco-root /path/to/pbfeb_coco \
  --config configs/fasterrcnn.yaml \
  --output-dir result/fasterrcnn
```

## Detailed workflow

### 1. Audit the dataset

```bash
python scripts/audit_dataset.py \
  --coco-root /path/to/pbfeb_coco \
  --output reports/dataset_audit.md
```

The audit report covers:

- Per-split image / annotation counts.
- Per-class counts for `pore` and `swelling`.
- A class-by-modality table showing how often each class is annotated on each
  imaging modality (`sum`, `topo01_23`, `topo02_13`, `topo0_3`, `topo1_2`).
- Cross-split leakage checks at the exact-image-name and physical-layer level.

### 2. Train YOLO

```bash
python scripts/train_yolo.py \
  --data-yaml /path/to/pbfeb_yolo/data.yaml \
  --config configs/yolo.yaml \
  --output-dir result/yolo
```

Outputs (under `result/yolo/training/<project_name>/`):

- `weights/best.pt`, `weights/last.pt`
- `results.csv` (Ultralytics history)
- `training_charts/` with the same set of separate plots Faster R-CNN produces

Validate on the chosen split:

```bash
python scripts/validate_yolo.py \
  --model result/yolo/training/pbfeb_yolo/weights/best.pt \
  --data-yaml /path/to/pbfeb_yolo/data.yaml \
  --split test \
  --output-dir result/yolo
```

This writes the metrics JSON and the standard Ultralytics evaluation plots to
`result/yolo/evaluation/`.

Run prediction on a folder or single image:

```bash
python scripts/predict_yolo.py \
  --model result/yolo/training/pbfeb_yolo/weights/best.pt \
  --source /path/to/images_or_single_image \
  --output-dir result/yolo
```

Overlay PNGs are saved to `result/yolo/predictions/`.

### 3. Train Faster R-CNN

```bash
python scripts/train_fasterrcnn.py \
  --coco-root /path/to/pbfeb_coco \
  --config configs/fasterrcnn.yaml \
  --output-dir result/fasterrcnn
```

The Faster R-CNN training script supports YOLO-style optimizer choices
(`auto`, `SGD`, `Adam`, `AdamW`, `Adamax`, `NAdam`, `RAdam`, `RMSProp`,
`MuSGD`) and learning-rate schedulers (`step`, `linear`, `cosine`, `auto`,
`none`).

Outputs (under `result/fasterrcnn/training/`):

- `best_model.pth`, `last_model.pth`
- `training_history.csv`
- `training_charts/total_loss_train_vs_valid.png`,
  `validation_map_metrics.png`, learning-rate curve, etc.
- `test_metrics.json` and a `test_evaluation_plots/` folder

Evaluate any checkpoint on a chosen split:

```bash
python scripts/evaluate_fasterrcnn.py \
  --coco-root /path/to/pbfeb_coco \
  --checkpoint result/fasterrcnn/training/best_model.pth \
  --split test \
  --output-dir result/fasterrcnn
```

Run prediction on a folder or single image:

```bash
python scripts/predict_fasterrcnn.py \
  --checkpoint result/fasterrcnn/training/best_model.pth \
  --source /path/to/images_or_single_image \
  --output-dir result/fasterrcnn
```

### 4. Bayesian hyperparameter search (Faster R-CNN)

`configs/fasterrcnn_opt.yaml` extends the regular Faster R-CNN config with a
`bayes_optimization` section that defines the search space and the optimisation
budget.  The search uses a small Gaussian-process surrogate with Expected
Improvement on top of a random warm-up phase.

```bash
python scripts/tune_fasterrcnn_bayes.py \
  --coco-root /path/to/pbfeb_coco \
  --config configs/fasterrcnn_opt.yaml \
  --output-dir result/fasterrcnn_bayes
```

Per-trial artifacts (history CSV, charts, checkpoints, best config) and a
shared `trial_results.csv` / `optimization_progress.png` summary are written
under `result/fasterrcnn_bayes/bayes_search/`.

### 5. Regenerate training charts

If you already trained a model, recreate the charts later without retraining:

```bash
python scripts/visualize_training.py \
  --source result/fasterrcnn/training
```

You can also point `--source` directly at a CSV file such as
`training_history.csv` or `results.csv`.  The script auto-detects whether the
file came from Faster R-CNN or YOLO.

## Configuration files

| File                          | Purpose                                                   |
| ----------------------------- | --------------------------------------------------------- |
| `configs/yolo.yaml`           | Seed, training hyperparameters, augmentation for YOLO.    |
| `configs/fasterrcnn.yaml`     | Seed, training, augmentation, model settings for FRCNN.   |
| `configs/fasterrcnn_opt.yaml` | Same as above plus a `bayes_optimization` search space.   |

Each config file is heavily commented inline so that every key is
self-documenting.  Configs are loaded with `yaml.safe_load` and the resolved
config (including any CLI overrides) is dumped into the run folder as
`resolved_config.json` for traceability.

## Design decisions

### COCO class mapping
The COCO export contains the categories `defect`, `pore`, and `swelling`, but
the actual annotations only use `pore` and `swelling`.  `PbfEbCocoDataset`
filters to the expected classes and remaps them to contiguous TorchVision
labels (`1 -> pore`, `2 -> swelling`, `0 -> background`).

### Modality-aware audit
The audit script reports how often each class appears in each modality.  This
matters because the current dataset strongly couples:

- `pore` with `sum`
- `swelling` with topology images

The code trains on the exported dataset as-is, but the audit report makes the
bias visible so it can be discussed transparently.

### Conservative transforms
Aggressive color augmentation is intentionally avoided because the images are
signal-derived reconstructions, not natural-image photographs.  Minimal
spatial augmentation is supported (a horizontal flip on Faster R-CNN, the
standard YOLO knobs from Ultralytics), but defaults are set to 0 to start
from a faithful reproduction of the raw data.

### Reproducibility
- Seeds are set for Python, NumPy, and PyTorch (and CUDA when available).
- The resolved config is saved to every run folder.
- Training history is written to CSV after every epoch (so charts can always
  be reconstructed even if a run is interrupted).
- Best / last checkpoints are saved for both models.

### Weighted sampling
Because `pore` is the minority class on the current export, the Faster R-CNN
training script offers an optional image-level weighted sampler controlled by
`training.weighted_sampler` in the YAML config.

## Outputs and reports

Every run produces a self-contained folder under `--output-dir`:

```text
<output-dir>/
├── training/
│   ├── resolved_config.json
│   ├── training_history.csv
│   ├── training_time.json
│   ├── training_charts/*.png
│   ├── best_model.pth   (Faster R-CNN)
│   └── last_model.pth   (Faster R-CNN)
├── evaluation/
│   ├── <split>_metrics.json
│   ├── PR_curve.png / F1_curve.png / P_curve.png / R_curve.png
│   └── confusion_matrix.png / confusion_matrix_normalized.png
└── predictions/
    ├── prediction_time.json
    └── <image>.png      (overlay)
```

The exact files differ slightly between YOLO and Faster R-CNN, but the
locations and naming conventions are matched so the two model families can be
compared directly.

## Suggested first runs

**YOLO**

| Parameter | Value         |
| --------- | ------------- |
| `model`   | `yolo11s.pt`  |
| `imgsz`   | `512`         |
| `epochs`  | `100`         |
| `batch`   | `16`          |
| `patience`| `20`          |

**Faster R-CNN**

| Parameter             | Value     |
| --------------------- | --------- |
| pretrained backbone   | `true`    |
| `epochs`              | `40`      |
| `patience`            | `10`      |
| `batch_size`          | `4`       |
| `optimizer`           | `SGD`     |
| `scheduler`           | `cosine`  |
| `learning_rate`       | `0.005`   |
| `weighted_sampler`    | `true`    |

## License

This project is released under the [MIT License](LICENSE).
