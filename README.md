#  Crop Image Classification — End-to-End PyTorch + Streamlit

**[Live app on Streamlit Community Cloud →](https://crop-image-classification-5znotpjes5ttyxgutjnyx4.streamlit.app/)**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crop-image-classification-5znotpjes5ttyxgutjnyx4.streamlit.app/)

An end-to-end data-science project that classifies **30 agricultural crop types** from
images using **PyTorch transfer learning**, served through a **Streamlit** app.

```
Agricultural-crops/ (829 images, 30 classes)
        │
        ▼
src/data ──► src/models ──► src/training ──► artifacts/best_model.pth
   split.json      build_model()    trainer        (checkpoint contract)
        │                                            │
        ▼                                            ▼
src/evaluation ──► artifacts/reports/      src/inference/predictor.py
   metrics + plots                              CropClassifier
                                                       │
                                                       ▼
                                            app/streamlit_app.py  
                                            packaging/ (desktop launcher)
```

## Quickstart

```bash
cd "/home/abdel/Desktop/Crop Image Classification "

# 1. Environment (already created as .venv during setup)
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

# 2. Train the model (CPU-friendly, ~minutes)
.venv/bin/python scripts/train.py --arch resnet18 --epochs 20

# 3. Evaluate on the held-out test split
.venv/bin/python scripts/evaluate.py

# 4. Launch the app
.venv/bin/streamlit run app/streamlit_app.py
# or as a desktop window:
.venv/bin/python packaging/launch_desktop.py
```

## Results

Trained 20 epochs on CPU (~30 min), seed 42, stratified 70/15/15 split
(580 train / 124 val / 121 test images). Full reports: `artifacts/reports/`.

| Metric | Value |
|---|---|
| **Test accuracy** | **83.47%** (101/121) |
| **Test macro-F1** | **0.8315** |
| Val accuracy / macro-F1 | 83.33% / 0.8318 |
| Backbone | resnet18 (ImageNet pretrained, 2-stage fine-tune) |
| Input size | 224×224 (ImageNet normalization) |
| Training time | 1823 s (~30 min) on CPU (torch 2.15.0+cpu) |

Val and test scores are nearly identical (83.3% vs 83.5%) — the model generalizes
without a visible overfitting gap. 8 of 30 classes reached a perfect 1.0 F1
(wheat, rice, coconut, lemon, cucumber, jowar, pineapple, soyabean);
the weakest classes (tea 0.57, tomato 0.60) have only 3–5 test samples each,
so their scores carry wide uncertainty.

**Reports generated** (`artifacts/reports/`): `classification_report.json`,
`test_report.json`, `confusion_matrix.png`, `training_curves.png`,
`per_class_f1.png`.

## Project layout

```
config.py               # single source of truth: paths, hyperparams, checkpoint schema
Agricultural-crops/     # dataset: 30 class folders, 829 images
src/
  data/                 # dataset, transforms, stratified split (split.json)
  models/               # build_model(): resnet18 | mobilenet_v3_small | efficientnet_b0
  training/             # two-stage fine-tune, early stopping, checkpointing
  evaluation/           # metrics, confusion matrix, curves, per-class F1
  inference/            # CropClassifier: checkpoint → predictions
scripts/
  train.py              # end-to-end training CLI
  evaluate.py           # test-set evaluation CLI
app/
  streamlit_app.py      #  Classify |  Batch |  Model Card
packaging/
  launch_desktop.py     # desktop launcher (streamlit + webview/browser)
  README.md             # desktop distribution decision record
docs/adr/               # architecture decision records
tests/                  # pytest suite (synthetic fixtures)
artifacts/              # generated: best_model.pth, split.json, reports/, logs/
```

## Interface contracts

Defined in [`config.py`](config.py):

- **Checkpoint** (`artifacts/best_model.pth`): `model_state_dict`, `arch`, `num_classes`,
  `class_names`, `image_size`, `normalize`, `metrics`, `trained_at`, `torch_version`, `seed`.
- **Prediction** (from `CropClassifier.predict`): `predicted_class`, `confidence`,
  `low_confidence`, `top_k[{class, confidence}]`.
- **Eval/inference transform**: `Resize((224,224)) → ToTensor → Normalize(ImageNet stats)`.

## Responsible use

This model classifies **crop type only** — it is **not** a plant-disease diagnosis tool and
not agronomic advice. The dataset (~829 web images) has lighting/geography bias;
low-confidence predictions are flagged for human review. See the app's **Model Card** tab.

## Architecture decisions

- [ADR-0001: Transfer learning instead of training from scratch](docs/adr/0001-transfer-learning-instead-of-training-from-scratch.md)
- [ADR-0002: Project layout and checkpoint contract](docs/adr/0002-project-layout-and-checkpoint-contract.md)
- [ADR-0003: Streamlit delivery and desktop packaging](docs/adr/0003-streamlit-delivery-and-desktop-packaging.md)
