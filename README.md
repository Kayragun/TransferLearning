# Transfer Learning — Flower Classification with EfficientNetB0

CMPE452 project implementing transfer learning on the TensorFlow Flowers dataset using EfficientNetB0.

## Overview

Classifies 5 flower species (daisy, dandelion, roses, sunflowers, tulips) using a pre-trained EfficientNetB0 backbone with a two-phase training strategy: feature extraction followed by fine-tuning.

## Files

| File | Description |
|------|-------------|
| `transfer_learning.ipynb` | Main notebook — full pipeline, ready to run on Colab |
| `transfer_learning_rehberi.md` | Technical guide on transfer learning concepts and workflow |

## Quick Start (Google Colab)

1. Upload `transfer_learning.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU → T4** (Runtime → Change runtime type)
3. Run all cells

No additional installs needed — `tensorflow-datasets` is pre-installed on Colab.

## Model Architecture

```
EfficientNetB0 (ImageNet weights, include_top=False)
    └── GlobalAveragePooling2D
    └── Dense(256, relu)
    └── Dropout(0.5)
    └── Dense(5, softmax)
```

## Training Strategy

| Phase | Epochs | Learning Rate | Base Model |
|-------|--------|---------------|------------|
| 1 — Feature Extraction | 10 | 1e-3 | Frozen |
| 2 — Fine-tuning | 5 | 1e-5 | Last 20 layers unfrozen |

## Dataset

[TensorFlow Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers) — 3,670 images, 5 classes, loaded automatically via `tensorflow_datasets`.
