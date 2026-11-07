# Deep-Shield

**Detecting AI-generated images — and keeping the detector honest under attack.**

Deep-Shield is an end-to-end synthetic-image detection pipeline. It fine-tunes a ResNet-18 to separate real photos from AI-generated ones, explains every prediction with Grad-CAM, stress-tests the model with adversarial and image-quality attacks, and then hardens it with adversarial training.

![Python](https://img.shields.io/badge/Python-3670A0?logo=python&logoColor=ffdd54) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

---

## Highlights

- **Transfer learning** — ImageNet-pretrained ResNet-18, full fine-tuning on GPU or head-only training on CPU
- **Explainability (XAI)** — Grad-CAM and Score-CAM heatmaps show *where* the model looks to call an image fake
- **Robustness testing** — FGSM adversarial attack, Gaussian blur, and frequency-domain attacks (a known deepfake weakness)
- **Adversarial training** — retrains on clean + FGSM-perturbed images so the detector resists attacks
- **Rich evaluation** — classification report, confusion matrix, ROC curve, confidence-drop graphs, and a Grad-CAM stability metric

## Pipeline

```
CIFAKE images (REAL / FAKE)
        │  balanced subset: 2,500 / class train, 1,000 / class test
        ▼
Augmentation (resize 224, flip, rotation) ──► ResNet-18 fine-tune
        │
        ├──► Evaluation (accuracy, F1, ROC, confusion matrix)
        ├──► Grad-CAM / Score-CAM explanations
        ├──► Attacks: FGSM · blur · frequency  ──► confidence drop, CAM stability
        └──► Adversarial training (clean + FGSM) ──► re-evaluate
```

## Results (baseline model, 2,000 held-out images)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Real | 0.91 | 0.69 | 0.79 |
| Fake | 0.75 | 0.93 | 0.83 |
| **Overall accuracy** | | | **0.81** |

Robustness results (FGSM / blur / frequency attacks) and the adversarially-trained model's evaluation are in `main.ipynb`.

## Repository

```
Deep-Shield/
├── main.ipynb                                          # Full pipeline: data → training → XAI → attacks → hardening
├── Deepfake Detection with Adversarial Robustness.pdf  # Project report
└── 3. Problem Statement.pdf
```

## Run it

1. Download the [CIFAKE dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) (folders `train/REAL`, `train/FAKE`, `test/REAL`, `test/FAKE`).
2. Install dependencies:
   ```bash
   pip install torch torchvision grad-cam scikit-learn seaborn matplotlib pandas pillow
   ```
3. Open `main.ipynb`, set `DATASET_PATH` to your dataset folder, and run all cells. A GPU is used automatically when available.
