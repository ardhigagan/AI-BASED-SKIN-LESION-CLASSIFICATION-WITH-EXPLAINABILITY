# AI-Based Skin Lesion Classification with Explainability

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-torchvision-EE4C2C?logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react&logoColor=black)
![Flask](https://img.shields.io/badge/Backend-Flask-000000?logo=flask&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-HAM10000-blue)

A deep learning system that classifies dermoscopic images into seven skin lesion types and explains each prediction with Grad-CAM heatmaps. It is built as a **first-opinion screening aid**, with melanoma recall as the priority metric.

> **Disclaimer:** This tool is for educational and research purposes only. It is not a medical device and is not a substitute for professional medical diagnosis.

## Overview

Skin cancer is common and melanoma is the most dangerous form, but specialists are scarce and many lesion types look alike. This project compares three pretrained CNNs on HAM10000 and wraps the best one in a web application that returns the predicted class, per-class confidence scores and a Grad-CAM explanation.

**Targets:** accuracy of at least 85% and melanoma recall of at least 80%. Both were met by the selected model.

## Highlights

- **Seven-class classification:** AK, BCC, BKL, DF, MEL, NV and VASC.
- **Three-step preprocessing:** hair removal, white-streak removal and CLAHE contrast enhancement.
- **Transfer learning comparison:** ResNet50, EfficientNet-B0 and DenseNet121 across 20 configurations with block-based fine-tuning.
- **Explainability:** Grad-CAM heatmaps and overlays for every prediction.
- **Web application:** React frontend and Flask backend with confidence scores, lesion information and disclaimers.

## Pipeline

```
Dermoscopic image
   -> Preprocessing (hair removal, white-streak removal, CLAHE)
   -> Resize to 224x224 + ImageNet normalisation
   -> CNN classifier (7 classes)
   -> Prediction + confidence scores
   -> Grad-CAM heatmap
```

## Dataset

[HAM10000](https://doi.org/10.1038/sdata.2018.161) dermoscopic images, split 70:30 into training and test sets.

| Class | Description | Training images |
| --- | --- | --- |
| AK | Actinic keratosis | 981 |
| BCC | Basal cell carcinoma | 1,080 |
| BKL | Benign keratosis-like lesion | 1,536 |
| DF | Dermatofibroma | 390 |
| MEL | Melanoma | 1,554 |
| NV | Melanocytic nevus | 4,693 |
| VASC | Vascular lesion | 495 |
| **Total** | | **10,729** |

Minority classes were augmented offline (flips and rotations of 45, 90 and 270 degrees) on the training set only. The test set contains 336 melanoma images.

## Methodology

**Models.** ResNet50, EfficientNet-B0 and DenseNet121, initialised with ImageNet weights, with the output layer replaced by a seven-class layer.

**Training strategy.**

1. Frozen-backbone baseline (cross-entropy).
2. Frozen backbone with class-weighted cross-entropy.
3. Progressive fine-tuning of the last N blocks with class-weighted loss.

| Architecture | Fine-tuning blocks | Configurations |
| --- | --- | --- |
| ResNet50 | 4 residual stages | 5 |
| EfficientNet-B0 | 9 feature-extractor groups | 10 |
| DenseNet121 | 4 dense-block groups | 5 |

**Settings.** Adam optimiser, batch size 32. Learning rate 1e-3 for frozen runs (10 epochs) and 1e-4 for fine-tuning (up to 30 epochs) with ReduceLROnPlateau. The checkpoint with the highest melanoma recall was kept. Training ran on a Google Colab T4 GPU.

## Results

Selected results on the test set (all 20 configurations were evaluated):

| Model | Accuracy | Melanoma recall |
| --- | --- | --- |
| **DenseNet121, last 2 blocks (selected)** | **88.51%** | **83.33%** |
| EfficientNet-B0, last 4 blocks | 87.62% | 84.52% |
| ResNet50, last 4 blocks | 85.56% | 83.93% |
| ResNet50, last 3 blocks (highest recall) | 79.22% | 87.80% |

Fine-tuning gave the largest gain: accuracy rose from 62-68% for frozen backbones to 79-89%, and unfreezing more blocks did not always help.

**Note on evaluation.** No separate validation set was used, so checkpoints and the final model were chosen on the test set. Reported scores are likely somewhat optimistic and should be confirmed on independent data.

## Explainability

Grad-CAM (via `pytorch-grad-cam`) highlights the regions that most influenced a prediction. Heatmaps are approximate and do not give exact lesion boundaries, and a confident prediction can still be wrong.

## Tech Stack

| Area | Tools |
| --- | --- |
| Deep learning | PyTorch, torchvision |
| Image processing | OpenCV, NumPy |
| Data and evaluation | pandas, scikit-learn, matplotlib |
| Explainability | pytorch-grad-cam |
| Application | React (frontend), Flask (backend) |

## Getting Started

```bash
git clone <repo-url>
cd <repo-name>
```

Set up the Python environment and install the dependencies, then start the Flask backend and the React frontend as described in each folder. Replace the placeholders above with your repository details.

## Future Work

- Ensembling, test-time augmentation and melanoma threshold tuning.
- Evaluation on a large independent dataset with a separate validation set.
- Systematic review of Grad-CAM failure cases (hair, rulers, image borders).
- Multi-input models using age, sex and body site, and risk-level grouping of classes.

## Team

Kanak Bahara, Anshuman Dev, Ardhi Gagan, Ashutosh Kumar, Sukriti Raj and Debopriyo Lahiri.

**Guide:** Abhijit Deuri, School of Computer Engineering, KIIT Deemed to be University, Bhubaneswar.

## Acknowledgements

Thanks to the contributors of the HAM10000 dataset and to the School of Computer Engineering, KIIT, for computational resources.
