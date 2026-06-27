# crack_detection
# Crack Detection Model Training & Edge Deployment

This repository provides an automated pipeline for training, evaluating, and deploying deep learning models to classify concrete surfaces into two categories: **Base** (intact surface) and **Crack** (damaged surface).

The project evaluates multiple convolutional neural network architectures to find the optimal balance between classification performance and model size. **MobileNetV2** is selected as the candidate architecture for resource-constrained environments and is deployed on an edge simulator using **EdgeSimPy**.

---

## Overview

* **Task**: Binary image classification (Base vs. Crack).
* **Framework**: PyTorch & Torchvision.
* **Target Models**: ResNet18, ResNet50, GoogLeNet, MobileNetV2, MobileNetV3 (Small & Large).
* **Deployment Target**: Edge simulation via EdgeSimPy (specifically utilizing the optimized MobileNetV2 architecture).

---

## Dataset

The model utilizes the **3000 Image Data for Crack Detection** dataset available on Kaggle.

* **Total Images**: 3,000 images.
* **Classes**: `Base` and `Crack`.
* **Data Split**: 80% Training (2,400 images), 20% Validation (600 images).
* **Preprocessing**: Images are resized to 224x224 pixels and normalized using standard ImageNet mean and standard deviation values.

---

## Installation & Setup

### Prerequisites

Ensure you have Python 3.10+ installed along with the required dependencies:

```bash
pip install torch torchvision torchaudio scikit-learn numpy pandas pillow kagglehub

```

### Downloading the Dataset

The training pipeline uses `kagglehub` to fetch the dataset automatically. Alternatively, you can download it manually and place it in the working directory:

```text
3000-imagedata-for-crack-detection/
└── 3000_ImageData/
    ├── Base/
    └── Crack/

```

---

## Model Training & Evaluation

The execution script runs an end-to-end benchmark across six pre-trained architectures using transfer learning:

```bash
# Run the training loop inside the Jupyter Notebook or export to script
python train_all_fixed.py

```

### Training Details

* **Optimizer**: Stochastic Gradient Descent (SGD) with a momentum of `0.9` and L2 regularization (`weight_decay=0.005`).
* **Learning Rate**: Initial rate of `1e-4`, adjusted using a step learning rate scheduler (`StepLR`) every 5 epochs.
* **Metrics Tracked**: Loss, Accuracy, Precision, Recall, and Macro F1-Score.
* **Model Checkpointing**: The best-performing weights based on the validation F1-score are saved automatically in the `models/` directory.

---


## Evaluation Summary

Upon completion of the training cycle, the metrics are compiled and exported to `model_evaluation_summary.csv`. The pipeline tracks performance and footprint size to guide edge suitability:

| Model | Accuracy | Precision | Recall | F1-Score | File Size (MB) |
| --- | --- | --- | --- | --- | --- |
| **ResNet18** | 0.9217 | 0.9460 | 0.8777 | 0.9027 | 42.71 MB |
| **ResNet50** | 0.9400 | 0.9552 | 0.9081 | 0.9271 | 89.99 MB |
| **GoogLeNet** | 0.8633 | 0.9091 | 0.7870 | 0.8186 | 21.54 MB |
| **MobileNetV2** | **0.9167** | **0.9251** | **0.8811** | **0.8988** | **8.73 MB** |
| **MobileNetV3 Small** | 0.8767 | 0.8920 | 0.8208 | 0.8448 | 5.93 MB |
| **MobileNetV3 Large** | 0.8917 | 0.9010 | 0.8459 | 0.8664 | 16.24 MB |

---

## Edge Simulator Deployment (EdgeSimPy)

While deeper models like ResNet50 yield the highest overall classification metrics, their substantial computational complexity and memory footprint make them less suitable for deployment in strict edge environments.

### Why MobileNetV2?

**MobileNetV2** is chosen as the deployment candidate due to its exceptional efficiency. It achieves an F1-score of `0.8988` (less than 3% shy of ResNet50) while compressing the storage requirement down to just **8.73 MB**—a reduction of over 90% compared to ResNet50. This striking balance of high accuracy and small footprint makes it ideal for resource-constrained hardware such as drone systems, edge gateways, or IoT field cameras inspecting concrete infrastructure.

### Deployment in EdgeSimPy

The trained and serialized `mobilenet_v2_best.pth` model parameters are integrated into the **EdgeSimPy** framework to simulate real-world edge execution behaviors.

* **Simulation Scope**: Evaluating network latency, edge node CPU/memory utilization, and energy consumption under varying, dynamic inference request loads.
* **Offloading Strategies**: Testing localized processing directly on edge devices versus partial or full offloading policies to cloud servers under shifting network bandwidth conditions and power constraints.
