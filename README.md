# ♻️ Garbage Classification using ResNet50 (Deep Learning)

## 📌 Project Overview

This project focuses on building an intelligent **Garbage Classification System** using Deep Learning to automatically categorize waste into multiple classes. The system helps improve waste segregation and supports sustainable environmental practices.

The model is built using **Transfer Learning with ResNet50**, enabling high performance even with limited data.

---

## 🧠 Problem Statement

Manual waste segregation is inefficient and error-prone. This project aims to automate the classification of garbage into categories such as plastic, paper, metal, glass, etc., using image data.

---

### 📊 Dataset Split

The dataset is programmatically divided into:

* 🟢 Train: 70%
* 🟡 Validation: 15%
* 🔵 Test: 15%

---

## ⚙️ Data Preprocessing

* Image resizing to **224 × 224**
* Data augmentation:

  * Rotation
  * Zoom
  * Horizontal flipping
* Preprocessing using **ResNet50 preprocessing function**

---

## 🏗️ Model Architecture

* 📌 Base Model: **ResNet50 (pretrained on ImageNet)**
* 🔒 Frozen base layers (initial training phase)
* ➕ Custom classification head:

  * Global Average Pooling
  * Dense layers
  * Dropout for regularization

---

## 🧪 Training Configuration

* 📦 Batch Size: 32
* 🔁 Epochs: 30
* 🎯 Loss Function: Categorical Crossentropy
* ⚡ Optimizer: Adam

### 🔄 Callbacks Used

* EarlyStopping (prevents overfitting)
* ReduceLROnPlateau (adaptive learning rate)
* ModelCheckpoint (save best model)

---

## 📊 Evaluation Metrics

* Accuracy
* Confusion Matrix
* Classification Report

---

## 📈 Results

* Achieved strong validation performance using transfer learning
* Reduced overfitting using augmentation and callbacks
* Model generalizes well across 12+ waste categories

---

## 🌍 Applications

* Smart waste segregation systems
* Recycling automation
* Environmental monitoring
* AI-powered smart bins

---

## 👨‍💻 Author

**Nithin Jacob**
Aspiring AI/ML Engineer 🤖 | Passionate about solving real-world problems using AI

