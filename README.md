# 🧵 Fashion-MNIST CNN Classifier
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Status](https://img.shields.io/badge/Build-Passing-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-FashionMNIST-lightgrey)

A professional-grade Convolutional Neural Network (CNN) built using TensorFlow/Keras to classify Fashion-MNIST clothing images.
This repository demonstrates clean ML code structure, reproducible training, and a high-accuracy deep learning workflow suitable for academic and production use.

---

## 🌟 Features
- Automatic dataset loading (Fashion-MNIST from TensorFlow)
- Fully reproducible CNN architecture
- Clean preprocessing pipeline (normalization + reshaping)
- Train / validation / test evaluation
- Extendable model structure
- Industry-standard project layout
- MIT open-source license

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install tensorflow numpy matplotlib
```

### 2. Train the Model
```bash
python fashion_cnn.py
```

### 3. Expected Output
- Model summary
- Training accuracy/loss
- Evaluation accuracy on test set

---

## 🧠 Model Architecture (High-Level)
```
Input (28×28×1)
    ↓
Conv2D (32 filters, 3×3) + ReLU
    ↓
MaxPooling2D
    ↓
Conv2D (64 filters, 3×3) + ReLU
    ↓
MaxPooling2D
    ↓
Flatten
    ↓
Dense (128) + ReLU
    ↓
Dense (10) + Softmax (classification)
```

---

## 👗 Fashion-MNIST Label Index
0 – T-shirt/top  
1 – Trouser  
2 – Pullover  
3 – Dress  
4 – Coat  
5 – Sandal  
6 – Shirt  
7 – Sneaker  
8 – Bag  
9 – Ankle boot  

---

## 📈 Model Performance

Typical results after training:

- Training accuracy: 90%–93%
- Test accuracy: 88%–91%
- Performance may vary depending on CPU/GPU.

---

## 🧩 Core Training Code (from fashion_cnn.py)
```python
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
```

---
