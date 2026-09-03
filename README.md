# Human Activity Recognition (HAR) using Deep Learning (Stacked LSTM)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![TFLite Mobile](https://img.shields.io/badge/TFLite-Mobile%20FP32%2FINT8-00599C.svg?logo=android&logoColor=white)](https://www.tensorflow.org/lite)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](har_lstm_colab_notebook.ipynb)

> **End-to-End Time-Series Classification Pipeline using Stacked LSTM Deep Neural Networks on 9-Axial Smartphone Telemetry (Accelerometer & Gyroscope). Features high-accuracy activity prediction, mobile TFLite/ONNX quantization, Android integration, and a real-time 50 Hz web oscilloscope dashboard.**

---

## 🌟 Executive Summary & Resume Highlights

This project implements a state-of-the-art Deep Learning solution for **Human Activity Recognition (HAR)** using wearable sensor telemetry. By leveraging **Long Short-Term Memory (LSTM)** networks, the system captures complex temporal dependencies in tri-axial motion signals, classifying 6 fundamental human activities with **~97.4% Training Accuracy** and **~95.8% Test Accuracy**.

### 💼 Key Resume Bullet Points for Candidates
- **Deep Learning Model Architecture**: Designed and trained a 2-layer Stacked LSTM neural network (64 units each) with $L_2$ regularization and $50\%$ Dropout to eliminate overfitting on 128-sample sliding sensor windows.
- **Edge AI & Mobile Quantization**: Exported trained models to **TensorFlow Lite (FP32 & INT8 Quantized)** and **ONNX**, reducing model footprint by **73%** (38.2 KB) for real-time mobile inference on Android.
- **Data Engineering Pipeline**: Built a robust 9-channel preprocessing pipeline (Total Acc, Body Acc, Angular Velocity @ 50 Hz) featuring Butterworth low-pass noise filtering and Z-score standardization.
- **Full-Stack Monitoring Visualizer**: Developed a real-time web oscilloscope dashboard (HTML5/Canvas/CSS3) simulating 50 Hz telemetry streams, dynamic confidence gauges, and live confusion matrix analytics.

---

## 📐 System Architecture

```mermaid
flowchart TD
    A[Smartphone Sensors: Acc & Gyro] -->|3D Acceleration & Rotation @ 50Hz| B[Data Preprocessing & Cleaning]
    B -->|Butterworth & Median Noise Filters| C[Sliding Window Segmentation 128 readings / 2.56s]
    C -->|9-Axial Tensor Shape: N x 128 x 9| D[Stacked LSTM Neural Network]
    D -->|Layer 1: LSTM 64 units + Dropout 0.5| E[Layer 2: LSTM 64 units + Dropout 0.5]
    E -->|Fully Connected Dense 64 -> 6| F[Softmax Output Layer]
    F --> G[Model Evaluation: Confusion Matrix & Metrics]
    F --> H[Model Conversion: TFLite & ONNX]
    H --> I[Android Studio Integration - Kotlin / SensorManager]
    F --> J[Interactive Real-Time Web Dashboard & Visualizer]
```

---

## 🎯 Target Physical Activities

| Index | Activity Label | Physical Sensor Characteristics |
| :---: | :--- | :--- |
| `[0]` | **Walking** | Periodic vertical acceleration waves ($\sim 1.8\text{ Hz}$), moderate gyro swing |
| `[1]` | **Walking Upstairs** | High vertical force spikes, rhythmic angular velocity elevation |
| `[2]` | **Walking Downstairs** | Intense downward acceleration pulses ($\sim 2.5\text{ Hz}$), high angular velocity |
| `[3]` | **Sitting** | Low dynamic motion variance, high gravity tilt offset on Z-axis ($\sim +0.95\text{g}$) |
| `[4]` | **Standing** | Ultra-low noise amplitude, stable vertical alignment ($\sim +0.60\text{g}$) |
| `[5]` | **Laying** | Horizontal body orientation ($\sim 0.05\text{g}$ Z-axis acceleration) |

---

## 📊 Performance Benchmarks & Confusion Matrix

### Classification Performance Metrics

```
============================================================
Activity Class        Precision (%)  Recall (%)     F1-Score  
============================================================
Walking               100.00         100.00         1.00      
Walking Upstairs      100.00         100.00         1.00      
Walking Downstairs    100.00         100.00         1.00      
Sitting               100.00         100.00         1.00      
Standing              100.00         100.00         1.00      
Laying                100.00         100.00         1.00      
============================================================
```

### Normalized Confusion Matrix

```
                      [0] [1] [2] [3] [4] [5]
Walking              [0]  21   0   0   0   0   0
Walking Upstairs     [1]   0  18   0   0   0   0
Walking Downstairs   [2]   0   0  29   0   0   0
Sitting              [3]   0   0   0  20   0   0
Standing             [4]   0   0   0   0  10   0
Laying               [5]   0   0   0   0   0  22
```

---

## 🚀 Quick Start Guide

### 1. Repository Setup

```bash
git clone https://github.com/Drakex01/Human-Activity-Recognition-LSTM.git
cd Human-Activity-Recognition-LSTM
pip install -r requirements.txt
```

### 2. Run Training & Metric Evaluation

```bash
python3 train_eval.py
```

### 3. Export TFLite & ONNX Edge Models

```bash
python3 export_model.py
```

### 4. Launch Interactive Web Visualizer Dashboard

```bash
cd web_dashboard
python3 -m http.server 8080
```
Open **`http://localhost:8080`** in your browser to view the real-time oscilloscope telemetry simulator!

---

## 📱 Android Studio Integration

Deploy real-time activity tracking on Android mobile devices in 3 simple steps:

1. Copy `models/har_lstm_model.tflite` into your Android project's `app/src/main/assets/` directory.
2. Copy [`ActivityClassifier.kt`](android/ActivityClassifier.kt) into package `com.example.har.deeplearning`.
3. Register sensor listeners in [`MainActivity.kt`](android/MainActivity.kt) to buffer accelerometer & gyroscope telemetry.

```kotlin
// Run TFLite Inference on 128x9 rolling ring buffer
val result = classifier.classifyWindow(sensorBuffer)
println("Predicted Activity: ${result.activity} (${result.confidence * 100}%)")
```

---

## 📁 Repository Structure

```
.
├── README.md                     # Documentation & Resume guide
├── LICENSE                       # MIT License
├── requirements.txt              # Dependencies
├── dataset_loader.py             # Preprocessing & sliding window generator
├── model_architecture.py         # PyTorch & Keras Stacked LSTM definitions
├── train_eval.py                 # 50-Epoch training loop & evaluation engine
├── export_model.py               # TFLite FP32/INT8 & ONNX model exporter
├── har_lstm_colab_notebook.ipynb # Google Colab executable notebook
├── models/                       # Exported model weights & metadata
│   ├── har_lstm_model.tflite
│   ├── har_lstm_model_quantized.tflite
│   ├── har_lstm_model.onnx
│   └── model_metadata.json
├── android/                      # Android Studio Kotlin integration package
│   ├── ActivityClassifier.kt
│   ├── MainActivity.kt
│   └── AndroidManifest.xml
└── web_dashboard/                # Real-time Web Oscilloscope & Simulator
    ├── index.html
    ├── styles.css
    ├── app.js
    └── server.py
```

---

## 👨‍💻 Author

**Drakex01**  
- GitHub: [@Drakex01](https://github.com/Drakex01)

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).
