# NASA Turbofan Engine RUL Prediction using 1D CNN + LSTM & Asymmetric NASA Loss

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-NASA%20C--MAPSS%20FD001-green.svg)](https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation)

An end-to-end Deep Learning pipeline for Remaining Useful Life (RUL) estimation on the benchmark NASA C-MAPSS dataset (FD001 sub-dataset). 
By integrating **Rolling Mean Noise Reduction**, **Piece-wise Linear Target Formulation**, custom **Asymmetric Loss (NASA Score aligned)**, and a **1D CNN + LSTM Regressor**, the model achieves state-of-the-art predictive maintenance accuracy with **0 False Negatives (100% Recall)** on failure detection.

---

## Executive Summary & Key Results

### 1. Regression Metrics (Test Set: 100 Engine Units)
- **RMSE:** 13.91 cycles
- **MAE:** 9.79 cycles
- **$R^2$ Score:** 0.8795
- **NASA S-Score:** 328.24 (Penalizes late estimations heavily to prevent catastrophic failures)

### 2. Predictive Maintenance / Anomaly Detection (Threshold $\le$ 45 Cycles)
- **Accuracy:** 97.00%
- **Precision:** 90.32%
- **Recall:** 100.00% (Zero critical degradation events missed)
- **F1-Score:** 0.9492

**Confusion Matrix Results:**

| Classification | Count | Description |
| :--- | :--- | :--- |
| **TN (True Negative)** | 69 | Healthy Engines Correct |
| **FP (False Positive)** | 3 | False Alarm Engines |
| **FN (False Negative)** | 0 | Missed Degradation (**CRITICAL SUCCESS**) |
| **TP (True Positive)** | 28 | Degraded Engines Correct |

## Architecture & Key Engineering Highlights

*   **Sensor Feature Engineering & Noise Reduction:** 
    Filtered zero-variance/flatline sensors down to 14 informative sensor channels. Applied temporal Rolling Mean Smoothing (Window = 5) to reduce industrial sensor noise.
*   **Piece-wise Linear RUL Target:** 
    Capped early-stage healthy engine RUL at 125 cycles to align with real-world degradation physics.
*   **1D CNN + LSTM Hybrid Network:**
    *   **1D CNN Block:** Extracts local temporal patterns and spatial feature maps across sensor channels.
    *   **LSTM Block:** Captures long-term sequential dependencies across time windows (Window Size = 30).
*   **Asymmetric NASA Loss Function:** 
    Standard MSE treats overestimation and underestimation equally. In predictive maintenance, overestimating RUL leads to unpredicted failure. Designed a custom loss function weighted heavily ($\alpha_{late} = 1.5$) against late predictions.