> Historical research material. Use [current verified status](PROJECT_STATUS.md) for portfolio claims; older detector/planning scores and deployment wording are not current evidence.

# Model Card: Fine-Tuned YOLO26n Aerial Thermal Detector

**Model Name:** `yolo26n_birdsai`  
**Version:** 1.0.0  
**Framework:** Ultralytics YOLO26 (PyTorch + ONNX)  
**Trained on:** BIRDSAI (Sequence-Stratified Train Split)  
**Date:** October 2026  

> **Historical evaluation notice:** The model and calibration metrics below were produced with the previous split. The current manifest was corrected to keep every sequence intact, so detector and calibration performance must be rerun before these values are used as current evidence. Inference applies Platt calibration from `data/calibration/detector_noise_tables.json`; it does not apply the isotonic comparison below.

---

## 1. Intended Use & Domain
* **Primary Intended Use:** Detection and classification of humans and wild animals in aerial thermal infrared (TIR) surveillance video captured by low-altitude UAVs for wildlife conservation.
* **Out-of-Scope Uses:** Autonomous lethal engagement, military targeting, human facial identification, or continuous civilian biometric tracking.

---

## 2. Dataset & Splitting Protocol
* **Source:** Benchmark for Infrared Detecting and Tracking in Animals, Birds, and Infraspecies (BIRDSAI).
* **Partition Protocol:** Strict sequence-stratified video splitting (60% Train, 20% Val, 20% Test across 33 flight videos). Zero frame or sequence leakage between splits.
* **Classes:** Humans (`human`) and Animals (`animal`).

---

## 3. Quantitative Performance
* **Mean Average Precision (mAP@0.5):** 0.5105
* **Precision:** 0.684
* **Recall:** 0.442
* **Historical Probability Calibration (ECE-15 on the old test split):**
  * Raw: 0.0389
  * Platt, used by inference: 0.1462
  * Isotonic, comparison only: 0.0251 (not used by inference)
* **ONNX Export Parity:** Maximum absolute difference $\le 0.000336$ ($< 10^{-3}$) against PyTorch FP32.

---

## 4. Operational Latency (Intel CPU)
* **Single-Frame Inference:** 46.10 ms (640x640 input resolution)
* **Calibration Transform:** 0.016 ms
* **Memory Footprint:** 9.3 MB (ONNX model), 5.3 MB (PyTorch `.pt`)

---

## 5. Limitations & Bias
* **Thermal Blooming & Noise:** Detector sensitivity drops sharply under elevated sensor noise ($\sigma \ge 0.10$).
* **False Alarms:** Thermal rocks, tree trunks, and sun-heated terrain can trigger false alarms, requiring the downstream 2D Bayesian spatial filter to temper evidence.
