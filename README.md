# Physics-Informed Neural Network for EIS Parameter Estimation

## 🚀 Overview

This project implements a Physics-Informed Neural Network (PINN) to estimate electrochemical parameters from Electrochemical Impedance Spectroscopy (EIS) data.

It combines machine learning with physical circuit models to ensure accurate and physically meaningful predictions.

---

## 💡 Problem

Traditional methods for EIS parameter estimation (like CNLS) often:

* Get stuck in local minima
* Are sensitive to noise
* Produce physically inconsistent results

---

## 🔬 Solution

We develop a hybrid PINN model that:

* Uses a neural network to learn impedance behavior
* Embeds physical laws (Randles circuit + Warburg impedance)
* Enforces parameter positivity constraints
* Combines data loss + physics loss for robust learning

---

## 🛠 Tech Stack

* Python
* PyTorch
* NumPy
* Matplotlib

---

## 📊 Key Results

* Achieved **<0.05% error** in parameter estimation
* Successfully recovered Rs, Rct, Cdl, and σ from noisy data
* Model validated using **Kramers-Kronig (KK) relations**
* Robust performance confirmed via **bootstrap uncertainty analysis**

---

## 📈 Output Visualizations

* Nyquist Plot (Z' vs -Z'')
* Bode Magnitude Plot
* Bode Phase Plot

*(Add images in future for better visualization)*

---

## ▶️ How to Run

```bash
pip install numpy torch matplotlib
python pinn_eis.py
```

---

## 📌 Applications

* Battery State of Health (SOH) estimation
* Semiconductor and electrochemical diagnostics
* Parameter identification in physical systems
* Physics-informed AI modeling

---

## 📄 Project Report

This project is based on a detailed study of PINNs for EIS parameter identification.
(You can add the full report PDF here later.)

---

## 👨‍💻 Author

Aryan Dubey
B.Tech 
VNIT Nagpur

---

