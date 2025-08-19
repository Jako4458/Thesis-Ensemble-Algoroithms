# Master’s Thesis – Analysis and Comparison of Ensemble Algorithms for Weak Learners

This repository contains the code and experiments from my Master’s thesis. The work focuses on the **analysis, implementation, and evaluation of ensemble learning** for classification tasks, especially when using weak learners.

---

## Overview

- Formal analysis of **Bagging**, **Random Forest**, **AdaBoost**, and **Gradient Boosting**
- **ClusterClassify** (new): combines k-means clustering with per-cluster classifiers and distance-weighted voting
- Unified experiment runner and lightweight plotting utilities
- Experiments on **HIGGS**, **MiniBooNE**, and a synthetic spiral dataset
- **Language & Tools:** Python (see `requirements.txt`)

---

## Quick start

1) (Optional) create and activate a virtual environment: `python -m venv .venv` then `source .venv/bin/activate` (Windows PowerShell: `.venv\Scripts\Activate.ps1`)  
2) Install dependencies: `pip install -r requirements.txt` (or `pip install -r Thesis_Ensemble_Learning/requirements.txt` if `requirements.txt` is inside a subfolder)  
3) Run an experiment: `python main.py` (or `python Thesis_Ensemble_Learning/main.py` if the entry point is in a subfolder)

**Results:** written to `experiments/` (ignored in Git).  
**Data overview:** `data/overview.yaml` (kept in Git).

---

## Key findings

- **Boosting (AdaBoost, Gradient Boosting)** works best with **shallow trees**, improving steadily with more estimators.
- **Bagging/Random Forest** perform best with **deeper trees**, often achieving the top validation accuracy on larger datasets by reducing variance.
- **ClusterClassify** yields **smoother decision boundaries** and can be **runtime-friendly** in some setups, but it did **not** surpass the strongest baselines in peak accuracy.
- Clear **accuracy–runtime trade-off**: more estimators and deeper trees cost time.
- Single trees can overfit at high depths; ensembles mitigate this and generalize better.