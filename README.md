# UK Train Rides – Railway Refund Prediction & Streamlit App

Machine learning modeling and interactive dashboard work on UK railway ticket transaction data (`railway.csv`), focusing on **railway refund prediction**, **imbalanced class handling**, **CatBoost hyperparameter and threshold tuning (`0.35`)**, and an **interactive Streamlit application (`app.py`)** developed as part of a collaborative DEPI graduation project.

---

## Overview

Ticket disruption and refund requests represent a minority class in railway transaction logs. This repository presents the modeling, preprocessing, and application work built around predicting refund likelihood from transaction and journey attributes so operational or support teams can prioritize high-risk cases effectively rather than relying solely on default classification cutoffs.

---

## Key Technical Work

- **Imbalanced Data Handling:** Addressed class imbalance in refund prediction workflows and evaluated classification trade-offs beyond raw accuracy.
- **CatBoost Modeling & Tuning:** Trained and tuned a CatBoost classifier (`src/train.py`, `models/catboost_railway_model.joblib`) across engineered and preprocessed features.
- **Decision Threshold Optimization (`0.35`):** Adjusted the probability threshold from the default `0.50` to `0.35` to better balance **precision vs. recall** for minority refund cases.
- **Modular Preprocessing & Notebooks:** Organized data cleaning and feature preparation into reusable modules (`src/clean.py`, `src/preprocessor.py`) alongside exploration and modeling notebooks (`notebooks/`).
- **Streamlit Dashboard (`app.py`):** Built an interactive web application to inspect predictions, test scenarios, and visualize model outputs.

---

## Repository Structure

```text
UK-Train-Rides/
├── app.py                          # Interactive Streamlit dashboard for refund predictions
├── models/
│   └── catboost_railway_model.joblib
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Cleaning.ipynb
│   ├── 03_Preprocessing.ipynb
│   └── 04_Forecasting.ipynb
├── src/
│   ├── clean.py                      # Data cleaning utilities
│   ├── preprocessor.py               # Feature preprocessing pipeline
│   └── train.py                      # Model training and evaluation script
└── README.md
```

*(Note: Local data folders, virtual environments, and temporary training artifacts such as `catboost_info/` and `__pycache__/` should remain excluded via `.gitignore`.)*

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Nourelden85/UK-Train-Rides.git
cd UK-Train-Rides
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies

Install the required packages (such as `numpy`, `pandas`, `scikit-learn`, `catboost`, `joblib`, and `streamlit`):

```bash
pip install numpy pandas scikit-learn catboost joblib streamlit
```

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

---

## Context & Notes

- Developed in the context of a collaborative **DEPI** graduation project using the UK railway ticket transactions dataset (`railway.csv`, 31,653 records).
- This branch/repository reflects the modeling, threshold tuning, and Streamlit application implementation. Please verify dataset terms and usage permissions before redistributing raw or processed data files.