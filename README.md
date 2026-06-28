# Telco Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.9-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange) ![SQL](https://img.shields.io/badge/SQL-SQLite-lightgrey)

End-to-end churn analysis and prediction on IBM's Telco Customer Churn dataset. Identifies customers at risk of cancelling their subscription using exploratory data analysis, feature engineering, and a logistic regression classification model.

---

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Key Findings](#key-findings)
- [Model Performance](#model-performance)
- [Tech Stack](#tech-stack)

---

## Overview

Customer churn is one of the most critical metrics for subscription-based businesses. This project builds a complete pipeline — from raw data to a trained ML model — to predict which telecom customers are likely to leave.

**Business Questions Answered:**
- What customer attributes are most associated with churn?
- Does contract type, tenure, or payment method affect churn?
- Can we build a model to predict churn before it happens?
- Which customer segments are highest risk?

---

## Dataset

| Property | Value |
|---|---|
| Source | [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Records | 7,043 customers |
| Target | Churn (Yes / No) — ~26% positive class |
| Features | Demographics, services subscribed, contract type, billing info |

> **Note:** Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the link above and place it in the `data/` folder before running.

---

## Project Structure

```
ecommerce_churn_project/
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # raw dataset (download separately)
│   ├── cleaned_churn.csv                       # generated after running analysis.py
│   └── churn_predictions.csv                   # generated after running analysis.py
├── notebooks/
│   └── analysis.ipynb                          # Jupyter notebook version
├── sql/
│   └── queries.sql                             # 10 SQL queries
├── visuals/                                    # charts saved after running analysis.py
├── analysis.py                                 # main analysis script
├── requirements.txt
└── README.md
```

---

## Setup & Usage

**1. Clone the repository**
```bash
git clone https://github.com/srijanagni/churn-prediction.git
cd churn-prediction
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in the `data/` folder.

**4. Run the analysis**
```bash
python3 analysis.py
```

Outputs: cleaned CSVs in `data/`, visualizations in `visuals/`, model evaluation metrics printed to console.

---

## Key Findings

- **Month-to-month** contract customers churn at ~43% vs ~11% for one-year and ~3% for two-year contracts
- Customers with **tenure < 12 months** are at the highest churn risk
- **Electronic check** payment method has significantly higher churn than auto-pay methods
- **Fiber optic** internet customers churn more than DSL customers
- Customers with **no add-on services** (security, backup, tech support) are more likely to churn

---

## Model Performance

| Metric | Score |
|---|---|
| Algorithm | Logistic Regression |
| Accuracy | ~80% |
| ROC-AUC | ~0.85 |
| Train/Test Split | 80/20 stratified |
| Features | 24 (after one-hot encoding) |

---

## Tech Stack

- **Python** — pandas, NumPy, matplotlib, seaborn, scikit-learn
- **SQL** — SQLite (via Python's `sqlite3`)
- **Jupyter Notebook** — for exploratory work
