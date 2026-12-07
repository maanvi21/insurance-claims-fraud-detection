# Insurance Claims Fraud Detection

A hybrid machine-learning prototype that scores insurance claims for fraud risk, paired with an analyst dashboard for reviewing flagged claims. It combines an unsupervised anomaly detector (Isolation Forest) with a supervised classifier (XGBoost) through a stacking learner. The system prioritizes claims for human review; it does not automatically deny claims.

> **Status:** The model pipeline is present, but the dashboard currently uses sample data from `frontend/lib/fraud-data.ts` and is not connected to a live inference API. See [Limitations & Roadmap](#limitations--roadmap).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Model Results](#model-results)
- [Why These Models?](#why-these-models)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Training the Models](#training-the-models)
- [Running the Dashboard](#running-the-dashboard)
- [Evaluation Methodology](#evaluation-methodology)
- [Limitations & Roadmap](#limitations--roadmap)

## Problem Statement

Insurance fraud detection is challenging because fraud is rare, labels may be delayed or incomplete, tactics evolve, and false positives create unnecessary investigation work. This project explores combining supervised classification with anomaly detection and presenting risk scores in an analyst-facing dashboard. A score indicates risk, not proof of fraud; a qualified human should review flagged claims.

---

## Model Results

The ensemble results below come from the backend evaluation output. The stacking meta-learner achieved the highest F1 among the evaluated strategies at a threshold of **0.9108**. The baseline values are included where they were logged by the code.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Isolation Forest (standalone) | Not evaluated standalone | Not evaluated standalone | Not evaluated standalone | Not evaluated standalone | Not evaluated standalone |
| XGBoost alone (ensemble comparison) | 0.4775 | 0.8281 | 0.6057 | Not recorded in this comparison | Not recorded in this comparison |
| **Stacked Ensemble** | **0.6486** | **0.7500** | **0.6957** | **0.9272** | **0.7500** |

A separate XGBoost v2 evaluation summary records **ROC-AUC 0.7567** and **PR-AUC 0.4595**. Those values are from a separate evaluation run and are not presented in the table as directly comparable to the ensemble results.

**Interpretation:** In the ensemble comparison, stacking increased precision and F1 over XGBoost alone, while lowering recall. These are prototype results, not production performance estimates: the code uses a random stratified split, selects thresholds and the winning strategy using the test split, and fits Isolation Forest using the full dataset before that split. The evaluation should be redone with an untouched final test set before drawing firm conclusions.

---

## Why These Models?

### Isolation Forest

An unsupervised anomaly detector that identifies records that differ from learned feature distributions. Anomalies are not necessarily fraud, so its score is treated as one signal for review rather than a fraud verdict.

### XGBoost

A supervised gradient-boosted tree model suited to structured data. It learns patterns from the dataset's `claim_status` label (with `D` used as the positive-class proxy in the training code); this proxy should not be interpreted as confirmed fraud without label validation.

### Stacking learner

A logistic-regression meta-model combines the XGBoost score and Isolation Forest anomaly score. In the current implementation, this is trained on base-model scores from the training split; it does not use out-of-fold predictions as some documentation had previously implied.

---

## Project Structure

```text
.
├── backend/
│   ├── final_fraud_dataset.csv
│   ├── merged_insurance_data.csv
│   ├── insurance_datapreproc.ipynb
│   ├── requirements.txt
│   └── models/
│       ├── ensemble.py
│       ├── isolation_forest.py
│       ├── xg_boost.py
│       └── results/
├── frontend/
│   ├── app/
│   ├── components/
│   ├── lib/fraud-data.ts
│   └── package.json
├── diagram.png
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9+
- Node.js 18+

### Install dependencies

```bash
# Python dependencies
cd backend
pip install -r requirements.txt

# Frontend dependencies
cd ../frontend
npm install
```

## Training the Models

The backend scripts expect their input files in the locations configured in each script. Review `DATA_PATH` and model paths before running them.

```bash
cd backend/models
python xg_boost.py
python ensemble.py
```

The training scripts write model artifacts and evaluation outputs. The repository also contains generated model artifacts and result files under `backend/models/`.

## Running the Dashboard

```bash
cd frontend
npm run dev
```

Open <http://localhost:3000>. The current dashboard uses sample data and is not connected to model inference.

## Evaluation Methodology

For imbalanced classification, PR-AUC, precision, recall, and workload-aware measures are more informative than accuracy alone. The code reports ROC-AUC, PR-AUC, threshold metrics, and confusion-matrix plots for the ensemble strategies.

**Current evaluation caveats:**

- The split is random and stratified, not temporal.
- The ensemble script searches thresholds and selects the best strategy on the same test split used for reporting metrics.
- The Isolation Forest is fit on the full dataset before the ensemble train/test split.
- The stacking meta-model is not trained on out-of-fold base-model predictions in the current implementation.
- `claim_status == 'D'` is used as the positive label proxy; the code does not establish that it represents confirmed fraud.
- Standalone Isolation Forest metrics, calibration metrics, confidence intervals, top-K investigator-capacity metrics, and subgroup metrics are not reported.

A stronger evaluation should use a validation set for model and threshold selection, followed by a final untouched temporal test set. It should also report workload-aware and subgroup metrics and assess calibration.

## Limitations & Roadmap

**Current limitations**

- The dashboard uses sample data and is not connected to a live inference service.
- Analyst decisions are not fed back into training data.
- There is no model monitoring for data drift or performance degradation.
- Per-claim SHAP explanations are not shown in the detail panel.
- Production readiness, calibration, fairness, and privacy controls have not been established.

**Planned improvements**

- [ ] Expose the ensemble through an inference API (for example, FastAPI) and connect the dashboard to it.
- [ ] Add robust feature engineering and validation.
- [ ] Add SHAP-based explanations to the detail panel.
- [ ] Capture analyst decisions and use them for periodic retraining.
- [ ] Add drift monitoring and model versioning.
- [ ] Add fairness and bias audits before any production use.
- [ ] Rework evaluation to avoid test-set selection and data leakage.

## Disclaimer

This system is a decision-support prototype. Fraud scores indicate risk, not proof of fraud, and every flagged claim should be reviewed by a qualified human before any action is taken.
