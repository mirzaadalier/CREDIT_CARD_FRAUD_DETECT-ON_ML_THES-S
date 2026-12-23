# Credit Card Fraud Detection: v2 (follow-up to my thesis)

This repository started as my graduation thesis project at Piri Reis University (Management Information Systems, June 2026): *Evaluating Machine Learning Algorithm Families for Real-Time Credit Card Fraud Detection Under Extreme Class Imbalance*.

**The thesis itself is unchanged.** The original notebook (`veri_analizi.ipynb`) is still here. After submitting it, I re-checked some of its assumptions with a cleaner setup. This is v2: what I tested, what I found, and what I would do differently.

Data: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, 492 frauds = 0.17%). Download `creditcard.csv` and put it in the repository root (it is git-ignored).

## Setup used in all v2 experiments

- One stratified 80/20 split (`random_state=42`). The test set (56,962 rows, **98 frauds**) is used only for final measurement.
- `RobustScaler` and, where used, `SMOTE` live **inside the pipeline**, so they only learn from training data.
- Model: Random Forest (100 trees, `max_depth=50`, `criterion=entropy`), the best configuration from the thesis.
- Thresholds are chosen on out-of-fold predictions of the training set (3-fold CV), never on the test set.

## What I checked and what I found

### 1. Does scaling before the split matter? (`v2/adim1_sizinti_olcumu.py`)
In the thesis notebook, `RobustScaler` was fitted on the full dataset *before* the train/test split, which is a (small) leak. I moved it into the pipeline and measured the effect.

| | Scaler fitted on all data | Scaler inside pipeline |
|---|---|---|
| `Amount` IQR | 71.565 | 71.850 |
| Logistic Regression PR-AUC | 0.7235 | 0.7251 |

The effect is very small (one run, so the difference is within noise). Tree models are not affected by feature scaling at all. The pipeline version is still the correct design.

### 2. Is SMOTE needed? (`v2/adim2_smote_karsilastirma.py`)
The thesis used SMOTE but never compared it with a no-SMOTE baseline. Same Random Forest, threshold 0.5, single split:

| Method | PR-AUC | Precision | Recall | Caught | False alarms | Missed |
|---|---|---|---|---|---|---|
| No resampling | 0.8767 | 0.942 | 0.827 | 81 | 5 | 17 |
| `class_weight` | 0.8714 | 0.963 | 0.796 | 78 | 3 | 20 |
| SMOTE | 0.8857 | 0.869 | 0.878 | 86 | 13 | 12 |

SMOTE catches more fraud but raises false alarms. It is a trade-off, not a clear win.

### 3. Which method is cheapest? (`v2/adim3_*.py`)
Cost = amount of each missed fraud + a fixed cost per false alarm (5, 20 or 50 EUR; the currency of `Amount` is assumed to be EUR). Each method gets its own best threshold, chosen on the training data only. Total cost on the test set (no model at all: 10,645 EUR):

| False alarm cost | No resampling | `class_weight` | SMOTE |
|---|---|---|---|
| 5 EUR | 2,015 | 1,940 | 1,932 |
| 20 EUR | 2,070 | 2,031 | 2,210 |
| 50 EUR | 2,281 | 2,182 | 2,480 |

Differences between methods are small compared with the noise: the test set has only 98 frauds, and a few large missed transactions move the total. A paired bootstrap on the test set (`v2/adim3_bootstrap.py`) shows SMOTE is somewhat worse than `class_weight` at 20 and 50 EUR. It measures test-set noise only, not training randomness.

**Conclusion:** on this data and with this design I found no evidence that SMOTE helps. `class_weight` is simpler and was never clearly worse. This is one split, not a proof that SMOTE never works.

### 4. Real-time API and latency (`api/`)
The thesis described a FastAPI scoring service, but the code was never in this repository. It is now. The served model is the `class_weight` Random Forest with a threshold of 0.23 (the 20 EUR scenario).

1000 real test transactions, sequential requests, single client, localhost:

| | Mean | p95 | p99 |
|---|---|---|---|
| End to end (HTTP) | 8.8 ms | 11.8 ms | 14.1 ms |
| Model only | 6.9 ms | 8.4 ms | 11.3 ms |

On the 98 test frauds the API blocks 85 and misses 13, matching the offline analysis.

## Differences from the thesis text

- Thesis result tables (PR-AUC, precision, recall) come from cross-validation on the training data. The v2 numbers are measured on the held-out test set. They are not directly comparable.
- The thesis text mentions "over 22,000 false alarms" for Logistic Regression. The precision in its own Table 2 (about 0.058) and the notebook output (90 caught, 1,433 false alarms) imply roughly 1,400-1,500.
- The scaling leak (point 1) and the missing no-SMOTE comparison (point 2) were not part of the thesis.

## Limitations

- Single split, 98 frauds in the test set: small differences between methods are not reliable.
- A random split, not a time-based one. Real fraud systems should be tested on later transactions than they were trained on.
- Latency is measured on one machine with one client. It is not a load test.
- The results were produced on a cloud Linux machine (2 CPU cores, scikit-learn 1.9.1). Numbers may differ slightly on other setups.
- Hyperparameters were fixed to the thesis best, not re-tuned.

## How to run

```bash
pip install -r requirements.txt
# put creditcard.csv in the repository root, then run from the root:
python v2/adim1_sizinti_olcumu.py
python v2/adim2_smote_karsilastirma.py 42
for m in smote_yok class_weight smote; do python v2/adim3_olasilik_topla.py $m; done
python v2/adim3_maliyet_analizi.py
python v2/adim3_bootstrap.py

# API
python api/egit_ve_kaydet.py        # trains and saves the model
cd api && uvicorn app:app --port 8000
python gecikme_olc.py               # in another terminal, from the api folder
```

`v2/adim3_olasilik_topla.py` is slow for SMOTE (several minutes on 2 cores).

## Repository structure

- `veri_analizi.ipynb`: original thesis notebook (unchanged)
- `v2/`: follow-up experiments (steps 1-3)
- `api/`: FastAPI scoring service and latency benchmark
- `results/`: result tables from the experiments
- `requirements.txt`: package versions used
