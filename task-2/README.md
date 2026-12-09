# Project 2: Supervised Learning — Fraud Detection Pipeline

## 1. Overview

The goal of this project was to build and tune classification models that detect fraudulent credit card transactions in a highly imbalanced dataset, without letting any information from the test data leak into training.

I trained Logistic Regression and Random Forest models inside `imblearn` pipelines with SMOTE, tuned them with GridSearchCV, and evaluated them on a held-out test set using Precision, Recall, F1 and ROC-AUC instead of accuracy.

**Result:** the tuned Random Forest caught 74 of the 95 frauds in the test set (recall 0.78) while raising only 7 false alarms among 56,651 normal transactions (precision 0.91).

| File | Purpose |
|---|---|
| `project2.py` | Full pipeline (Steps 1–5) |
| `roc_curves.png` | ROC curves of both tuned models on the test set |
| `requirements.txt` | Python packages needed |

**Dataset:** the Credit Card Fraud Detection dataset (284,807 transactions from European cardholders, 0.17% fraud). The file is about 150 MB, too large for GitHub, so it is not included. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) or from [this direct mirror](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) and place it in this folder.

**How to run** (takes about 15 minutes, mostly Random Forest training):

```
cd task-2
pip install -r requirements.txt
python project2.py
```

## 2. The data

The dataset has 30 features: `Time`, `Amount`, and `V1`–`V28` (anonymised by the bank using PCA). The target `Class` is 1 for fraud and 0 for a normal transaction.

| | |
|---|---|
| Normal transactions | 284,315 |
| Fraud transactions | 492 (0.173%) |
| Missing values | none |
| Duplicate rows | 1,081 |

**Why accuracy is useless here:** a "model" that labels every transaction as normal scores 99.83% accuracy while catching zero fraud. All evaluation in this project therefore uses Precision, Recall, F1 and ROC-AUC.

## 3. Preventing data leakage

1. **Removed the 1,081 duplicate rows first** (283,726 rows and 473 frauds left). Otherwise one copy of a transaction could end up in training and the other in testing.
2. **Stratified 80/20 train/test split before anything else.** Stratifying keeps the fraud rate identical in both parts:

   | | Rows | Frauds | Fraud rate |
   |---|---|---|---|
   | Training | 226,980 | 378 | 0.167% |
   | Test | 56,746 | 95 | 0.167% |

3. **Scaling and SMOTE live inside an `imblearn` Pipeline.** The scaler learns its mean and standard deviation from training data only, and SMOTE only runs while training. When the pipeline predicts, SMOTE is skipped, so validation and test data keep the real 0.17% fraud rate. `sklearn`'s own Pipeline cannot do this, because SMOTE changes `y` as well as `X`.
4. **The test set was used exactly once,** for the final evaluation. All model comparison and tuning used cross-validation on the training set.

## 4. The pipelines

| Model | Pipeline | Why |
|---|---|---|
| Logistic Regression | `StandardScaler` → `SMOTE` → `LogisticRegression` | Needs scaled features: `Amount` goes up to 25,691 while `V1`–`V28` sit around −5 to +5 |
| Random Forest | `SMOTE` → `RandomForestClassifier` | Trees split on "is value > x?", so scale does not matter |

**SMOTE** creates new synthetic fraud examples by picking a fraud, picking one of its nearest fraud neighbours, and placing a new point at a random spot on the line between them. Unlike simple duplication, this gives the model new, slightly different examples to learn from.

**First comparison** (3-fold cross-validation on the training set, default settings):

| Pipeline | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| LR without SMOTE | 0.861 | 0.601 | 0.706 | 0.979 |
| LR + SMOTE | 0.053 | 0.907 | 0.101 | 0.980 |
| RF + SMOTE | 0.872 | 0.820 | 0.844 | 0.967 |

SMOTE pushed Logistic Regression's recall from 60% to 91%, but made it far too eager: only 5% of its fraud flags were correct.

## 5. Hyperparameter tuning

I used GridSearchCV with 3-fold stratified cross-validation, picking the best combination by F1 (the balance of precision and recall). Because the whole pipeline is passed to GridSearchCV, SMOTE and the scaler are re-fitted inside every fold, so tuning is also leak-free.

| Model | Settings tried | Best |
|---|---|---|
| Logistic Regression | `C`: 0.01, 0.1, 1.0 · SMOTE `k_neighbors`: 3, 5, 7 · SMOTE `sampling_strategy`: 0.1, 0.5 | `C=0.01`, `k_neighbors=5`, `sampling_strategy=0.1` |
| Random Forest | `max_depth`: 10, None · SMOTE `sampling_strategy`: 0.1, 0.5 | `max_depth=None`, `sampling_strategy=0.1` |

The Random Forest grid was kept small because each training run takes about 1.5–2 minutes.

**Effect of tuning** (cross-validation scores):

| Model | F1 before | F1 after | Precision before → after |
|---|---|---|---|
| Logistic Regression | 0.101 | **0.569** | 0.053 → 0.425 |
| Random Forest | 0.844 | **0.850** | 0.872 → 0.871 |

**The most important setting was SMOTE's `sampling_strategy`.** Creating fewer synthetic frauds (until fraud is 10% of the training data rather than 50%) gave the best F1 for both models; all nine best Logistic Regression combinations used 0.1. Too many synthetic frauds teach the model that fraud is common, so it flags far too many normal transactions.

## 6. Final results on the test set

| | Frauds caught | Frauds missed | False alarms |
|---|---|---|---|
| Logistic Regression | 76 of 95 | 19 | 107 |
| Random Forest | 74 of 95 | 21 | 7 |

| Model | Precision | Recall | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.415 | 0.800 | 0.547 | 0.967 | 0.9978 |
| **Random Forest** | **0.914** | 0.779 | **0.841** | 0.941 | 0.9995 |
| Always guessing "normal" | — | 0 | — | — | 0.9983 |

![ROC curves of both models on the test set](roc_curves.png)

**Random Forest is the better fraud detector.** It catches almost as many frauds as Logistic Regression (74 vs 76) but raises 7 false alarms instead of 107, so 91% of the transactions it flags really are fraud.

**Accuracy is misleading:** Logistic Regression's accuracy (99.78%) is lower than that of a model that catches nothing (99.83%), even though it caught 80% of the frauds.

**ROC-AUC and F1 disagree.** Logistic Regression has the higher ROC-AUC (0.967 vs 0.941), but Random Forest has a much higher F1. ROC-AUC measures how well a model ranks fraud above normal transactions across every possible threshold, including thresholds that flag a large share of all transactions. The ROC chart shows Random Forest ahead in the bottom-left corner, at very low false positive rates, which is where a bank actually operates. That is why I chose the final model by F1 rather than ROC-AUC alone. Both models clear the brief's 0.85+ ROC-AUC target.

**No sign of leakage or overfitting:** test scores closely match the cross-validation scores (Random Forest F1: 0.850 in cross-validation, 0.841 on the test set).

## 7. Limitations and next steps

- The test set contains only 95 frauds, so each missed fraud moves recall by about 1 percentage point. The scores have real uncertainty.
- Both models use the default 0.5 probability threshold. Moving the threshold would let a bank trade false alarms for caught frauds to match the real costs of each.
- The Random Forest grid was small because of training time. A larger search (e.g. `n_estimators`, `min_samples_leaf`), or a faster model such as gradient boosting, could improve results.
- Other resampling methods (e.g. SMOTE combined with undersampling, or class weights instead of SMOTE) would be worth comparing.
