# Project 2 - Fraud detection with supervised learning

import pandas as pd
import numpy as np


# ---------------- STEP 1: LOAD AND LOOK AT THE DATA ----------------

df = pd.read_csv("creditcard.csv")

print("Shape:", df.shape)
print(df.head())

# Columns: Time, V1-V28 (anonymised features from the bank), Amount, Class
# Class = 1 means fraud, 0 means a normal transaction
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# How imbalanced is it?
counts = df["Class"].value_counts()
print("\nNormal transactions:", counts[0])
print("Fraud transactions: ", counts[1])
print("Fraud rate: %.3f%%" % (counts[1] / len(df) * 100))

# Why accuracy is useless here: a "model" that says "normal" every time
always_normal_accuracy = counts[0] / len(df)
print("Accuracy of always guessing 'normal': %.2f%%" % (always_normal_accuracy * 100))
print("...and it catches 0 frauds.")

# Amount and Time are on very different scales from V1-V28
print("\n", df[["Time", "Amount", "V1", "V2"]].describe().round(2))


# ---------------- STEP 2: REMOVE DUPLICATES + TRAIN/TEST SPLIT ----------------

from sklearn.model_selection import train_test_split

# Remove duplicate rows first. If a transaction appeared twice, one copy could
# land in training and the other in testing - the model would be "tested" on
# something it already saw.
before = len(df)
df = df.drop_duplicates()
print("\nRemoved", before - len(df), "duplicate rows ->", len(df), "rows left")
print("Frauds left:", df["Class"].sum())

# X = the features (everything except Class), y = the answer (Class)
X = df.drop(columns=["Class"])
y = df["Class"]

# 80% for training, 20% kept aside as the final test ("blind exam").
# stratify=y keeps the same fraud rate in both parts - without it, the
# test set could get very few frauds just by bad luck.
# NO scaling and NO SMOTE here - those happen later, only on training data.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\nTraining set:", X_train.shape[0], "rows,", y_train.sum(), "frauds",
      "(%.3f%%)" % (y_train.mean() * 100))
print("Test set:    ", X_test.shape[0], "rows,", y_test.sum(), "frauds",
      "(%.3f%%)" % (y_test.mean() * 100))


# ---------------- STEP 3: BUILD THE PIPELINES ----------------

from imblearn.pipeline import Pipeline          # imblearn's Pipeline, NOT sklearn's
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

# Why imblearn's Pipeline? sklearn's Pipeline can't run SMOTE, because SMOTE
# changes y (adds new fraud rows), not just X. imblearn's Pipeline can - and it
# only runs SMOTE while TRAINING. When predicting, SMOTE is skipped, so the
# validation/test data always keeps the real 0.17% fraud rate.

# Logistic Regression needs scaled features (Amount goes up to 25,000 while
# V1-V28 sit around -5..5). The scaler is INSIDE the pipeline, so it learns the
# mean/std from training data only.
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("classifier", LogisticRegression(max_iter=1000)),
])

# Random Forest doesn't care about scale (it splits on "is value > x?"),
# so no scaler is needed.
rf_pipeline = Pipeline([
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)),
])

# For comparison: Logistic Regression WITHOUT SMOTE, to see what SMOTE changes
lr_no_smote = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000)),
])

# Score each pipeline with 3-fold cross-validation on the TRAINING data only.
# The test set stays locked away until the very end.
# Each fold: SMOTE + training on 2/3, then scoring on the untouched 1/3.
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
metrics = ["precision", "recall", "f1", "roc_auc"]

print("\nCross-validating the pipelines (Random Forest takes a few minutes)...")
results = []
for name, pipe in [("LR without SMOTE", lr_no_smote),
                   ("LR + SMOTE", lr_pipeline),
                   ("RF + SMOTE", rf_pipeline)]:
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=metrics)
    row = {"model": name}
    for m in metrics:
        row[m] = round(scores["test_" + m].mean(), 3)
    row["seconds"] = round(scores["fit_time"].mean(), 1)
    results.append(row)
    print("  done:", name)

print("\nAverage scores over 3 folds (training data only):")
print(pd.DataFrame(results).set_index("model"))


# ---------------- STEP 4: HYPERPARAMETER TUNING (GridSearchCV) ----------------

from sklearn.model_selection import GridSearchCV

# GridSearchCV tries every combination of settings in the grid. Because the
# whole pipeline goes in, SMOTE and the scaler are re-run inside EVERY fold,
# so the validation fold is never touched by them (no leakage while tuning).
#
# The "step__setting" names point into the pipeline:
#   smote__k_neighbors      -> how many neighbours SMOTE draws new frauds between
#   smote__sampling_strategy -> how many frauds to create: 0.1 = until frauds
#                               are 10% of normals, 0.5 = 50%
#   classifier__C           -> LR regularisation (smaller = simpler model)
#   classifier__max_depth   -> how deep each tree may grow (None = no limit)
#
# We pick the winner by F1 (balance of precision and recall), and also record
# precision, recall and ROC-AUC for every combination.
scoring = {"f1": "f1", "precision": "precision", "recall": "recall", "roc_auc": "roc_auc"}

lr_grid = {
    "smote__k_neighbors": [3, 5, 7],
    "smote__sampling_strategy": [0.1, 0.5],
    "classifier__C": [0.01, 0.1, 1.0],
}
rf_grid = {
    "smote__sampling_strategy": [0.1, 0.5],
    "classifier__max_depth": [10, None],
}

# LR is fast, so let GridSearch run several fits at once (n_jobs=-1).
# RF already uses all CPU cores for its trees, so GridSearch runs one at a time.
lr_search = GridSearchCV(lr_pipeline, lr_grid, cv=cv, scoring=scoring, refit="f1", n_jobs=-1)
rf_search = GridSearchCV(rf_pipeline, rf_grid, cv=cv, scoring=scoring, refit="f1", n_jobs=1)

print("\nTuning Logistic Regression (18 combinations x 3 folds)...")
lr_search.fit(X_train, y_train)
print("Tuning Random Forest (4 combinations x 3 folds, this is the slow one)...")
rf_search.fit(X_train, y_train)


def show_results(name, search):
    res = pd.DataFrame(search.cv_results_)
    cols = ["params", "mean_test_precision", "mean_test_recall",
            "mean_test_f1", "mean_test_roc_auc"]
    table = res[cols].sort_values("mean_test_f1", ascending=False)
    table.columns = ["settings", "precision", "recall", "f1", "roc_auc"]
    print("\n" + name + " - all combinations, best first:")
    print(table.round(3).to_string(index=False))
    print("Best settings:", search.best_params_)


pd.set_option("display.max_colwidth", 120)
show_results("Logistic Regression", lr_search)
show_results("Random Forest", rf_search)

best_lr = lr_search.best_estimator_     # already re-trained on all training data
best_rf = rf_search.best_estimator_


# ---------------- STEP 5: FINAL EVALUATION ON THE TEST SET ----------------
# The test set (20%, never used until now) is the "blind exam". It still has
# the real-world 0.17% fraud rate: no SMOTE, and the scaler only uses what it
# learned from training data.

from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, accuracy_score, confusion_matrix,
                             roc_curve)

print("\n" + "=" * 60)
print("FINAL TEST SET RESULTS (" + str(len(y_test)) + " transactions, "
      + str(y_test.sum()) + " frauds)")
print("=" * 60)

final = []
roc_data = {}
for name, model in [("Logistic Regression", best_lr), ("Random Forest", best_rf)]:
    y_pred = model.predict(X_test)                 # 0 or 1 for each transaction
    y_prob = model.predict_proba(X_test)[:, 1]     # fraud probability, for ROC-AUC
    roc_data[name] = roc_curve(y_test, y_prob)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    final.append({
        "model": name,
        "precision": round(precision_score(y_test, y_pred), 3),
        "recall": round(recall_score(y_test, y_pred), 3),
        "f1": round(f1_score(y_test, y_pred), 3),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 3),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
    })

    print("\n" + name)
    print("  Confusion matrix:")
    print("                      predicted normal   predicted fraud")
    print("    actual normal    %10d          %10d   (false alarms)" % (tn, fp))
    print("    actual fraud     %10d          %10d   (caught)" % (fn, tp))
    print("  -> caught %d of %d frauds, missed %d, raised %d false alarms"
          % (tp, tp + fn, fn, fp))

print("\nSummary:")
print(pd.DataFrame(final).set_index("model"))
print("\n(Accuracy is shown only to prove the point: always guessing 'normal'")
print(" would score %.4f and catch nothing.)" % (1 - y_test.mean()))


# ROC curve chart, saved as an image for the README
import matplotlib
matplotlib.use("Agg")              # save to file, don't open a window
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 5.5))
styles = {"Logistic Regression": ("#257de0", "-"),
          "Random Forest": ("#f47230", "--")}
for row in final:
    name = row["model"]
    fpr, tpr, _ = roc_data[name]
    color, dash = styles[name]
    ax.plot(fpr, tpr, color=color, linestyle=dash, linewidth=2,
            label="%s (AUC = %.3f)" % (name, row["roc_auc"]))
ax.plot([0, 1], [0, 1], color="#9c9c9c", linewidth=1, linestyle=":",
        label="Random guessing (AUC = 0.5)")

ax.set_title("ROC curves on the test set", color="#191919", loc="left")
ax.set_xlabel("False positive rate (normal transactions flagged)", color="#666666")
ax.set_ylabel("True positive rate (frauds caught)", color="#666666")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.grid(color="#e6e6e6", linewidth=0.8)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_color("#c4c4c4")
ax.tick_params(colors="#666666")
ax.legend(loc="lower right", frameon=False, labelcolor="#191919")
fig.tight_layout()
fig.savefig("roc_curves.png", dpi=150)
print("\nSaved ROC chart to roc_curves.png")
