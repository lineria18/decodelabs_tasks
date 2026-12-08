# Project 1 - optional extras
#   Extra 1: compare ways of filling missing Age (median vs group median vs KNN)
#   Extra 2: check the cleaned data with a Pandera schema

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
import pandera.pandas as pa


# =====================================================================
# EXTRA 1: WHICH WAY OF FILLING AGE WORKS BEST?
# =====================================================================
# We can't check our guesses on the real missing ages (we don't know them).
# Trick: take passengers whose age we DO know, hide 20% of those ages,
# fill them back in with each method, and compare with the real values.

df = pd.read_csv("titanic.csv")
df["Title"] = df["Name"].str.split(", ").str[1].str.split(".").str[0]
df["Sex"] = (df["Sex"] == "male").astype(int)       # KNN needs numbers

known = df[df["Age"].notnull()].copy()               # 714 passengers

np.random.seed(42)                                   # same random pick every run
hide = np.random.rand(len(known)) < 0.2              # pick ~20% of rows
true_ages = known.loc[hide, "Age"]                   # remember the real answers
known.loc[hide, "Age"] = np.nan                      # and hide them

# Method A: one global median for everyone
guess_median = known["Age"].fillna(known["Age"].median())

# Method B: median of people with the same title and class (what we used)
group_median = known.groupby(["Title", "Pclass"])["Age"].transform("median")
guess_group = known["Age"].fillna(group_median).fillna(known["Age"].median())

# Method C: KNN - find the 5 most similar passengers and average their ages
# Similar = close on class, sex, family and fare. We scale the columns first,
# otherwise Fare (0-512) would matter far more than Sex (0-1) in the distance.
knn_cols = ["Pclass", "Sex", "SibSp", "Parch", "Fare"]
scaled = StandardScaler().fit_transform(known[knn_cols])
knn_input = np.column_stack([scaled, known["Age"]])  # Age as the last column
filled = KNNImputer(n_neighbors=5).fit_transform(knn_input)
guess_knn = pd.Series(filled[:, -1], index=known.index)

# Compare: average error on the hidden ages, and how much spread is kept
real_std = df["Age"].std()
results = []
for name, guess in [("Global median", guess_median),
                    ("Group median", guess_group),
                    ("KNN (k=5)", guess_knn)]:
    error = (guess[hide] - true_ages).abs().mean()
    results.append([name, round(error, 2), round(guess.std(), 2)])

print("EXTRA 1: comparing imputation methods on", hide.sum(), "hidden ages")
print(pd.DataFrame(results, columns=["method", "avg_error_years", "std_after"]))
print("Real std of Age:", round(real_std, 2), "(closer = spread better kept)")


# =====================================================================
# EXTRA 2: PANDERA SCHEMA (a "data contract" for the clean file)
# =====================================================================
# A schema lists what every column must look like. If the data breaks
# a rule, Pandera tells us exactly which rows and values are wrong.

binary = pa.Check.isin([0, 1])       # reused for every 0/1 column

schema = pa.DataFrameSchema(
    {
        "Survived":       pa.Column(int, binary),
        "Pclass":         pa.Column(int, pa.Check.isin([1, 2, 3])),
        "Age":            pa.Column(float, pa.Check.in_range(0, 58.5)),
        "SibSp":          pa.Column(int, pa.Check.ge(0)),
        "Parch":          pa.Column(int, pa.Check.ge(0)),
        "Fare":           pa.Column(float, pa.Check.in_range(0, 65.66)),
        "HasCabin":       pa.Column(int, binary),
        "IsAlone":        pa.Column(int, binary),
        "TicketCount":    pa.Column(int, pa.Check.ge(1)),
        "FarePerPerson":  pa.Column(float, pa.Check.ge(0)),
        # all the one-hot columns: any column starting with these names
        "^(Embarked|Title|AgeGroup)_": pa.Column(int, binary, regex=True),
    },
    checks=pa.Check(lambda d: d["FarePerPerson"] <= d["Fare"],
                    name="FarePerPerson <= Fare"),
    strict=True,        # no surprise extra columns allowed
)

print("\nEXTRA 2: Pandera validation")

clean = pd.read_csv("titanic_clean.csv")
schema.validate(clean, lazy=True)
print("titanic_clean.csv passed every rule.")

# Now break a copy on purpose to see what a failure report looks like.
# lazy=True means Pandera checks EVERYTHING and lists all problems,
# instead of stopping at the first one.
broken = clean.copy()
broken.loc[0, "Survived"] = 5          # not 0/1
broken.loc[1, "Pclass"] = 4            # no 4th class
broken.loc[2, "Age"] = -3.0            # negative age

try:
    schema.validate(broken, lazy=True)
except pa.errors.SchemaErrors as err:
    print("\nBroken copy failed, as expected. Failure report:")
    print(err.failure_cases[["column", "check", "index", "failure_case"]])
