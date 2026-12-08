# Project 1: Advanced EDA & Feature Engineering — Titanic Dataset

## 1. Overview

The goal of this project was to turn a raw dataset into a clean, fully numeric dataset ready for a machine learning model. I used the Titanic passenger dataset (891 rows, 12 columns), where the target is `Survived` (1 = survived, 0 = did not).

The pipeline has six steps: explore the data, handle missing values, handle outliers, engineer new features, encode and remove redundant columns, then validate and save the result.

**Result:** 889 rows × 19 columns, all numeric, no missing values, saved as `titanic_clean.csv`.

| File | Purpose |
|---|---|
| `project1.py` | Main cleaning pipeline (Steps 1–6) |
| `extras.py` | Imputation method comparison and Pandera validation |
| `titanic.csv` | Raw data |
| `titanic_clean.csv` | Cleaned output |
| `requirements.txt` | Python packages needed |

**How to run:**

```
cd task-1
pip install -r requirements.txt
python project1.py     # creates titanic_clean.csv
python extras.py       # runs the extras (needs titanic_clean.csv)
```

## 2. Exploring the data

The first look showed three columns with missing values and one column with extreme values:

| Column | Missing |
|---|---|
| `Cabin` | 77.1% |
| `Age` | 19.9% |
| `Embarked` | 0.2% (2 rows) |

`Fare` had a median of 14.45 but a maximum of 512.33, a strong sign of outliers. There were no duplicate rows.

## 3. Handling missing values

I chose a method for each column based on how much of it was missing, following the brief's decision matrix:

- **`Embarked` (0.2%) → dropped the rows.** Only 2 rows were affected, so dropping them loses almost nothing and avoids inventing data. Rows went from 891 to 889.
- **`Age` (19.9%) → group-wise median.** I extracted each passenger's title from their name (Mr, Mrs, Miss, Master…) and filled each missing age with the median age of passengers with the same title and class. A title says a lot about age: "Master" was used for young boys, so filling them with the overall median (28) would have been badly wrong. I used the median rather than the mean because age is skewed and the median is not pulled by extreme values.
- **`Cabin` (77.1%) → turned into a feature.** Filling 77% of a column would mean making up most of it. Instead I created `HasCabin` (1 if a cabin was recorded, 0 if not) and dropped `Cabin`.

**Trade-off:** filling in values makes the data look less spread out than it really is. The standard deviation of `Age` dropped from 14.49 to 13.45, while the mean barely changed (29.6 → 29.1).

## 4. Handling outliers

I used the Interquartile Range (IQR) method. Any value below Q1 − 1.5×IQR or above Q3 + 1.5×IQR is an outlier. Instead of deleting those rows, I **capped** the values at the bounds (winsorization), so no rows or information in other columns were lost.

| | Fare | Age |
|---|---|---|
| Upper bound | 65.66 | 58.5 |
| Values capped | 114 (12.8%) | 27 (3.0%) |
| Would be flagged by Z-score (\|z\| > 3) | 20 | 7 |
| Maximum before → after | 512.33 → 65.66 | 80 → 58.5 |

**Trade-off:** IQR flagged far more fares than the Z-score rule would have, because `Fare` is heavily right-skewed. Those high fares are real first-class tickets, not errors, so capping them removes some real differences between expensive tickets. I accepted this because it stops a handful of very large values from dominating a model. If keeping more of the fare detail mattered, the Z-score rule or a log transform would be gentler alternatives.

## 5. Feature engineering

I created five new features. For each one I checked whether it relates to survival:

| Feature | How it is built | Evidence |
|---|---|---|
| `HasCabin` | 1 if a cabin was recorded | 66.3% survived with a cabin vs 30.0% without |
| `IsAlone` | 1 if travelling with no family | 30.1% survived alone vs 50.6% with family |
| `FarePerPerson` | Fare ÷ number of passengers on the same ticket | Correlation with survival: 0.27 |
| `Title` | Taken from the name; rare titles grouped as "Rare" | Mr 15.7%, Master 57.5%, Miss 70.1%, Mrs 79.2% |
| `AgeGroup` | Age split into Child / Teen / YoungAdult / Adult | Children 57.5% vs young adults 33.0% |

I also built `FamilySize` (SibSp + Parch + 1), but it was later removed in the collinearity step (see below).

`FarePerPerson` divides by the number of passengers sharing a ticket rather than by family size, because one ticket often covered a whole group, including friends and servants.

## 6. Encoding and collinearity

- **Dropped** `PassengerId` (just a row number), `Name` and `Ticket` (free text whose useful information was already extracted into `Title` and `TicketCount`).
- **One-hot encoded** `Sex`, `Embarked`, `Title` and `AgeGroup`. Label encoding (e.g. Mr = 1, Mrs = 2) would invent a false order between categories. I used `drop_first=True` to avoid a redundant column per category.
- **Removed highly correlated columns.** For every pair of features with correlation above 0.80, I kept the one more strongly related to `Survived`:

| Pair | Correlation | Dropped | Why |
|---|---|---|---|
| `SibSp` ↔ `FamilySize` | 0.89 | `FamilySize` | Weaker link to survival (0.018 vs 0.034) |
| `Sex_male` ↔ `Title_Mr` | 0.87 | `Sex_male` | Weaker link to survival (0.542 vs 0.548) |

Dropping `Sex_male` loses no information, because the title columns already encode sex, and also distinguish boys ("Master") from men. After this step, the strongest single predictor in the dataset is `Title_Mr` (correlation −0.55), one of the engineered features.

## 7. Validation and output

Before saving, the pipeline checks that no values are missing and that the row count is 889. In `extras.py`, I also defined a Pandera schema that sets rules for every column: `Survived` and all 0/1 columns may only contain 0 or 1, `Pclass` must be 1–3, `Age` and `Fare` must stay within their capped ranges, `FarePerPerson` must not exceed `Fare`, and no unexpected columns are allowed. The cleaned file passed every rule. To confirm the schema actually catches problems, I deliberately broke three values in a copy; with `lazy=True`, Pandera reported all three failures together.

## 8. Extra: comparing imputation methods

To test whether the group-median choice for `Age` was a good one, I took the 714 passengers with a known age, hid 163 of those ages at random, filled them back in with three methods, and compared the results with the true values:

| Method | Average error | Std after filling |
|---|---|---|
| Global median | 11.8 years | 12.69 |
| **Group median (title + class)** | **8.6 years** | 13.47 |
| KNN (k = 5, scaled features) | 10.1 years | 13.49 |

(Standard deviation of all known ages: 14.53.)

The group median was the most accurate and preserved the spread about as well as KNN. KNN did worse because its inputs did not include the passenger's title, which is the strongest clue to age. A simple method given the right information beat a more complex one.

## 9. Limitations and next steps

- Capping `Fare` with IQR removes real variation among first-class fares. A log transform could be tested instead.
- Capping `Age` at 58.5 means older passengers can no longer be distinguished from each other.
- The cleaning statistics (medians, IQR bounds) were calculated on the whole dataset. In a real modelling project, they should be calculated on the training set only and then applied to the test set, to avoid data leakage.
- A natural next step is to train a model (e.g. logistic regression) on the cleaned data and compare its accuracy with a model trained on the raw data.
