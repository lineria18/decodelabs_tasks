# Project 1 - Titanic data cleaning

import pandas as pd
import numpy as np


# ---------------- STEP 1: LOAD AND LOOK AT THE DATA ----------------

df = pd.read_csv("titanic.csv")

print(df.shape)
print(df.head())

# percentage of missing values in each column
print(df.isnull().sum() / len(df) * 100)


# ---------------- STEP 2: MISSING VALUES ----------------

# Embarked: only 2 missing (less than 5%) -> just drop those rows
df = df.dropna(subset=["Embarked"])

# Age: about 20% missing -> fill with a median
# First get the title (Mr, Mrs, Miss...) out of the name
# Name looks like "Braund, Mr. Owen Harris" -> take the part between ", " and "."
df["Title"] = df["Name"].str.split(", ").str[1].str.split(".").str[0]

# fill missing age with the median age of people with the same title and class
df["Age"] = df["Age"].fillna(df.groupby(["Title", "Pclass"])["Age"].transform("median"))

# if anything is still missing, use the overall median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Cabin: 77% missing -> too much to fill
# instead make a new column: 1 if they had a cabin, 0 if not
df["HasCabin"] = df["Cabin"].notnull().astype(int)
df = df.drop(columns=["Cabin"])

print("Missing values left:", df.isnull().sum().sum())


# ---------------- STEP 3: OUTLIERS (IQR) ----------------

# Fare
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
print("Fare outliers:", ((df["Fare"] < lower) | (df["Fare"] > upper)).sum())
df["Fare"] = df["Fare"].clip(lower, upper)   # cap them instead of deleting

# Age
Q1 = df["Age"].quantile(0.25)
Q3 = df["Age"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
print("Age outliers:", ((df["Age"] < lower) | (df["Age"] > upper)).sum())
df["Age"] = df["Age"].clip(lower, upper)


# ---------------- STEP 4: NEW FEATURES ----------------

# 1. family size = siblings/spouse + parents/children + the person
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# 2. is the person travelling alone?
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# 3. fare per person (people on the same ticket shared one fare)
df["TicketCount"] = df.groupby("Ticket")["Ticket"].transform("count")
df["FarePerPerson"] = df["Fare"] / df["TicketCount"]

# 4. clean up the titles: fix spellings, put rare ones in one group
df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
df.loc[~df["Title"].isin(["Mr", "Mrs", "Miss", "Master"]), "Title"] = "Rare"

# 5. age groups
df["AgeGroup"] = pd.cut(df["Age"], bins=[0, 12, 18, 35, 100],
                        labels=["Child", "Teen", "YoungAdult", "Adult"])

# check if the new features matter: survival rate for each group
print(df.groupby("Title")["Survived"].mean())
print(df.groupby("IsAlone")["Survived"].mean())
print(df.groupby("HasCabin")["Survived"].mean())


# ---------------- STEP 5: ENCODING + CORRELATION ----------------

# remove columns we can't use directly
df = df.drop(columns=["PassengerId", "Name", "Ticket"])

# turn text categories into 0/1 columns (one-hot encoding)
df = pd.get_dummies(df, columns=["Sex", "Embarked", "Title", "AgeGroup"],
                    drop_first=True, dtype=int)

# look for pairs of columns that are very similar (correlation above 0.8)
corr = df.corr().abs()
for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        if corr.iloc[i, j] > 0.8:
            print(corr.columns[i], "and", corr.columns[j], "->", round(corr.iloc[i, j], 2))

# the printout shows two pairs:
#   SibSp and FamilySize   -> FamilySize is less related to Survived, drop it
#   Sex_male and Title_Mr  -> Sex_male is (slightly) less related, drop it
print(df.corr()["Survived"].sort_values())
df = df.drop(columns=["FamilySize", "Sex_male"])


# ---------------- STEP 6: FINAL CHECK AND SAVE ----------------

assert df.isnull().sum().sum() == 0      # nothing missing
assert len(df) == 889                    # only the 2 Embarked rows were dropped

df.to_csv("titanic_clean.csv", index=False)
print("Saved:", df.shape)
