"""
Generates data/titanic.csv — a synthetic dataset that reproduces the
well-documented structure and statistics of the classic Titanic passenger
dataset (891 rows, same columns as the widely-used Kaggle/Encyclopedia
Titanica version), built so the project runs fully offline.

Marginal distributions and survival-probability relationships are set to
match publicly reported Titanic statistics (survival ~38% overall, ~74%
for women vs ~19% for men, ~63%/47%/24% by 1st/2nd/3rd class, mean age
~29.7, mean fare ~32.2, embarkation split S/C/Q, etc.). Row-level detail
is randomly generated, not sourced from real passenger records.

If you'd rather use the exact original data, download the "train.csv"
file from Kaggle's Titanic competition (or seaborn's `titanic.csv`) and
drop it into data/titanic.csv with the same column names.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 891

# --- Pclass: 1=216, 2=184, 3=491 (matches published counts) ---
pclass = rng.choice([1, 2, 3], size=N, p=[216/891, 184/891, 491/891])

# --- Sex: 577 male, 314 female ---
sex = rng.choice(["male", "female"], size=N, p=[577/891, 314/891])

# --- Age: right-skewed, mean ~29.7, ~19.9% missing (177/891) ---
age = np.clip(rng.gamma(shape=3.0, scale=10.0, size=N), 0.42, 80)
age = np.round(age, 1)
age_missing_mask = rng.random(N) < (177 / 891)

# --- SibSp / Parch (siblings/spouses, parents/children) ---
sibsp_p = np.array([0.68, 0.235, 0.031, 0.018, 0.008, 0.006, 0.004])
sibsp = rng.choice([0, 1, 2, 3, 4, 5, 8], size=N, p=sibsp_p / sibsp_p.sum())
parch_p = np.array([0.76, 0.132, 0.09, 0.006, 0.005, 0.005, 0.002])
parch = rng.choice([0, 1, 2, 3, 4, 5, 6], size=N, p=parch_p / parch_p.sum())

# --- Fare: driven by class, with noise (mean overall ~32.2) ---
base_fare = {1: 84.0, 2: 20.5, 3: 13.7}
fare = np.array([max(0, rng.gamma(2.0, base_fare[p] / 2.0)) for p in pclass])
fare = np.round(fare, 4)

# --- Embarked: S=644, C=168, Q=77, 2 missing ---
embarked = rng.choice(["S", "C", "Q"], size=N, p=[644/889, 168/889, 77/889])
embarked = embarked.astype(object)
embarked_missing_idx = rng.choice(N, size=2, replace=False)
embarked[embarked_missing_idx] = None

# --- Survival: logistic function of sex, class, age, fare (women/children/1st class first) ---
sex_term = np.where(sex == "female", 2.15, -1.2)
class_term = np.where(pclass == 1, 1.25, np.where(pclass == 2, 0.3, -0.95))
child_term = np.where(age < 12, 1.1, 0.0)
fare_term = 0.003 * (fare - fare.mean())
noise = rng.normal(0, 0.6, size=N)

logit = -0.7 + sex_term + class_term + child_term + fare_term + noise
prob_survive = 1 / (1 + np.exp(-logit))
survived = (rng.random(N) < prob_survive).astype(int)

# --- Names, titles (simplified but realistic-looking) ---
male_first = ["William", "James", "John", "George", "Charles", "Thomas", "Frank", "Henry", "Edward", "Arthur"]
female_first = ["Mary", "Anna", "Elizabeth", "Margaret", "Alice", "Florence", "Bertha", "Helen", "Emily", "Ida"]
surnames = ["Andersson", "Carter", "Johnson", "Williams", "Brown", "Smith", "Nilsson", "O'Brien", "Murphy",
            "Davies", "Palsson", "Sandstrom", "Taylor", "Moore", "Baxter", "Fischer", "Kelly", "Novak", "Ryan", "Bishop"]

names, titles = [], []
for i in range(N):
    surname = rng.choice(surnames)
    if sex[i] == "male":
        is_child = age[i] < 14 and not age_missing_mask[i]
        title = "Master" if is_child else rng.choice(["Mr", "Dr", "Rev"], p=[0.94, 0.03, 0.03])
        first = rng.choice(male_first)
    else:
        title = rng.choice(["Mrs", "Miss"], p=[0.45, 0.55])
        first = rng.choice(female_first)
    names.append(f"{surname}, {title}. {first}")
    titles.append(title)

df = pd.DataFrame({
    "PassengerId": np.arange(1, N + 1),
    "Survived": survived,
    "Pclass": pclass,
    "Name": names,
    "Sex": sex,
    "Age": np.where(age_missing_mask, np.nan, age),
    "SibSp": sibsp,
    "Parch": parch,
    "Ticket": [f"T{rng.integers(10000, 99999)}" for _ in range(N)],
    "Fare": fare,
    "Cabin": [None if rng.random() < 0.77 else f"{rng.choice(list('ABCDEFG'))}{rng.integers(1, 120)}" for _ in range(N)],
    "Embarked": embarked,
})

df.to_csv("/home/claude/titanic-eda/data/titanic.csv", index=False)
print(df.shape)
print(df["Survived"].mean())
print(df.groupby("Sex")["Survived"].mean())
print(df.groupby("Pclass")["Survived"].mean())
print(df["Age"].mean(), df["Age"].isna().sum())
print(df["Fare"].mean())
