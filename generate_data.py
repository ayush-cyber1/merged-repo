"""
Generates a realistic 'raw' retail sales dataset with common data quality issues:
missing values, duplicates, outliers, inconsistent text formatting.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

n = 500

regions = ["North", "South", "East", "West", "north", "SOUTH", " East "]
categories = ["Electronics", "Clothing", "Groceries", "Furniture", "Toys"]
payment_modes = ["Credit Card", "Cash", "UPI", "Debit Card", "credit card", "CASH"]

dates = pd.date_range("2024-01-01", "2024-12-31", periods=n)

df = pd.DataFrame({
    "OrderID": range(1001, 1001 + n),
    "OrderDate": dates,
    "Region": np.random.choice(regions, n),
    "Category": np.random.choice(categories, n),
    "UnitsSold": np.random.randint(1, 50, n),
    "UnitPrice": np.round(np.random.uniform(5, 500, n), 2),
    "PaymentMode": np.random.choice(payment_modes, n),
    "CustomerAge": np.random.randint(18, 70, n),
})

df["Revenue"] = np.round(df["UnitsSold"] * df["UnitPrice"], 2)

# Inject missing values
for col in ["UnitPrice", "CustomerAge", "Region", "PaymentMode"]:
    idx = np.random.choice(df.index, size=int(n * 0.05), replace=False)
    df.loc[idx, col] = np.nan

# Inject outliers
outlier_idx = np.random.choice(df.index, size=8, replace=False)
df.loc[outlier_idx, "UnitsSold"] = np.random.randint(500, 2000, len(outlier_idx))
df.loc[outlier_idx, "Revenue"] = df.loc[outlier_idx, "UnitsSold"] * df.loc[outlier_idx, "UnitPrice"]

age_outlier_idx = np.random.choice(df.index, size=5, replace=False)
df.loc[age_outlier_idx, "CustomerAge"] = np.random.choice([150, -5, 200], len(age_outlier_idx))

# Inject duplicates
dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

# Shuffle
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("raw_sales_data.csv", index=False)
print("Generated raw_sales_data.csv with", len(df), "rows")
print(df.isna().sum())
