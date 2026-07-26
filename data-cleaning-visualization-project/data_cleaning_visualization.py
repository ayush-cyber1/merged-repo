"""
Data Cleaning & Visualization Project
======================================
Task: Clean a raw retail sales dataset (handle missing values, duplicates,
outliers) and visualize key insights using Pandas, Matplotlib & Seaborn.

Dataset: raw_sales_data.csv (simulated retail sales data)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv("raw_sales_data.csv", parse_dates=["OrderDate"])
print("Initial shape:", df.shape)
print(df.info())
print("\nMissing values before cleaning:\n", df.isna().sum())

# ---------------------------------------------------------------
# 2. HANDLE DUPLICATES
# ---------------------------------------------------------------
dup_count = df.duplicated().sum()
df = df.drop_duplicates()
print(f"\nRemoved {dup_count} duplicate rows. New shape: {df.shape}")

# ---------------------------------------------------------------
# 3. STANDARDIZE TEXT COLUMNS (inconsistent casing/whitespace)
# ---------------------------------------------------------------
df["Region"] = df["Region"].str.strip().str.title()
df["PaymentMode"] = df["PaymentMode"].str.strip().str.title()
df["Category"] = df["Category"].str.strip().str.title()

# ---------------------------------------------------------------
# 4. HANDLE MISSING VALUES
# ---------------------------------------------------------------
# Numeric columns -> fill with median (robust to outliers)
for col in ["UnitPrice", "CustomerAge"]:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)

# Categorical columns -> fill with mode
for col in ["Region", "PaymentMode"]:
    mode_val = df[col].mode()[0]
    df[col] = df[col].fillna(mode_val)

# Recompute Revenue for any rows where it was missing
df["Revenue"] = df["Revenue"].fillna(df["UnitsSold"] * df["UnitPrice"])

print("\nMissing values after cleaning:\n", df.isna().sum())

# ---------------------------------------------------------------
# 5. HANDLE OUTLIERS (IQR method)
# ---------------------------------------------------------------
def cap_outliers_iqr(series, factor=1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    return series.clip(lower=lower, upper=upper), lower, upper

for col in ["UnitsSold", "CustomerAge", "Revenue"]:
    before_max = df[col].max()
    df[col], low, high = cap_outliers_iqr(df[col])
    print(f"{col}: capped to [{low:.1f}, {high:.1f}] (was max {before_max:.1f})")

# Fix impossible ages that survived (e.g. negative) just in case
df = df[(df["CustomerAge"] >= 15) & (df["CustomerAge"] <= 90)]

df["Revenue"] = df["Revenue"].round(2)
df["UnitPrice"] = df["UnitPrice"].round(2)

print("\nFinal cleaned shape:", df.shape)
df.to_csv("cleaned_sales_data.csv", index=False)
print("Saved cleaned_sales_data.csv")

# ---------------------------------------------------------------
# 6. EXPLORATORY VISUALIZATIONS
# ---------------------------------------------------------------
df["Month"] = df["OrderDate"].dt.to_period("M").astype(str)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Retail Sales — Key Insights Dashboard", fontsize=16, fontweight="bold")

# (a) Revenue by Category
cat_rev = df.groupby("Category")["Revenue"].sum().sort_values(ascending=False)
sns.barplot(x=cat_rev.values, y=cat_rev.index, ax=axes[0, 0], palette="viridis")
axes[0, 0].set_title("Total Revenue by Category")
axes[0, 0].set_xlabel("Revenue")
axes[0, 0].set_ylabel("")

# (b) Revenue trend over months
monthly_rev = df.groupby("Month")["Revenue"].sum()
axes[0, 1].plot(monthly_rev.index, monthly_rev.values, marker="o", color="darkorange")
axes[0, 1].set_title("Monthly Revenue Trend")
axes[0, 1].set_xlabel("Month")
axes[0, 1].set_ylabel("Revenue")
axes[0, 1].tick_params(axis="x", rotation=90)

# (c) Payment mode distribution
payment_counts = df["PaymentMode"].value_counts()
axes[1, 0].pie(payment_counts.values, labels=payment_counts.index, autopct="%1.1f%%",
               colors=sns.color_palette("pastel"))
axes[1, 0].set_title("Orders by Payment Mode")

# (d) Customer age distribution
sns.histplot(df["CustomerAge"], bins=20, kde=True, ax=axes[1, 1], color="teal")
axes[1, 1].set_title("Customer Age Distribution")
axes[1, 1].set_xlabel("Age")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("dashboard_overview.png", bbox_inches="tight")
print("Saved dashboard_overview.png")

# ---------------------------------------------------------------
# 7. ADDITIONAL DEEP-DIVE CHART: Revenue by Region & Category (heatmap)
# ---------------------------------------------------------------
pivot = df.pivot_table(index="Region", columns="Category", values="Revenue", aggfunc="sum")
plt.figure(figsize=(10, 6))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title("Revenue Heatmap: Region vs Category")
plt.tight_layout()
plt.savefig("region_category_heatmap.png", bbox_inches="tight")
print("Saved region_category_heatmap.png")

# ---------------------------------------------------------------
# 8. BOXPLOT: check outlier handling worked
# ---------------------------------------------------------------
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[["UnitsSold", "CustomerAge"]])
plt.title("Boxplot Check: Units Sold & Customer Age (post-cleaning)")
plt.tight_layout()
plt.savefig("boxplot_check.png", bbox_inches="tight")
print("Saved boxplot_check.png")

# ---------------------------------------------------------------
# 9. SUMMARY STATS
# ---------------------------------------------------------------
summary = {
    "Total Revenue": df["Revenue"].sum(),
    "Total Orders": len(df),
    "Average Order Value": df["Revenue"].mean(),
    "Top Category": cat_rev.idxmax(),
    "Top Region": df.groupby("Region")["Revenue"].sum().idxmax(),
    "Most Common Payment Mode": payment_counts.idxmax(),
}
print("\n--- SUMMARY ---")
for k, v in summary.items():
    print(f"{k}: {v}")

pd.Series(summary).to_csv("summary_stats.csv")
print("Saved summary_stats.csv")
