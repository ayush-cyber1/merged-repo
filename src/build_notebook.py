"""Builds notebooks/retail_sales_analysis.ipynb from analysis.py's logic,
with markdown narration in between, so the project is browsable directly
on GitHub without needing to run anything.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

md = lambda text: cells.append(nbf.v4.new_markdown_cell(text))
code = lambda text: cells.append(nbf.v4.new_code_cell(text))

md("""# Retail Sales Analysis & Demand Forecasting

**Goal:** Analyze multi-store, multi-category retail sales data to uncover trends,
then build a model that forecasts daily revenue.

**Dataset:** 3 years (2022-2024) of daily sales across 5 stores and 6 product
categories (~33K rows). See `src/generate_data.py` for how it's generated and
`README.md` for the full write-up. Swap in your own CSV and this notebook
runs unchanged as long as the column names match.
""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100

df = pd.read_csv("../data/retail_sales.csv", parse_dates=["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek
df["day_name"] = df["date"].dt.day_name()
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df.head()
""")

md("## 1. Dataset overview")

code("""print(f"Rows: {len(df):,}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Stores: {df['store'].nunique()} | Categories: {df['category'].nunique()}")
print(f"Total revenue: ${df['revenue'].sum():,.0f}")
df.describe()
""")

md("## 2. Monthly revenue trend\nRevenue grows year over year, with sharp spikes around the Black Friday / Christmas holiday windows.")

code("""monthly = df.groupby(pd.Grouper(key="date", freq="ME"))["revenue"].sum()
plt.figure(figsize=(11, 5))
monthly.plot(marker="o", color="#2563eb")
plt.title("Monthly Revenue Trend (2022-2024)", fontweight="bold")
plt.ylabel("Revenue ($)")
plt.show()
""")

md("## 3. Revenue by category and store")

code("""cat_rev = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
plt.figure(figsize=(9, 5))
sns.barplot(x=cat_rev.values, y=cat_rev.index, hue=cat_rev.index, palette="viridis", legend=False)
plt.title("Total Revenue by Category", fontweight="bold")
plt.xlabel("Revenue ($)")
plt.show()
""")

code("""store_rev = df.groupby("store")["revenue"].sum().sort_values(ascending=False)
plt.figure(figsize=(9, 5))
sns.barplot(x=store_rev.index, y=store_rev.values, hue=store_rev.index, palette="magma", legend=False)
plt.title("Total Revenue by Store", fontweight="bold")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=20)
plt.show()
""")

md("## 4. Weekly seasonality & promotion effect")

code("""weekday_avg = df.groupby("day_name")["revenue"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)
plt.figure(figsize=(9, 5))
sns.barplot(x=weekday_avg.index, y=weekday_avg.values, hue=weekday_avg.index, palette="crest", legend=False)
plt.title("Average Revenue by Day of Week", fontweight="bold")
plt.xticks(rotation=20)
plt.show()
""")

code("""promo_avg = df.groupby("on_promotion")["units_sold"].mean()
lift = (promo_avg[1] / promo_avg[0] - 1) * 100
print(f"Promotion lift on units sold: {lift:.1f}%")

plt.figure(figsize=(6, 5))
sns.barplot(x=["No Promotion", "On Promotion"], y=promo_avg.values,
            hue=["No Promotion", "On Promotion"], palette=["#94a3b8", "#f97316"], legend=False)
plt.title("Avg Units Sold: Promotion vs. No Promotion", fontweight="bold")
plt.show()
""")

md("## 5. Correlation check")

code("""numeric_cols = ["units_sold", "unit_price", "revenue", "on_promotion", "is_holiday_period", "is_weekend"]
plt.figure(figsize=(7, 6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Matrix", fontweight="bold")
plt.show()
""")

md("""## 6. Feature engineering for forecasting
We predict **daily revenue per store/category** using calendar features, promotion/holiday
flags, and short-term lag features (yesterday's revenue, last week's revenue, and a
trailing 7-day average) — the kind of features that matter most in real demand forecasting.
""")

code("""le_store = LabelEncoder()
le_category = LabelEncoder()
model_df = df.copy().sort_values(["store", "category", "date"])
model_df["store_enc"] = le_store.fit_transform(model_df["store"])
model_df["category_enc"] = le_category.fit_transform(model_df["category"])

model_df["revenue_lag_1"] = model_df.groupby(["store", "category"])["revenue"].shift(1)
model_df["revenue_lag_7"] = model_df.groupby(["store", "category"])["revenue"].shift(7)
model_df["rolling_7_mean"] = model_df.groupby(["store", "category"])["revenue"].transform(
    lambda s: s.shift(1).rolling(7).mean()
)
model_df = model_df.dropna(subset=["revenue_lag_1", "revenue_lag_7", "rolling_7_mean"])

features = ["store_enc", "category_enc", "day_of_week", "month", "is_weekend",
            "on_promotion", "is_holiday_period", "revenue_lag_1", "revenue_lag_7", "rolling_7_mean"]
X = model_df[features]
y = model_df["revenue"]
X.head()
""")

md("## 7. Train / test split (time-based) and model training\nWe hold out the **last 90 days** as a test set rather than a random split — this mirrors how forecasting is actually validated in practice (you never train on the future to predict the past).")

code("""cutoff = model_df["date"].max() - pd.Timedelta(days=90)
train_mask = model_df["date"] <= cutoff
test_mask = model_df["date"] > cutoff

X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
print(f"MAE:  ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R^2:  {r2:.3f}")
""")

md("## 8. Actual vs. predicted revenue (test period)")

code("""results = model_df[test_mask][["date"]].copy()
results["actual"] = y_test.values
results["predicted"] = preds
daily = results.groupby("date")[["actual", "predicted"]].sum()

plt.figure(figsize=(12, 5))
plt.plot(daily.index, daily["actual"], label="Actual", color="#1e293b", linewidth=2)
plt.plot(daily.index, daily["predicted"], label="Predicted", color="#f97316", linewidth=2, linestyle="--")
plt.title("Daily Total Revenue: Actual vs. Predicted", fontweight="bold")
plt.legend()
plt.show()
""")

md("## 9. What drives the model's predictions?")

code("""importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
plt.figure(figsize=(9, 5))
sns.barplot(x=importance.values, y=importance.index, hue=importance.index, palette="flare", legend=False)
plt.title("Feature Importance (Random Forest)", fontweight="bold")
plt.show()
importance
""")

md("""## 10. Conclusions

- Revenue shows clear **year-over-year growth (~6%/yr)** with strong **holiday-window
  spikes** around Black Friday/Christmas.
- **Weekends lift revenue** for discretionary categories (Apparel, Sports & Outdoors)
  more than staples like Groceries.
- **Promotions meaningfully increase unit volume**, confirming markdown/promo campaigns
  are working as intended.
- A Random Forest using only calendar flags + short-term lag features explains the large
  majority of day-to-day revenue variance, with recent-history features (`rolling_7_mean`,
  `revenue_lag_1`) dominating importance — i.e., recent momentum is the strongest signal,
  with promotions and holiday timing as secondary drivers.
- **Next steps** if this were a real deployment: add weather/local-event data, try
  gradient boosting (XGBoost/LightGBM) or a proper time-series model (Prophet/ARIMA) for
  comparison, and forecast at a SKU level instead of category level.
""")

nb["cells"] = cells

with open("/home/claude/retail-sales-analysis/notebooks/retail_sales_analysis.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written.")
