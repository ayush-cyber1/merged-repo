"""
analysis.py
-----------
End-to-end retail sales analysis:
  1. Load + clean data
  2. Exploratory Data Analysis (EDA) with saved visualizations
  3. Feature engineering
  4. Train/test a demand forecasting model (Random Forest)
  5. Evaluate + save results (metrics, plots, feature importance)

Run with:  python3 src/analysis.py
Outputs land in ../images and a metrics summary is printed + saved to
../reports/metrics.json
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "retail_sales.csv")
IMG_DIR = os.path.join(BASE_DIR, "images")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_name"] = df["date"].dt.day_name()
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


# --------------------------------------------------------------------
# EDA
# --------------------------------------------------------------------
def eda(df):
    print("\n=== Dataset overview ===")
    print(f"Rows: {len(df):,} | Date range: {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"Stores: {df['store'].nunique()} | Categories: {df['category'].nunique()}")
    print(f"Total revenue: ${df['revenue'].sum():,.0f}")
    print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    # 1. Monthly revenue trend
    monthly = df.groupby(pd.Grouper(key="date", freq="ME"))["revenue"].sum()
    plt.figure(figsize=(11, 5))
    monthly.plot(marker="o", color="#2563eb")
    plt.title("Monthly Revenue Trend (2022-2024)", fontsize=14, fontweight="bold")
    plt.ylabel("Revenue ($)")
    plt.xlabel("Month")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "01_monthly_revenue_trend.png"))
    plt.close()

    # 2. Revenue by category
    cat_rev = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=cat_rev.values, y=cat_rev.index, hue=cat_rev.index, palette="viridis", legend=False)
    plt.title("Total Revenue by Category", fontsize=14, fontweight="bold")
    plt.xlabel("Revenue ($)")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "02_revenue_by_category.png"))
    plt.close()

    # 3. Revenue by store
    store_rev = df.groupby("store")["revenue"].sum().sort_values(ascending=False)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=store_rev.index, y=store_rev.values, hue=store_rev.index, palette="magma", legend=False)
    plt.title("Total Revenue by Store", fontsize=14, fontweight="bold")
    plt.ylabel("Revenue ($)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "03_revenue_by_store.png"))
    plt.close()

    # 4. Weekday pattern
    weekday_avg = df.groupby("day_name")["revenue"].mean().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(x=weekday_avg.index, y=weekday_avg.values, hue=weekday_avg.index, palette="crest", legend=False)
    plt.title("Average Revenue per Transaction Row by Day of Week", fontsize=13, fontweight="bold")
    plt.ylabel("Avg Revenue ($)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "04_weekday_pattern.png"))
    plt.close()

    # 5. Promotion impact
    promo_avg = df.groupby("on_promotion")["units_sold"].mean()
    plt.figure(figsize=(6, 5))
    sns.barplot(
        x=["No Promotion", "On Promotion"],
        y=promo_avg.values,
        hue=["No Promotion", "On Promotion"],
        palette=["#94a3b8", "#f97316"],
        legend=False,
    )
    plt.title("Avg Units Sold: Promotion vs. No Promotion", fontsize=13, fontweight="bold")
    plt.ylabel("Avg Units Sold")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "05_promotion_impact.png"))
    plt.close()

    # 6. Correlation heatmap
    numeric_cols = ["units_sold", "unit_price", "revenue", "on_promotion", "is_holiday_period", "is_weekend"]
    plt.figure(figsize=(7, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "06_correlation_heatmap.png"))
    plt.close()

    print(f"\nSaved 6 EDA charts to {IMG_DIR}")

    return {
        "total_revenue": float(df["revenue"].sum()),
        "avg_daily_revenue": float(monthly.mean()),
        "top_category": cat_rev.index[0],
        "top_store": store_rev.index[0],
        "promo_lift_pct": float((promo_avg[1] / promo_avg[0] - 1) * 100),
    }


# --------------------------------------------------------------------
# Modeling: forecast daily revenue per store/category
# --------------------------------------------------------------------
def build_features(df):
    model_df = df.copy()

    le_store = LabelEncoder()
    le_category = LabelEncoder()
    model_df["store_enc"] = le_store.fit_transform(model_df["store"])
    model_df["category_enc"] = le_category.fit_transform(model_df["category"])

    # Lag features: previous day's revenue for the same store/category
    model_df = model_df.sort_values(["store", "category", "date"])
    model_df["revenue_lag_1"] = model_df.groupby(["store", "category"])["revenue"].shift(1)
    model_df["revenue_lag_7"] = model_df.groupby(["store", "category"])["revenue"].shift(7)
    model_df["rolling_7_mean"] = model_df.groupby(["store", "category"])["revenue"].transform(
        lambda s: s.shift(1).rolling(7).mean()
    )
    model_df = model_df.dropna(subset=["revenue_lag_1", "revenue_lag_7", "rolling_7_mean"])

    features = [
        "store_enc",
        "category_enc",
        "day_of_week",
        "month",
        "is_weekend",
        "on_promotion",
        "is_holiday_period",
        "revenue_lag_1",
        "revenue_lag_7",
        "rolling_7_mean",
    ]
    X = model_df[features]
    y = model_df["revenue"]
    return X, y, features, model_df


def train_and_evaluate(X, y, features, model_df):
    # Time-based split: last 3 months = test set (more realistic than random split for a forecasting task)
    cutoff = model_df["date"].max() - pd.Timedelta(days=90)
    train_mask = model_df["date"] <= cutoff
    test_mask = model_df["date"] > cutoff

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    model = RandomForestRegressor(
        n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n=== Model performance (held-out last 90 days) ===")
    print(f"MAE:  ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R^2:  {r2:.3f}")

    # Actual vs predicted (aggregated daily across all stores/categories for readability)
    results = model_df[test_mask][["date"]].copy()
    results["actual"] = y_test.values
    results["predicted"] = preds
    daily = results.groupby("date")[["actual", "predicted"]].sum()

    plt.figure(figsize=(12, 5))
    plt.plot(daily.index, daily["actual"], label="Actual", color="#1e293b", linewidth=2)
    plt.plot(daily.index, daily["predicted"], label="Predicted", color="#f97316", linewidth=2, linestyle="--")
    plt.title("Daily Total Revenue: Actual vs. Predicted (Test Period)", fontsize=13, fontweight="bold")
    plt.ylabel("Revenue ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "07_actual_vs_predicted.png"))
    plt.close()

    # Feature importance
    importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=importance.values, y=importance.index, hue=importance.index, palette="flare", legend=False)
    plt.title("Feature Importance (Random Forest)", fontsize=13, fontweight="bold")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "08_feature_importance.png"))
    plt.close()

    print(f"Saved model evaluation charts to {IMG_DIR}")

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "top_feature": importance.index[0],
        "test_period_days": 90,
    }


def main():
    df = load_data()
    eda_results = eda(df)
    X, y, features, model_df = build_features(df)
    model_results = train_and_evaluate(X, y, features, model_df)

    summary = {"eda": eda_results, "model": model_results}
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary saved to reports/metrics.json ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
