"""
Regression Demo: Predicting Disease Progression
==================================================
Compares Linear Regression, Decision Tree, and Random Forest regressors
on the scikit-learn Diabetes dataset (predicting a quantitative measure
of disease progression one year after baseline). Generates
predicted-vs-actual plots, a residuals plot, and a model comparison
bar chart.

Run:
    python src/regression.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RANDOM_STATE = 42
IMAGES_DIR = os.path.join(os.path.dirname(__file__), "..", "images")
os.makedirs(IMAGES_DIR, exist_ok=True)


def load_data():
    """Load the Diabetes dataset into a DataFrame."""
    data = load_diabetes()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="DiseaseProgression")
    return X, y


def build_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1),
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n{'=' * 55}")
    print(f"Model: {name}")
    print(f"{'=' * 55}")
    print(f"RMSE    : {rmse:.4f}")
    print(f"MAE     : {mae:.4f}")
    print(f"R2 Score: {r2:.4f}")

    return {"name": name, "model": model, "y_pred": y_pred, "rmse": rmse, "mae": mae, "r2": r2}


def plot_predicted_vs_actual(results, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        ax.scatter(y_test, res["y_pred"], alpha=0.3, s=10, color="steelblue")
        lims = [min(y_test.min(), res["y_pred"].min()), max(y_test.max(), res["y_pred"].max())]
        ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
        ax.set_xlabel("Actual Value")
        ax.set_ylabel("Predicted Value")
        ax.set_title(f"{res['name']}\nR2 = {res['r2']:.3f}")
        ax.legend()

    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "predicted_vs_actual.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nSaved: {path}")


def plot_residuals(results, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 4.5))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        residuals = y_test - res["y_pred"]
        ax.scatter(res["y_pred"], residuals, alpha=0.3, s=10, color="darkorange")
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Predicted Value")
        ax.set_ylabel("Residual (Actual - Predicted)")
        ax.set_title(f"{res['name']} Residuals")

    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "residuals.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_model_comparison(results):
    names = [r["name"] for r in results]
    rmse_vals = [r["rmse"] for r in results]
    r2_vals = [r["r2"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.barplot(x=names, y=rmse_vals, hue=names, palette="mako", legend=False, ax=ax1)
    ax1.set_title("RMSE by Model (lower is better)")
    ax1.set_ylabel("RMSE")
    ax1.tick_params(axis="x", rotation=15)

    sns.barplot(x=names, y=r2_vals, hue=names, palette="mako", legend=False, ax=ax2)
    ax2.set_title("R2 Score by Model (higher is better)")
    ax2.set_ylabel("R2 Score")
    ax2.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "regression_model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    models = build_models()
    results = []
    for name, model in models.items():
        if name == "Linear Regression":
            res = evaluate_model(name, model, X_train_scaled, X_test_scaled, y_train, y_test)
        else:
            res = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(res)

    plot_predicted_vs_actual(results, y_test)
    plot_residuals(results, y_test)
    plot_model_comparison(results)

    best = max(results, key=lambda r: r["r2"])
    print(f"\nBest model by R2 Score: {best['name']} ({best['r2']:.4f})")


if __name__ == "__main__":
    main()
