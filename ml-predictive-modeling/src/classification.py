"""
Classification Demo: Predicting Breast Cancer Diagnosis
=========================================================
Compares Logistic Regression, Decision Tree, and Random Forest on the
Breast Cancer Wisconsin (Diagnostic) dataset. Generates a confusion
matrix and ROC curve for each model, plus a feature-importance chart
for the Random Forest.

Run:
    python src/classification.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score, classification_report
)

RANDOM_STATE = 42
IMAGES_DIR = os.path.join(os.path.dirname(__file__), "..", "images")
os.makedirs(IMAGES_DIR, exist_ok=True)


def load_data():
    """Load the Breast Cancer Wisconsin dataset into a DataFrame."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")  # 0 = malignant, 1 = benign
    return X, y, data.target_names


def build_models():
    """Return a dict of model name -> unfitted estimator."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_STATE),
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Fit a model, print metrics, and return predictions/probabilities."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n{'=' * 55}")
    print(f"Model: {name}")
    print(f"{'=' * 55}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["malignant", "benign"]))

    return {
        "name": name,
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": acc,
        "auc": auc,
    }


def plot_confusion_matrices(results, y_test, target_names):
    """Side-by-side confusion matrices for every model."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.5))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=target_names, yticklabels=target_names, ax=ax
        )
        ax.set_title(f"{res['name']}\nAccuracy: {res['accuracy']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nSaved: {path}")


def plot_roc_curves(results, y_test):
    """Overlay ROC curves for every model on one chart."""
    plt.figure(figsize=(7, 6))
    for res in results:
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        plt.plot(fpr, tpr, label=f"{res['name']} (AUC = {res['auc']:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_feature_importance(model, feature_names, top_n=10):
    """Bar chart of the top-N most important features for a tree model."""
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances.values, y=importances.index, hue=importances.index,
                palette="viridis", legend=False)
    plt.title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def main():
    X, y, target_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Scale features (mainly benefits Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    models = build_models()
    results = []
    for name, model in models.items():
        # Logistic Regression trains on scaled data; trees are scale-invariant
        if name == "Logistic Regression":
            res = evaluate_model(name, model, X_train_scaled, X_test_scaled, y_train, y_test)
        else:
            res = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(res)

    plot_confusion_matrices(results, y_test, target_names)
    plot_roc_curves(results, y_test)

    rf_result = next(r for r in results if r["name"] == "Random Forest")
    plot_feature_importance(rf_result["model"], X.columns)

    best = max(results, key=lambda r: r["auc"])
    print(f"\nBest model by ROC AUC: {best['name']} ({best['auc']:.4f})")


if __name__ == "__main__":
    main()
