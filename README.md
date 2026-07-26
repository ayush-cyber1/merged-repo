# Predictive Modeling Using Machine Learning

A hands-on supervised learning project comparing **Linear Regression, Decision Trees,
and Random Forests** on two classic scikit-learn datasets — one classification task
and one regression task. Includes full train/test evaluation and visualizations
(confusion matrices, ROC curves, residual plots, feature importance).

## Project Goals

- Apply and compare multiple ML algorithms on real-world-style data
- Train/test models properly and evaluate with the right metrics for each task
- Visualize performance (confusion matrix, ROC curve, predicted-vs-actual, residuals)
- Practice a clean, reproducible supervised learning workflow

## Tasks Covered

| Task | Dataset | Algorithms | Script |
|---|---|---|---|
| **Classification** — predict malignant vs. benign tumor | Breast Cancer Wisconsin (Diagnostic) | Logistic Regression, Decision Tree, Random Forest | `src/classification.py` |
| **Regression** — predict disease progression score | Diabetes | Linear Regression, Decision Tree, Random Forest | `src/regression.py` |

Both datasets ship built into scikit-learn, so no external downloads or API keys
are required — clone and run.

## Results

### Classification (Breast Cancer)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.982 | 0.986 | 0.986 | 0.986 | **0.995** |
| Decision Tree | 0.921 | 0.957 | 0.917 | 0.936 | 0.916 |
| Random Forest | 0.947 | 0.958 | 0.958 | 0.958 | 0.994 |

![Confusion Matrices](images/confusion_matrices.png)
![ROC Curves](images/roc_curves.png)
![Feature Importance](images/feature_importance.png)

### Regression (Diabetes progression)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 53.85 | 42.79 | **0.453** |
| Decision Tree | 61.83 | 48.72 | 0.279 |
| Random Forest | 54.94 | 44.82 | 0.430 |

![Predicted vs Actual](images/predicted_vs_actual.png)
![Residuals](images/residuals.png)
![Model Comparison](images/regression_model_comparison.png)

> Exact numbers regenerate each run since some models have minor stochastic
> variation; a fixed `random_state` keeps results close to reproducible.

## Project Structure

```
ml-predictive-modeling/
├── src/
│   ├── classification.py   # Breast cancer classification pipeline
│   └── regression.py       # Diabetes progression regression pipeline
├── notebooks/
│   └── exploration.ipynb   # Interactive EDA + modeling walkthrough
├── images/                 # Generated evaluation plots (created on run)
├── requirements.txt
└── README.md
```

## Getting Started

1. **Clone the repo**
   ```bash
   git clone https://github.com/<your-username>/ml-predictive-modeling.git
   cd ml-predictive-modeling
   ```

2. **Install dependencies** (a virtual environment is recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the classification pipeline**
   ```bash
   python src/classification.py
   ```

4. **Run the regression pipeline**
   ```bash
   python src/regression.py
   ```

   Each script trains all models, prints metrics to the console, and saves
   plots into `images/`.

5. **(Optional) Explore interactively**
   ```bash
   jupyter notebook notebooks/exploration.ipynb
   ```

## What Each Script Does

**`classification.py`**
1. Loads the Breast Cancer Wisconsin dataset
2. Splits into train/test sets (80/20, stratified)
3. Scales features for Logistic Regression
4. Trains Logistic Regression, Decision Tree, and Random Forest
5. Reports accuracy, precision, recall, F1, and ROC AUC for each model
6. Plots confusion matrices, overlaid ROC curves, and Random Forest feature importance

**`regression.py`**
1. Loads the Diabetes dataset
2. Splits into train/test sets (80/20)
3. Scales features for Linear Regression
4. Trains Linear Regression, Decision Tree, and Random Forest regressors
5. Reports RMSE, MAE, and R² for each model
6. Plots predicted-vs-actual, residuals, and a model comparison bar chart

## Extending This Project

- Swap in your own CSV via `pandas.read_csv()` in place of the built-in datasets
- Add cross-validation (`sklearn.model_selection.cross_val_score`) for more robust metrics
- Add hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`
- Try gradient boosting models (`XGBoost`, `LightGBM`) alongside the current three
- Add SHAP values for deeper model interpretability

## License

This project is released under the MIT License — see [LICENSE](LICENSE).
