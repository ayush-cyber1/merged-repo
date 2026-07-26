# 🚢 Titanic Survival — Exploratory Data Analysis

An end-to-end EDA project on the classic Titanic passenger dataset: statistical
summaries, visualizations, feature engineering, and correlation analysis to
uncover what actually drove survival.

## 📁 Project Structure

```
titanic-eda/
├── data/
│   ├── titanic.csv            # dataset used by the notebook
│   └── generate_dataset.py    # script that generates titanic.csv (see note below)
├── notebooks/
│   └── titanic_eda.ipynb      # main analysis notebook (fully executed, with outputs)
├── requirements.txt
└── README.md
```

## 📊 What's inside the notebook

1. **Data loading & overview** — shape, dtypes, first look at the data
2. **Missing values** — which columns are incomplete and by how much
3. **Statistical summary** — `describe()` for numeric and categorical columns
4. **Univariate analysis** — distributions of survival, class, sex, age, fare, embarkation
5. **Bivariate analysis** — survival rate broken down by sex, class, and port
6. **Age & fare vs. survival** — KDE and boxplot comparisons
7. **Feature engineering** — title extraction, family size, `IsAlone`, age groups
8. **Correlation analysis** — full correlation matrix + ranked correlation with survival
9. **Multivariate analysis** — survival rate by class × sex (heatmap)
10. **Key insights & conclusions** — summary of findings

## 🔑 Key Findings

- **Overall survival rate: ~38.8%**
- **Sex is the strongest predictor**: women survived at **~73.8%** vs. **~19.1%** for men
- **Class matters almost as much**: 1st class **~61.8%** → 2nd class **~40.6%** → 3rd class **~27.6%**
- **Class and sex compound**: 1st-class women had by far the best odds; 3rd-class men the worst
- **Fare correlates with survival mainly because it proxies for class**, not as an independent effect
- Very young children survived at above-average rates; traveling completely alone was associated with lower survival than traveling with a small family group
- Age and embarkation port are comparatively weak predictors next to sex and class

## 🗃️ About the dataset

`data/titanic.csv` is a **synthetically generated dataset** (891 rows, same
columns as the classic Kaggle/Encyclopedia Titanica Titanic dataset) built so
this project runs **fully offline** with no external downloads. It's
calibrated to match the well-documented real-world statistics of the original
dataset (overall/by-sex/by-class survival rates, age and fare distributions,
embarkation split, etc.) — see `data/generate_dataset.py` for exactly how.

If you'd rather analyze the original data, download `train.csv` from
[Kaggle's Titanic competition](https://www.kaggle.com/competitions/titanic)
(or seaborn's `titanic` dataset) and drop it in as `data/titanic.csv` with the
same column names — every cell in the notebook will run unchanged.

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/<your-username>/titanic-eda.git
cd titanic-eda

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook notebooks/titanic_eda.ipynb
```

## 🛠️ Tech Stack

- Python 3
- pandas, numpy — data wrangling
- matplotlib, seaborn — visualization
- Jupyter Notebook

## 🎯 Purpose

Built as a hands-on exercise in analytical thinking and data exploration:
reading raw tabular data, questioning it systematically, and turning
statistical patterns into a structured, readable narrative.

## 📄 License

MIT — see [LICENSE](LICENSE).
