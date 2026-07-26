# Data Cleaning & Visualization Project

Cleaning a raw retail sales dataset (missing values, duplicates, outliers) and visualizing key business insights using **Pandas**, **Matplotlib**, and **Seaborn**.

## 📌 Objective
Take a messy, real-world-style dataset and turn it into clean, analysis-ready data — then extract and visualize meaningful insights.

## 📂 Project Structure
```
├── raw_sales_data.csv                 # Raw, uncleaned dataset
├── generate_data.py                   # Script that generated the raw sample data
├── data_cleaning_visualization.py     # Main cleaning + visualization pipeline
├── cleaned_sales_data.csv             # Final cleaned dataset
├── summary_stats.csv                  # Key summary metrics
├── dashboard_overview.png             # 4-panel insights dashboard
├── region_category_heatmap.png        # Revenue heatmap (Region x Category)
├── boxplot_check.png                  # Outlier-check boxplot
└── PROJECT_REPORT.md                  # Full write-up of methodology & findings
```

## 🧹 Data Cleaning Steps
1. **Duplicates** — detected and removed 15 fully duplicated rows.
2. **Text standardization** — fixed inconsistent casing/whitespace (e.g. `" East "`, `"north"`, `"credit card"`).
3. **Missing values**
   - Numeric columns → filled with median
   - Categorical columns → filled with mode
   - Revenue recalculated where missing (`UnitsSold × UnitPrice`)
4. **Outliers** — applied the IQR method (1.5× interquartile range) to cap extreme values in `UnitsSold`, `CustomerAge`, and `Revenue`.

**Result:** 515 → 495 clean rows, zero missing values.

## 📊 Visualizations

### Key Insights Dashboard
![Dashboard](dashboard_overview.png)

### Revenue Heatmap — Region vs Category
![Heatmap](region_category_heatmap.png)

### Outlier Check (Post-Cleaning)
![Boxplot](boxplot_check.png)

## 🔍 Key Findings
- **Top category:** Toys generated the highest total revenue
- **Top region:** East led in total sales
- **Preferred payment mode:** Credit Card
- Monthly revenue shows clear fluctuation, useful for spotting seasonal trends
- Customer age is fairly evenly distributed across 18–70, no single dominant segment

## 🛠️ Tools & Libraries
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn
python generate_data.py                  # (optional) regenerate raw data
python data_cleaning_visualization.py    # run the full pipeline
```

## 📄 Full Report
See [PROJECT_REPORT.md](PROJECT_REPORT.md) for detailed methodology and findings.
