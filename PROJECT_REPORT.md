# Data Cleaning & Visualization Project

## Objective
Clean a raw retail sales dataset and visualize key business insights using Python (Pandas, Matplotlib, Seaborn).

## Dataset
`raw_sales_data.csv` — 515 simulated retail transaction records with the following fields:
OrderID, OrderDate, Region, Category, UnitsSold, UnitPrice, PaymentMode, CustomerAge, Revenue.

The raw data intentionally contained common real-world quality issues:
- Missing values in Region, PaymentMode, UnitPrice, CustomerAge, Revenue
- 15 duplicate rows
- Inconsistent text formatting (e.g. `" East "`, `"north"`, `"credit card"`)
- Extreme outliers in UnitsSold, CustomerAge, and Revenue

## Cleaning Steps
1. **Duplicates** — identified and removed 15 fully duplicated rows.
2. **Text standardization** — trimmed whitespace and standardized casing for Region, Category, and PaymentMode.
3. **Missing values**
   - Numeric columns (UnitPrice, CustomerAge) → filled with column median.
   - Categorical columns (Region, PaymentMode) → filled with column mode.
   - Revenue recomputed from UnitsSold × UnitPrice where missing.
4. **Outliers** — applied the IQR method (1.5× interquartile range) to cap extreme values in UnitsSold, CustomerAge, and Revenue, then dropped a small number of rows with impossible ages that remained.

**Result:** dataset reduced from 515 → 495 clean rows, with zero missing values remaining.

## Visualizations Produced
| File | Insight |
|---|---|
| `dashboard_overview.png` | 4-panel dashboard: revenue by category, monthly revenue trend, payment mode split, customer age distribution |
| `region_category_heatmap.png` | Revenue breakdown across Region × Category |
| `boxplot_check.png` | Confirms outliers were successfully capped |

## Key Findings
- **Top-performing category:** Toys generated the highest total revenue.
- **Top-performing region:** East region led in total sales.
- **Preferred payment mode:** Credit Card was the most common payment method among customers.
- Monthly revenue shows visible fluctuation across the year, useful for identifying seasonal demand patterns.
- Customer age is fairly evenly spread across the 18–70 range, suggesting no single dominant age segment.

## Tools Used
- **Pandas** — data loading, cleaning, aggregation
- **NumPy** — outlier bounds calculation
- **Matplotlib / Seaborn** — all visualizations

## Files in this submission
- `generate_data.py` — creates the raw sample dataset (only needed if regenerating from scratch)
- `raw_sales_data.csv` — raw input data
- `data_cleaning_visualization.py` — full cleaning + visualization pipeline
- `cleaned_sales_data.csv` — final cleaned dataset
- `summary_stats.csv` — key summary metrics
- `dashboard_overview.png`, `region_category_heatmap.png`, `boxplot_check.png` — visual outputs
- `PROJECT_REPORT.md` — this report
