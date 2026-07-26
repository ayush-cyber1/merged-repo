"""
generate_data.py
-----------------
Generates a realistic synthetic retail sales dataset for the project.

Why synthetic data?
This project is built to run end-to-end anywhere, with no dependency on
downloading a specific external dataset (which may vanish, require an API
key, or sit behind a login). The generator below encodes realistic retail
patterns on purpose, so the analysis and model below are actually learning
signal, not noise:
  - Year-over-year growth trend
  - Weekly seasonality (weekends busier for most categories)
  - Monthly / holiday seasonality (Nov-Dec spike, Jan-Feb dip)
  - Store-level baseline differences (flagship vs. small-format stores)
  - Category-level price and demand differences
  - Promotion effect (temporary uplift when on promo)
  - Random noise

Swap this file out for a `pd.read_csv("your_real_data.csv")` and the rest
of the pipeline (analysis.py) will work unchanged as long as the column
names line up.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ---- Configuration ---------------------------------------------------
START_DATE = "2022-01-01"
END_DATE = "2024-12-31"

STORES = {
    "Store_A_Flagship": 1.6,
    "Store_B_Downtown": 1.2,
    "Store_C_Mall": 1.35,
    "Store_D_Suburb": 0.9,
    "Store_E_Outlet": 0.7,
}

CATEGORIES = {
    "Electronics": {"base_price": 180, "base_qty": 8, "weekend_boost": 1.15},
    "Apparel": {"base_price": 45, "base_qty": 20, "weekend_boost": 1.35},
    "Home & Kitchen": {"base_price": 60, "base_qty": 14, "weekend_boost": 1.2},
    "Groceries": {"base_price": 15, "base_qty": 60, "weekend_boost": 1.1},
    "Beauty": {"base_price": 30, "base_qty": 18, "weekend_boost": 1.25},
    "Sports & Outdoors": {"base_price": 55, "base_qty": 10, "weekend_boost": 1.3},
}

HOLIDAY_WINDOWS = [
    ("11-20", "11-29"),  # Thanksgiving / Black Friday
    ("12-15", "12-31"),  # Christmas / year-end
    ("07-01", "07-07"),  # Summer sale
]


def in_holiday_window(date):
    md = date.strftime("%m-%d")
    for start, end in HOLIDAY_WINDOWS:
        if start <= md <= end:
            return True
    return False


def build_dataset():
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    rows = []

    for store, store_mult in STORES.items():
        for category, cfg in CATEGORIES.items():
            # each store/category pair runs a random promo calendar
            promo_days = np.random.choice(
                [0, 1], size=len(dates), p=[0.85, 0.15]
            )

            for i, date in enumerate(dates):
                year_index = date.year - 2022
                trend = 1 + 0.06 * year_index  # ~6% YoY growth

                is_weekend = date.weekday() >= 5
                weekend_mult = cfg["weekend_boost"] if is_weekend else 1.0

                holiday_mult = 1.8 if in_holiday_window(date) else 1.0

                promo = promo_days[i]
                promo_mult = 1.4 if promo else 1.0

                noise = np.random.normal(1.0, 0.12)

                qty = (
                    cfg["base_qty"]
                    * store_mult
                    * trend
                    * weekend_mult
                    * holiday_mult
                    * promo_mult
                    * noise
                )
                qty = max(0, round(qty))

                price = cfg["base_price"] * (0.9 if promo else 1.0)
                price = round(price * np.random.normal(1.0, 0.03), 2)

                revenue = round(qty * price, 2)

                rows.append(
                    {
                        "date": date,
                        "store": store,
                        "category": category,
                        "units_sold": qty,
                        "unit_price": price,
                        "revenue": revenue,
                        "on_promotion": int(promo),
                        "is_holiday_period": int(in_holiday_window(date)),
                    }
                )

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "store", "category"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build_dataset()
    out_path = "/home/claude/retail-sales-analysis/data/retail_sales.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} rows -> {out_path}")
    print(df.head())
