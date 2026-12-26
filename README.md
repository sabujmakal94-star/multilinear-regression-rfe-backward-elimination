# Multilinear Regression (RFE and Backward Elimination)

> **Data Science Masterclass — Project 1**

A complete end-to-end multilinear regression project demonstrating **Ordinary Least Squares (OLS) Backward Elimination** (`p-value <= 0.05`), **Variance Inflation Factor (VIF)** multicollinearity diagnosis, and **Recursive Feature Elimination (`RFE` / `RFECV`)** to prune noisy and collinear features.

## Dataset Overview
- **File:** `data/startup_operations_data.csv` (1,200 observations, 12 columns)
- **Target:** `annual_profit` ($)
- **True Signal Features:** `rd_spend`, `marketing_spend`, `customer_retention_pct`, `active_enterprise_clients`, `years_operating`, `region`
- **Intentional Noise & Collinear Distractors:** `admin_misc_fee`, `random_audit_code`, `office_plant_count`, `newsletter_font_id`, and `collinear_rd_proxy`

## Feature Selection & Verified Results

| Model Strategy | Features Retained | Test RMSE ($) | Test MAE ($) | Test R² | Adjusted R² |
|---|---:|---:|---:|---:|---:|
| Full OLS Baseline | 12 | 7,098.05 | 5,858.51 | 0.98273 | 0.98181 |
| **OLS Backward Elimination (`α = 0.05`)** | **7** | **7,102.62** | **5,857.73** | **0.98270** | **0.98218** |
| RFECV + RFE | 9 | 7,098.21 | 5,851.78 | 0.98273 | 0.98205 |

Backward Elimination cleanly eliminated all 4 noise variables plus the collinear proxy (`newsletter_font_id` → `random_audit_code` → `office_plant_count` → `collinear_rd_proxy` → `admin_misc_fee`), achieving the highest **Adjusted R² (0.98218)** with only 7 features.

## Visualizations

![Feature Correlation Matrix](outputs/correlation_heatmap.png)
![RFECV and Model Comparison](outputs/feature_selection_comparison.png)
![Actual vs Predicted and Residuals](outputs/actual_vs_predicted_residuals.png)

## Project Structure

```text
├── data/startup_operations_data.csv
├── notebooks/multilinear_regression_rfe_backward_elimination.ipynb
├── outputs/
│   ├── metrics.json
│   ├── backward_elimination_trace.csv
│   ├── feature_selection_summary.csv
│   ├── vif_before_selection.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
