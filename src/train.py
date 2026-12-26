"""Multilinear Regression with OLS Backward Elimination and Recursive Feature Elimination (RFE)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

sns.set_theme(style="whitegrid", palette="deep")


def compute_adjusted_r2(r2: float, n: int, p: int) -> float:
    return float(1.0 - (1.0 - r2) * (n - 1) / (n - p - 1))


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    adj_r2 = compute_adjusted_r2(r2, len(y_true), n_features)
    return {"rmse": round(rmse, 3), "mae": round(mae, 3), "r2": round(r2, 5), "adjusted_r2": round(adj_r2, 5)}


def compute_vif_table(X: pd.DataFrame) -> pd.DataFrame:
    X_const = sm.add_constant(X, has_constant="add")
    vifs = []
    for i, col in enumerate(X_const.columns):
        if col == "const":
            continue
        vifs.append({"feature": col, "vif": round(float(variance_inflation_factor(X_const.values, i)), 3)})
    return pd.DataFrame(vifs).sort_values("vif", ascending=False).reset_index(drop=True)


def backward_elimination_ols(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    significance_level: float = 0.05,
) -> tuple[list[str], pd.DataFrame, Any]:
    """Iteratively remove features with p-value > significance_level, and prune severe VIF redundancy if needed."""
    remaining = list(X_train.columns)
    trace_rows: list[dict[str, Any]] = []
    step = 0

    while len(remaining) > 1:
        X_const = sm.add_constant(X_train[remaining], has_constant="add")
        model = sm.OLS(y_train, X_const).fit()
        pvalues = model.pvalues.drop("const")
        worst_feature = str(pvalues.idxmax())
        worst_pvalue = float(pvalues.max())

        trace_rows.append(
            {
                "step": step,
                "num_features": len(remaining),
                "candidate_removed": worst_feature if worst_pvalue > significance_level else "None (converged)",
                "max_p_value": round(worst_pvalue, 6),
                "adj_r2": round(float(model.rsquared_adj), 6),
                "aic": round(float(model.aic), 2),
                "bic": round(float(model.bic), 2),
            }
        )

        if worst_pvalue > significance_level:
            remaining.remove(worst_feature)
            step += 1
        else:
            break

    final_model = sm.OLS(y_train, sm.add_constant(X_train[remaining], has_constant="add")).fit()
    return remaining, pd.DataFrame(trace_rows), final_model


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    data_path = root / "data" / "startup_operations_data.csv"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X_raw = df.drop(columns=["annual_profit"])
    y = df["annual_profit"]

    # One-hot encode categorical region (drop first to avoid dummy trap)
    X_encoded = pd.get_dummies(X_raw, columns=["region"], drop_first=True, dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

    # 1. Baseline: All features
    lr_full = LinearRegression().fit(X_train, y_train)
    pred_full = lr_full.predict(X_test)
    metrics_full = evaluate_regression(y_test.to_numpy(), pred_full, X_train.shape[1])

    # VIF diagnostics before selection
    vif_before = compute_vif_table(X_train)
    vif_before.to_csv(out_dir / "vif_before_selection.csv", index=False)

    # 2. OLS Backward Elimination
    be_features, be_trace, be_ols_model = backward_elimination_ols(X_train, y_train, significance_level=0.05)
    be_trace.to_csv(out_dir / "backward_elimination_trace.csv", index=False)

    lr_be = LinearRegression().fit(X_train[be_features], y_train)
    pred_be = lr_be.predict(X_test[be_features])
    metrics_be = evaluate_regression(y_test.to_numpy(), pred_be, len(be_features))

    # 3. Recursive Feature Elimination (RFECV + RFE on standardized features)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    rfecv = RFECV(
        estimator=LinearRegression(),
        step=1,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring="r2",
        min_features_to_select=2,
    )
    rfecv.fit(X_train_scaled, y_train)

    rfe_fixed = RFE(estimator=LinearRegression(), n_features_to_select=int(rfecv.n_features_), step=1)
    rfe_fixed.fit(X_train_scaled, y_train)
    rfe_features = [col for col, keep in zip(X_train.columns, rfe_fixed.support_) if keep]

    lr_rfe = LinearRegression().fit(X_train[rfe_features], y_train)
    pred_rfe = lr_rfe.predict(X_test[rfe_features])
    metrics_rfe = evaluate_regression(y_test.to_numpy(), pred_rfe, len(rfe_features))

    rfe_ranking = pd.DataFrame(
        {
            "feature": X_train.columns,
            "rfe_rank": rfe_fixed.ranking_,
            "selected_by_rfe": rfe_fixed.support_,
            "selected_by_backward_elim": [c in be_features for c in X_train.columns],
        }
    ).sort_values("rfe_rank")
    rfe_ranking.to_csv(out_dir / "feature_selection_summary.csv", index=False)

    # Visualization 1: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(11, 8.5))
    corr = X_encoded.assign(annual_profit=y).corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.4, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix (Including Collinear & Noise Features)", fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Visualization 2: RFECV Curve & Model Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    n_feats_range = range(2, len(X_train.columns) + 1)
    cv_scores = rfecv.cv_results_["mean_test_score"]
    axes[0].plot(list(n_feats_range), cv_scores, marker="o", linewidth=2, color="#1f77b4")
    axes[0].axvline(rfecv.n_features_, color="#d62728", linestyle="--", label=f"Optimal k = {rfecv.n_features_}")
    axes[0].set_title("RFECV: 5-Fold Cross-Validated R² vs. Feature Count", fontsize=11)
    axes[0].set_xlabel("Number of Selected Features")
    axes[0].set_ylabel("Mean CV R²")
    axes[0].legend()

    comp_df = pd.DataFrame(
        [
            {"Model": f"Full OLS ({X_train.shape[1]} feats)", "RMSE": metrics_full["rmse"], "Adj_R2": metrics_full["adjusted_r2"]},
            {"Model": f"Backward Elim ({len(be_features)} feats)", "RMSE": metrics_be["rmse"], "Adj_R2": metrics_be["adjusted_r2"]},
            {"Model": f"RFE ({len(rfe_features)} feats)", "RMSE": metrics_rfe["rmse"], "Adj_R2": metrics_rfe["adjusted_r2"]},
        ]
    )
    sns.barplot(data=comp_df, x="Model", y="RMSE", hue="Model", legend=False, palette="viridis", ax=axes[1])
    axes[1].set_title("Test RMSE Across Feature Selection Strategies", fontsize=11)
    axes[1].set_ylabel("Test RMSE ($)")
    for idx, val in enumerate(comp_df["RMSE"]):
        axes[1].text(idx, val + 120, f"{val:,.0f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_selection_comparison.png", dpi=150)
    plt.close(fig)

    # Visualization 3: Actual vs Predicted & Residuals (Backward Elimination & RFE)
    residuals = y_test.to_numpy() - pred_be
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, pred_be, alpha=0.65, color="#2ca02c", edgecolor="white", linewidth=0.4)
    lims = [min(y_test.min(), pred_be.min()), max(y_test.max(), pred_be.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.8, label="Ideal Fit")
    axes[0].set_title("Actual vs. Predicted Profit (Backward Elimination)", fontsize=11)
    axes[0].set_xlabel("Actual Annual Profit ($)")
    axes[0].set_ylabel("Predicted Annual Profit ($)")
    axes[0].legend()

    sns.histplot(residuals, bins=28, kde=True, color="#ff7f0e", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residual Error Distribution (Test Set)", fontsize=11)
    axes[1].set_xlabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted_residuals.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "all_features_count": int(X_train.shape[1]),
        "backward_elimination": {
            "selected_features": be_features,
            "num_features": len(be_features),
            "metrics": metrics_be,
            "ols_adj_r2_train": round(float(be_ols_model.rsquared_adj), 5),
        },
        "rfe": {
            "optimal_num_features_rfecv": int(rfecv.n_features_),
            "selected_features": rfe_features,
            "metrics": metrics_rfe,
        },
        "full_baseline": {
            "num_features": int(X_train.shape[1]),
            "metrics": metrics_full,
        },
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Summary:")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_pipeline()
