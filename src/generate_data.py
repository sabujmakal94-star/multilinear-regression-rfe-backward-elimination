"""Deterministic dataset generator for Multilinear Regression with RFE & Backward Elimination."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_startup_operations_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    rd_spend = rng.uniform(15_000, 220_000, n_samples)
    marketing_spend = rng.uniform(10_000, 420_000, n_samples)
    customer_retention_pct = rng.uniform(55.0, 98.0, n_samples)
    active_enterprise_clients = rng.integers(5, 85, n_samples)
    years_operating = rng.uniform(1.0, 20.0, n_samples)
    region = rng.choice(["North America", "Europe", "Asia-Pacific"], size=n_samples, p=[0.42, 0.33, 0.25])

    # Non-informative / weak / redundant features intentionally included to test feature selection
    admin_misc_fee = rng.uniform(40_000, 160_000, n_samples)
    random_audit_code = rng.integers(100, 999, n_samples)
    office_plant_count = rng.integers(1, 35, n_samples)
    newsletter_font_id = rng.integers(1, 10, n_samples)
    # Highly collinear proxy with rd_spend (tests VIF & RFE pruning)
    collinear_rd_proxy = rd_spend * 1.08 + rng.normal(0, 1200, n_samples)

    region_effect = np.where(region == "North America", 14_500.0, np.where(region == "Europe", 7_500.0, 0.0))
    noise = rng.normal(0, 7_500.0, n_samples)

    annual_profit = (
        28_000.0
        + 0.78 * rd_spend
        + 0.14 * marketing_spend
        + 1_150.0 * customer_retention_pct
        + 820.0 * active_enterprise_clients
        + 1_650.0 * years_operating
        + region_effect
        + noise
    )

    df = pd.DataFrame(
        {
            "rd_spend": np.round(rd_spend, 2),
            "marketing_spend": np.round(marketing_spend, 2),
            "customer_retention_pct": np.round(customer_retention_pct, 2),
            "active_enterprise_clients": active_enterprise_clients,
            "years_operating": np.round(years_operating, 2),
            "region": region,
            "admin_misc_fee": np.round(admin_misc_fee, 2),
            "random_audit_code": random_audit_code,
            "office_plant_count": office_plant_count,
            "newsletter_font_id": newsletter_font_id,
            "collinear_rd_proxy": np.round(collinear_rd_proxy, 2),
            "annual_profit": np.round(annual_profit, 2),
        }
    )
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "startup_operations_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_startup_operations_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset with shape {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
