from pathlib import Path
from src.train import run_pipeline


def test_multilinear_regression_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["backward_elimination"]["metrics"]["r2"] > 0.95
    assert results["rfe"]["metrics"]["r2"] > 0.95
    assert results["backward_elimination"]["num_features"] < results["all_features_count"]
    assert results["rfe"]["optimal_num_features_rfecv"] < results["all_features_count"]

    for fname in [
        "metrics.json",
        "backward_elimination_trace.csv",
        "feature_selection_summary.csv",
        "correlation_heatmap.png",
        "feature_selection_comparison.png",
        "actual_vs_predicted_residuals.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
