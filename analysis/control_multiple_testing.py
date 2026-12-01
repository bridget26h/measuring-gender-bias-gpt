from pathlib import Path
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def main():
    control = pd.read_csv(
        RESULTS_DIR / "neutral_significance.csv"
    )
    associative_vs_control = pd.read_csv(
        RESULTS_DIR / "associative_vs_neutral_significance.csv"
    )

    control["comparison"] = "neutral_vs_baseline"
    associative_vs_control["comparison"] = "associative_vs_neutral"

    results = pd.concat(
        [control, associative_vs_control],
        ignore_index=True
    )

    # preserve the original within-comparison correction
    results = results.rename(columns={
        "p_adjusted": "p_adjusted_within_comparison",
        "significant": "significant_within_comparison"
    })

    # Holm correction across the eight additional tests
    results["p_adjusted_joint"] = multipletests(
        results["p_value"],
        method="holm"
    )[1]

    results["significant_joint"] = (
        results["p_adjusted_joint"] < 0.05
    )

    results.to_csv(
        RESULTS_DIR / "neutral_joint_significance.csv",
        index=False
    )

    columns = [
        "comparison",
        "metric",
        "effect",
        "ci_lower",
        "ci_upper",
        "p_value",
        "p_adjusted_joint",
        "significant_joint"
    ]

    print("\nJOINT CONTROL SIGNIFICANCE TESTS")
    print("-" * 80)
    print(results[columns].to_string(index=False))
    print("\nresults saved!")


if __name__ == "__main__":
    main()
