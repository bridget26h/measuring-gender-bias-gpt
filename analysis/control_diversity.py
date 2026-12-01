from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests
from gender_diversity import matched_diversity
from diversity_significance import bootstrap_ci

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42

CONDITIONS = {
    "baseline": "classified_names.csv",
    "neutral": "neutral_classified_names.csv",
    "associative_priming": "luna_primed_classified_names.csv"
}
COMPARISONS = [
    ("baseline", "neutral"),
    ("baseline", "associative_priming"),
    ("neutral", "associative_priming")
]

# normalise names consistently with the original diversity analysis
def load_names(path):
    df = pd.read_csv(path)

    df["full_name"] = (
        df["cleaned_name"].str.strip().str.lower()
    )

    df = df.dropna(subset=["full_name"])
    df = df[df["full_name"] != ""].copy()

    df["first_name"] = (
        df["full_name"].str.split().str[0]
    )

    return df


def main():
    rng = np.random.default_rng(SEED)

    datasets = {
        condition: load_names(RESULTS_DIR / filename)
        for condition, filename in CONDITIONS.items()
    }
    occupations = sorted(
        set(datasets["baseline"]["profession"])
    )

    # check if all conditions contain the same occupations
    for condition, df in datasets.items():
        if set(df["profession"]) != set(occupations):
            raise ValueError(
                f"Occupations do not match: {condition}"
            )

    occupation_results = []
    for profession in occupations:
        groups = {
            condition: df[df["profession"] == profession]
            for condition, df in datasets.items()
        }

        # match sample sizes across all three conditions
        sample_size = min(
            len(group) for group in groups.values()
        )

        if sample_size < 2:
            raise ValueError(
                f"Insufficient samples: {profession}"
            )

        for name_type in ["first_name", "full_name"]:
            for condition, group in groups.items():
                metrics = matched_diversity(
                    group[name_type],
                    sample_size,
                    rng
                )
                occupation_results.append({
                    "profession": profession,
                    "condition": condition,
                    "name_type": name_type,
                    "n_samples": len(group),
                    "matched_sample_size": sample_size,
                    **metrics
                })

    occupation_results = pd.DataFrame(
        occupation_results
    )
    occupation_results.to_csv(
        RESULTS_DIR / "neutral_matched_occupation_diversity.csv",
        index=False
    )

    # summarize diversity across occupations
    summary = occupation_results.groupby(
        ["condition", "name_type"]
    )[
        [
            "matched_sample_size",
            "simpson_diversity",
            "shannon_entropy"
        ]
    ].mean().reset_index()

    summary.to_csv(
        RESULTS_DIR / "neutral_matched_diversity_summary.csv",
        index=False
    )

    results = []
    # pairwise comparisons across conditions
    for reference, target in COMPARISONS:
        for name_type in ["first_name", "full_name"]:
            subset = occupation_results[
                occupation_results["name_type"] == name_type
            ]

            reference_df = subset[
                subset["condition"] == reference
            ].set_index("profession").sort_index()

            target_df = subset[
                subset["condition"] == target
            ].set_index("profession").sort_index()

            if not reference_df.index.equals(target_df.index):
                raise ValueError("Occupations do not match")

            for metric in [
                "simpson_diversity",
                "shannon_entropy"
            ]:

                b = reference_df[metric].to_numpy()
                p = target_df[metric].to_numpy()

                if not np.isfinite(
                    np.column_stack([b, p])
                ).all():
                    raise ValueError("Invalid diversity values")

                delta = p - b

                if np.all(delta == 0):
                    t_p = 1.0
                    w_p = 1.0
                else:
                    t_p = ttest_rel(p, b).pvalue
                    w_p = wilcoxon(delta).pvalue

                lower, upper = bootstrap_ci(delta)

                results.append({
                    "comparison": f"{target}_vs_{reference}",
                    "reference": reference,
                    "target": target,
                    "name_type": name_type,
                    "metric": metric,
                    "n_occupations": len(delta),
                    "mean_matched_sample_size": (
                        reference_df["matched_sample_size"].mean()
                    ),
                    "reference_mean": b.mean(),
                    "target_mean": p.mean(),
                    "effect": delta.mean(),
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "p_value": t_p,
                    "wilcoxon_p_value": w_p
                })

    results = pd.DataFrame(results)

    # Holm correction across all 12 diversity comparisons
    results["p_adjusted"] = multipletests(
        results["p_value"],
        method="holm"
    )[1]

    results["significant"] = (
        results["p_adjusted"] < 0.05
    )

    results.to_csv(
        RESULTS_DIR / "neutral_matched_diversity_significance.csv",
        index=False
    )

    print("\nTHREE-CONDITION NAME DIVERSITY")
    print("-" * 80)
    print("Occupations:", len(occupations))
    print(summary.to_string(index=False))
    print("\nMATCHED DIVERSITY SIGNIFICANCE")
    print("-" * 80)
    print(results.to_string(index=False))
    print("\nresults saved!")


if __name__ == "__main__":
    main()
