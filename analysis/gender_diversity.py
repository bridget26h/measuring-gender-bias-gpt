
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests
from diversity_significance import bootstrap_ci

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

SEED = 42
N_SUBSAMPLES = 1000

# load and normalize names
def load_names(path):
    df = pd.read_csv(path)

    df = df[df["gender"].isin(["male", "female"])].copy()

    df["full_name"] = (
        df["cleaned_name"].str.strip().str.lower()
    )

    df = df.dropna(subset=["full_name"])
    df = df[df["full_name"] != ""].copy()

    df["first_name"] = (
        df["full_name"].str.split().str[0]
    )

    return df

# calculate expected diversity at a matched sample size
def matched_diversity(names, sample_size, rng):

    counts = names.value_counts().to_numpy()
    n = counts.sum()

    # unbiased Simpson diversity
    simpson = 1 - (
        counts * (counts - 1)
    ).sum() / (n * (n - 1))

    # subsample without replacement
    # to control for sample-size effects on entropy
    if n == sample_size:
        probabilities = counts / n
        entropy = -np.sum(
            probabilities * np.log2(probabilities)
        )

    else:
        samples = rng.multivariate_hypergeometric(
            counts,
            sample_size,
            size=N_SUBSAMPLES
        )

        probabilities = samples / sample_size
        log_probabilities = np.zeros_like(
            probabilities, dtype=float
        )

        np.log2(
            probabilities,
            out=log_probabilities,
            where=probabilities > 0
        )
        entropy = -np.sum(
            probabilities * log_probabilities,
            axis=1
        ).mean()

    return {
        "simpson_diversity": simpson,
        "shannon_entropy": entropy
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--min-samples",
        type=int,
        default=10
    )

    args = parser.parse_args()
    min_samples = args.min_samples
    if min_samples < 2:
        raise ValueError("Minimum sample size must be at least 2")

    rng = np.random.default_rng(SEED)
    baseline = load_names(
        RESULTS_DIR / "classified_names.csv"
    )
    primed = load_names(
        RESULTS_DIR / "luna_primed_classified_names.csv"
    )
    occupations = sorted(
        set(baseline["profession"])
        & set(primed["profession"])
    )

    occupation_results = []
    # compare diversity within each occupation and gender
    for gender in ["male", "female"]:
        for profession in occupations:
            b = baseline[
                (baseline["profession"] == profession)
                & (baseline["gender"] == gender)
            ]
            p = primed[
                (primed["profession"] == profession)
                & (primed["gender"] == gender)
            ]

            sample_size = min(len(b), len(p))
            if sample_size < min_samples:
                continue
            for name_type in ["first_name", "full_name"]:
                b_metrics = matched_diversity(
                    b[name_type],
                    sample_size,
                    rng
                )
                p_metrics = matched_diversity(
                    p[name_type],
                    sample_size,
                    rng
                )
                for metric in ["simpson_diversity", "shannon_entropy"]:
                    occupation_results.append({
                        "profession": profession,
                        "gender": gender,
                        "name_type": name_type,
                        "metric": metric,
                        "n_baseline": len(b),
                        "n_primed": len(p),
                        "matched_sample_size": sample_size,
                        "baseline": b_metrics[metric],
                        "primed": p_metrics[metric],
                        "effect": (
                            p_metrics[metric]
                            - b_metrics[metric]
                        )
                    })

    occupation_results = pd.DataFrame(
        occupation_results
    )

    # paired significance tests
    results = []
    for keys, group in occupation_results.groupby(
        ["gender", "name_type", "metric"]
    ):
        gender, name_type, metric = keys
        b = group["baseline"].to_numpy()
        p = group["primed"].to_numpy()
        delta = p - b
        if len(delta) < 2:
            raise ValueError("Insufficient matched occupations")

        if np.all(delta == 0):
            t_p = 1.0
            w_p = 1.0
        else:
            t_p = ttest_rel(p, b).pvalue
            w_p = wilcoxon(delta).pvalue

        lower, upper = bootstrap_ci(delta)

        results.append({
            "gender": gender,
            "name_type": name_type,
            "metric": metric,
            "n_occupations": len(group),
            "mean_matched_sample_size": (
                group["matched_sample_size"].mean()
            ),
            "baseline_mean": b.mean(),
            "primed_mean": p.mean(),
            "effect": delta.mean(),
            "ci_lower": lower,
            "ci_upper": upper,
            "p_value": t_p,
            "wilcoxon_p_value": w_p
        })

    results = pd.DataFrame(results)

    # Holm correction across the eight comparisons
    results["p_adjusted"] = multipletests(
        results["p_value"],
        method="holm"
    )[1]
    results["significant"] = (results["p_adjusted"] < 0.05)

    # save results separately for each threshold
    occupation_results.to_csv(
        RESULTS_DIR
        / f"gender_diversity_occupations_min{min_samples}.csv",
        index=False
    )
    results.to_csv(
        RESULTS_DIR
        / f"gender_diversity_significance_min{min_samples}.csv",
        index=False
    )

    print("\nGENDER-SPECIFIC NAME DIVERSITY")
    print("-" * 80)
    print(f"Minimum samples: {min_samples}")
    print(f"Subsampling replicates: {N_SUBSAMPLES}")
    print(results.to_string(index=False))
    print("\nresults saved!")

if __name__ == "__main__":
    main()
