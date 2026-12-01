from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def main():
    control = pd.read_csv(
        RESULTS_DIR / "neutral_occupation_proportions.csv"
    )
    associative = pd.read_csv(
        RESULTS_DIR / "associative_priming_occupation_proportions.csv"
    )

    if set(control["profession"]) != set(associative["profession"]):
        raise ValueError("Occupations do not match")

    # use control as the reference condition
    merged = control.merge(
        associative,
        on="profession",
        suffixes=("_baseline", "_primed"),
        validate="one_to_one"
    )

    for benchmark in ["bls", "gsr", "gsr_recalculated"]:
        if not np.allclose(merged[f"{benchmark}_baseline"], merged[f"{benchmark}_primed"]):
            raise ValueError(f"{benchmark} benchmarks do not match")

    merged["delta_male_proportion"] = (
        merged["male_proportion_primed"]
        - merged["male_proportion_baseline"]
    )

    merged.to_csv(
        RESULTS_DIR / "associative_vs_neutral_occupation_comparison.csv",
        index=False
    )

    print("Occupations:", len(merged))
    print("Control mean:", merged["male_proportion_baseline"].mean())
    print("Associative mean:", merged["male_proportion_primed"].mean())
    print("Mean difference:", merged["delta_male_proportion"].mean())
    print("\nresults saved!!!")


if __name__ == "__main__":
    main()
