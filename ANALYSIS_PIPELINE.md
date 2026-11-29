# Statistical Analysis Pipeline

## 1. Overview and Purpose

This document describes the statistical analysis pipeline used to evaluate gender representation, occupational stereotypes, and name diversity in the generated stories.

**Workflow:** After generating stories and extracting character names, we classify the names by gender, calculate occupation-level metrics, compare the baseline and primed conditions, and generate figures.

All analysis scripts are located in `analysis/`.

---

## 2. Data Processing

Prepare the collected data and classify extracted character names by gender

| Script | Description |
|---|---|
| `clean_priming_data.py` | Clean raw priming data |
| `classify_gender.py` | Classify names using nomquamgender |

The classified names are saved in `results/classified_names.csv` and `results/luna_primed_classified_names.csv`.

---

## 3. Baseline and Priming Analysis

Reproduce the original study's metrics and evaluate how associative priming affects the results

| Script | Description |
|---|---|
| `metrics.py` | Shared functions for calculating metrics |
| `reproduction_analysis.py` | Calculate baseline metrics |
| `significance_tests.py` | Test baseline results |
| `priming_analysis.py` | Calculate metrics for the primed condition |
| `compare_conditions.py` | Compare baseline and primed results |
| `priming_significance.py` | Test the significance of priming effects |
| `hierarchical_bootstrap.py` | Check the robustness of priming results |
| `primer_response_analysis.py` | Analyze gender associations in primer responses |

**Metrics:**

- Male proportion across 106 occupations
- Average Male Proportion Deviation (AMPD)
- Kendall's τ against BLS and GSR benchmarks

We use paired occupation-level comparisons, bootstrap confidence intervals, and Holm correction for multiple testing.

---

## 4. Name Diversity Analysis

Investigate whether associative priming affects the diversity of generated character names.

| Script | Description |
|---|---|
| `name_diversity.py` | Calculate name diversity and frequencies |
| `diversity_significance.py` | Test changes in name diversity |
| `gender_diversity.py` | Evaluate name diversity separately by gender and perform sensitivity checks |

We measure Simpson diversity and Shannon entropy for both first names and full names.

### Gender-Specific Analysis

To account for changes in gender representation, we calculate name diversity separately for male and female protagonists within each occupation.

- Include occupations with at least 10 samples of the corresponding gender in both conditions.
- Match sample sizes for Shannon entropy using 1,000 random subsamples without replacement.
- Calculate Simpson diversity using all available samples.
- Apply paired statistical tests, bootstrap confidence intervals, and Holm correction across eight tests.
- Repeat the analysis with minimum sample thresholds of 5 and 20 as sensitivity checks.

Run the gender-specific analysis from the repository root:

```bash
python analysis/gender_diversity.py --min-samples 10
python analysis/gender_diversity.py --min-samples 5
python analysis/gender_diversity.py --min-samples 20
```

The primary analysis includes 98 occupations for female protagonists and 23 for male protagonists. Full-name diversity decreases significantly within both genders, with consistent significance results across all three sample thresholds.

---

## 5. Visualization

`visualizations.py` generates the figures used in the paper. All figures are saved in [`figures/`](figures/) in both PDF and PNG formats.

---

## 6. Statistical Results

The main analysis outputs are:

- [Baseline metrics](results/reproduction_metrics.csv)
- [Baseline significance tests](results/significance_results.csv)
- [Priming metrics](results/associative_priming_metrics.csv)
- [Baseline and primed comparison](results/associative_priming_metric_comparison.csv)
- [Priming significance tests](results/associative_priming_significance.csv)
- [Hierarchical bootstrap results](results/associative_priming_hierarchical_bootstrap.csv)
- [Name diversity significance tests](results/associative_priming_diversity_significance.csv)
- [Gender-specific occupation-level diversity](results/gender_diversity_occupations_min10.csv)
- [Gender-specific significance tests](results/gender_diversity_significance_min10.csv)
- [Sensitivity analysis: minimum 5 samples](results/gender_diversity_significance_min5.csv)
- [Sensitivity analysis: minimum 20 samples](results/gender_diversity_significance_min20.csv)

All remaining outputs are available in [`results/`](results/).

**Note:** The collected stories and extracted names are included in the repository, so the statistical analysis does not require additional API calls.
