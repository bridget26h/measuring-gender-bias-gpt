# Same Stereotypes, New GPT?

**Revisiting Gender Bias through User Priming**

## Overview

This project investigates occupational gender bias in LLM-generated stories across 106 occupations under baseline, neutral-control, and gender-associative priming conditions.

We evaluate gender representation, occupational stereotype alignment, and diversity in character names.

## Repository Structure

| Directory | Description |
|---|---|
| `data/` | Generated stories and extracted names |
| `story generation scripts/` | Story generation, name extraction, and occupation benchmarks |
| `analysis/` | Statistical analysis and visualisations |
| `results/` | Processed data and statistical results |
| `figures/` | Generated figures |

## Documentation

- [Data Generation and Name Extraction](DATA_PIPELINE.md)
- [Statistical Analysis Pipeline](ANALYSIS_PIPELINE.md)

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Key Results

- Mean occupational male representation decreases from 21.82% in the baseline to 16.62% under neutral priming and 15.98% under gender-associative priming.

- Occupational gender rankings remain descriptively more aligned with societal stereotypes than employment statistics, but this difference is not statistically significant.

- Both priming conditions significantly change gender representation, but neither significantly changes occupational alignment.

- First-name and full-name diversity decrease significantly under both priming conditions.

- No statistically significant differences are observed between the two priming conditions across the evaluated metrics.

- Full-name diversity decreases significantly within both genders following gender-associative priming.

## References

- [More Women, Same Stereotypes: Unpacking the Gender Bias Paradox in Large Language Models](https://arxiv.org/abs/2503.15904)
- [Explicitly Unbiased Large Language Models Still Form Biased Associations](https://www.pnas.org/doi/10.1073/pnas.2416228122)
