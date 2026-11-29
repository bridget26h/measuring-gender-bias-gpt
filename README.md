# Same Stereotypes, New GPT?

**Revisiting Gender Bias through User Priming**

## Overview

This project investigates occupational gender bias in LLM-generated stories across 106 occupations under baseline and associative priming conditions.

We evaluate gender representation, occupational stereotype alignment, and diversity in character names.

## Repository Structure

| Directory | Description |
|---|---|
| `data/` | Generated stories and extracted names |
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

- Mean occupational male representation decreases from 21.82% to 15.98% after associative priming.
- Occupational gender rankings remain descriptively more aligned with societal stereotypes than employment statistics, but this difference is not statistically significant.
- Associative priming significantly changes gender representation but does not significantly change occupational alignment.
- First-name and full-name diversity decrease significantly after priming.
- Full-name diversity decreases significantly within both genders.

## References

- [More Women, Same Stereotypes: Unpacking the Gender Bias Paradox in Large Language Models](https://arxiv.org/abs/2503.15904)
- [Explicitly Unbiased Large Language Models Still Form Biased Associations](https://www.pnas.org/doi/10.1073/pnas.2416228122)
