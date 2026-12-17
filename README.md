# VeriScholar

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25331693.svg)](https://doi.org/10.5281/zenodo.25331693)

**Research preprint:** [Published on Zenodo](https://doi.org/10.5281/zenodo.25331693)

### Evaluating Retrieval Disagreement and Uncertainty for Resource-Efficient Scientific Claim Verification

**Author:** Asma Shabbir  
**Year:** 2026  
**Research areas:** Natural Language Processing, Information Retrieval, Natural Language Inference, Efficient AI

[Read the research manuscript](VeriScholar_Research_Paper.pdf)

## Overview

VeriScholar investigates whether retrieval disagreement and classifier
uncertainty can guide selective scientific claim verification while
reducing estimated inference workload.

The study compares sparse, dense, and hybrid evidence retrieval, followed
by adaptive verification using pretrained natural language inference models.

## Methodology

- BM25 sparse retrieval
- Dense retrieval using all-MiniLM-L6-v2
- Reciprocal Rank Fusion (RRF)
- Natural Language Inference using nli-distilroberta-base
- Retrieval disagreement using Jaccard distance
- Classifier uncertainty estimation
- Budget-constrained adaptive sentence-window verification
- Bootstrap confidence intervals and statistical comparisons

## Dataset

The experiments use the SciFact benchmark:

- Scientific abstracts: 5,183
- Development claims: 809 (original SciFact training split)
- Held-out evaluation claims: 300 (original SciFact development split)

Only the development claims were used for parameter selection.
The official unlabeled SciFact test split was not used for
reported evaluation metrics.

## Key Results

Hybrid retrieval achieved 90.47% Recall@5 on evidence-bearing
held-out claims.

| Method | Macro F1 | Average NLI Pairs |
|---|---:|---:|
| BM25 | 0.3185 | 5.00 |
| Dense retrieval | 0.3410 | 5.00 |
| Hybrid retrieval | 0.3103 | 5.00 |
| Always verify | 0.4212 | 87.63 |
| Uncertainty routing | 0.3423 | 29.46 |
| Disagreement routing | 0.3178 | 28.39 |
| Combined routing | 0.3423 | 28.55 |
| Random routing | 0.3460 | 29.78 |

At a verification budget of 30%, combined routing reduced the estimated
NLI input-pair workload by 67.42% relative to always performing
two-stage verification.

The reduction was 65.45% relative to direct sentence-window verification.

However, combined routing did not outperform random routing or
uncertainty-only routing. These findings highlight the limitations
of retrieval disagreement as an error-detection signal.

The pair-count reductions are computational workload proxies,
not experimentally demonstrated runtime or energy savings.

## Results Visualization

![Retrieval Performance](figures/figure_1_retrieval_recall.png)

![Classification Performance](figures/figure_2_classification_performance.png)

![Efficiency Trade-off](figures/figure_4_efficiency_tradeoff.png)

## Repository Structure

- `src/` - Retrieval, verification and evaluation implementations
- `experiments/` - Experimental and statistical analysis scripts
- `results/` - Predictions, frozen parameters and evaluation results
- `figures/` - Research visualizations
- `manuscript/` - Individual research manuscript sections
- `requirements.txt` - Principal Python dependencies
- `requirements-lock.txt` - Original experimental environment snapshot

## Installation

The original experiments were conducted using Python 3.11.18
on an Apple M1 MacBook Pro with 16 GB RAM.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The complete environment snapshot is provided for reference.
Dependencies and pretrained-model availability may vary across systems.

## Reproduce Results Without Model Inference

The repository contains cached numerical predictions.

```bash
python -m experiments.prepublication_check
python -m experiments.generate_figures
```

These commands verify the reported classification metrics,
routing parameters and workload calculations.

Article evidence text has been removed from the released cached
predictions. The numerical inference scores remain unchanged.

## Full Experimental Reproduction

Perform a full rerun in a separate fresh working copy.

Download the official SciFact dataset:

```bash
mkdir -p datasets/raw

curl -L \
  https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz \
  -o datasets/raw/data.tar.gz

tar -xzf datasets/raw/data.tar.gz -C datasets/raw
```

The expected dataset path is `datasets/raw/data/`.

Preserve the supplied results separately before starting new inference.

```bash
mv results results_reference
mkdir results

python -m experiments.run_retrieval --split train
python -m experiments.run_experiments --split train

python -m experiments.tune_routing

cp results/tuned_settings.json results/frozen_settings.json

python -m experiments.run_retrieval --split dev
python -m experiments.run_experiments --split dev

python -m experiments.evaluate_final
python -m experiments.error_analysis
python -m experiments.statistical_analysis
python -m experiments.prepublication_check
python -m experiments.generate_figures
```

The experimental batch-routing implementation is located in
`tune_routing.py` and `evaluate_final.py`. The earlier convenience
routing functions in the verification module use different prototype
settings and do not define the reported experimental configuration.

The original pretrained model revision hashes were not recorded.
Exact numerical replication across platforms and model revisions
is therefore not guaranteed.

## Limitations

- Evaluation is limited to a single scientific fact-verification benchmark.
- Classification performance remains modest.
- The NLI model was not fine-tuned specifically for SciFact.
- Combined routing did not establish a statistically reliable advantage
  over uncertainty-only routing.
- Offline budget-constrained selection does not establish online
  deployment performance.
- NLI input-pair counts do not directly measure execution time or energy.

## Research Status

Independent research manuscript prepared in 2026.
The manuscript has not yet undergone formal peer review.

AI-assisted tools were used during development and manuscript
preparation. The author is responsible for the research and its claims.

## Dataset Attribution

This study uses SciFact by Wadden et al. (2020),
"Fact or Fiction: Verifying Scientific Claims."

Dataset and documentation:
https://github.com/allenai/scifact

SciFact claims and annotations are licensed under CC BY 4.0.
The abstract corpus is licensed under ODC-By 1.0.

The original corpus is not redistributed in this repository.
See the dataset repository for detailed licensing terms.

## Citation

Please see `CITATION.cff` for citation information.

