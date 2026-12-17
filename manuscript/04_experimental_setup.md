# 4. Experimental Setup

## 4.1 Dataset

The experiments are conducted using SciFact [1], a publicly available benchmark for scientific claim verification.

The corpus contains 5,183 scientific abstracts. Each claim is associated with a unique identifier, claim text, and, where available, annotated evidence documents and sentence-level rationales.

The original SciFact training split is used for experimental development and hyperparameter selection. The original development split is reserved for held-out evaluation.

The official test split is not used in this study.

### Dataset Distribution

| Category | Development (original training split) | Held-out (original development split) |
|---|---:|---:|
| SUPPORTS | 332 | 124 |
| REFUTES | 173 | 64 |
| NO_INFORMATION | 304 | 112 |
| Total | 809 | 300 |

The development split contains 505 claims with annotated supporting or refuting evidence, while the held-out split contains 188 such claims.

Retrieval effectiveness metrics are calculated only for claims containing annotated evidence. Classification metrics are calculated across all claims in the respective split.

Gold evidence identifiers and claim labels are used exclusively for evaluation and development-stage parameter selection. They are not provided as inputs to the retrieval or inference models.

## 4.2 Implementation Environment

The experimental framework is implemented in Python using publicly available machine learning libraries and pretrained models.

Experiments were conducted on an Apple M1 MacBook Pro with 16 GB of unified memory, using the PyTorch Metal Performance Shaders (MPS) backend. The recorded environment used Python 3.11.18, PyTorch 2.15.0, Transformers 5.27.1, Sentence Transformers 6.3.0, and scikit-learn 1.9.1.

The principal implementation libraries include:

- PyTorch for neural model inference.
- Transformers for pretrained natural language inference.
- Sentence Transformers for dense text representations.
- rank-bm25 for sparse evidence retrieval.
- NumPy for numerical computation.
- Pandas for experimental result processing.
- Scikit-learn for classification evaluation.
- SciPy for statistical testing.
- Matplotlib for experimental visualization.

No paid external language model APIs are required. The pretrained model parameters remain unchanged throughout the experiments.

## 4.3 Model Configuration

The dense retrieval component employs sentence-transformers/all-MiniLM-L6-v2 [11].

The natural language inference component employs cross-encoder/nli-distilroberta-base [12].

The same NLI model is used for initial document-level classification and additional sentence-level verification, ensuring that differences between these configurations are not attributable to different model architectures.

### Experimental Parameters

| Parameter | Value |
|---|---|
| Dense retrieval model | all-MiniLM-L6-v2 |
| NLI model | nli-distilroberta-base |
| Candidates per retrieval method | 20 |
| Final retrieved documents | 5 |
| RRF constant | 60 |
| Embedding batch size | 32 |
| NLI batch size | 16 |
| Maximum NLI input length | 512 tokens |
| Initial evidence threshold | 0.50 |
| Additional verification threshold | 0.80 |
| Combined routing alpha | 0.75 |
| Primary verification budget | 30% |
| Random seed | 42 |
| Bootstrap resamples | 2,000 |

## 4.4 Development and Parameter Selection

An initial pilot experiment involving 20 randomly selected development claims is conducted to validate the classification pipeline and investigate prediction behavior.

Subsequently, the complete development split of 809 claims is processed.

Evidence thresholds are evaluated using the following candidate values:

0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, and 0.99.

The threshold achieving the highest development Macro F1 is selected independently for each initial retrieval configuration and the additional verification configuration.

Combined routing is evaluated using alpha values of 0.25, 0.50, and 0.75. The value achieving the highest development Macro F1 among the combined strategies at the primary 30% verification budget is selected.

All selected parameters are frozen before held-out evaluation.

No model weights are updated using SciFact claims. The development split is used for parameter selection rather than neural model training. After the primary held-out evaluation, a supplementary matched-threshold analysis compares document-level and sentence-window predictions at both already-selected thresholds. This post-hoc diagnostic uses the cached maximum evidence scores and does not select new thresholds, change routing decisions, or overwrite primary results.

## 4.5 Experimental Configurations

Seven primary experimental configurations are evaluated.

| ID | Configuration | Description |
|---|---|---|
| E1 | BM25 | Sparse retrieval followed by initial NLI classification |
| E2 | Dense | Dense retrieval followed by initial NLI classification |
| E3 | Hybrid | RRF-based hybrid retrieval followed by initial NLI classification |
| E4 | Always verify | Hybrid retrieval with additional verification for every claim |
| E5 | Uncertainty-only | Additional verification selected using classifier uncertainty |
| E6 | Disagreement-only | Additional verification selected using retrieval disagreement |
| E7 | Combined | Additional verification selected using weighted uncertainty and disagreement |

Two additional control configurations are included.

Random routing selects claims uniformly at random for additional verification at the same primary verification budget. Results are averaged across 100 random selections using a fixed random seed.

The majority-class baseline predicts the most frequent claim label in the development split for every held-out claim.

The primary comparison between adaptive strategies is conducted at a 30% verification budget, corresponding to 90 of the 300 held-out claims.

Secondary comparisons examine verification budgets of 0%, 10%, 20%, 30%, 40%, 50%, 75%, and 100%.

## 4.6 Retrieval Evaluation Metrics

Retrieval performance is evaluated using Recall@5, Precision@5, Mean Reciprocal Rank at five (MRR@5), and Hit@5.

Recall@5 measures the proportion of annotated evidence documents retrieved within the top five results.

Precision@5 measures the proportion of retrieved documents that correspond to annotated evidence documents.

MRR@5 measures the reciprocal rank of the first relevant document within the top five results, assigning zero when no relevant document is retrieved.

Hit@5 measures whether at least one annotated evidence document appears among the top five retrieved results.

Retrieval latency is also recorded for all claims. Hybrid retrieval latency includes the execution times of sparse retrieval, dense retrieval, and reciprocal rank fusion.

## 4.7 Classification Evaluation Metrics

Classification performance is evaluated using accuracy, macro-averaged precision, macro-averaged recall, and Macro F1.

Macro F1 is treated as the principal classification metric because the dataset contains unequal class frequencies.

Macro averaging assigns equal importance to SUPPORTS, REFUTES, and NO_INFORMATION regardless of their respective frequencies.

Confusion matrices and per-class classification reports are generated to examine prediction behavior.

## 4.8 Routing Evaluation Metrics

The ability of each routing signal to identify incorrect initial classifications is evaluated using the area under the receiver operating characteristic curve (AUROC).

An incorrect initial classification is treated as a positive instance, while a correct initial classification is treated as a negative instance.

An AUROC of 0.5 corresponds to chance-level ranking. Values above 0.5 indicate a positive ability to rank incorrect classifications above correct classifications, while values below 0.5 indicate an inverse ranking tendency.

The number of initially incorrect claims corrected by additional verification and the number of initially correct claims made incorrect are also recorded.

## 4.9 Computational Efficiency Metrics

Computational requirements are estimated using the average number of NLI input pairs required per claim.

Initial classification processes five document-claim pairs. Additional verification processes individual sentences and adjacent two-sentence windows from the retrieved abstracts.

For claims selected for additional verification, computational accounting includes both initial classification and additional verification pairs.

The verification rate and percentage reduction in NLI pairs relative to the always-verify baseline are reported.

Because adaptive strategies are evaluated through offline simulation using precomputed predictions, these metrics represent estimated inference workload rather than directly measured end-to-end runtime.

## 4.10 Statistical Analysis

Statistical uncertainty is evaluated using 2,000 bootstrap resamples with a fixed random seed.

Percentile-based 95% confidence intervals are calculated for classification accuracy and Macro F1.

Paired bootstrap confidence intervals are calculated for selected differences in Macro F1 and retrieval Recall@5 by resampling corresponding claim-level observations.

Exact McNemar tests are used to compare paired classification accuracy. Holm correction is applied across the five selected McNemar comparisons to account for multiple testing.

Bootstrap confidence intervals are reported without multiplicity adjustment and are interpreted accordingly.

The bootstrap analysis is conditional on the existing predictions and routing selections. It does not estimate variation resulting from retraining models or rerouting entirely new batches of claims.

## 4.11 Reproducibility

The framework preserves intermediate retrieval results, raw NLI scores, claim-level predictions, parameter configurations, statistical summaries, and generated figures.

A fixed random seed is used for randomized experimental procedures.

The selected parameter configuration is stored separately before held-out evaluation. Python dependency versions are recorded using a dependency lock file.

These measures support transparent inspection and reproduction of the experimental pipeline.
