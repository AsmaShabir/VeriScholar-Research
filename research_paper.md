# VeriScholar: Evaluating Retrieval Disagreement and Uncertainty for Resource-Efficient Scientific Claim Verification

**Asma Shabbir**

## Abstract

Scientific claim verification requires retrieving relevant evidence and determining whether it supports or contradicts a given claim. Although additional evidence processing may improve verification performance, it introduces computational overhead. This study investigates whether retrieval disagreement and classifier uncertainty can guide the selective application of additional verification.

We introduce VeriScholar, an experimental framework integrating sparse retrieval, dense retrieval, reciprocal rank fusion, natural language inference, and budget-constrained adaptive verification. Experiments are conducted using the SciFact dataset, comprising 5,183 scientific abstracts, 809 claims for development and parameter selection, and 300 held-out claims for evaluation.

Hybrid retrieval achieves a Recall@5 of 90.47% on the held-out split. With separately optimized thresholds, additional sentence-window verification increases observed Macro F1 from 0.3103 to 0.4212 but increases the average number of natural language inference pairs from 5.00 to 87.63 per claim. At a 30% verification budget, combined uncertainty and disagreement routing achieves a Macro F1 of 0.3423 while reducing inference-pair requirements by 67.42% relative to always performing additional verification.

However, the combined strategy does not demonstrate an advantage over uncertainty-only or random routing. Paired bootstrap analysis further indicates that its improvement over initial hybrid classification remains uncertain.

These findings highlight the limitations of retrieval disagreement as an adaptive verification signal and demonstrate the importance of evaluating computational savings alongside classification effectiveness and strong control baselines.

**Keywords:** Scientific claim verification, hybrid retrieval, natural language inference, retrieval disagreement, adaptive verification, computational efficiency, SciFact.

# 1. Introduction

The rapid growth of scientific literature has increased the difficulty of identifying reliable evidence for scientific claims. Researchers, healthcare professionals, and information-seeking individuals frequently encounter claims that require verification against existing scientific publications. Manually identifying and interpreting relevant evidence can be time-consuming, motivating the development of automated scientific claim verification systems.

Scientific claim verification typically involves two major components: evidence retrieval and evidence-based classification. The retrieval component identifies potentially relevant scientific documents, while the classification component determines whether the retrieved evidence supports, contradicts, or provides insufficient information about a given claim. The SciFact benchmark introduced a structured evaluation framework for this task using scientific claims and annotated evidence from research abstracts [1].

Sparse retrieval methods such as BM25 identify relevant documents through lexical matching, whereas dense retrieval methods employ semantic representations to capture relationships beyond exact keyword overlap. Hybrid retrieval combines these complementary approaches and may improve evidence coverage. However, improved retrieval effectiveness does not necessarily guarantee accurate claim classification.

Natural language inference (NLI) provides a mechanism for evaluating the relationship between a claim and retrieved evidence. Although document-level inference can provide an initial classification, scientific abstracts may contain complex relationships, multiple findings, and contextual information that complicate prediction. Additional sentence-level verification may identify more localized evidence but increases computational requirements.

Performing additional verification for every claim may be inefficient, particularly when an initial prediction is already correct. Adaptive verification offers an alternative by selectively allocating additional computation to claims that are expected to benefit from further processing.

An important challenge is identifying reliable signals for this selection process. Classifier uncertainty is one possible signal, as uncertain predictions may require further examination. Retrieval disagreement provides another potential signal. When sparse and dense retrieval methods identify substantially different documents, their disagreement may reflect differences in evidence interpretation or retrieval difficulty. However, whether this disagreement reliably indicates classification errors or the need for additional verification remains an empirical question.

This study presents VeriScholar, an experimental framework for investigating the effectiveness of retrieval disagreement and classifier uncertainty in budget-constrained scientific claim verification. The framework integrates sparse retrieval, dense retrieval, reciprocal rank fusion, document-level NLI, sentence-level additional verification, and adaptive routing.

Rather than assuming that combining retrieval disagreement and uncertainty necessarily improves verification, this study evaluates their effectiveness against individual routing strategies, random selection, and non-adaptive baselines.

## 1.1 Research Questions

The study addresses the following research questions:

- **RQ1:** How does hybrid retrieval compare with individual sparse and dense retrieval methods in scientific evidence retrieval?
- **RQ2:** Does retrieval disagreement reliably indicate incorrect initial claim classifications?
- **RQ3:** Does combining classifier uncertainty and retrieval disagreement improve adaptive verification compared with individual routing signals at matched verification budgets?
- **RQ4:** To what extent can adaptive verification reduce computational requirements while retaining classification effectiveness?

## 1.2 Research Contributions

The principal contributions of this study are:

1. A unified experimental framework integrating sparse, dense, and hybrid evidence retrieval with document-level and sentence-level natural language inference.

2. A controlled evaluation of retrieval disagreement and classifier uncertainty as routing signals for additional scientific claim verification.

3. A comparative analysis of classification effectiveness and computational requirements across multiple verification budgets, including random routing and always-verify controls.

4. An empirical investigation of the limitations of disagreement-aware routing, supported by held-out evaluation, paired statistical analysis, and classification error analysis.

The study emphasizes transparent evaluation of both positive and negative findings rather than assuming that increased architectural complexity necessarily produces improved performance.

## 1.3 Paper Organization

The remainder of this paper is organized as follows. Section 2 reviews related work in scientific claim verification, evidence retrieval, natural language inference, and adaptive processing. Section 3 describes the proposed experimental methodology. Section 4 presents the experimental setup, dataset, evaluation metrics, and baseline configurations. Section 5 reports the experimental results. Section 6 discusses the findings and error analysis. Section 7 presents the limitations of the study, and Section 8 concludes the paper and identifies directions for future research.

# 2. Related Work

## 2.1 Scientific Claim Verification

Scientific claim verification investigates whether claims are supported or contradicted by evidence from scientific literature.

Wadden et al. [1] introduced SciFact, a benchmark containing expert-written scientific claims associated with evidence-bearing abstracts and annotated rationales. The benchmark provides a structured foundation for evaluating evidence retrieval, rationale identification, and claim verification.

Subsequent research has investigated the importance of contextual information and domain-specific supervision. MultiVerS [2] incorporates full-document context and weak supervision to improve scientific claim verification.

These studies highlight the importance of both evidence identification and contextual reasoning. The present investigation focuses on a complementary problem: determining whether additional evidence processing can be selectively allocated under computational constraints.

## 2.2 Sparse and Dense Evidence Retrieval

Evidence retrieval is a fundamental component of automated claim verification.

BM25 [3] is a widely used probabilistic retrieval approach that estimates document relevance using term frequency, inverse document frequency, and document-length normalization.

Although sparse retrieval is effective when claims and relevant documents share terminology, lexical differences may limit its ability to identify semantically related evidence.

Dense retrieval addresses this limitation by representing claims and documents as continuous vectors. Sentence-BERT [4] introduced an efficient approach to generating sentence embeddings suitable for semantic similarity comparisons.

Sparse and dense retrieval capture different relevance signals. Consequently, combining their rankings may improve evidence coverage.

Reciprocal Rank Fusion, introduced by Cormack et al. [5], provides a rank-based mechanism for integrating multiple retrieval systems without requiring their relevance scores to share a common numerical scale.

This study evaluates sparse, dense, and hybrid retrieval under a consistent experimental configuration.

## 2.3 Natural Language Inference for Evidence Verification

Natural language inference determines the relationship between a premise and a hypothesis. The relationship is commonly categorized as entailment, contradiction, or neutrality.

The Multi-Genre Natural Language Inference corpus [6] provides a benchmark for evaluating inference across multiple textual domains.

In scientific claim verification, retrieved evidence can serve as the premise, while the scientific claim serves as the hypothesis.

However, scientific texts frequently contain specialized terminology, complex relationships, numerical findings, and contextual dependencies. General-purpose NLI models may therefore encounter difficulties when applied directly to scientific evidence.

The present study investigates document-level and sentence-level inference using a pretrained NLI model without additional task-specific fine-tuning.

## 2.4 Adaptive Retrieval and Verification

Adaptive processing has received attention in retrieval-augmented language model research.

Self-RAG [7] introduces a framework that dynamically retrieves information and evaluates retrieved content and generated responses through learned reflection mechanisms.

Corrective Retrieval Augmented Generation (CRAG) [8] investigates the use of retrieval-quality assessment to trigger corrective retrieval actions.

Adaptive-RAG [9] selects retrieval strategies according to estimated question complexity, providing a mechanism for allocating different levels of processing to different questions.

These approaches motivate the broader principle that additional computational effort should be allocated selectively rather than uniformly.

Unlike these generative systems, VeriScholar performs retrieval-based claim classification using natural language inference. Its adaptive component determines whether finer-grained evidence verification should be applied to a claim.

## 2.5 Retrieval Disagreement and Classifier Uncertainty

Classifier uncertainty provides a potential signal for identifying predictions that require additional examination.

However, neural network prediction scores are not necessarily calibrated estimates of correctness. Guo et al. [10] demonstrate the importance of evaluating and improving probability calibration in modern neural networks.

In this study, uncertainty is represented using a heuristic based on proximity to an evidence decision threshold rather than a calibrated probability of classification error.

Retrieval disagreement provides a complementary perspective by measuring differences between the evidence sets returned by sparse and dense retrieval systems.

High disagreement may indicate differences in lexical and semantic matching. Nevertheless, disagreement does not necessarily imply poor retrieval quality or incorrect classification. Different retrieval systems may identify complementary relevant evidence.

The relationship between retrieval disagreement, classification correctness, and the effectiveness of additional verification therefore requires empirical investigation.

## 2.6 Positioning of the Present Study

The reviewed literature establishes the importance of scientific evidence retrieval, contextual inference, uncertainty estimation, and adaptive computational allocation.

VeriScholar investigates these components within a controlled scientific claim verification framework. Specifically, it evaluates whether combining retrieval disagreement with heuristic classifier uncertainty improves the selection of claims for additional sentence-level verification.

The evaluation includes individual routing strategies, random routing, initial classification, and always-verify baselines. Classification effectiveness and estimated inference requirements are examined at matched claim-level verification budgets.

The study does not claim that hybrid retrieval, natural language inference, or adaptive processing are individually novel. Its contribution is an empirical evaluation of their interaction and limitations within the investigated scientific claim verification configuration.

# 3. Methodology

## 3.1 Problem Formulation

Given a scientific claim and a corpus of scientific abstracts,
the objective is to retrieve relevant evidence and predict
one of three claim-level labels: SUPPORTS, REFUTES,
or NO_INFORMATION.

The proposed experimental framework investigates whether
selective additional verification can improve classification
effectiveness while limiting computational requirements.

## 3.2 Sparse Evidence Retrieval

BM25 is employed as the sparse retrieval baseline.
Scientific abstracts are indexed using their titles
and abstract text. Claims and documents are tokenized
using lowercase word-level tokenization.

For each claim, BM25 produces a ranked list of candidate
documents based on lexical relevance.

## 3.3 Dense Evidence Retrieval

Dense retrieval is implemented using the pretrained
all-MiniLM-L6-v2 sentence embedding model.

Scientific documents and claims are represented as
normalized dense vectors.

Document relevance is calculated using cosine similarity
between the claim embedding and document embeddings.

Corpus embeddings are cached to avoid repeated encoding.

## 3.4 Hybrid Evidence Retrieval

Sparse and dense retrieval rankings are combined using
Reciprocal Rank Fusion (RRF).

The RRF score for a document d is calculated as:

$$
RRF(d)=\sum_{r\in R_d}
\frac{1}{60+\operatorname{rank}_r(d)}
$$

Where:

- d represents a candidate document.
- R_d represents the retrieval rankings containing d.
- rank_r(d) represents the position of d in ranking r.
- 60 is the RRF constant.

The top 20 candidates from each retrieval method are
considered during fusion. The five highest-ranked
documents are retained for claim classification.

Documents absent from a retrieval ranking contribute
zero to the corresponding fusion term.

## 3.5 Retrieval Disagreement

Retrieval disagreement is quantified using the complement
of Jaccard similarity between the document identifier
sets returned by BM25 and dense retrieval.

$$
D=1-\frac{|B_5\cap E_5|}{|B_5\cup E_5|}
$$

Where:

- D represents retrieval disagreement.
- B_5 represents the top-five BM25 document identifiers.
- E_5 represents the top-five dense retrieval identifiers.

The disagreement score ranges from zero to one.

A score of zero indicates identical retrieved document
sets, whereas a score of one indicates no overlap.

## 3.6 Initial Claim Classification

Initial classification employs the pretrained
cross-encoder/nli-distilroberta-base natural language
inference model.

Each retrieved document is treated as a premise,
while the scientific claim is treated as a hypothesis.

The model produces probabilities corresponding to
entailment, contradiction, and neutrality.

Entailment is mapped to SUPPORTS, contradiction to
REFUTES, and neutrality to NO_INFORMATION at the
evidence-pair level.

The maximum support and refutation scores across
the retrieved documents are retained.

The strongest evidence score is defined as:

$$
m=\max(p_{\text{support}},p_{\text{refute}})
$$

Where p_support and p_refute represent the maximum
support and refutation scores across retrieved documents.

The claim-level prediction is determined as follows:

$$
\hat{y}=
\begin{cases}
\text{NO\_INFORMATION}, & m<\tau\\
\text{SUPPORTS}, & m\geq\tau
\text{ and }p_{\text{support}}\geq p_{\text{refute}}\\
\text{REFUTES}, & \text{otherwise}
\end{cases}
$$

Where tau represents the evidence decision threshold.

The optimized initial evidence threshold is 0.50,
selected using development data.

## 3.7 Additional Evidence Verification

Additional verification operates at a finer evidence
granularity.

Each retrieved abstract is decomposed into individual
sentences and adjacent two-sentence windows.

Every resulting evidence window is evaluated against
the claim using the same NLI model.

The final prediction is obtained through maximum-score
aggregation with a separately optimized evidence
threshold of 0.80.

This approach increases the number of evidence
comparisons and may identify localized supporting
or contradicting information.

However, it may also introduce misleading predictions
when sentences are evaluated without sufficient
surrounding context.

## 3.8 Classifier Uncertainty

Because the initial aggregation scores do not constitute
calibrated claim-level probabilities, uncertainty is
approximated using proximity to the evidence decision
threshold.

The uncertainty score is calculated as:

$$
U=1-|m-\tau|
$$

Where:

- U represents the heuristic uncertainty score.
- m represents the strongest evidence score.
- tau represents the initial evidence threshold.

Claims with maximum support or refutation scores close
to the threshold receive higher uncertainty scores.

This measure is treated as a heuristic routing signal
rather than a calibrated estimate of prediction
correctness.

The uncertainty measure captures threshold proximity but not ambiguity between competing support and refutation scores. At the initial threshold of 0.50, its theoretical range is 0.50 to 1, whereas disagreement ranges from 0 to 1. These scores are combined without rescaling; their weights should not be interpreted as equal-scale contributions.

## 3.9 Adaptive Verification Strategies

Three adaptive verification strategies are investigated.

### 3.9.1 Uncertainty-Only Routing

Claims are prioritized according to their classifier
uncertainty scores.

$$
S_U=U
$$

### 3.9.2 Disagreement-Only Routing

Claims are prioritized according to their retrieval
disagreement scores.

$$
S_D=D
$$

### 3.9.3 Combined Routing

The combined routing strategy integrates classifier
uncertainty and retrieval disagreement.

$$
S=\alpha U+(1-\alpha)D
$$

Where:

- S represents the combined routing score.
- U represents classifier uncertainty.
- D represents retrieval disagreement.
- alpha controls the relative contribution of each signal.

Three alpha values are evaluated during development:
0.25, 0.50, and 0.75.

The selected value is 0.75, which is frozen before
held-out evaluation.

Therefore, the final combined routing score is:

$$
S=0.75U+0.25D
$$

## 3.10 Budget-Constrained Verification

Claims are ranked in descending order of their routing scores using a stable sort. In held-out evaluation, claims are first ordered by claim identifier, so equal routing scores preserve that order.

Additional verification is applied to the highest-ranked
claims within a predefined verification budget.

The primary comparison uses a 30% verification budget.
Additional budgets are examined to characterize the
relationship between classification performance and
computational requirements.

For selected claims, the additional verification
prediction replaces the initial prediction.

For unselected claims, the initial prediction is retained.

The experiments use offline routing simulation with
precomputed initial and additional verification
predictions.

Consequently, computational efficiency is measured
using the number of NLI input pairs required by each
configuration rather than directly measured end-to-end
inference time.

## 3.11 Computational Efficiency

Computational efficiency is evaluated by comparing the
average number of NLI input pairs required by adaptive
verification against the always-verify baseline.

The percentage reduction in NLI input pairs is
calculated as:

$$
\text{Savings}=
\left(
1-\frac{C_{\text{adaptive}}}
{C_{\text{always}}}
\right)\times100
$$

Where:

- C_adaptive represents the average number of NLI
  input pairs required by an adaptive strategy.
- C_always represents the average number of NLI
  input pairs required by the always-verify baseline.

The primary always-verify baseline includes the five initial document pairs and all additional sentence-window pairs. Pair accounting uses the logical number of evidence comparisons, not cache misses observed during the multi-method experiment. The metric is a proxy for inference workload, not an equivalent reduction in elapsed time. Section 5.8 also reports a sensitivity comparison with direct sentence-window verification that does not require the initial step.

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

# 5. Results

## 5.1 Evidence Retrieval Performance

The retrieval experiments evaluate the effectiveness of BM25, dense retrieval, and hybrid retrieval in identifying annotated scientific evidence.

Table 1 presents retrieval performance on the development split.

**Table 1. Development retrieval performance**

| Method | Recall@5 | Precision@5 | MRR@5 | Hit@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.8913 | 0.1952 | 0.7919 | 0.9050 |
| Dense | 0.8876 | 0.1945 | 0.7798 | 0.9050 |
| Hybrid | 0.9182 | 0.2020 | 0.8285 | 0.9287 |

Hybrid retrieval achieves the highest observed performance across all four retrieval effectiveness metrics.

Table 2 presents the corresponding held-out results.

**Table 2. Held-out retrieval performance**

| Method | Recall@5 | Precision@5 | MRR@5 | Hit@5 | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.8848 | 0.1872 | 0.7783 | 0.9043 | 11.94 |
| Dense | 0.8685 | 0.1872 | 0.7259 | 0.8777 | 10.83 |
| Hybrid | 0.9047 | 0.1915 | 0.7916 | 0.9202 | 22.79 |

Hybrid retrieval achieves a held-out Recall@5 of 90.47%, representing improvements of 1.99 percentage points over BM25 and 3.62 percentage points over dense retrieval.

However, hybrid retrieval introduces additional retrieval latency because it executes both individual retrieval methods and reciprocal rank fusion.

Retrieval effectiveness is evaluated on the 188 held-out claims containing annotated evidence, whereas retrieval latency is measured across all 300 claims.

![Recall@5 comparison across development and held-out splits](figures/figure_1_retrieval_recall.png)

## 5.2 Development Classification and Parameter Selection

Evidence thresholds are optimized using the 809 development claims.

The selected threshold is 0.50 for BM25, dense, and hybrid initial classification. Additional verification uses a separately optimized threshold of 0.80.

The initial hybrid configuration achieves a development Macro F1 of 0.3478, whereas always performing additional verification increases Macro F1 to 0.4772.

At the primary 30% verification budget, uncertainty-only routing achieves a Macro F1 of 0.4165. Disagreement-only routing achieves 0.3665.

Among the combined configurations, an alpha value of 0.75 achieves the highest development Macro F1 of 0.3941.

Although uncertainty-only routing performs better than the combined configurations during development, the best combined configuration is retained to evaluate the original research question.

All selected parameters are frozen before held-out evaluation.

## 5.3 Held-Out Classification Performance

Table 3 presents classification results for the seven primary experimental configurations and two additional controls.

**Table 3. Held-out classification performance**

| Configuration | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| E1: BM25 | 0.3533 | 0.4357 | 0.3723 | 0.3185 |
| E2: Dense | 0.3733 | 0.4150 | 0.3940 | 0.3410 |
| E3: Hybrid | 0.3467 | 0.4136 | 0.3666 | 0.3103 |
| E4: Always verify | 0.4233 | 0.5117 | 0.4689 | 0.4212 |
| E5: Uncertainty | 0.3700 | 0.4612 | 0.3975 | 0.3423 |
| E6: Disagreement | 0.3467 | 0.4229 | 0.3753 | 0.3178 |
| E7: Combined | 0.3700 | 0.4721 | 0.3975 | 0.3423 |
| Random routing | 0.3676 | 0.4509 | 0.3948 | 0.3460 |
| Majority class | 0.4133 | 0.1378 | 0.3333 | 0.1950 |

Always performing additional verification achieves the highest observed classification performance, with an accuracy of 42.33% and Macro F1 of 0.4212.

The combined adaptive strategy improves Macro F1 by 3.20 percentage points relative to initial hybrid classification.

However, its performance is approximately equal to uncertainty-only routing and slightly below the average performance of random routing.

Despite achieving the highest retrieval recall, the hybrid initial classification configuration does not achieve the highest initial classification Macro F1.

Most configurations also fail to outperform the majority-class baseline in accuracy, although all NLI-based configurations achieve higher Macro F1.

![Accuracy and Macro F1 across held-out experimental configurations](figures/figure_2_classification_performance.png)

## 5.4 Computational Efficiency

Table 4 presents the estimated computational requirements of the hybrid verification configurations.

**Table 4. Estimated inference workload**

| Configuration | Verification Rate | Average NLI Pairs | Pair Reduction |
|---|---:|---:|---:|
| Initial hybrid | 0% | 5.00 | 94.29% |
| Always verify | 100% | 87.63 | 0.00% |
| Uncertainty-only | 30% | 29.46 | 66.38% |
| Disagreement-only | 30% | 28.39 | 67.60% |
| Combined | 30% | 28.55 | 67.42% |
| Random routing | 30% | 29.78 | 66.01% |

The combined strategy reduces the average NLI input-pair requirement from 87.63 to 28.55 pairs per claim.

This corresponds to a 67.42% reduction relative to the always-verify configuration.

However, the reduction is accompanied by a Macro F1 decrease of 7.89 percentage points relative to always performing additional verification.

Consequently, computational savings are achieved at the expense of classification effectiveness.

![Classification performance across verification budgets](figures/figure_3_budget_comparison.png)

![Estimated inference workload and Macro F1](figures/figure_4_efficiency_tradeoff.png)

These results characterize the trade-off between additional evidence processing and classification performance. The reported pair reductions do not represent directly measured runtime reductions.

## 5.5 Error Detection Performance

The routing signals are evaluated according to their ability to identify incorrect initial hybrid classifications.

**Table 5. Error detection AUROC**

| Routing Strategy | Development | Held-out |
|---|---:|---:|
| Uncertainty-only | 0.5459 | 0.5316 |
| Disagreement-only | 0.4357 | 0.4234 |
| Combined | 0.5130 | 0.4975 |

Uncertainty-only routing achieves slightly above-chance error detection performance on both splits.

Disagreement-only routing achieves below-chance AUROC on both splits, indicating an inverse ranking tendency in the investigated configuration.

The combined strategy achieves approximately chance-level error detection on the held-out split.

These results do not support the hypothesis that higher retrieval disagreement reliably identifies incorrect initial classifications.

![Held-out error detection AUROC](figures/figure_5_error_detection.png)

## 5.6 Statistical Analysis

Table 6 presents percentile-based 95% bootstrap confidence intervals for selected held-out classification configurations.

**Table 6. Classification confidence intervals**

| Configuration | Macro F1 | 95% Confidence Interval |
|---|---:|---|
| BM25 | 0.3185 | [0.2642, 0.3725] |
| Dense | 0.3410 | [0.2857, 0.3943] |
| Hybrid | 0.3103 | [0.2583, 0.3597] |
| Always verify | 0.4212 | [0.3644, 0.4742] |
| Uncertainty | 0.3423 | [0.2880, 0.3953] |
| Disagreement | 0.3178 | [0.2659, 0.3680] |
| Combined | 0.3423 | [0.2922, 0.3942] |
| Majority class | 0.1950 | [0.1753, 0.2132] |

![Macro F1 with 95% bootstrap confidence intervals](figures/figure_6_confidence_intervals.png)

\clearpage

Paired bootstrap comparisons provide further insight into differences between verification configurations.

**Table 7. Paired classification comparisons**

| Comparison | Macro F1 Difference | 95% Difference CI | Holm-Adjusted McNemar p |
|---|---:|---|---:|
| Combined vs Hybrid | 0.0320 | [-0.0039, 0.0691] | 0.8886 |
| Combined vs Uncertainty | -0.00004 | [-0.0229, 0.0227] | 1.0000 |
| Combined vs Disagreement | 0.0245 | [-0.0159, 0.0637] | 0.8886 |
| Combined vs Always verify | -0.0789 | [-0.1288, -0.0277] | 0.1762 |
| Always verify vs Hybrid | 0.1109 | [0.0497, 0.1700] | 0.0959 |

The confidence interval for the Macro F1 difference between combined and initial hybrid classification includes zero. Therefore, the observed improvement remains statistically uncertain.

The unadjusted bootstrap intervals indicate higher Macro F1 for always verify relative to both initial hybrid and combined routing.

None of the five paired accuracy comparisons reaches statistical significance at the 0.05 level following Holm correction.

Retrieval comparisons are presented in Table 8.

**Table 8. Paired retrieval Recall@5 comparisons**

| Comparison | Recall Difference | 95% Confidence Interval |
|---|---:|---|
| Hybrid vs BM25 | 0.0199 | [-0.0160, 0.0572] |
| Hybrid vs Dense | 0.0362 | [0.0025, 0.0723] |

The unadjusted bootstrap interval excludes zero for the hybrid-versus-dense comparison but not for the hybrid-versus-BM25 comparison.

## 5.7 Classification Error Analysis

The combined strategy selects 90 held-out claims for additional verification.

Across the complete held-out split, additional verification corrects 20 initially incorrect classifications while changing 13 initially correct classifications into incorrect predictions.

**Table 9. Combined routing outcomes**

| Outcome | Claims | Mean Disagreement | Mean Routing Score |
|---|---:|---:|---:|
| Corrected | 20 | 0.8363 | 0.9064 |
| Harmed | 13 | 0.8422 | 0.9090 |
| Remained correct | 91 | 0.7767 | 0.7434 |
| Remained incorrect | 176 | 0.7281 | 0.7482 |

Corrected and harmed claims exhibit similar average disagreement and routing scores.

This observation suggests that the combined routing score does not clearly distinguish claims that benefit from additional verification from claims that are negatively affected by it.

The results highlight the importance of evaluating the potential benefit of additional processing rather than relying exclusively on estimated initial prediction difficulty.

## 5.8 Matched-Threshold and Workload Sensitivity Analysis

A post-hoc sensitivity analysis uses the saved evidence scores to compare document-level and sentence-window classification at the same thresholds. Both values were already selected during development; no new hyperparameter is selected on the held-out data.

**Table 10. Matched-threshold classification (Macro F1)**

| Evidence granularity | Threshold | Development | Held-out |
|---|---:|---:|---:|
| Hybrid document-level | 0.50 | 0.3478 | 0.3103 |
| Hybrid document-level | 0.80 | 0.2756 | 0.2875 |
| Sentence-window verification | 0.50 | 0.4179 | 0.3940 |
| Sentence-window verification | 0.80 | 0.4772 | 0.4212 |

Sentence-window classification yields higher observed Macro F1 at both fixed thresholds, on both splits. The held-out gains are 8.37 and 13.37 percentage points at thresholds 0.50 and 0.80, respectively. This suggests that the original observed improvement is not attributable solely to using a different threshold. However, the comparison remains descriptive and cannot isolate evidence localization from the increased number of comparisons or the effects of maximum-score aggregation.

The two-stage always-verify baseline averages 87.63 NLI pairs per claim: 5.00 initial document pairs and 82.63 additional sentence-window pairs. If direct sentence-window verification bypasses initial classification while retaining the same sentence-window predictions, its estimated workload is 82.63 pairs per claim. Combined routing requires 28.55 pairs, a 65.45% reduction relative to this direct alternative, versus 67.42% relative to the primary two-stage baseline. Both comparisons measure logical NLI input pairs rather than measured runtime.

## 5.9 Per-Class Classification Performance

**Table 11. Held-out per-class F1**

| Configuration | SUPPORTS | REFUTES | NO_INFORMATION |
|---|---:|---:|---:|
| Initial hybrid | 0.1549 | 0.3176 | 0.4583 |
| Always verify | 0.3976 | 0.4245 | 0.4414 |
| Combined | 0.2083 | 0.3497 | 0.4689 |

Always verify increases F1 most substantially for SUPPORTS, but its NO_INFORMATION F1 decreases slightly. Combined routing leaves SUPPORTS performance low. These class-specific results reinforce the limitations of the prototype and the importance of reporting Macro F1 alongside accuracy.

# 6. Discussion

## 6.1 Effectiveness of Hybrid Evidence Retrieval

The experimental results demonstrate that hybrid retrieval achieves higher observed evidence recall than either sparse or dense retrieval independently.

This finding is consistent with the complementary nature of lexical and semantic retrieval. Sparse retrieval emphasizes shared terminology, while dense retrieval can identify semantically related documents despite differences in wording.

Reciprocal rank fusion combines these retrieval signals without requiring direct normalization of their relevance scores.

Nevertheless, the improvement over BM25 remains statistically uncertain under the reported paired bootstrap analysis. The improvement over dense retrieval is supported by an unadjusted confidence interval excluding zero.

The results therefore provide qualified support for hybrid retrieval rather than establishing universal superiority.

## 6.2 Retrieval Effectiveness and Classification Performance

An important finding is that improved evidence retrieval does not necessarily translate into improved claim classification.

Although hybrid retrieval achieves the highest Recall@5, its initial classification Macro F1 is lower than that of both individual retrieval configurations.

This discrepancy indicates that retrieving relevant documents and correctly interpreting their contents are distinct challenges.

Potential contributing factors include the limitations of the pretrained NLI model, the presence of irrelevant or misleading retrieved evidence, document truncation, and the maximum-score aggregation strategy.

These explanations remain hypotheses because the current experiments do not independently isolate their effects.

The findings emphasize that retrieval quality should not be used as the sole indicator of end-to-end scientific verification effectiveness.

## 6.3 Benefits and Risks of Additional Verification

With separately optimized thresholds, additional sentence-level verification increases observed held-out Macro F1 from 0.3103 to 0.4212 when applied to every claim. The supplementary matched-threshold comparison in Section 5.8 shows higher observed Macro F1 for sentence-window processing at both thresholds. This addresses the threshold confound descriptively without isolating the role of context, evidence count, or score aggregation.

Evaluating individual sentences and adjacent sentence windows may allow the inference model to identify localized evidence that is difficult to recognize within complete abstracts.

However, additional verification does not consistently improve individual predictions.

Always performing additional verification corrects 56 initially incorrect classifications but harms 33 initially correct classifications.

Similarly, combined adaptive routing corrects 20 claims while harming 13.

One possible explanation is that sentence-level processing removes contextual information required to interpret scientific findings accurately. Another is that evaluating many evidence windows increases the opportunity for an incorrectly high support or contradiction score to dominate maximum-score aggregation.

Further controlled experiments would be required to establish the relative importance of these mechanisms.

## 6.4 Limitations of Retrieval Disagreement as a Routing Signal

The original motivation for retrieval disagreement is that substantially different evidence sets may indicate difficult claims requiring additional examination.

However, the experimental results do not support this assumption within the investigated configuration.

Disagreement-only routing achieves an error detection AUROC of 0.4357 on the development split and 0.4234 on the held-out split.

These below-chance results indicate that greater retrieval disagreement is not a reliable positive indicator of initial classification errors.

A possible interpretation is that different retrieval methods identify complementary relevant evidence. Conversely, agreement between retrieval methods does not guarantee that the shared evidence is sufficient or correctly interpreted.

The Jaccard-based disagreement measure captures document-set overlap but does not evaluate evidence relevance, semantic consistency, or reasoning difficulty.

Therefore, retrieval disagreement alone may provide insufficient information for determining whether additional verification is necessary.

## 6.5 Effectiveness of Combined Adaptive Routing

The combined routing strategy achieves a held-out Macro F1 of 0.3423 at a 30% verification budget.

Although this represents an observed improvement over initial hybrid classification, the paired bootstrap confidence interval includes zero.

The combined strategy also fails to establish an advantage over uncertainty-only routing. Their classification performance is nearly identical, while the combined strategy requires slightly fewer estimated NLI pairs.

Furthermore, random routing achieves a slightly higher average Macro F1 than either strategy.

This result highlights the importance of strong control baselines. An adaptive strategy should demonstrate benefits beyond those obtainable by simply applying additional processing to a randomly selected subset of claims.

The present results do not establish that the proposed combination provides such benefits.

## 6.6 Error Detection Versus Verification Benefit

Identifying an incorrect initial classification and identifying a claim that will benefit from additional verification are related but distinct objectives.

An incorrect initial prediction may remain incorrect after additional processing. Similarly, an initially correct prediction may become incorrect.

The error analysis demonstrates that corrected and harmed claims receive similar mean disagreement and combined routing scores.

Consequently, routing strategies based exclusively on estimated prediction difficulty may fail to identify the expected benefit of additional computation.

Future routing mechanisms could instead estimate the probability that additional verification will correct an error, while accounting for the risk of damaging an initially correct prediction.

## 6.7 Qualitative Evidence Analysis

Six illustrative held-out claims were examined
after the primary evaluation to investigate potential
failure mechanisms. These examples were purposively
selected and are not statistically representative.

### Evidence Localization

For claim 50, concerning AIRE expression in skin
tumors, the annotated supporting document was
successfully retrieved. However, initial document-level
classification predicted REFUTES.

Additional sentence-level verification identified
the annotated supporting sentence with a support
score of 0.9490, producing the correct benchmark label.

This example illustrates how finer-grained evidence
processing may recover information missed during
document-level inference.

### Competing Evidence Signals

For claim 70, concerning PPM1D activation and
suppression of p53 function, additional verification
identified annotated supporting evidence.

However, the maximum support and refutation scores
were 0.9796 and 0.9675, respectively.

These competing scores illustrate a limitation of
maximum-score aggregation, which selects the strongest
score without explicitly representing ambiguity
between competing evidence signals.

### False Contradiction

For claim 132, concerning aspirin and PGE2 production,
additional verification incorrectly changed the
benchmark-consistent NO_INFORMATION prediction
to REFUTES.

The selected sentence discussed the role of PGE2
in tumor progression but did not establish a
contradictory relationship between aspirin and
PGE2 production.

Despite this, the model assigned a refutation
score of 0.9885.

This example illustrates how topically related
information may be incorrectly interpreted as
contradictory evidence.

### Scientific Scope and Context

For claim 597, concerning decreasing cervical
cancer incidence, additional verification changed
an initially correct SUPPORTS prediction to REFUTES.

The selected evidence discussed unchanged incidence
for a particular cancer subtype, whereas other
annotated evidence described declining incidence.

This example suggests that differences in scientific
scope and population context may contribute to
incorrect sentence-level inference.

### Complex Evidence Interpretation

For claim 3, concerning rare genetic variants,
the annotated document was successfully retrieved,
but both verification stages predicted NO_INFORMATION.

The relationship between the claim and its annotated
evidence involves indirect scientific reasoning.

This example demonstrates that retrieving an
annotated document does not necessarily ensure
successful claim classification.

### Potential Missed Verification Opportunities

For claim 49, concerning ADAR1 and Dicer interactions,
initial classification predicted NO_INFORMATION.

Additional verification identified an annotated
two-sentence evidence window and produced the
benchmark-consistent SUPPORTS label with a
support score of 0.8736.

This example illustrates the potential benefit
of additional verification for certain initially
incorrect predictions.

### Interpretation

The inspected examples suggest several potential
failure mechanisms:

- Failure to identify localized supporting evidence.
- Competing support and contradiction scores.
- Incorrect interpretation of related information.
- Loss of scientific scope and contextual information.
- Difficulty interpreting indirect scientific evidence.

These observations are exploratory and do not
establish the frequency or causal contribution of
individual failure mechanisms.

The examples are interpreted relative to SciFact
annotations rather than as independent assessments
of scientific truth.

## 6.8 Natural Language Inference Sanity Check

A supplementary qualitative sanity check evaluates the NLI model using three synthetic premise-hypothesis pairs representing supporting, contradicting, and unrelated evidence.

The model correctly identifies the supporting example with a score of 0.9923 and the contradicting example with a score of 0.9954.

However, it classifies an unrelated premise concerning sleep quality as contradicting a claim concerning blood pressure reduction, assigning a contradiction score of 0.6051.

This example illustrates a failure to distinguish insufficient information from contradiction.

Such behavior is particularly relevant to scientific claim verification, where retrieved documents may discuss related topics without providing sufficient evidence to support or refute a specific claim.

The sanity check is illustrative rather than statistically representative. Additional controlled evaluation would be necessary to quantify this failure mode across the dataset.

## 6.9 Computational Trade-Offs

At a 30% verification budget, the combined strategy reduces estimated NLI input-pair requirements by 67.42% relative to the two-stage always-verify baseline, or by 65.45% relative to bypassing the initial stage and directly performing sentence-window verification.

However, this reduction is accompanied by a Macro F1 decrease of 7.89 percentage points.

The unadjusted paired bootstrap confidence interval indicates lower Macro F1 for the combined configuration relative to always verify.

Therefore, the results demonstrate a computational trade-off rather than equivalent classification effectiveness at reduced computational cost.

Whether this trade-off is acceptable depends on the application requirements. In high-stakes scientific or healthcare settings, the observed classification performance would be insufficient to justify autonomous verification decisions.

## 6.10 Summary of Research Questions

RQ1: Hybrid retrieval achieves the highest observed evidence recall, with qualified statistical support for its improvement over dense retrieval.

RQ2: Retrieval disagreement does not reliably identify incorrect initial classifications in the investigated configuration.

RQ3: Combining uncertainty and retrieval disagreement does not establish an advantage over uncertainty-only or random routing.

RQ4: Adaptive verification substantially reduces estimated inference workload, but the reduction is accompanied by lower classification effectiveness relative to always performing additional verification.

Overall, the findings demonstrate that additional verification can improve classification performance, but selecting claims that genuinely benefit from additional processing remains an unresolved challenge.

# 7. Limitations

## 7.1 Dataset Generalizability

The experimental evaluation is conducted using a single scientific claim verification benchmark, SciFact.

Although SciFact provides annotated scientific claims and evidence, the findings may not generalize to other scientific domains, larger document collections, general-purpose fact-checking datasets, or real-world information verification scenarios.

The official SciFact development split is used for held-out evaluation. The official test split is not evaluated.

## 7.2 Pretrained Model Limitations

The framework employs a general-purpose pretrained NLI model without additional scientific claim verification fine-tuning.

The model may encounter difficulties interpreting specialized terminology, numerical relationships, scientific reasoning, and distinctions between contradiction and insufficient evidence.

The qualitative sanity check identifies an instance in which unrelated evidence is incorrectly classified as contradictory.

The relatively low overall classification performance limits the practical applicability of the current implementation.

Furthermore, the absence of task-specific fine-tuning does not independently establish that the pretrained models have never encountered benchmark-related material during their original training.

## 7.3 Evidence Aggregation

The classification framework uses maximum-score aggregation across retrieved documents or sentence windows.

This strategy does not explicitly model interactions between multiple evidence sources, contradictory findings, or the reliability of individual documents.

Evaluating many sentence windows may increase the probability of selecting an incorrectly high inference score.

Sentence-level processing may also remove contextual information required for accurate interpretation.

## 7.4 Input Length and Context

The NLI model processes inputs using a maximum sequence length of 512 tokens.

Long scientific abstracts may therefore be truncated during document-level classification.

Additional sentence-level verification reduces individual input lengths but may omit broader contextual relationships.

The effect of truncation is not independently quantified in this study.

## 7.5 Heuristic Uncertainty Estimation

Classifier uncertainty is estimated using distance from an evidence decision threshold.

This score is not a calibrated probability of prediction error and does not explicitly account for competing support and refutation scores.

More sophisticated uncertainty estimation methods may produce different routing behavior. The uncertainty and disagreement scores have different theoretical ranges at the selected threshold and were combined without normalization; future comparisons could examine scale-normalized combinations.

## 7.6 Retrieval Disagreement Representation

Retrieval disagreement is measured using the complement of Jaccard similarity between the top-five sparse and dense document sets.

The measure does not consider document ranking positions, relevance scores, semantic similarity between different documents, or evidence quality.

The negative findings concerning disagreement are therefore specific to the investigated representation and experimental configuration.

## 7.7 Offline Routing Simulation

Adaptive verification is evaluated using precomputed initial and additional verification predictions.

Claims are ranked within a complete evaluation batch to satisfy a fixed verification budget.

This procedure does not demonstrate independent real-time routing for individual incoming claims.

The experimental results should therefore be interpreted as an offline assessment of budget-constrained selection strategies.

## 7.8 Computational Cost Measurement

Computational requirements are estimated using the number of NLI input pairs.

Different input pairs may have different sequence lengths, batching characteristics, and processing requirements.

Consequently, pair counts do not directly represent execution time, energy consumption, memory usage, or financial cost.

The reported computational reductions should not be interpreted as equivalent reductions in these quantities. The primary comparison assumes a two-stage always-verify pipeline. A supplementary direct sentence-window workload comparison is included in Section 5.8; neither comparison measures deployment latency.

## 7.9 Statistical and Experimental Scope

The held-out evaluation contains 300 claims, limiting the precision of some statistical comparisons.

Bootstrap confidence intervals are conditional on the existing predictions and routing selections.

They do not capture variability associated with different pretrained models, alternative dataset splits, or rerouting newly sampled batches.

The bootstrap intervals are not adjusted for multiple comparisons.

Additionally, random routing is evaluated through 100 random selections, while the primary adaptive strategies use fixed selections. The reported comparison against random routing is descriptive rather than a paired statistical demonstration of superiority or inferiority.

## 7.10 Baseline and Evidence Evaluation Scope

The study compares internal retrieval and verification configurations, random routing, and majority-class prediction.

It does not include a comprehensive comparison against fine-tuned or state-of-the-art scientific claim verification systems.

Furthermore, the evaluation focuses on document retrieval and claim-level classification. Sentence-level rationale accuracy is not independently evaluated.

The qualitative error analysis identifies prediction transitions but does not systematically annotate their underlying causes. The supplementary matched-threshold comparison is post-hoc and descriptive; it cannot distinguish the effects of evidence granularity from the larger number of candidate pairs and maximum-score aggregation.

## 7.11 Practical and Ethical Considerations

The current framework should be considered an experimental research prototype rather than a reliable autonomous scientific verification service.

Incorrect support or refutation predictions may misrepresent scientific evidence.

The system should not be used as a substitute for expert review, particularly in healthcare, scientific decision-making, or other high-stakes applications.

Future deployment would require substantially stronger validation, calibrated uncertainty, transparent evidence presentation, and appropriate human oversight.

# 8. Conclusion and Future Work

This study introduced VeriScholar, an experimental framework for evaluating retrieval disagreement and classifier uncertainty as routing signals for resource-efficient scientific claim verification.

The framework integrates BM25, dense retrieval, reciprocal rank fusion, pretrained natural language inference, and additional sentence-level evidence verification.

Experiments conducted using the SciFact benchmark demonstrate that hybrid retrieval achieves the highest observed evidence recall, reaching a held-out Recall@5 of 90.47%.

With separately optimized thresholds, additional verification increases observed held-out Macro F1 from 0.3103 to 0.4212 when applied to every claim, but substantially increases the estimated inference workload.

At a 30% verification budget, the combined adaptive strategy achieves a Macro F1 of 0.3423 while reducing NLI input-pair requirements by 67.42% relative to always performing additional verification.

However, the combined strategy does not establish an advantage over uncertainty-only or random routing. Retrieval disagreement also fails to reliably identify incorrect initial classifications, achieving a held-out error detection AUROC of 0.4234.

The findings demonstrate that improved evidence retrieval does not necessarily guarantee improved claim classification and that greater architectural complexity does not automatically produce more effective adaptive verification.

The results further suggest that identifying claims likely to benefit from additional computation requires more than measuring initial prediction uncertainty or retrieval disagreement.

Future research should investigate scientifically fine-tuned inference models, calibrated uncertainty estimation, context-preserving evidence aggregation, relevance-aware disagreement measures, and routing strategies that directly estimate the expected benefit of additional verification.

Evaluation across additional datasets, comparisons with stronger scientific verification systems, sentence-level rationale assessment, and direct runtime measurements would provide a more comprehensive understanding of adaptive verification effectiveness.

Overall, this study contributes an empirical assessment of the limitations and computational trade-offs associated with disagreement-aware scientific claim verification. Its findings emphasize the importance of transparent evaluation, strong control baselines, and the reporting of negative results when developing resource-efficient artificial intelligence systems.

# References

[1] D. Wadden, S. Lin, K. Lo, L. L. Wang, M. van Zuylen, A. Cohan, and H. Hajishirzi, "Fact or Fiction: Verifying Scientific Claims," Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2020.

https://aclanthology.org/2020.emnlp-main.609/

[2] D. Wadden, K. Lo, L. L. Wang, A. Cohan, I. Beltagy, and H. Hajishirzi, "MultiVerS: Improving Scientific Claim Verification with Weak Supervision and Full-Document Context," Findings of the Association for Computational Linguistics: NAACL, 2022.

https://aclanthology.org/2022.findings-naacl.6/

[3] S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," Foundations and Trends in Information Retrieval, vol. 3, no. 4, pp. 333–389, 2009.

https://doi.org/10.1561/1500000019

[4] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings Using Siamese BERT-Networks," Proceedings of EMNLP-IJCNLP, 2019.

https://aclanthology.org/D19-1410/

[5] G. V. Cormack, C. L. A. Clarke, and S. Büttcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval, 2009.

https://doi.org/10.1145/1571941.1572114

[6] A. Williams, N. Nangia, and S. R. Bowman, "A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference," Proceedings of NAACL-HLT, 2018.

https://aclanthology.org/N18-1101/

[7] A. Asai, Z. Wu, Y. Wang, A. Sil, and H. Hajishirzi, "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection," International Conference on Learning Representations (ICLR), 2024.

https://arxiv.org/abs/2310.11511

[8] S.-Q. Yan, J.-C. Gu, Y. Zhu, and Z.-H. Ling, "Corrective Retrieval Augmented Generation," arXiv preprint arXiv:2401.15884, 2024.

https://arxiv.org/abs/2401.15884

[9] S. Jeong, J. Baek, S. Cho, S. J. Hwang, and J. Park, "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity," Proceedings of NAACL-HLT, 2024.

https://aclanthology.org/2024.naacl-long.389/

[10] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," Proceedings of the 34th International Conference on Machine Learning (ICML), 2017.

https://proceedings.mlr.press/v70/guo17a.html

[11] Sentence Transformers, "all-MiniLM-L6-v2," pretrained model card. Hugging Face.

https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

[12] Sentence Transformers Cross-Encoders, "nli-distilroberta-base," pretrained model card. Hugging Face.

https://huggingface.co/cross-encoder/nli-distilroberta-base
