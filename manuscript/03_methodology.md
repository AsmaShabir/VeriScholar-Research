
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
