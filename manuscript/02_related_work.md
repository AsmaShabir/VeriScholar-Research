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