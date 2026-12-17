# VeriScholar: Evaluating Retrieval Disagreement and Uncertainty for Resource-Efficient Scientific Claim Verification

**Asma Shabbir**

## Abstract

Scientific claim verification requires retrieving relevant evidence and determining whether it supports or contradicts a given claim. Although additional evidence processing may improve verification performance, it introduces computational overhead. This study investigates whether retrieval disagreement and classifier uncertainty can guide the selective application of additional verification.

We introduce VeriScholar, an experimental framework integrating sparse retrieval, dense retrieval, reciprocal rank fusion, natural language inference, and budget-constrained adaptive verification. Experiments are conducted using the SciFact dataset, comprising 5,183 scientific abstracts, 809 claims for development and parameter selection, and 300 held-out claims for evaluation.

Hybrid retrieval achieves a Recall@5 of 90.47% on the held-out split. With separately optimized thresholds, additional sentence-window verification increases observed Macro F1 from 0.3103 to 0.4212 but increases the average number of natural language inference pairs from 5.00 to 87.63 per claim. At a 30% verification budget, combined uncertainty and disagreement routing achieves a Macro F1 of 0.3423 while reducing inference-pair requirements by 67.42% relative to always performing additional verification.

However, the combined strategy does not demonstrate an advantage over uncertainty-only or random routing. Paired bootstrap analysis further indicates that its improvement over initial hybrid classification remains uncertain.

These findings highlight the limitations of retrieval disagreement as an adaptive verification signal and demonstrate the importance of evaluating computational savings alongside classification effectiveness and strong control baselines.

**Keywords:** Scientific claim verification, hybrid retrieval, natural language inference, retrieval disagreement, adaptive verification, computational efficiency, SciFact.