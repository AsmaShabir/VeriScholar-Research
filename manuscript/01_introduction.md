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