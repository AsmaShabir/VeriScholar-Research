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
