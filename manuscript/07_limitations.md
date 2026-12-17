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
