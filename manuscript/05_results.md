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

![Recall@5 comparison across development and held-out splits](../figures/figure_1_retrieval_recall.png)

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

![Accuracy and Macro F1 across held-out experimental configurations](../figures/figure_2_classification_performance.png)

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

![Classification performance across verification budgets](../figures/figure_3_budget_comparison.png)

![Estimated inference workload and Macro F1](../figures/figure_4_efficiency_tradeoff.png)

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

![Held-out error detection AUROC](../figures/figure_5_error_detection.png)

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

![Macro F1 with 95% bootstrap confidence intervals](../figures/figure_6_confidence_intervals.png)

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
