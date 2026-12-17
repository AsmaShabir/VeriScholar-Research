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