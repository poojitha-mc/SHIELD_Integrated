# Model evaluation review

`results/model_comparison.json` evaluates both saved checkpoints on the same 2,100 frozen test windows. Each model gets an F1-maximizing decision threshold for each cloud, selected from that cloud's separate validation windows. The test labels are not used to choose the thresholds.

| Model | Validation F1 | Test F1 | Test ROC-AUC | Test false positives | Test false negatives |
|---|---:|---:|---:|---:|---:|
| Standalone LSTM | 1.000 | 0.999 | 1.000 | 0 | 3 |
| Federated LSTM | 0.970* | 0.953 | 0.961 | 94 | 19 |

*The federated validation F1 shown here is the window-count-weighted combination of the three per-cloud validation results; the saved report also records each cloud's value.

| Cloud | Federated test F1 | Test ROC-AUC | False positives | False negatives |
|---|---:|---:|---:|---:|
| AWS | 0.986 | 0.998 | 7 | 3 |
| Azure | 0.975 | 0.998 | 17 | 4 |
| GCP | 0.901 | 0.971 | 70 | 12 |

Cloud-specific calibration reduces GCP false positives from 258 to 70 and improves its test F1 from 0.750 to 0.901. Across all clouds, it improves federated test F1 from 0.883 with one global cutoff to 0.953 with per-cloud cutoffs. The cutoffs are saved in `results/federated_test_metrics.json`, and inference applies the cutoff for the input record's cloud.

The standalone model separates this synthetic test set almost perfectly. That does not establish real-world performance: the generator injects anomalies through pronounced changes in the same numeric features supplied to the model, including request volume, failure rate, hour/data volume, and geographic variance. Additional tests should use subtler, overlapping anomaly distributions and additional random seeds.

Threshold choice changes the federated precision/recall balance. A single global cutoff (`0.291`) gives test F1 `0.883`, 268 false positives, and 30 false negatives. Per-cloud cutoffs selected on validation give test F1 `0.953`, 94 false positives, and 19 false negatives. ROC-AUC stays `0.961` because it does not depend on a decision threshold. Review the operating tradeoff against the intended cost of false alarms versus missed anomalies before deployment.

The comparison is still limited to one generated dataset and one seed. Before making performance claims, repeat training over multiple seeds and assess the models on anomaly patterns that do not follow the generator's strong feature rules.
