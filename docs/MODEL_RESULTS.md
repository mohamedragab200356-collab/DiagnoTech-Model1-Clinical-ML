# Model 1 Results

Model comparison on the held-out test set (61 features, disease target):

| Model | Train Accuracy | Test Accuracy | Test Macro F1 | Test Macro Recall | Accuracy Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hist Gradient Boosting | 0.9845 | 0.9221 | 0.9220 | 0.9221 | 0.0624 |
| Random Forest | 1.0000 | 0.9193 | 0.9192 | 0.9194 | 0.0807 |
| Extra Trees | 1.0000 | 0.9175 | 0.9175 | 0.9175 | 0.0825 |

Hist Gradient Boosting achieved the best test accuracy (0.9221) and macro F1 (0.9220), with the smallest train-test accuracy gap (0.0624), indicating the least overfitting among the three candidates. Source file: `DiagnoTech_Model1_Results.csv`.
