# High-Spender Classification

**Problem:** On Sep 30, 2026, predict whether each customer's October net spend will be **≥ 250 SAR** (`1` = high spender). Classes: 54.5% / 45.5%, fairly balanced.

**Data:** 420 customers. 9 features built from June–September orders and the customer profile: `avg_order_value`, `frequency`, `spend_last_30d`, `recency_days`, `return_rate`, `loyalty_tier_rank`, `app_sessions_30d`, `annual_income_sar`, `preferred_channel`. Cleaning and feature engineering live in [`../data_prep.py`](../data_prep.py).

**Preprocessing:** median imputation + StandardScaler for numeric columns, mode imputation + One-Hot Encoding for categorical columns, all inside a `Pipeline`.

**Notebook:** [`high_spender_classification.ipynb`](high_spender_classification.ipynb). It covers EDA, preprocessing, models, tuning, comparison and the best model.

## Results (test set, 84 customers)
Tuned with 5-fold stratified CV on the training set (scoring = ROC-AUC).

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **SVC** (linear, C=1) | **0.799** | **0.702** | 0.710 | 0.579 | 0.638 | **0.764** |
| Naive Bayes | 0.769 | 0.702 | **0.724** | 0.553 | 0.627 | 0.756 |
| Logistic Regression (C=0.1) | 0.797 | 0.679 | 0.677 | 0.553 | 0.609 | 0.753 |
| Gradient Boosting | 0.794 | 0.690 | 0.700 | 0.553 | 0.618 | 0.753 |
| Random Forest | 0.798 | 0.667 | 0.656 | 0.553 | 0.600 | 0.747 |
| KNN (k=31) | 0.780 | 0.655 | 0.645 | 0.526 | 0.580 | 0.716 |
| Decision Tree (depth 2) | 0.760 | 0.655 | 0.605 | **0.684** | **0.642** | 0.704 |

Confusion matrices and ROC curves are in the notebook.

## Best model: SVC (linear kernel)
It has the best test ROC-AUC and accuracy and the best CV ROC-AUC. The tuned SVC picked a **linear** kernel, and the other top models are also simple (Logistic Regression, Naive Bayes, depth-2 boosting). The signal is mostly linear (higher order value, September spend and app activity mean a higher chance of being a high spender), and with only 336 training rows the flexible models (Decision Tree, KNN) overfit.

## Conclusion
The top 5 models are within about 0.02 ROC-AUC of each other, so the features matter more than the algorithm. SVC and Logistic Regression perform about the same, and Logistic Regression is easier to explain. Recall (about 58%) is the main weakness. Lowering the decision threshold (for example to 0.40) catches more high spenders at the cost of more false positives.
