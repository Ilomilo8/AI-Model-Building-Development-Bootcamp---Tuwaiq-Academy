# Next-Month Spend Regression

**Problem:** On Sep 30, 2026, predict each customer's **October net spend (SAR)**. The target is right-skewed: median 208 SAR, max 5,029 SAR, and 52 customers spent 0.

**Data:** 420 customers. 28 numeric features from June–September orders and the customer profile: RFM, order value statistics, promo, discount, return and cancel rates, channel shares, recent vs previous 30-day spend, monthly trend, tier, income, app sessions, tenure, and more. Cleaning and feature engineering live in [`../data_prep.py`](../data_prep.py).

**Preprocessing:** median imputation (fitted on train) + StandardScaler, inside a `Pipeline`.

**Notebook:** [`spend_regression.ipynb`](spend_regression.ipynb). It covers EDA, preprocessing, models, tuning, comparison and the best model.

## Results (test set, 84 customers)
Tuned with 5-fold CV on the training set (scoring = R²).

| Model | CV R² | Train R² | MAE (SAR) | RMSE (SAR) | R² |
|---|---|---|---|---|---|
| **SVR** (linear, C=300, ε=50) | **0.291** | 0.453 | **172.5** | **238.1** | **0.467** |
| Gradient Boosting | 0.148 | 0.654 | 198.9 | 254.1 | 0.393 |
| Random Forest | 0.225 | 0.545 | 199.3 | 254.6 | 0.390 |
| KNN (k=40, distance) | 0.179 | 1.000 | 201.3 | 270.4 | 0.313 |
| Linear Regression | 0.243 | 0.532 | 194.6 | 274.5 | 0.292 |
| Decision Tree (depth 3) | 0.121 | 0.293 | 220.4 | 290.0 | 0.209 |

## Best model: SVR (linear kernel)
It is best on both the test set and CV. Linear Regression minimises **squared** error, so a few extreme spenders pull its fit. SVR's **epsilon-insensitive loss** ignores errors under 50 SAR and penalises large errors only linearly, which makes it robust to the skewed target. The tree ensembles show a large train/test gap (overfitting on 336 rows), and KNN memorises the training set (train R² = 1.0).

## Conclusion
Compared with Linear Regression, SVR raises R² from 0.29 to 0.47 and cuts MAE by about 22 SAR. Next-month spend is still hard to predict because many customers stop or start buying suddenly. The test R² is higher than the CV R², so expect about 0.3 on new data.
