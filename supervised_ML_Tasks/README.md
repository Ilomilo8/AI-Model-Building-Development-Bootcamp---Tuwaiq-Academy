# Supervised Machine Learning Tasks — Customer Spending

Two supervised learning projects built on the same e-commerce customer data. Each one applies and compares the algorithms covered in the bootcamp.

| Project | Question | Target | Best model |
|---|---|---|---|
| [Classification](classification/) | Will the customer be a **high spender** next month? | `high_spender_next_month` (October net spend ≥ 250 SAR) | **SVC (linear)**: ROC-AUC 0.764, F1 0.64 |
| [Regression](regression/) | **How much** will the customer spend next month? | `october_net_spend` (SAR) | **SVR (linear)**: R² 0.467, MAE 172.5 SAR |

## Structure
```
supervised_ML_Tasks/
├── data/                       # raw datasets
│   ├── customer_profiles_challenge.csv
│   └── customer_transactions_challenge.csv
├── data_prep.py                # shared cleaning + feature engineering + targets
├── classification/
│   ├── README.md
│   └── high_spender_classification.ipynb
├── regression/
│   ├── README.md
│   └── spend_regression.ipynb
└── requirements.txt
```

## Dataset
- **Customer profiles** (420 rows): city, loyalty tier, age, household size, income, preferred channel, support tickets, app sessions, marketing opt-in.
- **Transactions** (4,887 rows, June–October 2026): order date, channel, category, quantity, subtotal, discount, shipping, refund, status, payment method, promo code.

The raw data is messy: dates in 3 formats, duplicate transactions, inconsistent labels, impossible values and missing values. All cleaning lives in [`data_prep.py`](data_prep.py) and is explained below.

## Data Cleaning: What We Did and Why

### Customer profiles (420 rows, none removed)
| Problem found | What we did | Why |
|---|---|---|
| `city` written 18 ways (`dammam`, `JEDDAH`, `Riyadh `, `Al Madinah`, ...) | Stripped spaces, converted to Title Case, merged `Al Madinah` into `Madinah`, giving 6 cities | Otherwise one city becomes several categories and One-Hot Encoding creates fake columns |
| `loyalty_tier` written 15 ways | Same standardisation (4 tiers), then mapped to a rank: Bronze 1, Silver 2, Gold 3, Platinum 4 | Tiers have a natural order, so a rank keeps that order in a single column |
| Impossible `age` (−3, 0, 122, 145) | Set to NaN | They are data-entry errors. Deleting the customer would lose their real purchase history |
| Impossible `household_size` (0, 0, 14, 18) | Set to NaN | Same reason |
| 18 missing `annual_income_sar` | Kept as NaN (filled with the training median inside the model pipeline) and added an `income_missing` flag | Imputing after the split avoids leakage. The flag lets the model learn if "income not given" means something |
| 12 missing `preferred_channel` | Filled with `"Unknown"` | Missing is a valid answer, so it becomes its own category instead of a guess |
| `customer_since` in 3 date formats, 8 missing | Parsed each format explicitly and converted to `customer_tenure_days` at Sep 30 | Tenure is a usable number; a raw date is not |
| `marketing_opt_in` as Yes/No | Mapped to 1/0 | Models need numbers |

### Transactions (4,887 rows → 4,837)
| Problem found | What we did | Rows affected | Why |
|---|---|---|---|
| `order_date` in 3 formats (`2026-06-10`, `2026/06/10`, `10/06/2026`) | Parsed each format explicitly | 4,181 / 233 / 453 | Automatic parsing can swap day and month, which would put orders in the wrong month and corrupt the target |
| Duplicate `transaction_id` (17 exact copies, 9 differing only in shipping fee) | Kept the first row | −26 | Same order recorded twice; keeping both double-counts spend. Shipping isn't part of net spend, so which copy is kept doesn't matter |
| Missing `order_date` | Dropped | −20 | Without a date we can't tell if an order is history (feature) or October (target) |
| Impossible subtotals (−120, −20, 15,000, 22,000 SAR) | Dropped | −4 | Negative prices are impossible, and the 15k and 22k values are about 100× the median (148 SAR): typing errors |
| `order_status` (7 spellings) and `product_category` (27 spellings) | Stripped spaces and converted to Title Case, giving 3 statuses and 7 categories | — | Same reason as city |
| 35 missing `product_category`, 28 missing `payment_method` | Filled with `"Unknown"` | — | The order itself is valid; only the label is missing |
| `quantity` ≤ 0 | Set to NaN | 3 | Impossible quantity. The order amount itself is still valid |

### Defining `net_order_spend` (the basis of both targets)
`net_order_spend = item_subtotal − discount − refund`, with these rules:
- **Discount is capped at the subtotal** (8 orders had a larger discount). A customer can't pay a negative amount.
- **Refund is capped at what was actually paid** (205 orders refunded more than they paid). Otherwise net spend becomes negative.
- **Shipping is excluded.** It's a delivery cost, not spending on products.
- **Cancelled orders count as 0.** No money changed hands.

### Building the modeling table
- **Prediction date = Sep 30, 2026.** Features use **June–September** orders only, and **October** orders are used only to build the target. This is checked with an `assert` in the code, so no future information leaks into the features.
- Customers with no October orders (52) get a target of **0 SAR**. They are real customers who didn't buy, not missing data.
- One row per customer (420), built by joining the history features onto the profile table.

## Approach
1. **Prediction date = Sep 30, 2026.** June–September orders become features and October orders become the target only (no leakage).
2. **`net_order_spend`** = subtotal − discount − refund (capped), shipping excluded, cancelled = 0.
3. **Customer features:** RFM, order value statistics, promo and discount rates, return and cancel rates, channel shares, recent vs previous 30-day spend, monthly trend, and profile columns.
4. **Same split for every model:** `train_test_split(test_size=0.20, random_state=42)`, stratified for classification.
5. **Each model is tuned** with `GridSearchCV` (5-fold CV on the training set) inside a `Pipeline`, so imputation, scaling and encoding never see the test set.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook   # open either notebook and run all cells
```
