# Customer Segmentation — Unsupervised Learning

**Goal:** Using the same customer data as the [supervised projects](../supervised_ML_Tasks/), but with **no target**, discover hidden customer groups, unusual customers and the main patterns in customer behaviour.

📓 **Notebook:** [`customer_segmentation.ipynb`](customer_segmentation.ipynb). It contains every implementation, visualisation, evaluation and interpretation.

## Data Preparation
- **Excluded:** the previous targets (`october_net_spend`, `high_spender_next_month`) and `customer_id`.
- **Features (8, from June–September behaviour):** `monetary_total`, `frequency`, `avg_order_value`, `recency_days`, `return_rate`, `promo_usage_rate`, `app_sessions_30d`, `loyalty_tier_rank`.
- **Preprocessing:** `log1p` on the skewed money and recency features, then `StandardScaler`.
- Cleaning comes from the shared [`data_prep.py`](../supervised_ML_Tasks/data_prep.py). The decisions are explained [here](../supervised_ML_Tasks/README.md#data-cleaning-what-we-did-and-why).

## Clustering Results
| Algorithm | Tuned | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Verdict |
|---|---|:-:|:-:|:-:|---|
| **K-Means** | k = 2…10 (Elbow + Silhouette) | 3 | **0.197** | **1.72** | ✅ Selected |
| Hierarchical | 4 linkages × k = 2…6, dendrogram | 3 (Ward) | 0.160 | 1.92 | Same broad segments (ARI 0.6) |
| DBSCAN | eps (k-distance plot) × min_samples | 1 + 4 noise | — | — | No density gaps: works as an outlier detector |

## Customer Segments (K-Means, k = 3)
| Segment | Customers | Profile | Oct. spend | High-spender rate |
|---|:-:|---|:-:|:-:|
| 🟢 **Loyal high-value** | 165 | 12 orders, 2,239 SAR, big baskets, mostly Silver / Gold / Platinum | 533 SAR | **62%** |
| 🔵 **Occasional low-tier** | 180 | Few orders, few returns, most app sessions but low spend, mostly Bronze | 239 SAR | 38% |
| 🟠 **Bargain returners** | 75 | Smallest baskets (59 SAR), **26% returned**, heavy promo use | 193 SAR | 27% |

*October spend was not used for clustering. It was added afterwards to check that the segments are meaningful.*

## PCA
- PC1 (36%) is a **customer value** axis and PC2 (17%) is **returns vs recency**. 5 components explain 80% of the variance.
- Clustering on 2 PCs finds the same segments (ARI 0.91). PCA is useful for **visualising** the segments but doesn't improve them.

## Anomaly Detection
Isolation Forest and LOF each flag 13 customers (3%), and 6 are flagged by both. There are two types:
- **Tiny, return-heavy buyers:** 1–2 orders with half of them returned.
- **Extreme VIPs:** up to 12,122 SAR. One of them (CUST0281) was the largest error in the regression project.

## New Insights vs Supervised Learning
- **App activity ≠ value.** The segment with the most app sessions spends the least per order.
- **Returns are a hidden segment.** 18% of customers are heavy returners, a cost the prediction models didn't show.
- **No sharp groups** (silhouette ≈ 0.2). Behaviour is a continuum, which explains the supervised models' limited accuracy.
- **Anomalies are known ahead of time.** The customers the supervised models struggle with can be flagged in advance.

## How to Run
```bash
pip install -r ../supervised_ML_Tasks/requirements.txt
jupyter notebook customer_segmentation.ipynb
```
