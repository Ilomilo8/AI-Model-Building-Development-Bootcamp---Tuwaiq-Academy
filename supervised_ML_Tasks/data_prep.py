"""
Shared data preparation for both projects (regression + classification).

Steps: clean the two raw tables -> net_order_spend -> October target
-> June–September customer features -> one row per customer (modeling table).

Prediction date = 2026-09-30. Only June–September orders are used for features;
October orders are used only to build the target.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

HISTORY_START = pd.Timestamp("2026-06-01")
CUTOFF_DATE = pd.Timestamp("2026-09-30")  # prediction date
TARGET_START = pd.Timestamp("2026-10-01")
TARGET_END = pd.Timestamp("2026-10-31")
HIGH_SPEND_THRESHOLD = 250  # SAR, for the classification target


def load_raw():
    customers = pd.read_csv(DATA_DIR / "customer_profiles_challenge.csv", encoding="utf-8-sig")
    transactions = pd.read_csv(DATA_DIR / "customer_transactions_challenge.csv", encoding="utf-8-sig")
    return customers, transactions


def parse_mixed_dates(s):
    """Dates come in 3 text formats: YYYY-MM-DD, YYYY/MM/DD and DD/MM/YYYY."""
    s = s.astype("string").str.strip()
    return (pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
            .fillna(pd.to_datetime(s, format="%Y/%m/%d", errors="coerce"))
            .fillna(pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")))


def clean_customers(customers):
    c = customers.copy()
    c["city"] = c["city"].str.strip().str.title().replace({"Al Madinah": "Madinah"})
    c["loyalty_tier"] = c["loyalty_tier"].str.strip().str.title()
    c["loyalty_tier_rank"] = c["loyalty_tier"].map({"Bronze": 1, "Silver": 2, "Gold": 3, "Platinum": 4})
    c["preferred_channel"] = c["preferred_channel"].fillna("Unknown")
    c["marketing_opt_in"] = c["marketing_opt_in"].str.strip().str.title().map({"Yes": 1, "No": 0})
    # impossible values -> NaN (imputed later with TRAIN medians inside the model pipeline)
    c.loc[~c["age"].between(18, 100), "age"] = np.nan
    c.loc[~c["household_size"].between(1, 10), "household_size"] = np.nan
    c["income_missing"] = c["annual_income_sar"].isna().astype(int)
    c["customer_tenure_days"] = (CUTOFF_DATE - parse_mixed_dates(c["customer_since"])).dt.days
    return c


def clean_transactions(transactions):
    tx = transactions.copy()
    tx["order_date"] = parse_mixed_dates(tx["order_date"])
    tx = tx.drop_duplicates(subset="transaction_id", keep="first")  # duplicated orders
    tx = tx[tx["order_date"].notna()]                               # can't place in time
    tx["order_status"] = tx["order_status"].str.strip().str.title()
    tx["product_category"] = tx["product_category"].str.strip().str.title().fillna("Unknown")
    tx["payment_method"] = tx["payment_method"].fillna("Unknown")
    tx = tx[tx["item_subtotal_sar"].between(0, 10_000)]             # negative / data-entry errors
    tx.loc[tx["quantity"] <= 0, "quantity"] = np.nan

    # net_order_spend = subtotal - discount - refund (both capped), shipping excluded, cancelled = 0
    discount = tx[["discount_sar", "item_subtotal_sar"]].min(axis=1)
    paid = tx["item_subtotal_sar"] - discount
    refund = pd.concat([tx["refund_amount_sar"], paid], axis=1).min(axis=1)
    tx["net_order_spend"] = (paid - refund).round(2)
    tx.loc[tx["order_status"] == "Cancelled", "net_order_spend"] = 0.0
    return tx


def build_features(hist):
    """Customer-level features from June–September orders only."""
    hist = hist.copy()
    hist["is_cancelled"] = hist["order_status"].eq("Cancelled")
    hist["is_returned"] = hist["order_status"].eq("Returned")
    buys = hist[~hist["is_cancelled"]]
    g = buys.groupby("customer_id")

    # RFM + order behaviour
    f = g.agg(last_date=("order_date", "max"),
              frequency=("transaction_id", "count"),
              monetary_total=("net_order_spend", "sum"),
              avg_order_value=("net_order_spend", "mean"),
              max_order_value=("net_order_spend", "max"),
              std_order_value=("net_order_spend", "std"),
              n_categories=("product_category", "nunique"))
    f["recency_days"] = (CUTOFF_DATE - f.pop("last_date")).dt.days
    f["std_order_value"] = f["std_order_value"].fillna(0)

    # promotions / channels
    capped_disc = buys[["discount_sar", "item_subtotal_sar"]].min(axis=1)
    f["promo_usage_rate"] = buys["promo_code"].ne("NONE").groupby(buys["customer_id"]).mean()
    f["discount_rate"] = capped_disc.groupby(buys["customer_id"]).sum() / g["item_subtotal_sar"].sum()
    f["app_order_share"] = buys["sales_channel"].eq("App").groupby(buys["customer_id"]).mean()
    f["store_order_share"] = buys["sales_channel"].eq("Store").groupby(buys["customer_id"]).mean()

    # returns / cancellations (rates over ALL orders placed)
    paid = hist["item_subtotal_sar"] - hist[["discount_sar", "item_subtotal_sar"]].min(axis=1)
    h = hist.groupby("customer_id")
    rc = pd.DataFrame({"return_rate": h["is_returned"].mean(),
                       "cancel_rate": h["is_cancelled"].mean(),
                       "refund_rate": (h["refund_amount_sar"].sum() / paid.groupby(hist["customer_id"]).sum()).clip(upper=1)})
    f = f.join(rc, how="outer")

    # time-based: last 30 days vs previous 30 days, months active, monthly trend
    last30 = CUTOFF_DATE - pd.Timedelta(days=29)  # Sep 1 – Sep 30
    prev30 = CUTOFF_DATE - pd.Timedelta(days=59)  # Aug 2 – Aug 31
    recent = buys[buys["order_date"] >= last30]
    before = buys[buys["order_date"].between(prev30, last30 - pd.Timedelta(days=1))]
    f["spend_last_30d"] = recent.groupby("customer_id")["net_order_spend"].sum()
    f["spend_prev_30d"] = before.groupby("customer_id")["net_order_spend"].sum()
    f["orders_last_30d"] = recent.groupby("customer_id").size()
    f["active_months"] = g["order_date"].apply(lambda d: d.dt.month.nunique())
    monthly = (buys.pivot_table(index="customer_id", columns=buys["order_date"].dt.month,
                                values="net_order_spend", aggfunc="sum", fill_value=0)
               .reindex(columns=[6, 7, 8, 9], fill_value=0))
    f["monthly_spend_trend"] = monthly.apply(lambda r: np.polyfit([6, 7, 8, 9], r.values, 1)[0], axis=1)
    return f


def build_modeling_table():
    """Returns one row per customer: profile + history features + both targets."""
    customers, transactions = load_raw()
    cust = clean_customers(customers)
    tx = clean_transactions(transactions)

    hist = tx[tx["order_date"].between(HISTORY_START, CUTOFF_DATE)]
    october = tx[tx["order_date"].between(TARGET_START, TARGET_END)]
    assert hist["order_date"].max() <= CUTOFF_DATE  # leakage guard: no October info in features

    feats = build_features(hist)
    df = cust.merge(feats, left_on="customer_id", right_index=True, how="left")

    # customers with no June–Sep purchases: 0 activity, recency = whole window
    behaviour_cols = feats.columns.drop("recency_days")
    df[behaviour_cols] = df[behaviour_cols].fillna(0)
    df["recency_days"] = df["recency_days"].fillna((CUTOFF_DATE - HISTORY_START).days + 1)

    # targets (October only); customers with no October orders spent 0
    df["october_net_spend"] = df["customer_id"].map(
        october.groupby("customer_id")["net_order_spend"].sum()).fillna(0.0)
    df["high_spender_next_month"] = (df["october_net_spend"] >= HIGH_SPEND_THRESHOLD).astype(int)
    return df
