"""
Phase 1: Data Pipeline, Behavioral Feature Engineering & XGBoost Risk Scorer
=============================================================================
Loads transaction ledger data, splits chronologically (70% train / 30% test) to
prevent future leakage, engineers per-account behavioral & velocity features,
trains an imbalance-aware XGBoost classifier, benchmarks against a naive bank
rule baseline, and exports scored test accounts + model artifacts for Phase 2.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb

DATA_PATH = os.path.join("data", "HI-Small_Trans.csv")
OUTPUT_DIR = "outputs"


def load_and_split_data(csv_path: str):
    """Loads transactions, normalizes schema columns, and splits 70/30 by time."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Please place HI-Small_Trans.csv in the data/ folder."
        )

    print(f"[1/5] Loading transaction ledger from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Normalize IBM AML column names (Account = sender, Account.1 = receiver)
    df = df.rename(
        columns={
            "Timestamp": "timestamp",
            "From Bank": "from_bank",
            "Account": "from_account",
            "To Bank": "to_bank",
            "Account.1": "to_account",
            "Amount Received": "amount_received",
            "Receiving Currency": "receiving_currency",
            "Amount Paid": "amount_paid",
            "Payment Currency": "payment_currency",
            "Payment Format": "payment_format",
            "Is Laundering": "is_laundering",
        }
    )

    # Assign a unique transaction ID so Phase 2 & Phase 4 can cite exact transactions
    df = df.reset_index(drop=True)
    df["txn_id"] = ["TXN_" + str(i).zfill(7) for i in range(len(df))]

    # Parse timestamps and sort chronologically so future data never leaks into training
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    laundering_rate = df["is_laundering"].mean() * 100
    print(f"      Loaded {len(df):,} transactions | Laundering rate: {laundering_rate:.4f}%")

    cutoff = int(len(df) * 0.70)
    train_df = df.iloc[:cutoff].copy()
    test_df = df.iloc[cutoff:].copy()

    print(
        f"[2/5] Chronological split complete -> "
        f"Train: {len(train_df):,} rows ({train_df['timestamp'].min().date()} to {train_df['timestamp'].max().date()}) | "
        f"Test: {len(test_df):,} rows ({test_df['timestamp'].min().date()} to {test_df['timestamp'].max().date()})"
    )
    return train_df, test_df


def build_account_features(txns: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates raw transactions into per-account behavioral features inside a single time window.
    This turns individual transfers into an account profile (fan-in, fan-out, pass-through speed,
    cross-bank/currency ratios, and burst activity).
    """
    txns = txns.copy()
    txns["is_cross_bank"] = (txns["from_bank"] != txns["to_bank"]).astype(int)
    txns["is_cross_curr"] = (txns["payment_currency"] != txns["receiving_currency"]).astype(int)

    # Outgoing (sender) statistics
    out_grp = txns.groupby("from_account").agg(
        out_count=("txn_id", "count"),
        out_total_amt=("amount_paid", "sum"),
        out_mean_amt=("amount_paid", "mean"),
        out_max_amt=("amount_paid", "max"),
        fan_out_unique=("to_account", "nunique"),
        out_cross_bank_ratio=("is_cross_bank", "mean"),
        out_cross_curr_ratio=("is_cross_curr", "mean"),
        first_out_ts=("timestamp", "min"),
        last_out_ts=("timestamp", "max"),
        out_laundering=("is_laundering", "max"),
    )

    # Incoming (receiver) statistics
    in_grp = txns.groupby("to_account").agg(
        in_count=("txn_id", "count"),
        in_total_amt=("amount_received", "sum"),
        in_mean_amt=("amount_received", "mean"),
        in_max_amt=("amount_received", "max"),
        fan_in_unique=("from_account", "nunique"),
        in_cross_bank_ratio=("is_cross_bank", "mean"),
        in_cross_curr_ratio=("is_cross_curr", "mean"),
        first_in_ts=("timestamp", "min"),
        last_in_ts=("timestamp", "max"),
        in_laundering=("is_laundering", "max"),
    )

    # Combine sender and receiver profiles for every unique account
    accounts = out_grp.join(in_grp, how="outer")

    # Fill numeric counts/amounts with 0 for accounts that only sent or only received
    zero_fill_cols = [
        "out_count", "out_total_amt", "out_mean_amt", "out_max_amt", "fan_out_unique",
        "out_cross_bank_ratio", "out_cross_curr_ratio", "out_laundering",
        "in_count", "in_total_amt", "in_mean_amt", "in_max_amt", "fan_in_unique",
        "in_cross_bank_ratio", "in_cross_curr_ratio", "in_laundering",
    ]
    accounts[zero_fill_cols] = accounts[zero_fill_cols].fillna(0)

    # Derived behavioral features tailored to money-laundering typologies
    accounts["total_txns"] = accounts["out_count"] + accounts["in_count"]
    accounts["total_volume"] = accounts["out_total_amt"] + accounts["in_total_amt"]

    # Pass-through ratio: values near 1.0 indicate money flowing straight through a mule account
    accounts["pass_through_ratio"] = np.where(
        accounts["in_total_amt"] > 0,
        np.minimum(accounts["out_total_amt"] / (accounts["in_total_amt"] + 1e-5), 5.0),
        0.0,
    )

    # Active span in hours & transaction velocity (txns per active hour)
    min_ts = accounts[["first_out_ts", "first_in_ts"]].min(axis=1)
    max_ts = accounts[["last_out_ts", "last_in_ts"]].max(axis=1)
    span_hours = ((max_ts - min_ts).dt.total_seconds() / 3600.0).clip(lower=1.0)
    accounts["txns_per_hour"] = accounts["total_txns"] / span_hours

    # Delay in hours between first incoming transfer and first outgoing transfer (fast = suspicious)
    pass_delay = (accounts["first_out_ts"] - accounts["first_in_ts"]).dt.total_seconds() / 3600.0
    accounts["in_to_out_delay_hours"] = pass_delay.fillna(999.0).clip(lower=-100.0, upper=999.0)

    # Ground-truth account label: 1 if involved in any laundering transaction
    accounts["is_laundering"] = np.maximum(
        accounts["out_laundering"], accounts["in_laundering"]
    ).astype(int)

    accounts = accounts.reset_index().rename(columns={"index": "account_id"})
    return accounts


FEATURE_COLS = [
    "out_count",
    "out_total_amt",
    "out_mean_amt",
    "out_max_amt",
    "fan_out_unique",
    "out_cross_bank_ratio",
    "out_cross_curr_ratio",
    "in_count",
    "in_total_amt",
    "in_mean_amt",
    "in_max_amt",
    "fan_in_unique",
    "in_cross_bank_ratio",
    "in_cross_curr_ratio",
    "total_txns",
    "total_volume",
    "pass_through_ratio",
    "txns_per_hour",
    "in_to_out_delay_hours",
]


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 100) -> float:
    """Fraction of the top-K highest-scored alerts that are confirmed laundering accounts."""
    k = min(k, len(scores))
    top_idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[top_idx]))


def recall_at_budget(y_true: np.ndarray, scores: np.ndarray, budget_frac: float = 0.05) -> float:
    """Percentage of all real laundering accounts caught when reviewing only the top X% alerts."""
    total_positives = np.sum(y_true)
    if total_positives == 0:
        return 0.0
    k = max(1, int(len(scores) * budget_frac))
    top_idx = np.argsort(scores)[::-1][:k]
    return float(np.sum(y_true[top_idx]) / total_positives)


def alerts_needed_for_recall(y_true: np.ndarray, scores: np.ndarray, target_recall: float) -> int:
    """Counts how many top alerts an analyst must review to achieve a target recall."""
    total_positives = np.sum(y_true)
    if total_positives == 0:
        return len(scores)
    order = np.argsort(scores)[::-1]
    cum_positives = np.cumsum(y_true[order])
    target_hits = int(np.ceil(target_recall * total_positives))
    idx = np.searchsorted(cum_positives, target_hits)
    return int(min(idx + 1, len(scores)))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load & split chronologically
    train_txns, test_txns = load_and_split_data(DATA_PATH)

    # 2. Engineer per-account features separately in train and test windows
    print("[3/5] Engineering per-account behavioral features...")
    train_accounts = build_account_features(train_txns)
    test_accounts = build_account_features(test_txns)

    X_train = train_accounts[FEATURE_COLS]
    y_train = train_accounts["is_laundering"].values
    X_test = test_accounts[FEATURE_COLS]
    y_test = test_accounts["is_laundering"].values

    print(
        f"      Train accounts: {len(train_accounts):,} (Laundering: {y_train.sum():,}) | "
        f"Test accounts: {len(test_accounts):,} (Laundering: {y_test.sum():,})"
    )

    # 3. Train imbalance-tuned XGBoost classifier
    print("[4/5] Training XGBoost risk scoring model...")
    neg_count = (y_train == 0).sum()
    pos_count = max(1, (y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    model = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Score test accounts (probability between 0 and 1)
    xgb_scores = model.predict_proba(X_test)[:, 1]
    test_accounts["risk_score"] = np.round(xgb_scores * 100, 2)

    # Naive Bank Rule Baseline: rank accounts solely by raw total transfer volume
    baseline_scores = test_accounts["total_volume"].values

    # 4. Compute Judge-Ready Metrics vs. Naive Rule Baseline
    p100_xgb = precision_at_k(y_test, xgb_scores, k=100)
    p100_base = precision_at_k(y_test, baseline_scores, k=100)

    rec5_xgb = recall_at_budget(y_test, xgb_scores, budget_frac=0.05)
    rec5_base = recall_at_budget(y_test, baseline_scores, budget_frac=0.05)

    # Compare how many alerts must be reviewed to catch 50% of all laundering accounts
    target_rec = 0.50
    alerts_xgb = alerts_needed_for_recall(y_test, xgb_scores, target_rec)
    alerts_base = alerts_needed_for_recall(y_test, baseline_scores, target_rec)
    reduction_factor = round(alerts_base / max(1, alerts_xgb), 2)

    metrics = {
        "total_test_accounts": int(len(test_accounts)),
        "true_laundering_accounts": int(y_test.sum()),
        "precision_at_100_xgb": round(p100_xgb * 100, 2),
        "precision_at_100_baseline": round(p100_base * 100, 2),
        "recall_at_5pct_budget_xgb": round(rec5_xgb * 100, 2),
        "recall_at_5pct_budget_baseline": round(rec5_base * 100, 2),
        "alerts_for_50pct_recall_xgb": alerts_xgb,
        "alerts_for_50pct_recall_baseline": alerts_base,
        "alert_reduction_factor": reduction_factor,
    }

    print("\n" + "=" * 64)
    print("PHASE 1 EVALUATION RESULTS (XGBoost vs. Traditional Rule Baseline)")
    print("=" * 64)
    print(f"Precision@100 Alerts     : {metrics['precision_at_100_xgb']}% (XGBoost) vs. {metrics['precision_at_100_baseline']}% (Rule Baseline)")
    print(f"Recall @ Top 5% Budget   : {metrics['recall_at_5pct_budget_xgb']}% (XGBoost) vs. {metrics['recall_at_5pct_budget_baseline']}% (Rule Baseline)")
    print(f"Alerts for 50% Recall    : {alerts_xgb:,} (XGBoost) vs. {alerts_base:,} (Rule Baseline)")
    print(f"Headline Alert Reduction : {reduction_factor}x fewer alerts reviewed at equal recall")
    print("=" * 64)

    # Sort test accounts descending by risk score
    ranked_accounts = test_accounts.sort_values("risk_score", ascending=False).reset_index(drop=True)
    if "account_id" not in ranked_accounts.columns:
        ranked_accounts = ranked_accounts.reset_index()
    if "account_id" not in ranked_accounts.columns:
        ranked_accounts = ranked_accounts.rename(columns={ranked_accounts.columns[0]: "account_id"})

    preview_cols = [
        c for c in [
            "account_id",
            "risk_score",
            "total_tx_count",
            "fan_in_unique",
            "fan_out_unique",
            "median_passthrough_mins",
            "is_laundering",
        ]
        if c in ranked_accounts.columns
    ]
    print(ranked_accounts[preview_cols].head(10).to_string(index=False))

    # 5. Save artifacts so Phase 2, Phase 3, and Phase 4 connect seamlessly
    print("\n[5/5] Saving Phase 1 outputs to outputs/ directory...")
    ranked_accounts.to_csv(os.path.join(OUTPUT_DIR, "phase1_ranked_accounts.csv"), index=False)
    test_txns.to_parquet(os.path.join(OUTPUT_DIR, "phase1_test_txns.parquet"), index=False)

    with open(os.path.join(OUTPUT_DIR, "phase1_xgb_model.pkl"), "wb") as f:
        pickle.dump({"model": model, "feature_cols": FEATURE_COLS}, f)

    with open(os.path.join(OUTPUT_DIR, "phase1_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Done! Phase 1 artifacts saved successfully.")


if __name__ == "__main__":
    main()