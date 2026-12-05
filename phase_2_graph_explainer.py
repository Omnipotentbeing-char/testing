"""
Phase 2: Explainable AI (SHAP) & Laundering Ring Graph Engine (NetworkX)
========================================================================
Part of the 4-Phase Modular AML Triage & STR Copilot:
  - Phase 1: Cleans ledger data, splits chronologically, trains XGBoost.
  - Phase 2 (this file):
      1. Loads the trained Phase 1 XGBoost model & exact Phase 1 feature builder.
      2. Computes SHAP values to generate top-3 plain-English alert reasons.
      3. Builds NetworkX ego-graphs & detects closed laundering rings (cycles).
      4. Runs a zero-retraining stress test on LI-Small_Trans.csv (if present).
      5. Exports live_unlabeled_batch.csv (no labels) for live demo uploads.
  - Phase 3: Serves Phase 1 & 2 results in a FastAPI + React dashboard.
  - Phase 4: Adds citation-grounded STR drafting (Groq Llama 3.3) & audit log.
"""

import os
import glob
import json
import pickle
import inspect
import numpy as np
import pandas as pd
import shap
import networkx as nx
import phase_1_risk_scorer as p1

HI_DATA_PATH = os.path.join("data", "HI-Small_Trans.csv")
LI_DATA_PATH = os.path.join("data", "LI-Small_Trans.csv")
OUTPUT_DIR = "outputs"
TOP_ALERTS_TO_ENRICH = 150


def load_phase1_model():
    """Finds and loads the trained XGBoost model saved by Phase 1."""
    pkl_files = glob.glob(os.path.join(OUTPUT_DIR, "*.pkl"))
    for pkl_path in pkl_files:
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict) and "model" in obj:
            print(f"[1/6] Loaded Phase 1 XGBoost model from '{pkl_path}'")
            return obj
        if hasattr(obj, "predict_proba"):
            print(f"[1/6] Loaded Phase 1 XGBoost model from '{pkl_path}'")
            return {"model": obj}

    raise FileNotFoundError(
        "Could not find a saved Phase 1 model (.pkl) inside outputs/. "
        "Please make sure Phase 1 completed successfully first."
    )


def load_and_split_data(csv_path: str):
    """Calls Phase 1's load_and_split_data with its exact single-argument signature."""
    res = p1.load_and_split_data(csv_path)
    return res[0], res[1]


def build_exact_phase1_features(window_df: pd.DataFrame) -> pd.DataFrame:
    """Calls Phase 1's exact feature engineering function so every column matches 100%."""
    for name, fn in inspect.getmembers(p1, inspect.isfunction):
        if "feature" in name.lower():
            out = fn(window_df)
            return out[0] if isinstance(out, tuple) else out
    raise RuntimeError("Could not find feature engineering function in phase_1_risk_scorer.py")


def normalize_tx_columns(df: pd.DataFrame, prefix: str = "TXN") -> pd.DataFrame:
    """Standardizes transaction DataFrame columns for NetworkX graph & CSV export."""
    tx_df = df.copy()
    rename_map = {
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
    tx_df = tx_df.rename(columns={k: v for k, v in rename_map.items() if k in tx_df.columns})
    if "tx_id" not in tx_df.columns:
        tx_df = tx_df.reset_index(drop=True)
        tx_df["tx_id"] = [f"{prefix}_{i:07d}" for i in range(len(tx_df))]
    tx_df["from_account"] = tx_df["from_account"].astype(str)
    tx_df["to_account"] = tx_df["to_account"].astype(str)
    return tx_df


def evaluate_vs_baseline(scored_df: pd.DataFrame, k: int = 100, budget_frac: float = 0.05) -> dict:
    """Compares XGBoost ranking against a naive bank rule (flagging highest total volume)."""
    y_true = scored_df["is_laundering"].values
    ai_scores = scored_df["risk_score"].values
    vol_col = next((c for c in ["total_volume", "out_total_amt", "amt_out_sum"] if c in scored_df.columns), scored_df.columns[0])
    rule_scores = scored_df[vol_col].values

    total_positives = max(int(y_true.sum()), 1)
    budget_k = max(int(len(scored_df) * budget_frac), 1)

    ai_order = np.argsort(ai_scores)[::-1]
    ai_precision_at_k = float(y_true[ai_order[:k]].mean())
    ai_recall_at_budget = float(y_true[ai_order[:budget_k]].sum() / total_positives)

    rule_order = np.argsort(rule_scores)[::-1]
    rule_precision_at_k = float(y_true[rule_order[:k]].mean())
    rule_recall_at_budget = float(y_true[rule_order[:budget_k]].sum() / total_positives)

    target_hits = int(np.ceil(0.50 * total_positives))
    ai_cum_hits = np.cumsum(y_true[ai_order])
    rule_cum_hits = np.cumsum(y_true[rule_order])

    ai_alerts_for_50pct = int(np.searchsorted(ai_cum_hits, target_hits) + 1)
    rule_alerts_for_50pct = int(np.searchsorted(rule_cum_hits, target_hits) + 1)
    alert_reduction_factor = round(rule_alerts_for_50pct / max(ai_alerts_for_50pct, 1), 2)

    return {
        "total_test_accounts": int(len(scored_df)),
        "confirmed_laundering_accounts": int(y_true.sum()),
        "precision_at_100_ai": round(ai_precision_at_k * 100, 2),
        "precision_at_100_rule": round(rule_precision_at_k * 100, 2),
        "recall_at_5pct_budget_ai": round(ai_recall_at_budget * 100, 2),
        "recall_at_5pct_budget_rule": round(rule_recall_at_budget * 100, 2),
        "alerts_for_50pct_recall_ai": ai_alerts_for_50pct,
        "alerts_for_50pct_recall_rule": rule_alerts_for_50pct,
        "alert_reduction_factor": alert_reduction_factor,
    }


def format_shap_reason(feature_name: str, val: float) -> str:
    """Translates all 19 Phase 1 features into plain-English compliance reasons."""
    templates = {
        "out_count": f"Frequent outbound activity: {int(round(val))} outgoing transfers",
        "out_total_amt": f"Elevated outgoing volume: ${val:,.2f} sent out",
        "out_mean_amt": f"High average outgoing transfer: ${val:,.2f} per transfer",
        "out_max_amt": f"Large peak outgoing transfer: ${val:,.2f}",
        "fan_out_unique": f"High dispersion (fan-out): funds split across {int(round(val))} unique recipients",
        "out_cross_bank_ratio": f"Cross-bank outbound layering: {val * 100:.0f}% of outgoing transfers sent to external banks",
        "out_cross_curr_ratio": f"Cross-currency outbound layering: {val * 100:.0f}% of outgoing transfers converted currency",
        "in_count": f"Frequent inbound activity: {int(round(val))} incoming transfers",
        "in_total_amt": f"Elevated incoming volume: ${val:,.2f} received",
        "in_mean_amt": f"High average incoming deposit: ${val:,.2f} per transfer",
        "in_max_amt": f"Large peak incoming deposit: ${val:,.2f}",
        "fan_in_unique": f"High collection (fan-in): funds aggregated from {int(round(val))} unique senders",
        "in_cross_bank_ratio": f"Cross-bank inbound collection: {val * 100:.0f}% of incoming transfers from external banks",
        "in_cross_curr_ratio": f"Cross-currency inbound collection: {val * 100:.0f}% of incoming transfers converted currency",
        "total_txns": f"High total transaction count: {int(round(val))} transfers",
        "total_volume": f"High cumulative throughput: ${val:,.2f} total volume",
        "pass_through_ratio": f"Rapid pass-through symmetry: {val:.2f} outgoing-to-incoming ratio",
        "txns_per_hour": f"High transaction velocity: {val:.2f} transfers per hour",
        "in_to_out_delay_hours": f"Fast fund turnaround: median {val:.2f} hours between receiving and forwarding funds",
    }
    return templates.get(feature_name, f"Elevated {feature_name.replace('_', ' ')}: {val:.2f}")


def compute_shap_explanations(model, X_top: pd.DataFrame, feature_cols: list) -> list[list[dict]]:
    """Computes top-3 SHAP feature drivers per account in plain English."""
    print(f"[3/6] Computing SHAP explanations for top {len(X_top)} alerts...")
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_top[feature_cols])

    if isinstance(raw_shap, list):
        shap_matrix = raw_shap[1]
    elif raw_shap.ndim == 3:
        shap_matrix = raw_shap[:, :, 1]
    else:
        shap_matrix = raw_shap

    all_reasons = []
    for row_idx in range(len(X_top)):
        row_shap = shap_matrix[row_idx]
        row_vals = X_top.iloc[row_idx]

        ranked_idx = np.argsort(row_shap)[::-1]
        reasons = []
        for f_idx in ranked_idx:
            if len(reasons) >= 3:
                break
            fname = feature_cols[f_idx]
            fval = float(row_vals[fname])
            impact = float(row_shap[f_idx])
            if impact <= 0 and len(reasons) > 0:
                continue
            reasons.append(
                {
                    "feature": fname,
                    "value": round(fval, 4),
                    "shap_impact": round(impact, 4),
                    "explanation": format_shap_reason(fname, fval),
                }
            )
        all_reasons.append(reasons)

    return all_reasons


def build_transaction_index(tx_df: pd.DataFrame):
    """Indexes incoming and outgoing transactions by account for fast graph lookups."""
    print("[4/6] Indexing test transactions for fast NetworkX ring extraction...")
    out_by_acc = {acc: grp for acc, grp in tx_df.groupby("from_account")}
    in_by_acc = {acc: grp for acc, grp in tx_df.groupby("to_account")}
    return out_by_acc, in_by_acc


def extract_account_graph(
    target_acc: str,
    out_by_acc: dict,
    in_by_acc: dict,
    score_lookup: dict,
    max_neighbors: int = 18,
) -> tuple[dict, list[dict]]:
    """Extracts a 2-hop NetworkX subgraph, detects closed cycles, and collects cited transactions."""
    subG = nx.DiGraph()
    collected_txs = []

    direct_in = in_by_acc.get(target_acc, pd.DataFrame()).head(max_neighbors)
    direct_out = out_by_acc.get(target_acc, pd.DataFrame()).head(max_neighbors)
    direct_df = pd.concat([direct_in, direct_out], ignore_index=True).drop_duplicates(subset=["tx_id"])

    neighbor_accounts = set()
    for _, row in direct_df.iterrows():
        u, v = row["from_account"], row["to_account"]
        if u != target_acc:
            neighbor_accounts.add(u)
        if v != target_acc:
            neighbor_accounts.add(v)
        collected_txs.append(row)

    for nb in list(neighbor_accounts)[:max_neighbors]:
        nb_out = out_by_acc.get(nb, pd.DataFrame())
        if not nb_out.empty:
            bridge = nb_out[nb_out["to_account"].isin(neighbor_accounts | {target_acc})].head(5)
            for _, row in bridge.iterrows():
                collected_txs.append(row)

    if collected_txs:
        tx_frame = pd.DataFrame(collected_txs).drop_duplicates(subset=["tx_id"]).head(35)
    else:
        tx_frame = pd.DataFrame()

    for _, row in tx_frame.iterrows():
        u, v = row["from_account"], row["to_account"]
        if subG.has_edge(u, v):
            subG[u][v]["amount"] += float(row["amount_paid"])
            subG[u][v]["tx_count"] += 1
            subG[u][v]["tx_ids"].append(row["tx_id"])
        else:
            subG.add_edge(
                u,
                v,
                amount=float(row["amount_paid"]),
                currency=str(row["payment_currency"]),
                tx_count=1,
                tx_ids=[row["tx_id"]],
            )

    if target_acc not in subG:
        subG.add_node(target_acc)

    raw_cycles = []
    try:
        for cyc in nx.simple_cycles(subG):
            if 2 <= len(cyc) <= 6 and target_acc in cyc:
                raw_cycles.append(cyc)
            if len(raw_cycles) >= 5:
                break
    except Exception:
        raw_cycles = []

    ring_nodes = {node for cyc in raw_cycles for node in cyc}
    ring_edges = set()
    for cyc in raw_cycles:
        for i in range(len(cyc)):
            ring_edges.add((cyc[i], cyc[(i + 1) % len(cyc)]))

    nodes_json = []
    for node in subG.nodes():
        r_score = round(float(score_lookup.get(node, 0.0)) * 100, 2)
        nodes_json.append(
            {
                "id": node,
                "is_target": node == target_acc,
                "is_ring_member": node in ring_nodes,
                "risk_score": r_score,
                "in_degree": int(subG.in_degree(node)),
                "out_degree": int(subG.out_degree(node)),
            }
        )

    edges_json = []
    for u, v, edata in subG.edges(data=True):
        edges_json.append(
            {
                "source": u,
                "target": v,
                "amount": round(edata["amount"], 2),
                "currency": edata["currency"],
                "tx_count": edata["tx_count"],
                "tx_ids": edata["tx_ids"][:5],
                "is_ring_edge": (u, v) in ring_edges,
            }
        )

    key_transactions = []
    if not tx_frame.empty:
        sorted_txs = tx_frame.sort_values("amount_paid", ascending=False).head(15)
        for _, row in sorted_txs.iterrows():
            key_transactions.append(
                {
                    "tx_id": row["tx_id"],
                    "timestamp": str(row["timestamp"]),
                    "from_account": row["from_account"],
                    "from_bank": str(row["from_bank"]),
                    "to_account": row["to_account"],
                    "to_bank": str(row["to_bank"]),
                    "amount_paid": round(float(row["amount_paid"]), 2),
                    "payment_currency": str(row["payment_currency"]),
                    "payment_format": str(row["payment_format"]),
                }
            )

    graph_payload = {
        "nodes": nodes_json,
        "edges": edges_json,
        "cycles_detected": raw_cycles,
        "ring_count": len(raw_cycles),
    }
    return graph_payload, key_transactions


def run_cross_ledger_stress_test(model, feature_cols: list):
    """Runs the already-trained HI-Small model blind on LI-Small_Trans.csv (no retraining)."""
    if not os.path.exists(LI_DATA_PATH):
        print(f"[5/6] Optional '{LI_DATA_PATH}' not found -> skipping cross-ledger stress test.")
        return None

    print(f"[5/6] Running ZERO-RETRAINING cross-ledger stress test on '{LI_DATA_PATH}'...")
    _, li_test_df = load_and_split_data(LI_DATA_PATH)
    li_accounts = build_exact_phase1_features(li_test_df)
    li_accounts["risk_score"] = model.predict_proba(li_accounts[feature_cols])[:, 1]
    li_accounts = li_accounts.sort_values("risk_score", ascending=False)

    li_metrics = evaluate_vs_baseline(li_accounts)
    li_metrics["dataset_tested"] = "LI-Small (Low-Illicit Unseen Banking Network)"
    li_metrics["retrained"] = False

    out_path = os.path.join(OUTPUT_DIR, "phase2_cross_ledger_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(li_metrics, f, indent=2)

    print("      Cross-Ledger Stress Test Results (Zero Retraining):")
    print(f"      -> Precision@100: {li_metrics['precision_at_100_ai']}% (AI) vs. {li_metrics['precision_at_100_rule']}% (Rule)")
    print(f"      -> Alert Reduction: {li_metrics['alert_reduction_factor']}x fewer false alarms")
    return li_metrics


def export_live_unlabeled_batch(tx_df: pd.DataFrame, top_account_ids: list):
    """Exports a clean ~8,000-row CSV with NO 'Is Laundering' column for live demo uploads."""
    ring_txs = tx_df[
        tx_df["from_account"].isin(top_account_ids[:25]) | tx_df["to_account"].isin(top_account_ids[:25])
    ]
    bg_txs = tx_df.sample(n=min(7500, len(tx_df)), random_state=42)
    batch = pd.concat([ring_txs, bg_txs]).drop_duplicates(subset=["tx_id"]).sort_values("timestamp")

    export_df = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(batch["timestamp"]).dt.strftime("%Y/%m/%d %H:%M"),
            "From Bank": batch["from_bank"],
            "Account": batch["from_account"],
            "To Bank": batch["to_bank"],
            "Account.1": batch["to_account"],
            "Amount Received": batch["amount_received"],
            "Receiving Currency": batch["receiving_currency"],
            "Amount Paid": batch["amount_paid"],
            "Payment Currency": batch["payment_currency"],
            "Payment Format": batch["payment_format"],
        }
    )
    batch_path = os.path.join(OUTPUT_DIR, "live_unlabeled_batch.csv")
    export_df.to_csv(batch_path, index=False)
    print(f"      Exported live zero-label demo batch -> '{batch_path}' ({len(export_df):,} rows, 0 labels)")


def run_phase2():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    artifacts = load_phase1_model()
    model = artifacts["model"]

    feature_cols = model.get_booster().feature_names
    print(f"[2/6] Using exact Phase 1 feature schema ({len(feature_cols)} features)")

    _, raw_test_df = load_and_split_data(HI_DATA_PATH)
    tx_df = normalize_tx_columns(raw_test_df, prefix="TXN")
    all_valid_ids = set(tx_df["from_account"]) | set(tx_df["to_account"])

    test_accounts = build_exact_phase1_features(raw_test_df)
    test_accounts["risk_score"] = model.predict_proba(test_accounts[feature_cols])[:, 1]
    test_accounts = test_accounts.sort_values("risk_score", ascending=False)

    # Match whichever column holds the real alphanumeric bank account IDs
    check_df = test_accounts.reset_index()
    found_col = None
    for col in check_df.columns:
        if col in feature_cols or col in ("is_laundering", "risk_score", "index"):
            continue
        if check_df[col].astype(str).head(500).isin(all_valid_ids).any():
            found_col = col
            break

    if found_col:
        test_accounts = check_df.rename(columns={found_col: "account_id"})
    else:
        test_accounts = check_df.rename(columns={check_df.columns[0]: "account_id"})
    test_accounts["account_id"] = test_accounts["account_id"].astype(str)

    score_lookup = dict(zip(test_accounts["account_id"], test_accounts["risk_score"]))
    top_df = test_accounts.head(TOP_ALERTS_TO_ENRICH).copy().reset_index(drop=True)

    shap_reasons_list = compute_shap_explanations(model, top_df, feature_cols)
    out_by_acc, in_by_acc = build_transaction_index(tx_df)

    enriched_alerts = []
    ring_alerts_found = 0
    for idx, row in top_df.iterrows():
        acc_id = row["account_id"]
        graph_data, key_txs = extract_account_graph(acc_id, out_by_acc, in_by_acc, score_lookup)
        if graph_data["ring_count"] > 0:
            ring_alerts_found += 1

        enriched_alerts.append(
            {
                "rank": idx + 1,
                "account_id": acc_id,
                "risk_score_pct": round(float(row["risk_score"]) * 100, 2),
                "is_laundering_ground_truth": int(row["is_laundering"]),
                "summary_stats": {
                    "total_tx_count": int(row.get("total_txns", 0)),
                    "total_volume": round(float(row.get("total_volume", 0.0)), 2),
                    "fan_in_unique": int(row.get("fan_in_unique", 0)),
                    "fan_out_unique": int(row.get("fan_out_unique", 0)),
                    "pass_through_ratio": round(float(row.get("pass_through_ratio", 0.0)), 2),
                    "in_to_out_delay_hours": round(float(row.get("in_to_out_delay_hours", 0.0)), 2),
                },
                "shap_reasons": shap_reasons_list[idx],
                "graph": graph_data,
                "key_transactions": key_txs,
            }
        )

    enriched_path = os.path.join(OUTPUT_DIR, "phase2_enriched_alerts.json")
    with open(enriched_path, "w", encoding="utf-8") as f:
        json.dump(enriched_alerts, f, indent=2)

    run_cross_ledger_stress_test(model, feature_cols)
    print("[6/6] Exporting live zero-label demo CSV...")
    export_live_unlabeled_batch(tx_df, top_df["account_id"].tolist())

    sample_alert = next((a for a in enriched_alerts if a["graph"]["ring_count"] > 0), enriched_alerts[0])
    print("\n" + "=" * 66)
    print("PHASE 2 COMPLETE: EXPLAINABILITY & RING DETECTION SUMMARY")
    print("=" * 66)
    print(f"Top Alerts Enriched        : {len(enriched_alerts)} accounts")
    print(f"Alerts with Detected Rings : {ring_alerts_found} accounts (closed cycles found)")
    print(f"Saved Enriched JSON        : {enriched_path}")
    print("-" * 66)
    print(f"SAMPLE FLAGGED ACCOUNT (Rank #{sample_alert['rank']}): {sample_alert['account_id']}")
    print(f"Risk Score: {sample_alert['risk_score_pct']}% | Closed Rings Detected: {sample_alert['graph']['ring_count']}")
    print("Top 3 SHAP Explanations:")
    for i, r in enumerate(sample_alert["shap_reasons"], 1):
        print(f"  {i}. {r['explanation']}")
    if sample_alert["graph"]["cycles_detected"]:
        cycle_str = " -> ".join(sample_alert["graph"]["cycles_detected"][0] + [sample_alert["graph"]["cycles_detected"][0][0]])
        print(f"Detected Laundering Ring: {cycle_str}")
    print("=" * 66)


if __name__ == "__main__":
    run_phase2()