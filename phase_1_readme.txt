================================================================================
PHASE 1: BEHAVIORAL FEATURE ENGINEERING & XGBOOST AML RISK SCORER
================================================================================

1. OVERVIEW
-----------
Phase 1 builds the core machine learning risk-scoring engine for our Anti-Money
Laundering (AML) Alert Triage Copilot. Instead of evaluating isolated single
transfers with static thresholds, this module aggregates historical ledger
transactions into account-level behavioral profiles (fan-in/fan-out counts,
pass-through velocity, cross-bank/currency ratios) and trains an imbalance-tuned
XGBoost model to rank suspicious accounts.

2. HOW TO RUN PHASE 1
---------------------
Step 1: Ensure your virtual environment is active and HI-Small_Trans.csv is
        placed inside the `data/` folder (`data/HI-Small_Trans.csv`).
Step 2: Run the Phase 1 scoring script from the project root:
        
        python phase1_scorer.py

3. OUTPUTS GENERATED (SAVED IN `outputs/`)
------------------------------------------
- `outputs/phase1_ranked_accounts.csv` : All test-window accounts ranked from
                                         highest to lowest risk score (0-100).
- `outputs/phase1_test_txns.parquet`   : Normalized test-window transactions
                                         with unique `TXN_XXXXXXX` IDs for
                                         graph tracing and report citations.
- `outputs/phase1_xgb_model.pkl`       : Trained XGBoost model & feature list
                                         used by Phase 2 for SHAP explanations.
- `outputs/phase1_metrics.json`        : Benchmark comparison metrics against a
                                         naive rule-based baseline.

4. WHAT TO SHOW MENTORS AT CHECKPOINT 1 (HOURS 0-6)
---------------------------------------------------
- Run `python phase1_scorer.py` in your terminal to display:
  1. Strict 70/30 chronological train/test split (preventing future data leakage).
  2. Precision@100 and Recall @ Top 5% Review Budget vs. traditional bank rules.
  3. The Top 10 highest-risk accounts pushed to the top of the analyst queue.
================================================================================