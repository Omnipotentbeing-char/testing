========================================================================
PHASE 2: EXPLAINABLE AI (SHAP) & LAUNDERING RING GRAPH ENGINE (NETWORKX)
========================================================================

1. WHAT THIS PHASE DOES
-----------------------
Phase 2 solves two major weaknesses of traditional bank AML systems:
  (a) "Black-Box" Alerts: Uses SHAP (TreeExplainer) to translate XGBoost
      risk scores into the top 3 plain-English reasons why an account was
      flagged (e.g., rapid fund pass-through time, fan-out dispersion, or
      cross-bank layering).
  (b) Single-Account Blindness: Builds a directed transaction graph using
      NetworkX around each flagged account and runs cycle detection to
      expose multi-account laundering rings (e.g., Account A -> B -> C -> A).

Additionally, Phase 2 runs a zero-retraining cross-ledger generalization
test on LI-Small_Trans.csv (if present in data/) and exports a clean,
unlabeled batch file (outputs/live_unlabeled_batch.csv) for live demo uploads.

2. HOW TO RUN PHASE 2
---------------------
Ensure Phase 1 has already been run so the trained model exists in outputs/.
Then activate your virtual environment and run:

  python phase_2_graph_explainer.py

3. OUTPUT FILES GENERATED
-------------------------
  - outputs/phase2_enriched_alerts.json
      Top 150 ranked alerts enriched with true bank account IDs, top-3
      SHAP plain-English explanations, 2-hop NetworkX graph nodes/edges,
      detected cycle paths, and key cited transactions.
  - outputs/phase2_cross_ledger_metrics.json (if LI-Small_Trans.csv is in data/)
      Blind generalization benchmark proving the model works on an unseen,
      lower-illicit banking ledger without retraining.
  - outputs/live_unlabeled_batch.csv
      ~8,000 raw transactions with the ground-truth label stripped out,
      ready for live upload in the dashboard demo.

4. WHAT TO SHOW MENTORS AT CHECKPOINT 2 (HOURS 6-12)
----------------------------------------------------
  - Run `python phase_2_graph_explainer.py` or open `outputs/phase2_enriched_alerts.json`.
  - Show a sample flagged account with:
      1) Its Risk Score and Top 3 plain-English SHAP reasons.
      2) A detected multi-hop cycle (Account A -> B -> C -> A) that single-
         transaction bank rules completely miss.
  - If asked about generalization, show `outputs/phase2_cross_ledger_metrics.json`
    proving the model catches laundering on a separate ledger without retraining.

5. GIT PUSH COMMAND FOR CHECKPOINT 2
------------------------------------
  git add phase_2_graph_explainer.py README_phase2.txt
  git commit -m "feat(phase-2): add SHAP plain-English explainer and NetworkX ring detection"
  git push
========================================================================