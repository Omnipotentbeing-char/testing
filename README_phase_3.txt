========================================================================
PHASE 3: FASTAPI BACKEND & INTERACTIVE ANALYST INVESTIGATION DASHBOARD
========================================================================

1. WHAT THIS PHASE DOES
-----------------------
Phase 3 connects the Phase 1 XGBoost risk model and Phase 2 SHAP/NetworkX
graph engine into an interactive, browser-based compliance workstation:
  - Prioritized Alert Queue: Ranks suspicious accounts by risk score with
    a one-click "Rings Only" filter to surface multi-account cycles.
  - Interactive NetworkX Ring Visualizer (Cytoscape.js): Draws the 2-hop
    money-flow spiderweb around any flagged account, highlighting closed
    laundering loops in crimson and amber.
  - SHAP Explainability & Evidence Table: Shows the top-3 plain-English
    reasons each alert fired alongside grounded transaction IDs.
  - Live Zero-Label Batch Scanner: Allows uploading raw CSV ledgers with
    no ground-truth labels (outputs/live_unlabeled_batch.csv) to score and
    graph accounts live during demos.
  - ROI & Cross-Ledger Benchmark Charts: Displays side-by-side comparisons
    on both HI-Small and the zero-retraining LI-Small stress test.

2. HOW TO RUN PHASE 3
---------------------
Ensure Phase 1 and Phase 2 have generated their files in outputs/.
Activate your virtual environment and run:

  python phase_3_dashboard.py

Then open your browser to:
  http://127.0.0.1:8000

(Press Ctrl + C in the terminal when you want to stop the server.)

3. WHAT TO SHOW MENTORS AT CHECKPOINT 3 (HOURS 12-18)
-----------------------------------------------------
  - Open http://127.0.0.1:8000 and click through top flagged accounts in
    the Alert Queue.
  - Toggle "Rings Only" to demonstrate how the Cytoscape.js graph exposes
    circular money transfers across multiple accounts.
  - Open Tab 2 ("Live Zero-Label Scanner") and upload
    outputs/live_unlabeled_batch.csv to prove the pipeline runs blind on
    unlabeled bank logs.
  - Open Tab 3 ("ROI & Cross-Ledger Proof") to show the 90% Precision@100
    and 3.58x false-alarm reduction charts.

4. GIT PUSH COMMAND FOR CHECKPOINT 3
------------------------------------
  git add phase_3_dashboard.py README_phase3.txt
  git commit -m "feat(phase-3): add FastAPI backend, interactive ring graph UI, and live scanner"
  git push
========================================================================