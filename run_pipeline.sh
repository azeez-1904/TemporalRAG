#!/usr/bin/env bash
# run_pipeline.sh — Run query gen + all 4 experiments after embedding is ready
set -e
cd "$(dirname "$0")"

echo "=============================="
echo "TemporalRAG Pipeline"
echo "=============================="
date

echo ""
echo "[1/5] Query dataset generation..."
python3 evaluation/query_dataset.py

echo ""
echo "[2/5] Experiment 1: Point-in-time retrieval..."
python3 experiments/exp1_pointintime.py

echo ""
echo "[3/5] Experiment 2: Change detection..."
python3 experiments/exp2_change_detection.py

echo ""
echo "[4/5] Experiment 3: Currency checking..."
python3 experiments/exp3_currency_check.py

echo ""
echo "[5/5] Experiment 4: Trend analysis..."
python3 experiments/exp4_trend_query.py

echo ""
echo "=============================="
echo "Pipeline complete"
date
echo "Results in: results/"
ls results/
