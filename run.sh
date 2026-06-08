#!/bin/bash
set -e
echo "🚀 Chronis Behavioral Insight Engine"
echo "────────────────────────────────────"
pip install -q -r requirements.txt
python3 insight_engine.py
