#!/usr/bin/env bash
# Waits for Kaggle's daily submission limit to reset (00:00 UTC), uploads the queued
# submissions, then saves all scores to logs/scores_after_reset.txt.
cd "$(dirname "$0")/.."
target=$(date -u -d "tomorrow 00:02" +%s)
now=$(date -u +%s)
[ "$target" -gt "$now" ] && sleep $((target - now))
echo "uploading queue at $(date -u)"
uv run python -c "from project.common import submit_pending; submit_pending()"
sleep 600
.venv/bin/kaggle competitions submissions -c otto-group-product-classification-challenge --csv > logs/scores_after_reset.csv
echo "done at $(date -u)"
