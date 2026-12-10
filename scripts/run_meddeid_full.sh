#!/usr/bin/env bash
# Full MedDeID corpus run on RedactOR v1 (corpus only; never the benchmark).
# Reads the local copy in /home/akshajs/meddeid-english-synthetic-corpus, so no
# Hugging Face access is needed.
# Resumable: rerunning skips notes already in MedDeID_data/v1_full/predictions.jsonl.
set -euo pipefail
ROOT=/home/akshajs/redactOR
OUT="$ROOT/MedDeID_data/v1_full"
mkdir -p "$OUT"
cd "$ROOT"
{
  echo "=== start $(date -Is) ==="
  rc=0
  /home/akshajs/anaconda3/bin/python3 -u scripts/run_meddeid_eval.py both --tag v1_full --workers 24 || rc=$?
  echo "=== end $(date -Is) exit=$rc ==="
} >>"$OUT/run.log" 2>&1
