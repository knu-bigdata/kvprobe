#!/bin/bash
set -e
cd "$(dirname "$0")"
RES=../results/full
TRACES=../fixtures
for s in fig_*.py; do
  case "$s" in
    fig_ceiling.py|fig_metric.py)
      if ! ls "$RES"/intrinsic__Qwen2.5-7B-Instruct__*__L8192.csv >/dev/null 2>&1; then
        echo "== $s skipped: needs the per-cell intrinsic files of Qwen2.5-7B at 8K"; continue
      fi ;;
    fig_running.py)
      if [ ! -f "$TRACES/Qwen2.5-7B-Instruct__needle__L8192.npz" ]; then
        echo "== $s skipped: needs the trace fixtures/Qwen2.5-7B-Instruct__needle__L8192.npz"; continue
      fi ;;
  esac
  echo "== $s"
  python3 "$s"
done
