#!/bin/bash
set -e
FX=$1; QT=$2; STAGE=$3; J=${4:-4}
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=1
KINDS="needle multikey vt aggregation fwe kvretrieve hotpotqa_long plain"
jobs=()
case $STAGE in
  main) for k in $KINDS; do jobs+=("Qwen2.5-7B-Instruct__${k}__L8192 index_sweep full"); done ;;
  len32) for k in needle aggregation hotpotqa_long; do jobs+=("Qwen2.5-7B-Instruct__${k}__L32768 index_len light"); done ;;
  len64) for k in needle aggregation hotpotqa_long; do jobs+=("Qwen2.5-7B-Instruct-1M__${k}__L65536 index_len light"); done ;;
  models) for m in Mistral-7B-Instruct-v0.3 Qwen1.5-7B-Chat Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct \
                   Qwen2.5-3B-Instruct Qwen2.5-14B-Instruct Qwen3-8B Qwen3.5-9B SmolLM2-1.7B-Instruct granite-4.2-8b; do
            for k in $KINDS; do jobs+=("${m}__${k}__L8192 index_models light"); done; done ;;
esac
run_one() {
  set -- $1
  out=results/full/$2/index__$1.csv
  [ -f "$out" ] && { echo "skip $1"; return 0; }
  [ -f "$QT/$1__qtrain.npz" ] || { echo "no training queries yet for $1"; return 0; }
  flag=""; [ "$3" = light ] && flag="--light"
  mkdir -p results/full/$2
  python scripts/run_index_sweep.py "$FX/$1.npz" --qtrain "$QT/$1__qtrain.npz" --out "$out" $flag \
    > "results/full/$2/index__$1.log" 2>&1 && echo "done $1" || echo "FAILED $1"
}
export -f run_one; export FX QT
printf '%s\n' "${jobs[@]}" | xargs -P "$J" -I{} bash -c 'run_one "{}"'
