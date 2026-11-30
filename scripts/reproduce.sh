#!/bin/bash
set -e
cd "$(dirname "$0")/.."
TRACES=fixtures
RES=results/full
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
mkdir -p "$TRACES" "$RES"
KINDS="needle multikey vt aggregation fwe kvretrieve hotpotqa_long plain"
MODELS="Mistral-7B-Instruct-v0.3 Qwen1.5-7B-Chat Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct Qwen2.5-3B-Instruct
        Qwen2.5-14B-Instruct Qwen3-8B Qwen3.5-9B SmolLM2-1.7B-Instruct granite-4.2-8b"
LONG="Qwen2.5-7B-Instruct__needle__L32768 Qwen2.5-7B-Instruct__aggregation__L32768
      Qwen2.5-7B-Instruct__hotpotqa_long__L32768 Qwen2.5-7B-Instruct-1M__needle__L65536
      Qwen2.5-7B-Instruct-1M__aggregation__L65536 Qwen2.5-7B-Instruct-1M__hotpotqa_long__L65536"
GRID="--layers 0,4,8,12,15,19,23,27 --n_pos 8 --max_kv_heads 8 --budgets 16,32,64,128,256"
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 NUMBA_NUM_THREADS=1; }

capture() {
  python3 scripts/capture.py --fixtures "$TRACES" --results "$RES"
  python3 scripts/capture_train_queries.py --fixtures "$TRACES" --out "$TRACES/qtrain"
  PYTHONPATH=/opt/hybrid python3 scripts/capture_train_queries.py --hybrid --fixtures "$TRACES" --out "$TRACES/qtrain"
  python3 scripts/capture_seeds.py --out "$TRACES/seeds" --seeds 1,2,3,4
  python3 scripts/capture_seeds.py --out "$TRACES/seeds" --seeds 5,6,7 --kinds kvretrieve
  python3 scripts/capture_decode.py --out "$TRACES/decode" --steps 16
}

grid() {
  python3 scripts/run_experiments.py --fixtures "$TRACES" --results "$RES" --threads 16
  python3 scripts/check_rule_cells.py "$RES"
  threads 2
  mkdir -p "$RES/seeds" "$RES/decode"
  for f in "$TRACES"/seeds/s*/*.npz; do
    s=$(basename "$(dirname "$f")"); b=$(basename "$f" .npz)
    o="$RES/seeds/intrinsic__${b}__${s}.csv"
    [ -f "$o" ] || python3 -m kveval.harness --fixture "$f" --qheads_per_group 2 --out "$o" $GRID
    o="$RES/seeds/kvmethods__${b}__${s}.csv"
    [ -f "$o" ] || python3 scripts/run_kvmethods.py "$f" --qpg 2 --out "$o" $GRID
  done
  for f in "$TRACES"/decode/*.npz; do
    o="$RES/decode/intrinsic__$(basename "$f" .npz).csv"
    [ -f "$o" ] || python3 -m kveval.harness --fixture "$f" --qheads_per_group 2 --out "$o" $GRID
  done
}

sweeps() {
  threads 2
  mkdir -p "$RES/rerank" "$RES/rerank_len" "$RES/rerank_models" "$RES/index_sweep_codes"
  for k in $KINDS; do
    t=Qwen2.5-7B-Instruct__${k}__L8192
    [ -f "$RES/rerank/rerank__$t.csv" ] || \
      python3 scripts/run_rerank_sweep.py "$TRACES/$t.npz" --out "$RES/rerank/rerank__$t.csv"
    [ -f "$RES/index_sweep_codes/index__$t.csv" ] || \
      python3 scripts/run_index_sweep.py "$TRACES/$t.npz" --out "$RES/index_sweep_codes/index__$t.csv" \
        --methods hnswsq_aug_rr,hnswsq4_aug_rr
  done
  for t in $LONG; do
    [ -f "$RES/rerank_len/rerank__$t.csv" ] || \
      python3 scripts/run_rerank_sweep.py "$TRACES/$t.npz" --light pq_M8_b8,sq4 --out "$RES/rerank_len/rerank__$t.csv"
  done
  for m in $MODELS; do
    for k in $KINDS; do
      t=${m}__${k}__L8192
      [ -f "$RES/rerank_models/rerank__$t.csv" ] || \
        python3 scripts/run_rerank_sweep.py "$TRACES/$t.npz" --light pq_M8_b8,sq4 --out "$RES/rerank_models/rerank__$t.csv"
    done
  done
  for stage in main len32 len64 models; do
    bash scripts/run_index_sweep_all.sh "$TRACES" "$TRACES/qtrain" $stage 4
  done
  mkdir -p "$TRACES/vibe" "$RES/vibe"
  for ds in yi-128-ip llama-128-ip; do
    [ -f "$TRACES/vibe/$ds.hdf5" ] || curl -fL -o "$TRACES/vibe/$ds.hdf5" \
      "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/$ds.hdf5"
    [ -f "$RES/vibe/vibe__$ds.csv" ] || \
      python3 scripts/run_vibe.py "$TRACES/vibe/$ds.hdf5" --out "$RES/vibe/vibe__$ds.csv" --threads 8
  done
}

wallclock() {
  threads 1
  python3 scripts/run_msweep_wallclock.py "$TRACES/Qwen2.5-7B-Instruct__aggregation__L32768.npz" \
      --out "$RES/msweep_wallclock.csv"
  python3 scripts/run_msweep_wallclock.py "$TRACES/Qwen2.5-7B-Instruct__hotpotqa_long__L32768.npz" \
      --out "$RES/msweep_wallclock_hotpot.csv"
  python3 scripts/run_msweep_wallclock.py "$TRACES/Qwen2.5-7B-Instruct-1M__needle__L65536.npz" \
      --layers 7,14,21 --out "$RES/msweep_wallclock_64k.csv"
  python3 scripts/run_msweep_wallclock.py "$TRACES/Qwen2.5-7B-Instruct__aggregation__L32768.npz" \
      --configured --out "$RES/msweep_wallclock_cfg.csv"
  python3 scripts/run_msweep_wallclock.py "$TRACES/Qwen2.5-7B-Instruct__hotpotqa_long__L32768.npz" \
      --configured --out "$RES/msweep_wallclock_hotpot_cfg.csv"
  python3 scripts/run_msweep_wallclock.py "$TRACES/Qwen2.5-7B-Instruct-1M__needle__L65536.npz" \
      --configured --layers 7,14,21 --out "$RES/msweep_wallclock_64k_cfg.csv"
}

decoding() {
  threads 9
  python3 scripts/run_e2e_full.py --model Qwen/Qwen2.5-7B-Instruct --len 8192 --n_examples 16 \
      --kinds needle,multikey,aggregation,kvretrieve,hotpotqa_long --budgets 32,64,128,256 \
      --max_new 32 --out "$RES/e2e__Qwen2.5-7B-Instruct__L8192.csv"
  python3 scripts/run_e2e_full.py --model mistralai/Mistral-7B-Instruct-v0.3 --len 8192 --n_examples 16 \
      --kinds needle,multikey,aggregation,kvretrieve,hotpotqa_long --budgets 32,64,128,256 \
      --max_new 32 --out "$RES/e2e__Mistral-7B-Instruct-v0.3__L8192.csv"
  python3 scripts/run_e2e_full.py --model Qwen/Qwen2.5-7B-Instruct --len 32768 --n_examples 8 \
      --kinds needle,aggregation,kvretrieve --budgets 32,64,128,256 \
      --max_new 32 --out "$RES/e2e__Qwen2.5-7B-Instruct__L32768.csv"
  python3 scripts/run_e2e_full.py --model Qwen/Qwen2.5-14B-Instruct --len 8192 --n_examples 8 \
      --kinds needle,aggregation,kvretrieve --budgets 32,64,128,256 \
      --max_new 32 --out "$RES/e2e__Qwen2.5-14B-Instruct__L8192.csv"
}

analyze() {
  threads 4
  python3 scripts/analyze_fullstudy.py --results "$RES" --fixtures "$TRACES"
  python3 scripts/analyze_rerank_sweep.py
  python3 scripts/analyze_rerank_models.py
  python3 scripts/analyze_index_sweep.py
  python3 scripts/analyze_index_models.py
  python3 scripts/analyze_seeds.py
  python3 scripts/analyze_ceiling_variants.py --fixtures "$TRACES"
  python3 scripts/models_table.py --results "$RES"
  bash figures/make_figures.sh
  python3 scripts/paper_numbers.py --results "$RES" --check
}

case "$1" in
  --analyze) analyze ;;
  --stage) shift; for s in "$@"; do $s; done ;;
  "") capture; grid; sweeps; wallclock; decoding; analyze ;;
  *) echo "usage: $0 [--analyze | --stage capture|grid|sweeps|wallclock|decoding|analyze ...]"; exit 2 ;;
esac
