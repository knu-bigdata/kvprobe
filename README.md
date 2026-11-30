# KVProbe

KVProbe is a trace benchmark and oracle harness for KV-cache retrieval. It captures the
post-RoPE queries, keys, and values of open language models in float32, replays them on the
CPU, and measures how well each method selects the tokens that attention needs. An exact
top-*k* oracle splits the attention error of every method into a *selection ceiling*, the
error of exact top-*k* selection, and an *estimation gap*, the error that the method adds.
The benchmark compares codecs, indexes, index designs for inner-product search, and
published selection rules on the same cells, under three cost metrics: resident bytes per
key, full-precision keys read per query, and measured search time. A decoding loop checks
the conclusions on the accuracy of generated answers.

This repository is the reproducibility package of the paper. It contains the code, the
scripts that run every experiment, the result tables, and the scripts that regenerate every
figure, table, and number of the paper.

## Contents

```
kveval/                library: attention and metrics, primitives, selection rules, workloads,
                       trace capture, intrinsic harness, decoding loop, query-aware graph index
scripts/               experiment drivers, analysis, model table, number check, reproduce.sh
figures/               one script per paper figure, and make_figures.sh
tests/                 correctness tests
results/full/          per-run results of the paper (see "Results")
results/full/summary/  summary tables read by the figures and the number check
fixtures/              traces (written by the capture stage; only hotpotqa_cache.json is shipped)
```

## Quick check (minutes, CPU only, no download)

The summary tables and the per-run results of every experiment except the per-cell harness
files are shipped. On a fresh clone:

```bash
docker build -t kvprobe .
docker run --rm -it -v "$PWD":/work -w /work kvprobe bash
python3 scripts/paper_numbers.py --check        # the 314 measured numbers that the paper prints
bash scripts/reproduce.sh --analyze             # summary tables, model table, figures, number check
```

`scripts/paper_numbers.py` recomputes the 314 measured numbers that the paper prints, in the
text, the tables, and the captions, from the shipped tables. It compares each with the
printed value, which `scripts/paper_numbers_expected.csv` lists with its section and line.
It writes `results/full/summary/paper_numbers.csv`, which names the source table and the
filter of each number, and exits non-zero with `--check` if any number differs. Bounds such
as "at least" are compared after rounding to the printed precision. Parameters of the
protocol, such as the forced set or the grid, and numbers quoted from other papers are not
part of the check.

`--analyze` recomputes the summary tables from the shipped per-run results, rebuilds the
model table, draws the figures, and runs the number check. Three inputs are not shipped
because of their size: the per-cell harness files (`intrinsic__*`, about 4 GB), the
traces, and the VIBE datasets. Summary tables that need them are kept as shipped, and the
three figure scripts that read them (`fig_ceiling`, `fig_metric`, `fig_running`) are skipped
with a message. After the capture and grid stages below, every table and figure is rebuilt.

## Requirements

Software. Everything runs in one container. The base image `nvcr.io/nvidia/pytorch:26.03-py3`
provides Python 3.12, a CUDA build of PyTorch, numpy, pandas, scipy, and matplotlib. The
pinned extras are in `requirements.txt`. Qwen3.5-9B needs a newer `transformers` than the
other models, so the Dockerfile installs it into a separate folder (`/opt/hybrid`,
`requirements-hybrid.txt`) that only the captures of that model use. The base image is
published for `linux/amd64` and `linux/arm64`, and every pinned package has wheels for both.

```bash
docker build -t kvprobe .
docker run --gpus all -it -v "$PWD":/work -w /work kvprobe bash
```

Hardware. Capture and the decoding loop need an NVIDIA GPU. Capture runs the models in
float32 with TF32 disabled, so the GPU must hold the float32 weights of the largest model
(Qwen2.5-14B, about 60 GB) plus the activations of an 8K-token forward pass. A 64K trace of
Qwen2.5-7B-Instruct-1M is about 7 GB and is assembled in host memory before it is written.
The decoding loop runs the models in bfloat16. Every other stage runs on the CPU. The traces
take about 270 GB of disk: 218 GB for the 102 traces of the grid, 28 GB for the further
instances, 7 GB for the decoding-query traces, 15 GB for the training queries of the graph
index, and 0.6 GB for the two VIBE datasets. The per-cell results take about 4 GB.

All numbers in the paper were measured on one NVIDIA GB10 (a 20-core ARM CPU and a Blackwell
GPU that share 128 GB of unified memory). Search times depend on the machine. All other
numbers are computed in float64 on the CPU from the traces and do not.

Models are downloaded from Hugging Face on first use. Some require accepting their license
on the Hugging Face website and a token (`huggingface-cli login`).

## Full reproduction

```bash
bash scripts/reproduce.sh                                  # all stages in order
bash scripts/reproduce.sh --stage sweeps analyze           # selected stages
```

Every stage skips outputs that already exist, so an interrupted run restarts with the same
command. The times are those of the machine above.

| Stage | Scripts | What it does | Time |
|---|---|---|---|
| `capture` | `capture.py`, `capture_train_queries.py`, `capture_seeds.py`, `capture_decode.py` | the 102 traces of the grid, with a logits check per model and a validation of every trace; context queries for the query-aware graph; four further instances of every workload on Qwen2.5-7B at 8K tokens; traces whose queries are the first 16 generated tokens | about 8 h (GPU) |
| `grid` | `run_experiments.py`, `check_rule_cells.py`, `kveval/harness.py`, `run_kvmethods.py` | per trace: intrinsic harness, published rules, value-aware selection, value quantizers, index statistics, trace checks, sampled supports, and drift on the multi-turn traces; the harness and the rules on the further instances and the decoding-query traces | about 45 CPU job-hours |
| `sweeps` | `run_rerank_sweep.py`, `run_index_sweep.py`, `run_index_sweep_all.sh`, `run_vibe.py` | codecs that rerank pools of *k* to 8*k* candidates, indexes over their search settings, and the index designs for inner-product search, on Qwen2.5-7B at 8K, 32K, and 64K tokens and on every model; graph indexes on the two attention datasets of VIBE | about 30 CPU job-hours |
| `wallclock` | `run_msweep_wallclock.py` | single-threaded faiss searches and a dense GPU scan on two 32K traces and one 64K trace, for the indexes as in the grid and as configured for inner-product search | about 50 min |
| `decoding` | `run_e2e_full.py` | generation with 12 methods at 4 budgets on four configurations | about 22 h (GPU) |
| `analyze` | `analyze_*.py`, `models_table.py`, `figures/make_figures.sh`, `paper_numbers.py` | summary tables, model table, figures, number check | about 30 min |

The search-time stage refuses to measure while another process of the study runs or holds
the GPU, because times taken under load are not comparable. Run it on an otherwise idle
machine.

Thread counts are fixed in `reproduce.sh`: 2 threads for the harness jobs (8 for the streamed
64K traces), 1 for the per-cell studies, 2 for the sweeps, 12 for drift, 9 for the decoding
loop, and 1 for search times. Graph indexes are built with single-threaded insertion, so the
intrinsic results are reproduced exactly. The residual-quantizer training of faiss depends on
the thread count, which is why the harness thread count is fixed.

## Paper figures and tables

Each figure script writes its PDF files next to itself in `figures/`. Tables are written to
`results/full/summary/`.

| Paper element | Script | Data read |
|---|---|---|
| Figure 1, running example | `figures/fig_running.py` | trace of Qwen2.5-7B, needle, 8K |
| Figure 2, selection ceiling | `figures/fig_ceiling.py` | `fa_ceiling`, intrinsic files of Qwen2.5-7B at 8K |
| Figure 3, recall metrics | `figures/fig_metric.py` | intrinsic files of Qwen2.5-7B at 8K, `fb_withincell` |
| Figure 4, primitives at equal cost | `figures/fig_pareto.py` | `fr_index_sweep` |
| Figure 5, search time | `figures/fig_wallclock.py` | `msweep_wallclock.csv`, `msweep_wallclock_cfg.csv` |
| Figure 6, published rules | `figures/fig_methods.py` | `fg_methods` |
| Figure 7, rules by ceiling | `figures/fig_rulegap.py` | `fg_rulegap_bins` |
| Figure 8, decoding loop | `figures/fig_e2e.py` | `fe_e2e`, `fe_calibration`, `fg_methods`, `fc_costquality` |
| Figure 9, gap and context length | `figures/fig_gaplen.py` | `fc_costquality`, `fa_ceiling` |
| Table 2, evaluated methods | `scripts/analyze_fullstudy.py`, `scripts/analyze_index_sweep.py` | `fc_costquality`, `fc_compressed`, `fr_index_sweep` |
| Table 3, conclusions per model | `scripts/models_table.py` | `models_table.tex` |
| Table 4, value compression | `scripts/analyze_fullstudy.py` | `fv_value_table` |
| Table 5, exact match at *k*=64 | `scripts/analyze_fullstudy.py` | `fe_e2e` |

The numbers in the text come from these tables and from `fs_seeds` (further instances),
`fs_decode` (decoding-query traces), `fc_ceiling_variants` (conventions of the oracle),
`fr_index_models` and `fr_rerank_models` (every model and context length),
`vibe/vibe__*.csv` (VIBE datasets), and the search-time files. `paper_numbers.csv` names the
table and the filter of each number.

## Models and data

| Model | Hugging Face identifier | Traces |
|---|---|---|
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B-Instruct` | 8 workloads, 8K |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B-Instruct` | 8 workloads, 8K |
| Qwen2.5-3B | `Qwen/Qwen2.5-3B-Instruct` | 8 workloads, 8K |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | 8 workloads, 8K, with four further instances and decoding-query traces; needle, aggregation, HotpotQA at 4K, 16K, 32K; multi-turn at 8K and 32K |
| Qwen2.5-14B | `Qwen/Qwen2.5-14B-Instruct` | 8 workloads, 8K |
| Qwen1.5-7B | `Qwen/Qwen1.5-7B-Chat` | 8 workloads, 8K |
| Qwen3-8B | `Qwen/Qwen3-8B` | 8 workloads, 8K |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | 8 workloads, 8K (the 8 full-attention layers) |
| Mistral-7B | `mistralai/Mistral-7B-Instruct-v0.3` | 8 workloads, 8K |
| SmolLM2-1.7B | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 8 workloads, 8K |
| Granite-4.2-8B | `ibm-granite/granite-4.2-8b` | 8 workloads, 8K |
| Qwen2.5-7B-1M | `Qwen/Qwen2.5-7B-Instruct-1M` | needle, aggregation, HotpotQA at 64K |

The eight workloads are needle, multi-key, variable tracking, aggregation, frequent-word
extraction, key-value retrieval, HotpotQA (long), and plain text (`kveval/workloads.py`).
Every workload is generated from a seed. HotpotQA uses the examples in
`fixtures/hotpotqa_cache.json`, the first 256 examples of the distractor training split of
HotpotQA (CC BY-SA 4.0); without the file they are streamed from Hugging Face
(`hotpotqa/hotpot_qa`). The two VIBE datasets (`yi-128-ip`, `llama-128-ip`, CC BY 4.0) are
downloaded from `huggingface.co/datasets/vector-index-bench/vibe` by the `sweeps` stage.

## Results

`results/full` holds one file per trace and experiment, named
`<experiment>__<model>__<workload>__L<length>.csv`. Shipped:

- the summary tables (`summary/`);
- the published rules (`kvmethods__*`, and `seeds/kvmethods__*` for the further instances);
- the decoding loop (`e2e__*`);
- drift on the multi-turn traces (`drift__*`);
- search times (`msweep_wallclock*.csv`);
- the value-aware study (`value_oracle.csv`, `check_value_greedy_bruteforce.csv`);
- the trace checks (`trace_checks.csv`) and the capture logits check (`capture_logits_check.csv`);
- the rerank sweeps (`rerank/`, `rerank_len/`, `rerank_models/`);
- the index sweeps (`index_sweep/`, `index_sweep_codes/`, `index_len/`, `index_models/`);
- the VIBE runs (`vibe/`).

Regenerated by the `grid` stage, about 4 GB together:

- the per-cell files of the intrinsic harness (`intrinsic__*`, also under `seeds/` and `decode/`);
- the sampled supports (`sampling__*`) and the value quantizers (`valuequant__*`);
- the per-query index statistics (`index_ndis.csv`).

## Correctness tests

```bash
for t in attention primitives harness_synth endtoend_mask metrics; do python3 tests/test_$t.py; done
```

Every trace is also validated when it is captured. The attention row computed inside the
forward pass of the model is reproduced from the stored tensors, and the oracle at *k* = *m*
reproduces full attention to within 1e-9.

## Adding a method

A new primitive implements one class of `kveval.primitives.Primitive`:

```python
class MyCodec(Primitive):
    family = "codec"
    def fit(self, K, scale): ...                    # build from the keys of one head
    def estimate_scores(self, q, k=None): ...       # one score per key; the top k are selected
```

Register it in `build()` of `kveval/primitives.py` and add its specification to
`DEFAULT_ZOO` in `kveval/harness.py` (or pass `--zoo` to the harness). An index returns
`-inf` for the keys it does not retrieve and receives the budget `k`, so it can retrieve
`max(128, k)` candidates as the built-in indexes do.

A new selection rule is one function in `kveval/kvmethods.py` that returns the indices of
the tokens it keeps for one head, given what the rule may observe (for example
`snapkv(imp, k)`), plus one entry in the method dictionary of `scripts/run_kvmethods.py`
(and, for the decoding loop, one branch in `MethodSel` of `kveval/e2egen.py`). Running the
`grid` stage again prices the new method against the ceiling on every cell of the grid.
