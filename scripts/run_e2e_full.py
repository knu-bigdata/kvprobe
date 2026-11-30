import argparse, os, sys, time
import numpy as np, pandas as pd
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import e2egen as G
from kveval import workloads as W

BASE = [
    ("oracle", None),
    ("codec", {"name": "scalar", "bits": 8}),
    ("codec", {"name": "pq", "M": 8, "nbits": 8}),
    ("codec", {"name": "rabitq"}),
    ("codec", {"name": "pca", "r": 32}),
    ("index", {"name": "ivf", "nlist": 64, "nprobe": 8}),
    ("index", {"name": "hnsw", "M": 32, "ef": 128}),
    ("method", "streamingllm"),
    ("method", "h2o"),
    ("method", "snapkv"),
    ("method", "quest"),
    ("method", "adakv"),
]
EXTRA = [
    ("oracle", None),
    ("codec", {"name": "scalar", "bits": 4}),
    ("codec", {"name": "opq", "M": 8, "nbits": 8}),
    ("codec", {"name": "rvq", "M": 4, "nbits": 8}),
    ("index", {"name": "lsh", "nbits": 256}),
]
ADAKV = [("oracle", None), ("method", "adakv")]
CONFIGS = BASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--kinds", default="needle,multikey,aggregation,kvretrieve,hotpotqa_long")
    ap.add_argument("--len", type=int, default=8192)
    ap.add_argument("--n_examples", type=int, default=16)
    ap.add_argument("--budgets", default="32,64,128,256")
    ap.add_argument("--max_new", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--subjects", default="base", choices=["base", "extra", "all", "adakv"],
                    help="base = the 12 methods of the paper, extra = the rest of the zoo")
    ap.add_argument("--resume", action="store_true",
                    help="keep the rows of a partial output file and skip every (workload, "
                         "example) whose rows are complete (use after stopping a run)")
    a = ap.parse_args()
    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    global CONFIGS
    CONFIGS = {"base": BASE, "extra": EXTRA, "all": BASE + EXTRA, "adakv": ADAKV}[a.subjects]
    budgets = [int(x) for x in a.budgets.split(",")]
    kinds = a.kinds.split(",")
    tag = a.model.split("/")[-1]
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "results", "full", f"e2e__{tag}__L{a.len}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n_dec = len(CONFIGS) - (1 if a.subjects == "adakv" else 0)
    expected = len(kinds) * a.n_examples * (1 + n_dec * len(budgets))
    if os.path.exists(out):
        try:
            done = len(pd.read_csv(out))
        except Exception:
            done = 0
        if done >= expected:
            print(f"{out} already complete ({done} rows >= {expected}); skipping")
            return
        if done > 0 and not a.resume and (time.time() - os.path.getmtime(out)) < 600:
            print(f"{out} is being written by another process (mtime fresh); skipping")
            return

    tok, model = G.load_model(a.model, device=a.device, dtype=torch.bfloat16)
    rows, complete = [], set()
    per_example = 1 + n_dec * len(budgets)
    if a.resume and os.path.exists(out):
        prev = pd.read_csv(out)
        cnt = prev.groupby(["kind", "example"]).size()
        complete = {k for k, v in cnt.items() if v >= per_example}
        prev = prev[[(k, e) in complete for k, e in zip(prev.kind, prev.example)]]
        rows = prev.to_dict("records")
        print(f"resume: {len(complete)} complete examples kept from {out}", flush=True)
    for kind in kinds:
        for ex_i in range(a.n_examples):
            if (kind, ex_i) in complete:
                continue
            w = W.BUILDERS[kind](tok, target_len=a.len, seed=ex_i)
            ids = w["input_ids"]
            n_ctx = w["query_region"][0]
            t0 = time.time()
            past, ctxK, snap_imp = G.prefill(model, ids, n_ctx, device=a.device)
            sels = {}
            for cfg in CONFIGS:
                s = G.make_selector(cfg)
                s.build(ctxK, a.device)
                sels[s.name] = (s, cfg[1] == "h2o")
            oracle_sel = sels["oracle"][0]
            gen_full = G.decode(model, tok, past, ids, oracle_sel, k=n_ctx, n_ctx=n_ctx,
                                snap_imp=snap_imp, max_new=a.max_new, device=a.device)
            em_f, f1_f = G.score_answer(kind, w["answer"], gen_full)
            rows.append(dict(model=tag, kind=kind, example=ex_i, T=len(ids), n_ctx=n_ctx,
                             method="full", budget_k=0, em=em_f, f1=f1_f,
                             gen=gen_full[:80].replace("\n", " ")))
            for name, (sel, want_h2o) in sels.items():
                if a.subjects == "adakv" and name == "oracle":
                    continue
                for k in budgets:
                    gen = G.decode(model, tok, past, ids, sel, k=k, n_ctx=n_ctx,
                                   snap_imp=snap_imp, max_new=a.max_new,
                                   device=a.device, h2o=want_h2o)
                    em, f1 = G.score_answer(kind, w["answer"], gen)
                    rows.append(dict(model=tag, kind=kind, example=ex_i, T=len(ids),
                                     n_ctx=n_ctx, method=name, budget_k=k, em=em, f1=f1,
                                     gen=gen[:80].replace("\n", " ")))
            del past, ctxK, sels
            torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"[{time.strftime('%H:%M:%S')}] {kind} ex{ex_i} done "
                  f"({time.time()-t0:.0f}s, full_em={em_f:.2f})", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"saved {out} ({len(df)} rows)")
    print(df.groupby(["kind", "method"]).em.mean().unstack().round(3))


if __name__ == "__main__":
    main()
