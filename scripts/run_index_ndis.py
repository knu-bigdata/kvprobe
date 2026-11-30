import argparse, json, os, re, sys, time
import numpy as np, pandas as pd
import faiss

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kveval import primitives as P

SPECS = [{"name": "hnsw", "M": 32, "ef": 128}, {"name": "ivf", "nlist": 64, "nprobe": 8},
         {"name": "hnswsq", "M": 32, "ef": 128},
         {"name": "ivfpq", "nlist": 64, "nprobe": 8, "M": 8, "nbits": 8}]


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture"); ap.add_argument("--out", required=True)
    ap.add_argument("--n_pos", type=int, default=8)
    ap.add_argument("--qpg", type=int, default=2)
    ap.add_argument("--max_kv_heads", type=int, default=8)
    ap.add_argument("--budgets", default=None)
    a = ap.parse_args()
    faiss.omp_set_num_threads(1)
    P.DETERMINISTIC_GRAPH = True
    z = np.load(a.fixture, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    keys, queries = z["keys"], z["queries"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    L, Hkv, T, d = keys.shape
    Hq, Pn = queries.shape[1], queries.shape[2]
    ctx = int(re.search(r"__L(\d+)\.npz$", a.fixture).group(1))
    if a.budgets:
        budgets = [int(x) for x in a.budgets.split(",")]
    else:
        budgets = ([64, 128, 256, 512, 1024, 2048] if ctx >= 65536 else
                   [16, 32, 64, 128, 256] if ctx <= 8192 else [16, 32, 64, 128, 256, 512, 1024])
    ncs = sorted({P.n_candidates(128, k) for k in budgets})
    pos_idx = np.unique(np.linspace(0, Pn - 1, min(a.n_pos, Pn), dtype=int))
    gset = range(Hkv) if not a.max_kv_heads or a.max_kv_heads >= Hkv else \
        np.linspace(0, Hkv - 1, a.max_kv_heads, dtype=int)
    rows = []; t0 = time.time()
    hs, vs = faiss.cvar.hnsw_stats, faiss.cvar.indexIVF_stats
    for l in spaced_layers(L):
        for g in gset:
            K = keys[l, g].astype(np.float64)
            qheads = [h for h in range(Hq) if h // groups == g][:a.qpg]
            for spec in SPECS:
                prim = P.build(spec).fit(K, scaling)
                coarse = int(prim.idx.nlist) if hasattr(prim.idx, "nlist") else 0
                for nc in ncs:
                    for h in qheads:
                        for pi in pos_idx:
                            q = queries[l, h, pi].astype(np.float64)
                            hs.reset(); vs.reset()
                            prim.estimate_scores(q, nc)
                            n_search = int(hs.ndis) if spec["name"].startswith("hnsw") else int(vs.ndis)
                            rows.append(dict(model=meta["model"], kind=meta["kind"], ctx_L=ctx,
                                             T=int(T), layer=l, kv_head=int(g), q_head=h,
                                             qpos=int(T - Pn + pi), primitive=prim.name,
                                             n_cand=int(nc),
                                             ndis_search=n_search, ndis_coarse=coarse,
                                             ndis_total=n_search + coarse,
                                             lists_probed=int(vs.nlist) if coarse else 0,
                                             ndc_formula=int(prim.n_distance_comps(nc))))
        print(f"{os.path.basename(a.fixture)} layer {l} done ({time.time() - t0:.0f}s)",
              flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["primitive", "n_cand"])[["ndis_search", "ndis_total", "ndc_formula"]].mean().round(1))
    print(f"saved {a.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
