import sys, os, argparse, json, time
import numpy as np, pandas as pd, faiss
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import attention as A, primitives as P


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


CODECS = [("sq8", {"name": "scalar", "bits": 8}), ("sq4", {"name": "scalar", "bits": 4}),
          ("opq_M8_b8", {"name": "opq", "M": 8, "nbits": 8}), ("pq_M8_b8", {"name": "pq", "M": 8, "nbits": 8}),
          ("rvq_M8_b4", {"name": "rvq", "M": 8, "nbits": 4}), ("rvq_M4_b8", {"name": "rvq", "M": 4, "nbits": 8}),
          ("pca_r32", {"name": "pca", "r": 32}), ("pca_r16", {"name": "pca", "r": 16}),
          ("rabitq", {"name": "rabitq"})]
REDUCED_SKIP = {"rvq_M4_b8", "pca_r32", "pca_r16"}


def run(fx, out, budgets=(64, 128), pools=(1, 2, 4, 8), nprobes=(1, 2, 4, 8, 16, 32),
        n_pos=8, qpg=2, n_sink=4, window=8, max_kv_heads=8, reduced=False, codec_names=None,
        with_lsh=True):
    P.DETERMINISTIC_GRAPH = True
    z = np.load(fx, allow_pickle=True, mmap_mode="r")
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    L, Hkv, T, d = keys.shape
    Hq, Pn = queries.shape[1], queries.shape[2]
    pos_idx = np.unique(np.linspace(0, Pn - 1, min(n_pos, Pn), dtype=int))
    gset = range(Hkv) if Hkv <= max_kv_heads else np.linspace(0, Hkv - 1, max_kv_heads, dtype=int)
    rows = []
    t0 = time.time()
    for l in spaced_layers(L):
        for g in gset:
            K = keys[l, g].astype(np.float64); V = values[l, g].astype(np.float64)
            Kf = np.ascontiguousarray(K.astype(np.float32))
            codecs = []
            for name, spec in CODECS:
                if reduced and name in REDUCED_SKIP:
                    continue
                if codec_names is not None and name not in codec_names:
                    continue
                codecs.append((name, P.build(spec).fit(K, scaling)))
            rbq = {}
            for nb in (() if reduced else (2, 4)):
                ix = faiss.IndexRaBitQ(d, faiss.METRIC_INNER_PRODUCT, nb)
                ix.train(P._train_sample(Kf)); ix.add(Kf)
                rbq[f"rabitq{nb}"] = ix
            ivf = P.IVF(nlist=64, nprobe=8).fit(K, scaling)
            hnsw = P.HNSW(M=32, ef=128).fit(K, scaling)
            lsh = P.LSH(nbits=256).fit(K, scaling) if with_lsh else None
            qheads = [h for h in range(Hq) if h // groups == g][:qpg]
            for h in qheads:
                for pi in pos_idx:
                    t = int(T - Pn + pi); m = t + 1
                    q = queries[l, h, pi].astype(np.float64)
                    qf = np.ascontiguousarray(q[None, :].astype(np.float32))
                    s = scaling * (K[:m] @ q); a = A.softmax(s); o = a @ V[:m]
                    on = np.linalg.norm(o) + 1e-12

                    def err(c):
                        sel = A.select_set(np.asarray(c, dtype=np.int64), m, n_sink, window)
                        return float(np.linalg.norm(A.restricted_attention(s, V[:m], sel)[0] - o) / on)

                    def rerank(c, k):
                        c = np.asarray(c, dtype=np.int64)
                        c = c[(c >= 0) & (c < m)]
                        if c.size <= k:
                            return c
                        return c[A.topk_idx(s[c], k)]

                    base = dict(kind=meta.get("kind", "?"), layer=l, kv_head=int(g), q_head=h, qpos=int(t), m=int(m))
                    for k in budgets:
                        rows.append(dict(base, k=k, method="oracle", param=0, fetched=k, err=err(A.topk_idx(s, k))))
                        for name, prim in codecs:
                            sh = prim.estimate_scores(q)[:m]
                            for r in pools:
                                R = min(r * k, m)
                                c = A.topk_idx(sh, R)
                                rows.append(dict(base, k=k, method=name, param=r, fetched=R, err=err(rerank(c, k))))
                        for name, ix in rbq.items():
                            for r in pools:
                                R = min(r * k, m)
                                I = ix.search(qf, R + (T - m))[1][0]
                                I = I[(I >= 0) & (I < m)][:R]
                                rows.append(dict(base, k=k, method=name, param=r, fetched=R, err=err(rerank(I, k))))
                        for npb in nprobes:
                            ivf.idx.nprobe = npb
                            faiss.cvar.indexIVF_stats.reset()
                            I = ivf.idx.search(qf, k + (T - m))[1][0]
                            nd = int(faiss.cvar.indexIVF_stats.ndis)
                            I = I[(I >= 0) & (I < m)][:k]
                            rows.append(dict(base, k=k, method="ivf_l64", param=npb, fetched=nd, err=err(I)))
                        for r in pools:
                            R = min(r * k, m)
                            hnsw.idx.hnsw.efSearch = R + 16
                            faiss.cvar.hnsw_stats.reset()
                            I = hnsw.idx.search(qf, R + (T - m))[1][0]
                            nd = int(faiss.cvar.hnsw_stats.ndis)
                            I = I[(I >= 0) & (I < m)][:R]
                            rows.append(dict(base, k=k, method="hnsw_M32", param=r, fetched=max(nd, R), err=err(rerank(I, k))))
                            if lsh is not None:
                                I = lsh.idx.search(qf, R + (T - m))[1][0]
                                I = I[(I >= 0) & (I < m)][:R]
                                rows.append(dict(base, k=k, method="lsh_256", param=r, fetched=R, err=err(rerank(I, k))))
            print(f"layer {l} kv {g} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture"); ap.add_argument("--out", required=True)
    ap.add_argument("--reduced", action="store_true", help="k=64, main codecs and indexes only")
    ap.add_argument("--light", default=None, help="comma list of codecs; k=64, 4 KV heads, IVF and HNSW only")
    a = ap.parse_args()
    if a.light:
        run(a.fixture, a.out, budgets=(64,), nprobes=(4, 8, 16, 32), reduced=True, max_kv_heads=4,
            codec_names=set(a.light.split(",")), with_lsh=False)
    elif a.reduced:
        run(a.fixture, a.out, budgets=(64,), nprobes=(2, 4, 8, 16, 32), reduced=True)
    else:
        run(a.fixture, a.out)
