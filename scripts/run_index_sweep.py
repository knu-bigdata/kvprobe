import sys, os, argparse, json, time
import numpy as np, pandas as pd, faiss
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import attention as A, primitives as P, qagraph as QG


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


def augment(Kf):
    nrm2 = (Kf.astype(np.float64) ** 2).sum(1)
    phi2 = nrm2.max()
    ext = np.sqrt(np.maximum(phi2 - nrm2, 0.0)).astype(np.float32)[:, None]
    return np.ascontiguousarray(np.hstack([Kf, ext])), float(np.sqrt(phi2))


def simple_lsh_keys(Kf):
    nrm = np.linalg.norm(Kf.astype(np.float64), axis=1)
    U = nrm.max()
    X = Kf.astype(np.float64) / U
    ext = np.sqrt(np.maximum(1.0 - (X ** 2).sum(1), 0.0))[:, None]
    return np.ascontiguousarray(np.hstack([X, ext]).astype(np.float32))


def stats_ndis(kind):
    return int(faiss.cvar.hnsw_stats.ndis) if kind == "hnsw" else int(faiss.cvar.indexIVF_stats.ndis)


def reset_stats():
    faiss.cvar.hnsw_stats.reset(); faiss.cvar.indexIVF_stats.reset()


def run(fx, qtrain, out, budgets=(64, 128), pools=(1, 2, 4, 8), nprobes=(1, 2, 4, 8, 16, 32),
        rr_nprobes=(8, 16, 32), sqrt_nprobes=(4, 8, 16, 32, 64, 128), n_pos=8, qpg=2, n_sink=4, window=8,
        max_kv_heads=8, methods=None):
    P.DETERMINISTIC_GRAPH = True
    use = (lambda name: methods is None or name in methods)
    z = np.load(fx, allow_pickle=True, mmap_mode="r")
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    L, Hkv, T, d = keys.shape
    Hq, Pn = queries.shape[1], queries.shape[2]
    qt = np.load(qtrain) if qtrain else None
    if qt is not None:
        assert int(qt["T"]) == T
    pos_idx = np.unique(np.linspace(0, Pn - 1, min(n_pos, Pn), dtype=int))
    gset = range(Hkv) if Hkv <= max_kv_heads else np.linspace(0, Hkv - 1, max_kv_heads, dtype=int)
    rows, build = [], []
    t0 = time.time()
    for l in spaced_layers(L):
        for g in gset:
            g = int(g)
            K = keys[l, g].astype(np.float64); V = values[l, g].astype(np.float64)
            Kf = np.ascontiguousarray(K.astype(np.float32))
            idx = {}
            tb = time.time()
            if use("qag"):
                a = qt["layers"].tolist().index(l); b = qt["groups"].tolist().index(g)
                idx["qag"] = QG.QAGraph().fit(K, qt["qtrain"][a, b], ep_limit=T - Pn)
                build.append(dict(layer=l, kv_head=g, method="qag", build_s=time.time() - tb,
                                  mean_degree=idx["qag"].mean_degree()))
            if any(use(x) for x in ("hnsw_aug", "ivf_aug", "qag_aug", "hnswsq_aug_rr", "hnswsq4_aug_rr")):
                Ka, _ = augment(Kf)
            if use("qag_aug"):
                a = qt["layers"].tolist().index(l); b = qt["groups"].tolist().index(g)
                Qa = np.hstack([qt["qtrain"][a, b], np.zeros((qt["qtrain"].shape[2], 1), np.float32)])
                tb2 = time.time()
                idx["qag_aug"] = QG.QAGraph().fit(Ka.astype(np.float64), Qa, ep_limit=T - Pn)
                build.append(dict(layer=l, kv_head=g, method="qag_aug", build_s=time.time() - tb2,
                                  mean_degree=idx["qag_aug"].mean_degree()))
            if use("hnsw_aug"):
                h = faiss.IndexHNSWFlat(d + 1, 32, faiss.METRIC_L2); h.hnsw.efConstruction = 256
                P._graph_add(h, Ka); idx["hnsw_aug"] = h
            if use("ivf_aug"):
                qz = faiss.IndexFlatL2(d + 1)
                v = faiss.IndexIVFFlat(qz, d + 1, 64, faiss.METRIC_L2)
                v.train(P._train_sample(Ka)); v.add(Ka); idx["ivf_aug"] = v
            if use("ivf_sqrt"):
                nl = int(round(4 * np.sqrt(T)))
                qz = faiss.IndexFlatIP(d)
                v = faiss.IndexIVFFlat(qz, d, nl, faiss.METRIC_INNER_PRODUCT)
                v.cp.min_points_per_centroid = 1
                v.train(P._train_sample(Kf)); v.add(Kf); idx["ivf_sqrt"] = v
            if use("slsh_256"):
                Ks = simple_lsh_keys(Kf)
                v = faiss.IndexLSH(d + 1, 256); v.train(Ks); v.add(Ks); idx["slsh_256"] = v
            if use("ivfpq_rr"):
                qz = faiss.IndexFlatIP(d)
                v = faiss.IndexIVFPQ(qz, d, 64, 8, 8, faiss.METRIC_INNER_PRODUCT)
                v.train(P._train_sample(Kf)); v.add(Kf); idx["ivfpq_rr"] = v
            for nm, qtype in (("hnswsq_aug_rr", faiss.ScalarQuantizer.QT_8bit),
                              ("hnswsq4_aug_rr", faiss.ScalarQuantizer.QT_4bit)):
                if use(nm):
                    v = faiss.IndexHNSWSQ(d + 1, qtype, 32, faiss.METRIC_L2)
                    v.hnsw.efConstruction = 256
                    v.train(Ka); P._graph_add(v, Ka); idx[nm] = v
            if use("hnswpq_rr"):
                v = faiss.IndexHNSWPQ(d, 8, 32, 8, faiss.METRIC_INNER_PRODUCT)
                v.hnsw.efConstruction = 256
                v.train(P._train_sample(Kf)); P._graph_add(v, Kf); idx["hnswpq_rr"] = v
            qheads = [h for h in range(Hq) if h // groups == g][:qpg]
            for h in qheads:
                for pi in pos_idx:
                    t = int(T - Pn + pi); m = t + 1
                    q = queries[l, h, pi].astype(np.float64)
                    qf = np.ascontiguousarray(q[None, :].astype(np.float32))
                    s = scaling * (K[:m] @ q); a_ = A.softmax(s); o = a_ @ V[:m]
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

                    def valid(I, R):
                        I = I[(I >= 0) & (I < m)]
                        return I[:R]

                    base = dict(kind=meta.get("kind", "?"), layer=l, kv_head=g, q_head=h, qpos=t, m=m)
                    qa = np.ascontiguousarray(np.hstack([qf, np.zeros((1, 1), np.float32)]))
                    qs = np.ascontiguousarray(np.hstack([qf / np.linalg.norm(qf), np.zeros((1, 1), np.float32)]))
                    for k in budgets:
                        rows.append(dict(base, k=k, method="oracle", param=0, fetched=k, scanned=0,
                                         err=err(A.topk_idx(s, k))))
                        for r in pools:
                            R = min(r * k, m)
                            if "qag" in idx:
                                ids, _, ns = idx["qag"].search(q, R + 16, m)
                                rows.append(dict(base, k=k, method="qag", param=r, fetched=ns, scanned=0,
                                                 err=err(rerank(ids, k))))
                            if "qag_aug" in idx:
                                ids, _, ns = idx["qag_aug"].search(np.append(q, 0.0), R + 16, m)
                                rows.append(dict(base, k=k, method="qag_aug", param=r, fetched=ns, scanned=0,
                                                 err=err(rerank(ids, k))))
                            if "hnsw_aug" in idx:
                                idx["hnsw_aug"].hnsw.efSearch = R + 16
                                reset_stats()
                                I = valid(idx["hnsw_aug"].search(qa, R + (T - m))[1][0], R)
                                nd = stats_ndis("hnsw")
                                rows.append(dict(base, k=k, method="hnsw_aug", param=r, fetched=max(nd, R),
                                                 scanned=0, err=err(rerank(I, k))))
                            if "slsh_256" in idx:
                                I = valid(idx["slsh_256"].search(qs, R + (T - m))[1][0], R)
                                rows.append(dict(base, k=k, method="slsh_256", param=r, fetched=R, scanned=m,
                                                 err=err(rerank(I, k))))
                            for nm in ("hnswsq_aug_rr", "hnswsq4_aug_rr"):
                                if nm in idx:
                                    idx[nm].hnsw.efSearch = R + 16
                                    reset_stats()
                                    I = valid(idx[nm].search(qa, R + (T - m))[1][0], R)
                                    nd = stats_ndis("hnsw")
                                    rows.append(dict(base, k=k, method=nm, param=r, fetched=R, scanned=nd,
                                                     err=err(rerank(I, k))))
                            if "hnswpq_rr" in idx:
                                idx["hnswpq_rr"].hnsw.efSearch = R + 16
                                reset_stats()
                                I = valid(idx["hnswpq_rr"].search(qf, R + (T - m))[1][0], R)
                                nd = stats_ndis("hnsw")
                                rows.append(dict(base, k=k, method="hnswpq_rr", param=r, fetched=R, scanned=nd,
                                                 err=err(rerank(I, k))))
                            if "ivfpq_rr" in idx:
                                for npb in rr_nprobes:
                                    idx["ivfpq_rr"].nprobe = npb
                                    reset_stats()
                                    I = valid(idx["ivfpq_rr"].search(qf, R + (T - m))[1][0], R)
                                    nd = stats_ndis("ivf")
                                    rows.append(dict(base, k=k, method=f"ivfpq_rr_p{npb}", param=r, fetched=R,
                                                     scanned=nd, err=err(rerank(I, k))))
                        if "ivf_aug" in idx:
                            for npb in nprobes:
                                idx["ivf_aug"].nprobe = npb
                                reset_stats()
                                I = valid(idx["ivf_aug"].search(qa, k + (T - m))[1][0], k)
                                nd = stats_ndis("ivf")
                                rows.append(dict(base, k=k, method="ivf_aug", param=npb, fetched=nd, scanned=0,
                                                 err=err(I)))
                        if "ivf_sqrt" in idx:
                            for npb in sqrt_nprobes:
                                idx["ivf_sqrt"].nprobe = npb
                                reset_stats()
                                I = valid(idx["ivf_sqrt"].search(qf, k + (T - m))[1][0], k)
                                nd = stats_ndis("ivf")
                                rows.append(dict(base, k=k, method="ivf_sqrt", param=npb, fetched=nd, scanned=0,
                                                 err=err(I)))
            print(f"layer {l} kv {g} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    if build:
        pd.DataFrame(build).to_csv(out.replace(".csv", "__build.csv"), index=False)
    print(f"{len(df)} rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture"); ap.add_argument("--qtrain", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--light", action="store_true",
                    help="k=64, 4 KV heads, the configured indexes: reduced query-aware graph and HNSW, sqrt-scaled IVF")
    ap.add_argument("--methods", default=None)
    a = ap.parse_args()
    meth = set(a.methods.split(",")) if a.methods else None
    if a.light:
        run(a.fixture, a.qtrain, a.out, budgets=(64,), max_kv_heads=4,
            methods=meth or {"qag_aug", "hnsw_aug", "ivf_sqrt"})
    else:
        run(a.fixture, a.qtrain, a.out, methods=meth)
