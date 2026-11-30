from __future__ import annotations
import json, os, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from . import attention as A
    from . import metrics as M
    from . import primitives as P
except ImportError:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kveval import attention as A, metrics as M, primitives as P


DEFAULT_ZOO = [
    {"name": "exact"}, {"name": "random"}, {"name": "recent"},
    {"name": "pq", "M": 8, "nbits": 8},
    {"name": "opq", "M": 8, "nbits": 8},
    {"name": "scalar", "bits": 8}, {"name": "scalar", "bits": 4},
    {"name": "rabitq"},
    {"name": "rvq", "M": 8, "nbits": 4}, {"name": "rvq", "M": 4, "nbits": 8},
    {"name": "pca", "r": 16}, {"name": "pca", "r": 32},
    {"name": "lsh", "nbits": 128}, {"name": "lsh", "nbits": 256},
    {"name": "ivf", "nlist": 64, "nprobe": 8},
    {"name": "hnsw", "M": 32, "ef": 128},
    {"name": "ivfpq", "nlist": 64, "nprobe": 8, "M": 8, "nbits": 8},
    {"name": "hnswsq", "M": 32, "ef": 128},
]


def load_fixture(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    return z, meta


class _Layers:
    def __init__(self, arrs, shape):
        self._a, self.shape = arrs, shape
    def __getitem__(self, idx):
        l, rest = (idx[0], idx[1:]) if isinstance(idx, tuple) else (idx, ())
        a = self._a[int(l)]
        return a[rest] if rest else a


def stream_layers(path, key, layers):
    import zipfile
    with zipfile.ZipFile(path) as zf, zf.open(key + ".npy") as fh:
        v = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0)
                                 else np.lib.format.read_array_header_2_0)(fh)
        assert not fortran
        per = int(np.prod(shape[1:])) * dtype.itemsize
        keep = set(int(l) for l in layers)
        out = {}
        for l in range(shape[0]):
            buf = fh.read(per)
            if l in keep:
                out[l] = np.frombuffer(buf, dtype=dtype).reshape(shape[1:]).copy()
    return _Layers(out, shape)


def run(fixture_path, zoo=None, budgets=(16, 32, 64, 128), n_pos=12,
        qheads_per_group=4, n_sink=4, window=8, value_bits=4, layers=None, seed=0,
        out_csv=None, progress=True, max_kv_heads=None, stream=False):
    zoo = zoo or DEFAULT_ZOO
    P.DETERMINISTIC_GRAPH = True
    z, meta = load_fixture(fixture_path)
    if stream and layers is not None:
        keys = stream_layers(fixture_path, "keys", layers)
        values = stream_layers(fixture_path, "values", layers)
    else:
        keys, values = z["keys"], z["values"]
    queries = z["queries"]
    scaling = float(z["scaling"]); groups = int(z["groups"])
    L, Hkv, T, d = keys.shape
    Hq = queries.shape[1]; Pn = queries.shape[2]
    rng = np.random.default_rng(seed)
    pos_idx = np.unique(np.linspace(0, Pn - 1, min(n_pos, Pn), dtype=int))
    layer_set = range(L) if layers is None else layers
    gset = range(Hkv) if not max_kv_heads or max_kv_heads >= Hkv else \
        np.linspace(0, Hkv - 1, max_kv_heads, dtype=int)
    rows = []
    t_start = time.time()
    for l in layer_set:
        for g in gset:
            K = keys[l, g].astype(np.float64)
            V = values[l, g].astype(np.float64)
            vq = P.ScalarQuant(value_bits).fit(V, 1.0); Vq_full = vq.Khat
            prims = []
            for spec in zoo:
                try:
                    prims.append((spec, P.build(spec).fit(K, scaling)))
                except Exception as e:
                    if progress: print(f"  [skip {spec}] {type(e).__name__}: {e}")
            qheads = [h for h in range(Hq) if h // groups == g]
            qheads = qheads[:qheads_per_group]
            for h in qheads:
                for pi in pos_idx:
                    t = T - Pn + pi
                    m = t + 1
                    q = queries[l, h, pi].astype(np.float64)
                    Kt, Vt, Vqt = K[:m], V[:m], Vq_full[:m]
                    s_true = scaling * (Kt @ q)
                    a_true = A.softmax(s_true)
                    o_full = a_true @ Vt
                    forced = A.forced_idx(m, n_sink, window)
                    geo = M.attention_geometry(a_true, s_true)
                    kgeo = M.key_geometry(q, Kt)
                    o_full_norm = np.linalg.norm(o_full) + 1e-12
                    for spec, prim in prims:
                        try:
                            s_base = prim.estimate_scores(q)[:m]
                        except Exception:
                            continue
                        bpv = prim.bytes_per_vector()
                        per_budget = prim.family == "index" and hasattr(prim, "topn")
                        for k in budgets:
                            s_hat = s_base
                            if per_budget and k > prim.topn:
                                try:
                                    s_hat = prim.estimate_scores(q, k)[:m]
                                except Exception:
                                    continue
                            cand = A.topk_idx(s_hat, k)
                            exact_c = A.select_set(A.topk_idx(s_true, k), m, n_sink, window)
                            approx_c = A.select_set(cand, m, n_sink, window)
                            o2, _ = A.restricted_attention(s_true, Vt, exact_c)
                            o3, _ = A.restricted_attention(s_true, Vqt, exact_c)
                            o4, _ = A.restricted_attention(s_true, Vt, approx_c)
                            o5, _ = A.restricted_attention(s_true, Vqt, approx_c)
                            d2 = np.linalg.norm(o2 - o_full) / o_full_norm
                            d3 = np.linalg.norm(o3 - o_full) / o_full_norm
                            d4 = np.linalg.norm(o4 - o_full) / o_full_norm
                            d5 = np.linalg.norm(o5 - o_full) / o_full_norm
                            rows.append({
                                "model": meta["model"], "kind": meta["kind"],
                                "layer": l, "layer_frac": l / max(L - 1, 1),
                                "kv_head": g, "q_head": h, "qpos": int(t), "m": int(m),
                                "budget_k": int(k), "primitive": prim.name,
                                "family": prim.family, "bytes_per_vec": float(bpv),
                                "ndc": int(prim.n_distance_comps(k)),
                                "recall": M.recall_at_k(s_true, s_hat, k),
                                "mass_recall": M.mass_recall(a_true, approx_c),
                                "content_mass_recall": M.content_mass_recall(a_true, cand, forced),
                                "err_ceiling": float(d2), "err_value_only": float(d3),
                                "err_key_only": float(d4), "err_joint": float(d5),
                                "err_interaction": float(d5 - (d3 + d4)),
                                **geo, **kgeo,
                            })
        if progress:
            print(f"  layer {l} done ({time.time()-t_start:.0f}s, {len(rows)} rows)")
    df = pd.DataFrame(rows)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"saved {out_csv}  ({len(df)} rows)")
    return df


if __name__ == "__main__":
    import argparse, glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--budgets", default="16,32,64,128")
    ap.add_argument("--n_pos", type=int, default=12)
    ap.add_argument("--qheads_per_group", type=int, default=4)
    ap.add_argument("--layers", default=None, help="comma list or None=all")
    ap.add_argument("--max_kv_heads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stream_layers", action="store_true")
    ap.add_argument("--zoo", default=None,
                    help="JSON list of primitive specs; default = DEFAULT_ZOO")
    a = ap.parse_args()
    zoo = None
    if a.zoo:
        import json
        zoo = json.loads(a.zoo)
    budgets = tuple(int(x) for x in a.budgets.split(","))
    layers = None if not a.layers else [int(x) for x in a.layers.split(",")]
    out = a.out or a.fixture.replace("fixtures", "results").replace(".npz", ".csv")
    run(a.fixture, zoo=zoo, budgets=budgets, n_pos=a.n_pos, qheads_per_group=a.qheads_per_group,
        layers=layers, out_csv=out, max_kv_heads=a.max_kv_heads, stream=a.stream_layers)
