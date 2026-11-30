import argparse, json, os, sys, time
import numpy as np, pandas as pd
import faiss

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import attention as A, metrics as M

_F32 = lambda X: np.ascontiguousarray(np.asarray(X, dtype=np.float32))


class Codec:
    def __init__(self, name, d):
        self.name, self.d = name, d
    def train(self, K):
        d = self.d; Kf = _F32(K)
        if self.name == "pq":
            self.q = faiss.ProductQuantizer(d, 8, 8); self.q.train(Kf)
        elif self.name == "opq":
            self.rot = faiss.OPQMatrix(d, 8); self.rot.train(Kf)
            self.q = faiss.ProductQuantizer(d, 8, 8); self.q.train(self.rot.apply_py(Kf))
        elif self.name == "pca32":
            self.rot = faiss.PCAMatrix(d, 32); self.rot.train(Kf)
        elif self.name == "sq8":
            self.q = faiss.ScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit); self.q.train(Kf)
        elif self.name == "rabitq":
            self.q = faiss.RaBitQuantizer(d); self.q.train(Kf)
        elif self.name == "lsh256":
            self.idx0 = faiss.IndexLSH(d, 256); self.idx0.train(Kf)
        elif self.name == "ivf":
            self.idx0 = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 64,
                                           faiss.METRIC_INNER_PRODUCT)
            self.idx0.train(Kf); self.idx0.nprobe = 8
        else:
            raise ValueError(self.name)
        return self
    def reconstruct(self, K):
        Kf = _F32(K)
        if self.name in ("pq", "sq8", "rabitq"):
            return self.q.decode(self.q.compute_codes(Kf)).astype(np.float64)
        if self.name == "opq":
            Y = self.rot.apply_py(Kf)
            return self.rot.reverse_transform(self.q.decode(self.q.compute_codes(Y))).astype(np.float64)
        if self.name == "pca32":
            return self.rot.reverse_transform(self.rot.apply_py(Kf)).astype(np.float64)
        return None
    def candidates(self, K, q, topn):
        Kf = _F32(K)
        if self.name == "lsh256":
            idx = faiss.IndexLSH(self.d, 256)
            idx.train(Kf)
            idx.add(Kf)
            return idx.search(_F32(q[None]), min(topn, Kf.shape[0]))[1][0]
        self.idx0.reset()
        self.idx0.add(Kf)
        return self.idx0.search(_F32(q[None]), min(topn, Kf.shape[0]))[1][0]


ADAPTIVE = ["pq", "opq", "pca32", "ivf"]
OBLIVIOUS = ["sq8", "rabitq", "lsh256"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--layers", default=None, help="comma list; default 8 spaced")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.fixture, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling = float(z["scaling"]); groups = int(z["groups"])
    L, Hkv, T, d = keys.shape
    P = queries.shape[2]
    turn_bounds = meta.get("turn_bounds")
    if turn_bounds is None:
        raise SystemExit("fixture lacks turn_bounds (capture the multiturn workload)")
    prefill_end = int(meta["prefill_end"])
    layers = ([int(x) for x in a.layers.split(",")] if a.layers
              else sorted(set(round(i * (L - 1) / 7) for i in range(8))))
    n_pos_per_turn = 4
    rows = []
    for l in layers:
        for g in range(Hkv):
            Kh = keys[l, g].astype(np.float64); Vh = values[l, g].astype(np.float64)
            stale = {nm: Codec(nm, d).train(Kh[:prefill_end]) for nm in ADAPTIVE + OBLIVIOUS}
            for ti, (qs, qe) in enumerate(turn_bounds):
                lo = max(qs, T - P)
                if lo >= qe:
                    continue
                pos_list = np.unique(np.linspace(lo, qe - 1, n_pos_per_turn, dtype=int))
                refit = {nm: Codec(nm, d).train(Kh[:pos_list[0] + 1])
                         for nm in ADAPTIVE + OBLIVIOUS}
                hs = [h for h in range(queries.shape[1]) if h // groups == g][:2]
                for tpos in pos_list:
                    pi = tpos - (T - P)
                    for h in hs:
                        q = queries[l, h, pi].astype(np.float64)
                        m = tpos + 1
                        s_true = A.true_scores(q, Kh[:m], scaling)
                        a_true = A.softmax(s_true)
                        o_full = a_true @ Vh[:m]
                        for nm in ADAPTIVE + OBLIVIOUS:
                            for mode, c in (("stale", stale[nm]), ("refit", refit[nm])):
                                if nm in ("lsh256", "ivf"):
                                    cand = c.candidates(Kh[:m], q, 128)
                                    s_hat = np.full(m, -np.inf); s_hat[cand] = s_true[cand]
                                else:
                                    Krec = c.reconstruct(Kh[:m])
                                    s_hat = scaling * (Krec @ q)
                                sel = A.select_set(A.topk_idx(s_hat, a.k), m, 4, 8)
                                o_hat = A.restricted_attention(s_true, Vh[:m], sel)[0]
                                rows.append(dict(
                                    model=meta["model"], layer=l, kv_head=g, q_head=h,
                                    turn=ti, qpos=int(tpos), codec=nm, mode=mode,
                                    adaptive=nm in ADAPTIVE,
                                    err_keyonly=A.rel_l2(o_hat, o_full),
                                    mass_recall=M.mass_recall(a_true, sel)))
        print(f"layer {l} done ({len(rows)} rows)", flush=True)
    df = pd.DataFrame(rows)
    out = a.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {out} ({len(df)} rows)")
    piv = df.groupby(["codec", "mode", "turn"]).err_keyonly.mean().round(4)
    print(piv.unstack().unstack(0).round(3))


if __name__ == "__main__":
    main()
