import argparse, glob, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from kveval import attention as A


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


def run(fx, budgets=(16, 64, 256), n_pos=8, qpg=2, n_sink=4, window=8, max_kv_heads=8):
    z = np.load(fx, allow_pickle=True)
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    meta = json.loads(str(z["meta"]))
    L, Hkv, T, d = keys.shape
    Hq, Pn = queries.shape[1], queries.shape[2]
    pos_idx = np.unique(np.linspace(0, Pn - 1, min(n_pos, Pn), dtype=int))
    gset = range(Hkv) if Hkv <= max_kv_heads else np.linspace(0, Hkv - 1, max_kv_heads, dtype=int)
    rows = []
    for l in spaced_layers(L):
        for g in gset:
            K = keys[l, g].astype(np.float64); V = values[l, g].astype(np.float64)
            heads = [h for h in range(Hq) if h // groups == g]
            for pi in pos_idx:
                t = int(T - Pn + pi); m = t + 1
                S = {h: scaling * (K[:m] @ queries[l, h, pi].astype(np.float64)) for h in heads}
                P = {h: A.softmax(S[h]) for h in heads}
                gscore = np.sum([P[h] for h in heads], axis=0)
                F = A.select_set(np.zeros(0, dtype=np.int64), m, n_sink, window)
                for h in heads[:qpg]:
                    s = S[h]; o = P[h] @ V[:m]; on = np.linalg.norm(o) + 1e-12

                    def err(c):
                        sel = A.select_set(np.asarray(c, dtype=np.int64), m, n_sink, window)
                        return float(np.linalg.norm(A.restricted_attention(s, V[:m], sel)[0] - o) / on)

                    s_out = s.copy(); s_out[F] = -np.inf
                    for k in budgets:
                        rows.append(dict(kind=meta.get("kind"), layer=l, kv_head=int(g), q_head=h, qpos=t, k=k,
                                         ceil_head=err(A.topk_idx(s, k)), ceil_outF=err(A.topk_idx(s_out, k)),
                                         ceil_group=err(A.topk_idx(gscore, k)),
                                         f_in_topk=int(np.isin(A.topk_idx(s, k), F).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=os.path.join(HERE, "..", "fixtures"))
    ap.add_argument("--pattern", default="Qwen2.5-7B-Instruct__*__L8192.npz")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "full", "summary", "fc_ceiling_variants.csv"))
    a = ap.parse_args()
    fs = [f for f in sorted(glob.glob(os.path.join(a.fixtures, a.pattern))) if "multiturn" not in f]
    if not fs:
        print(f"analyze_ceiling_variants: no traces match {a.pattern} in {a.fixtures}; keeping the shipped {a.out}")
        return
    d = pd.concat([run(f) for f in fs], ignore_index=True)
    d.to_csv(a.out, index=False)
    for k, s in d.groupby("k"):
        print(f"k={k}: mean head {s.ceil_head.mean():.4f}  outside F {s.ceil_outF.mean():.4f}  "
              f"group {s.ceil_group.mean():.4f}  | median head {s.ceil_head.median():.4f}  "
              f"| mean without layer 0 {s[s.layer > 0].ceil_head.mean():.4f}  | F tokens in top-k {s.f_in_topk.mean():.2f}")
    print(d.groupby(["k", "layer"]).ceil_head.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
