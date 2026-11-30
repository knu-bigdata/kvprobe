import argparse, json, os, re, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kveval import attention as A


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture"); ap.add_argument("--out", required=True)
    ap.add_argument("--max_kv_heads", type=int, default=8)
    a = ap.parse_args()
    z = np.load(a.fixture, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    keys, values, queries, val = z["keys"], z["values"], z["queries"], z["val_lastrow"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    L, Hkv, T, d = keys.shape
    Hq = queries.shape[1]
    devs, worst = [], (-1.0, 0, 0, 0.0, 0.0)
    for li in range(L):
        Kl = keys[li].astype(np.float64)
        for h in range(Hq):
            q = queries[li, h, -1].astype(np.float64)
            s = scaling * (Kl[h // groups] @ q)
            p = np.exp(s - s.max()); p /= p.sum()
            e = float(np.abs(p - val[li, h].astype(np.float64)).max())
            devs.append(e)
            if e > worst[0]:
                worst = (e, li, h, float(np.abs(s).max()), float(p.max()))
    gset = range(Hkv) if not a.max_kv_heads or a.max_kv_heads >= Hkv else \
        np.linspace(0, Hkv - 1, a.max_kv_heads, dtype=int)
    oi = []
    for l in spaced_layers(L):
        for g in gset:
            K = keys[l, g].astype(np.float64); V = values[l, g].astype(np.float64)
            h = [hh for hh in range(Hq) if hh // groups == g][0]
            q = queries[l, h, -1].astype(np.float64)
            s = A.true_scores(q, K, scaling)
            o_full = A.softmax(s) @ V
            m = s.shape[0]
            o_k, _ = A.restricted_attention(s, V, A.select_set(A.topk_idx(s, m), m, 4, 8))
            oi.append(A.rel_l2(o_k, o_full))
    ctx = int(re.search(r"__L(\d+)\.npz$", a.fixture).group(1))
    row = dict(fixture=os.path.basename(a.fixture), model=meta.get("model"),
               kind=meta.get("kind"), ctx_L=ctx, T_tokens=int(T), stored_layers=int(L),
               q_heads=int(Hq), val_heads_checked=len(devs), val_max_dev=max(devs),
               val_median_head_dev=float(np.median(devs)),
               val_argmax_layer=int(worst[1]), val_argmax_qhead=int(worst[2]),
               val_argmax_score_absmax=worst[3], val_argmax_top_prob=worst[4],
               oracle_cells=len(oi),
               oracle_identity_max=max(oi))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame([row]).to_csv(a.out, index=False)
    print(row)


if __name__ == "__main__":
    main()
