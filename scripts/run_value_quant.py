import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import attention as A, primitives as P


def per_token(V, bits):
    scale = np.abs(V).max(axis=1, keepdims=True) + 1e-30
    levels = 2 ** bits - 1
    return (np.round((V / scale + 1.0) / 2.0 * levels) / levels * 2.0 - 1.0) * scale


def run_one(fx, n_pos=8, qheads_per_group=2, budgets=(16, 32, 64, 128, 256), n_sink=4, window=8,
            layers=None, max_kv_heads=None):
    z = np.load(fx, allow_pickle=True)
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling = float(z["scaling"]); groups = int(z["groups"])
    meta = json.loads(str(z["meta"]))
    L, Hkv, T, d = keys.shape; Hq, Pn = queries.shape[1], queries.shape[2]
    pos_idx = np.unique(np.linspace(0, Pn - 1, min(n_pos, Pn), dtype=int))
    layer_set = range(L) if layers is None else layers
    gset = range(Hkv) if not max_kv_heads or max_kv_heads >= Hkv else \
        np.linspace(0, Hkv - 1, max_kv_heads, dtype=int)
    rows = []
    for l in layer_set:
        for g in gset:
            K = keys[l, g].astype(np.float64); V = values[l, g].astype(np.float64)
            Vq = {"sq4_dim": np.asarray(P.ScalarQuant(4).fit(V, 1.0).Khat, dtype=np.float64),
                  "sq8_dim": np.asarray(P.ScalarQuant(8).fit(V, 1.0).Khat, dtype=np.float64),
                  "tok4": per_token(V, 4), "tok8": per_token(V, 8)}
            vnorm = np.linalg.norm(V, axis=1)
            qheads = [h for h in range(Hq) if h // groups == g][:qheads_per_group]
            for h in qheads:
                for pi in pos_idx:
                    t = T - Pn + pi; m = t + 1
                    q = queries[l, h, pi].astype(np.float64)
                    s = scaling * (K[:m] @ q); a = A.softmax(s); o_full = a @ V[:m]
                    forced = A.forced_idx(m, n_sink, window); sinks = A.forced_idx(m, n_sink, 0)
                    for k in budgets:
                        if k >= m:
                            continue
                        C = A.select_set(A.topk_idx(s, k), m, n_sink, window)
                        row = dict(model=meta["model"], kind=meta["kind"], layer=l, kv_head=int(g),
                                   q_head=h, qpos=int(t), m=int(m), budget_k=int(k),
                                   err_ceiling=A.rel_l2(A.restricted_attention(s, V[:m], C)[0], o_full),
                                   mass_sinks=float(a[sinks].sum()), mass_forced=float(a[forced].sum()),
                                   vnorm_sinks=float(vnorm[sinks].mean()),
                                   vnorm_median=float(np.median(vnorm[:m])))
                        for name, vq in Vq.items():
                            row["err_" + name] = A.rel_l2(A.restricted_attention(s, vq[:m], C)[0], o_full)
                        for name, base, keep in (("sq4_dim_sx", "sq4_dim", sinks),
                                                 ("sq4_dim_fx", "sq4_dim", forced), ("tok4_fx", "tok4", forced)):
                            vv = Vq[base][:m].copy(); vv[keep] = V[keep]
                            row["err_" + name] = A.rel_l2(A.restricted_attention(s, vv, C)[0], o_full)
                        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture"); ap.add_argument("--out", required=True)
    ap.add_argument("--n_pos", type=int, default=8); ap.add_argument("--qpg", type=int, default=2)
    ap.add_argument("--budgets", default="16,32,64,128,256")
    ap.add_argument("--layers", default=None); ap.add_argument("--max_kv_heads", type=int, default=None)
    a = ap.parse_args()
    layers = None if not a.layers else [int(x) for x in a.layers.split(",")]
    df = run_one(a.fixture, n_pos=a.n_pos, qheads_per_group=a.qpg,
                 budgets=tuple(int(x) for x in a.budgets.split(",")), layers=layers,
                 max_kv_heads=a.max_kv_heads)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); df.to_csv(a.out, index=False)
    c = [x for x in df.columns if x.startswith("err_")]
    print(f"{len(df)} rows -> {a.out}")
    print((df.groupby("budget_k")[c].mean().sub(df.groupby("budget_k").err_ceiling.mean(), axis=0)).round(4).to_string())


if __name__ == "__main__":
    main()
