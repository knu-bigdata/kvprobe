import sys, os, argparse, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import attention as A, metrics as M, kvmethods as KV


def run_one(fx, n_pos=8, qheads_per_group=2, budgets=(16, 32, 64, 128), n_sink=4, window=8,
            obs_window=32, layers=None, max_kv_heads=None):
    z = np.load(fx, allow_pickle=True)
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling = float(z["scaling"]); groups = int(z["groups"])
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    model = meta.get("model", os.path.basename(fx)); kind = meta.get("kind", "?")
    L, Hkv, T, d = keys.shape; Hq, P = queries.shape[1], queries.shape[2]
    pos_all = np.unique(np.linspace(0, P - 1, min(n_pos, P), dtype=int))
    pos_idx = pos_all[pos_all >= P // 2]
    layer_set = range(L) if layers is None else layers
    gset = range(Hkv) if not max_kv_heads or max_kv_heads >= Hkv else \
        np.linspace(0, Hkv - 1, max_kv_heads, dtype=int)
    rows = []

    def emit(l, g, h, t, m, k, name, cand, c, err_oracle, true_top):
        sel = A.select_set(cand, m, n_sink, window)
        o_hat = A.restricted_attention(c["s_true"], c["V"], sel)[0]
        rows.append(dict(model=model, kind=kind, layer=l, kv_head=int(g), q_head=h,
                         qpos=int(t), m=int(m), budget_k=k, method=name,
                         err_keyonly=A.rel_l2(o_hat, c["o_full"]), err_oracle=err_oracle,
                         mass_recall=M.mass_recall(c["a_true"], sel),
                         recall=len(np.intersect1d(cand, true_top)) / max(1, len(true_top)),
                         n_sel=len(sel), n_cand=len(np.unique(cand))))

    for l in layer_set:
        cells = {}
        for g in gset:
            K = keys[l, g].astype(np.float64); V = values[l, g].astype(np.float64)
            qheads = [h for h in range(Hq) if h // groups == g][:qheads_per_group]
            for h in qheads:
                for pi in pos_idx:
                    t = T - P + pi; m = t + 1
                    q = queries[l, h, pi].astype(np.float64)
                    s_true = A.true_scores(q, K[:m], scaling)
                    a_true = A.softmax(s_true)
                    att = KV.observed_attention(K, queries[l, h, :pi], T - P + np.arange(pi),
                                                m, scaling)
                    cells[(g, h, pi)] = dict(
                        t=t, m=m, q=q, K=K, V=V[:m], s_true=s_true, a_true=a_true,
                        o_full=a_true @ V[:m], h2o=KV.h2o_scores(att),
                        snapkv=KV.snapkv_scores(att, obs_window))
        for pi in pos_idx:
            here = [(g, h) for (g, h, p) in cells if p == pi]
            if not here:
                continue
            m = cells[(here[0][0], here[0][1], pi)]["m"]
            imp_by_head = {g: np.mean([cells[(g, h, pi)]["snapkv"] for (g2, h) in here if g2 == g],
                                      axis=0) for g in sorted({g for g, _ in here})}
            for k in budgets:
                if k >= m:
                    continue
                ada = KV.adakv_layer(imp_by_head, k)
                for (g, h) in here:
                    c = cells[(g, h, pi)]
                    true_top = A.topk_idx(c["s_true"], k)
                    o_or = A.restricted_attention(c["s_true"], c["V"],
                                                  A.select_set(true_top, m, n_sink, window))[0]
                    err_oracle = A.rel_l2(o_or, c["o_full"])
                    cands = {"oracle": true_top,
                             "streamingllm": KV.streamingllm(m, k),
                             "h2o": KV.h2o(c["h2o"], k),
                             "snapkv": KV.snapkv(c["snapkv"], k),
                             "quest": KV.quest(c["K"], c["q"], m, k, scaling),
                             "adakv": ada[g]}
                    for name, cand in cands.items():
                        emit(l, g, h, c["t"], m, k, name, cand, c, err_oracle, true_top)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture"); ap.add_argument("--out", required=True)
    ap.add_argument("--n_pos", type=int, default=8,
                    help="query positions of the intrinsic harness; the second half is used")
    ap.add_argument("--qpg", type=int, default=2)
    ap.add_argument("--budgets", default="16,32,64,128")
    ap.add_argument("--layers", default=None, help="comma list; default all")
    ap.add_argument("--max_kv_heads", type=int, default=None)
    a = ap.parse_args()
    budgets = tuple(int(x) for x in a.budgets.split(","))
    layers = None if not a.layers else [int(x) for x in a.layers.split(",")]
    df = run_one(a.fixture, n_pos=a.n_pos, qheads_per_group=a.qpg, budgets=budgets,
                 layers=layers, max_kv_heads=a.max_kv_heads)
    out = a.out
    os.makedirs(os.path.dirname(out), exist_ok=True); df.to_csv(out, index=False)
    print(f"{len(df)} rows -> {out}")
    print("\nmean error by method and budget (oracle = selection ceiling on these cells):")
    print(df.groupby(["budget_k", "method"])["err_keyonly"].mean().unstack().round(3))
    print("\nmean attention-mass recall and recall@k by method (k=64):")
    s = df[df.budget_k == 64].groupby("method").agg(mass=("mass_recall", "mean"), recall=("recall", "mean")).round(3)
    print(s)


if __name__ == "__main__":
    main()
