import argparse, json, os, re, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kveval import attention as A

N_SINK, WINDOW, POOL = 4, 8, 512


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


def greedy_incremental(s, V, o_full, forced, k, pool_size=POOL):
    m = len(s)
    smax = s.max()
    w = np.exp(s - smax)
    mask = np.ones(m, bool); mask[forced] = False
    rest = np.flatnonzero(mask)
    pool = rest[A.topk_idx(s[rest], min(pool_size, rest.size))]
    pool = pool[np.argsort(-s[pool], kind="stable")]
    num = w[forced] @ V[forced]; den = w[forced].sum()
    nref = np.linalg.norm(o_full) + 1e-12
    alive = np.ones(pool.size, bool)
    Wp, Vp = w[pool], V[pool]
    added, err = [], float(np.linalg.norm(num / den - o_full) / nref)
    for _ in range(min(k, pool.size)):
        O = (num[None, :] + Wp[:, None] * Vp) / (den + Wp)[:, None]
        e = np.linalg.norm(O - o_full[None, :], axis=1) / nref
        e[~alive] = np.inf
        j = int(np.argmin(e))
        added.append(int(pool[j])); err = float(e[j])
        num = num + Wp[j] * Vp[j]; den = den + Wp[j]; alive[j] = False
    return np.array(added, dtype=np.int64), err


def greedy_bruteforce(s, V, o_full, forced, k, pool_size=POOL):
    m = len(s)
    mask = np.ones(m, bool); mask[forced] = False
    rest = np.flatnonzero(mask)
    pool = rest[A.topk_idx(s[rest], min(pool_size, rest.size))]
    pool = pool[np.argsort(-s[pool], kind="stable")]
    sel = list(forced); added, err = [], None
    for _ in range(min(k, pool.size)):
        best_i, best_e = None, np.inf
        for i in pool:
            if i in added:
                continue
            o, _ = A.restricted_attention(s, V, np.array(sel + [i], dtype=np.int64))
            e = A.rel_l2(o, o_full)
            if e < best_e:
                best_e, best_i = e, int(i)
        sel.append(best_i); added.append(best_i); err = best_e
    return np.array(added, dtype=np.int64), err


def run(fx, budgets=(16, 64), n_pos=8, max_kv_heads=8, check_bruteforce=0):
    z = np.load(fx, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    L, Hkv, T, d = keys.shape
    Hq, P = queries.shape[1], queries.shape[2]
    ctx = int(re.search(r"__L(\d+)\.npz$", fx).group(1))
    pos_idx = np.unique(np.linspace(0, P - 1, min(n_pos, P), dtype=int))
    gset = range(Hkv) if not max_kv_heads or max_kv_heads >= Hkv else \
        np.linspace(0, Hkv - 1, max_kv_heads, dtype=int)
    rows, checks, n_checked = [], [], 0
    t0 = time.time()
    for l in spaced_layers(L):
        for g in gset:
            K = keys[l, g].astype(np.float64); V = values[l, g].astype(np.float64)
            h = [hh for hh in range(Hq) if hh // groups == g][0]
            for pi in pos_idx:
                t = T - P + pi; m = t + 1
                q = queries[l, h, pi].astype(np.float64)
                s = A.true_scores(q, K[:m], scaling)
                a = A.softmax(s)
                Vm = V[:m]
                o_full = a @ Vm
                forced = A.forced_idx(m, N_SINK, WINDOW)
                vdev = np.linalg.norm(Vm - o_full[None, :], axis=1)
                for k in budgets:
                    if k >= m:
                        continue
                    c1 = A.select_set(A.topk_idx(s, k), m, N_SINK, WINDOW)
                    e1 = A.rel_l2(A.restricted_attention(s, Vm, c1)[0], o_full)
                    c2 = A.select_set(A.topk_idx(a * vdev, k), m, N_SINK, WINDOW)
                    e2 = A.rel_l2(A.restricted_attention(s, Vm, c2)[0], o_full)
                    added, e3 = greedy_incremental(s, Vm, o_full, forced, k)
                    e3_direct = A.rel_l2(A.restricted_attention(
                        s, Vm, np.unique(np.concatenate([forced, added])))[0], o_full)
                    if n_checked < check_bruteforce:
                        bad, eb = greedy_bruteforce(s, Vm, o_full, forced, k)
                        checks.append(dict(layer=l, kv_head=int(g), qpos=int(t), budget_k=k,
                                           same_tokens=bool(np.array_equal(bad, added)),
                                           err_diff=abs(eb - e3)))
                        n_checked += 1
                    rows.append(dict(model=meta["model"], kind=meta["kind"], ctx_L=ctx,
                                     T=int(T), layer=l, kv_head=int(g), q_head=h, qpos=int(t),
                                     m=int(m), budget_k=k, err_score_oracle=e1,
                                     err_value_heur=e2, err_greedy_value=e3,
                                     greedy_recompute_diff=abs(e3 - e3_direct)))
        print(f"{os.path.basename(fx)} layer {l} done ({len(rows)} rows, "
              f"{time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("--budgets", default="16,64")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check_bruteforce", type=int, default=0,
                    help="re-run the literal greedy loop on the first N cells")
    a = ap.parse_args()
    df, ck = run(a.fixture, budgets=tuple(int(x) for x in a.budgets.split(",")),
                 check_bruteforce=a.check_bruteforce)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    if len(ck):
        ck.to_csv(a.out.replace(".csv", "__bruteforce_check.csv"), index=False)
        print(f"brute-force check on {len(ck)} cells: same tokens {ck.same_tokens.mean():.0%}, "
              f"max |err diff| {ck.err_diff.max():.2e}")
    print(f"saved {a.out} ({len(df)} rows); max |greedy err - recomputed| "
          f"{df.greedy_recompute_diff.max():.2e}")


if __name__ == "__main__":
    main()
