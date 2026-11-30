import sys, os, json, tempfile, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import harness
from kveval.capture import save_fixture

rng = np.random.default_rng(0)


def make_fixture(path, kind, T=512, L=2, Hkv=2, Hq=4, d=64, concentrated=True):
    B = rng.standard_normal((d, 16))
    keys = np.empty((L, Hkv, T, d), np.float16)
    values = np.empty((L, Hkv, T, d), np.float16)
    P = 32
    queries = np.empty((L, Hq, P, d), np.float16)
    val_lastrow = np.zeros((L, Hq, T), np.float32)
    for l in range(L):
        for g in range(Hkv):
            K = (rng.standard_normal((T, 16)) @ B.T) + 0.3 * rng.standard_normal((T, d))
            keys[l, g] = K.astype(np.float16)
            values[l, g] = rng.standard_normal((T, d)).astype(np.float16)
    for l in range(L):
        for h in range(Hq):
            g = h // (Hq // Hkv)
            K = keys[l, g].astype(np.float64)
            for p in range(P):
                if concentrated:
                    tgt = rng.integers(0, T)
                    q = K[tgt] * 6.0 + 0.3 * rng.standard_normal(d)
                else:
                    q = 0.15 * rng.standard_normal(d)
                queries[l, h, p] = q.astype(np.float16)
    cap = dict(keys=keys, values=values, queries=queries, val_lastrow=val_lastrow,
               scaling=np.float64(1.0 / np.sqrt(d)), groups=np.int64(Hq // Hkv),
               T=np.int64(T), n_query=np.int64(P))
    save_fixture(path, cap, {"model": "synthetic", "kind": kind, "T": T,
                             "answer": None, "query_region": [T - P, T]})


def test_harness_ceiling():
    tmp = tempfile.mkdtemp()
    fc = os.path.join(tmp, "concentrated.npz"); fd = os.path.join(tmp, "dispersed.npz")
    make_fixture(fc, "needle", concentrated=True)
    make_fixture(fd, "aggregation", concentrated=False)
    zoo = [{"name": "exact"}, {"name": "random"}, {"name": "pq", "M": 8, "nbits": 6},
           {"name": "opq", "M": 8, "nbits": 6}, {"name": "scalar", "bits": 8},
           {"name": "rabitq"}, {"name": "lsh", "nbits": 128}, {"name": "pca", "r": 16}]
    csvs = []
    for f in (fc, fd):
        out = f.replace(".npz", ".csv")
        df = harness.run(f, zoo=zoo, budgets=(8, 32), n_pos=8, qheads_per_group=2,
                         out_csv=out, progress=False)
        csvs.append(out)
        ex = df[df.primitive == "exact"]
        assert (ex["recall"] >= 0.999).all(), "exact recall must be 1"
        assert (np.abs(ex["err_key_only"] - ex["err_ceiling"]) < 1e-6).all()
    import pandas as pd
    dc = pd.read_csv(csvs[0]); dd = pd.read_csv(csvs[1])
    c_ceil = dc[(dc.primitive == "exact") & (dc.budget_k == 8)]["err_ceiling"].mean()
    d_ceil = dd[(dd.primitive == "exact") & (dd.budget_k == 8)]["err_ceiling"].mean()
    print(f"  ceiling concentrated={c_ceil:.4f}  dispersed={d_ceil:.4f}")
    assert c_ceil < d_ceil, "concentrated attention should have a smaller selection ceiling"
    assert d_ceil > 2 * c_ceil, "dispersed ceiling should be substantially larger"


if __name__ == "__main__":
    test_harness_ceiling()
    print("\nPASS test_harness_synth")
