import sys, os, warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import primitives as P
from kveval.metrics import recall_at_k
from kveval.attention import true_scores

rng = np.random.default_rng(1)


def make_data(n=6000, d=128, rank=20):
    B = rng.standard_normal((d, rank)); Z = rng.standard_normal((n, rank))
    K = Z @ B.T + 0.3 * rng.standard_normal((n, d))
    return K, rng.standard_normal(d)


def eval_recall(prim, K, q, k=20):
    prim.fit(K, scale=1.0 / np.sqrt(K.shape[1]))
    s_true = true_scores(q, K, 1.0 / np.sqrt(K.shape[1]))
    return recall_at_k(s_true, prim.estimate_scores(q), k)


def test_exact_perfect():
    K, q = make_data(); assert eval_recall(P.Exact(), K, q) == 1.0


def test_random_low():
    K, q = make_data(); assert eval_recall(P.Random(seed=0), K, q, 20) < 0.2


def test_zoo_beats_random_and_orders():
    K, q = make_data()
    r_rand = eval_recall(P.Random(seed=0), K, q)
    res = {}
    for nm, prim in [("pq", P.PQ(8, 8)), ("opq", P.OPQ(8, 8)), ("sq8", P.ScalarQuant(8)),
                     ("sq4", P.ScalarQuant(4)), ("rabitq", P.RaBitQ()),
                     ("rvq", P.ResidualVQ(8, 4)), ("pca32", P.PCALowRank(32)),
                     ("lsh", P.LSH(256)), ("ivf", P.IVF(64, 8)), ("hnsw", P.HNSW(32, 128))]:
        res[nm] = eval_recall(prim, K, q)
    print("  recall@20:", {k: round(v, 3) for k, v in res.items()}, "rand", round(r_rand, 3))
    for nm, r in res.items():
        assert r > r_rand + 0.02, f"{nm}={r} not above random {r_rand}"
    assert res["sq8"] >= res["sq4"] - 1e-9
    assert res["opq"] >= res["pq"] - 1e-9
    assert res["pca32"] > 0.5


def test_bytes_accounting():
    K, q = make_data()
    p8 = P.ScalarQuant(8).fit(K, 1.0); p4 = P.ScalarQuant(4).fit(K, 1.0)
    pq = P.PQ(8, 8).fit(K, 1.0); rb = P.RaBitQ().fit(K, 1.0)
    print("  bytes:", {"sq8": p8.bytes_per_vector(), "sq4": p4.bytes_per_vector(),
                        "pq": pq.bytes_per_vector(), "rabitq": rb.bytes_per_vector()})
    assert p8.bytes_per_vector() > p4.bytes_per_vector() > 0
    assert pq.bytes_per_vector() <= p8.bytes_per_vector()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    p = 0
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}"); p += 1
    print(f"\n{p}/{len(fns)} primitive tests passed")
