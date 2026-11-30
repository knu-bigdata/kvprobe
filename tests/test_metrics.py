import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import metrics as M
from kveval import attention as A


def test_recall_at_k():
    s_true = np.array([5., 4., 3., 2., 1., 0.])
    assert M.recall_at_k(s_true, s_true.copy(), 3) == 1.0
    assert M.recall_at_k(s_true, -s_true, 3) == 0.0
    s_hat = np.array([5., 4., 0., 0., 1., 0.])
    assert abs(M.recall_at_k(s_true, s_hat, 3) - 2/3) < 1e-9


def test_mass_recall():
    a = np.array([0.5, 0.3, 0.15, 0.05])
    assert abs(M.mass_recall(a, np.array([0, 1])) - 0.8) < 1e-9
    assert abs(M.mass_recall(a, np.array([0, 1, 2, 3])) - 1.0) < 1e-9
    assert M.mass_recall(a, np.array([], dtype=int)) == 0.0


def test_content_mass_recall():
    a = np.array([0.4, 0.3, 0.2, 0.1])
    forced = np.array([0])
    assert abs(M.content_mass_recall(a, np.array([0, 1]), forced) - 0.5) < 1e-9
    assert abs(M.content_mass_recall(a, np.array([1, 2, 3]), forced) - 1.0) < 1e-9


def test_attention_geometry_gini():
    onehot = np.zeros(100); onehot[0] = 1.0
    unif = np.full(100, 0.01)
    g_one = M.attention_geometry(onehot, np.log(onehot + 1e-12))
    g_unif = M.attention_geometry(unif, np.zeros(100))
    print(f"  gini one-hot={g_one['gini']:.3f} uniform={g_unif['gini']:.3f}; "
          f"eff_keys one-hot={g_one['eff_keys']:.2f} uniform={g_unif['eff_keys']:.1f}")
    assert g_one["gini"] > 0.95 and g_unif["gini"] < 0.05
    assert g_one["eff_keys"] < 1.5 and g_unif["eff_keys"] > 95
    assert g_one["top1_mass"] == 1.0


def test_key_geometry_outlier():
    rng = np.random.default_rng(0)
    K = rng.standard_normal((200, 16)); q = rng.standard_normal(16)
    kg = M.key_geometry(q, K)
    K2 = K.copy(); K2[:, 0] += 50.0
    kg2 = M.key_geometry(q, K2)
    print(f"  outlier_dim_energy: base={kg['outlier_dim_energy']:.3f} spiked={kg2['outlier_dim_energy']:.3f}")
    assert kg2["outlier_dim_energy"] > kg["outlier_dim_energy"]
    assert 0 <= kg["intrinsic_dim_frac"] <= 1


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} metrics tests passed")
