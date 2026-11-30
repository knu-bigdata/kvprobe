import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import attention as A


rng = np.random.default_rng(0)


def test_softmax_basic():
    s = np.array([0.0, 0.0, 0.0])
    p = A.softmax(s)
    assert np.allclose(p, 1 / 3)
    s = np.array([1000.0, 0.0])
    p = A.softmax(s)
    assert np.isfinite(p).all() and abs(p.sum() - 1) < 1e-12


def test_full_equals_restricted_over_all():
    m, d = 50, 16
    K = rng.standard_normal((m, d)); V = rng.standard_normal((m, d))
    q = rng.standard_normal(d); scale = 1.0 / np.sqrt(d)
    o_full, a, s = A.full_attention(q, K, V, scale)
    sel = np.arange(m)
    o_r, a_r = A.restricted_attention(s, V, sel)
    assert A.rel_l2(o_r, o_full) < 1e-12
    assert np.allclose(a, a_r)


def test_oracle_kn_reproduces_full():
    m, d = 64, 32
    K = rng.standard_normal((m, d)); V = rng.standard_normal((m, d))
    q = rng.standard_normal(d); scale = 1.0 / np.sqrt(d)
    s_hat = rng.standard_normal(m)
    L = A.ladder(q, K, V, scale, k=m, s_hat=s_hat)
    assert L["err_ceiling"] < 1e-9, L["err_ceiling"]
    assert L["err_key_only"] < 1e-9, L["err_key_only"]
    assert L["err_value_only"] < 1e-9
    assert L["err_joint"] < 1e-9


def test_topk_idx():
    s = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    assert set(A.topk_idx(s, 2).tolist()) == {3, 4}
    assert set(A.topk_idx(s, 5).tolist()) == set(range(5))
    assert set(A.topk_idx(s, 99).tolist()) == set(range(5))


def test_forced_and_select():
    m = 100
    f = A.forced_idx(m, n_sink=4, window=8)
    assert set(f.tolist()) == set(range(4)) | set(range(92, 100))
    cand = np.array([50, 51, 3])
    sel = A.select_set(cand, m, n_sink=4, window=8)
    assert set(sel.tolist()) == {0, 1, 2, 3, 50, 51} | set(range(92, 100))
    assert len(sel) == len(set(sel.tolist()))


def test_ladder_perfect_estimator():
    m, d = 80, 24
    K = rng.standard_normal((m, d)); V = rng.standard_normal((m, d))
    q = rng.standard_normal(d); scale = 1.0 / np.sqrt(d)
    _, _, s_true = A.full_attention(q, K, V, scale)
    L = A.ladder(q, K, V, scale, k=10, s_hat=s_true.copy())
    assert abs(L["err_key_only"] - L["err_ceiling"]) < 1e-9


def test_ladder_errors_nonneg_and_ceiling_le_keyonly_for_bad_estimator():
    m, d = 200, 32
    K = rng.standard_normal((m, d)); V = rng.standard_normal((m, d))
    q = rng.standard_normal(d); scale = 1.0 / np.sqrt(d)
    _, _, s_true = A.full_attention(q, K, V, scale)
    s_hat = rng.standard_normal(m)
    L = A.ladder(q, K, V, scale, k=8, s_hat=s_hat)
    for key in ["err_ceiling", "err_value_only", "err_key_only", "err_joint"]:
        assert L[key] >= -1e-12
    assert L["err_key_only"] >= L["err_ceiling"] - 1e-9


def test_value_quant_changes_only_value_paths():
    m, d = 60, 16
    K = rng.standard_normal((m, d)); V = rng.standard_normal((m, d))
    q = rng.standard_normal(d); scale = 1.0 / np.sqrt(d)
    _, _, s_true = A.full_attention(q, K, V, scale)
    Vq = V + 0.1 * rng.standard_normal((m, d))
    L = A.ladder(q, K, V, scale, k=15, s_hat=s_true.copy(), V_quant=Vq)
    assert L["err_value_only"] > 0
    assert L["err_key_only"] == 0 or abs(L["err_key_only"] - L["err_ceiling"]) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}"); passed += 1
    print(f"\n{passed}/{len(fns)} attention-core tests passed")
