import sys, os
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kveval import e2egen as G

torch.manual_seed(0)


class FakeAttn:
    layer_idx = 0
    num_key_value_groups = 2


def _ref(q, k, v, scaling):
    ks = G._repeat_kv(k, 2); vs = G._repeat_kv(v, 2)
    return F.scaled_dot_product_attention(q, ks, vs, is_causal=q.shape[2] > 1, scale=scaling).transpose(1, 2)


def _decode(q, k, v, scaling, n_ctx, kk, n_sink, window):
    G.ST.clear()
    G.ST.update(phase="decode", n_ctx=n_ctx, k=kk, n_sink=n_sink, window=window,
                selector=G.OracleSel(), snap_imp={}, h2o_acc=None)
    out, _ = G._attn(FakeAttn(), q, k, v, None, scaling)
    return out


def test_oracle_fullcoverage_equals_full():
    Hq, T, d = 4, 24, 8; n_ctx = 20; scaling = 1.0 / np.sqrt(d)
    q = torch.randn(1, Hq, 1, d); k = torch.randn(1, 2, T, d); v = torch.randn(1, 2, T, d)
    diff = (_decode(q, k, v, scaling, n_ctx, n_ctx, 0, 0) - _ref(q, k, v, scaling)).abs().max().item()
    print(f"  oracle with full coverage vs full attention: max diff {diff:.2e}")
    assert diff < 1e-5, diff


def test_outside_decode_equals_reference():
    Hq, T, d = 4, 20, 8; scaling = 1.0 / np.sqrt(d)
    q = torch.randn(1, Hq, T, d); k = torch.randn(1, 2, T, d); v = torch.randn(1, 2, T, d)
    G.ST.clear(); G.ST.update(phase="off")
    out, _ = G._attn(FakeAttn(), q, k, v, None, scaling)
    assert (out - _ref(q, k, v, scaling)).abs().max().item() < 1e-5


def test_oracle_small_budget_changes_output():
    Hq, T, d = 4, 24, 8; n_ctx = 20; scaling = 1.0 / np.sqrt(d)
    q = torch.randn(1, Hq, 1, d); k = torch.randn(1, 2, T, d); v = torch.randn(1, 2, T, d)
    diff = (_decode(q, k, v, scaling, n_ctx, 2, 0, 1) - _ref(q, k, v, scaling)).abs().max().item()
    print(f"  oracle with k=2 vs full attention: max diff {diff:.3f}")
    assert diff > 1e-3


if __name__ == "__main__":
    fns = [v for kk, v in sorted(globals().items()) if kk.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} decoding-loop mask tests passed")
