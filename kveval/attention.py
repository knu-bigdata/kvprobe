from __future__ import annotations
import numpy as np


def softmax(s: np.ndarray, axis: int = -1) -> np.ndarray:
    s = s.astype(np.float64)
    s = s - np.max(s, axis=axis, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=axis, keepdims=True)


def true_scores(q: np.ndarray, K: np.ndarray, scale: float) -> np.ndarray:
    return (K.astype(np.float64) @ q.astype(np.float64)) * float(scale)


def full_attention(q: np.ndarray, K: np.ndarray, V: np.ndarray, scale: float):
    s = true_scores(q, K, scale)
    a = softmax(s)
    o = a @ V.astype(np.float64)
    return o, a, s


def topk_idx(s: np.ndarray, k: int) -> np.ndarray:
    m = s.shape[0]
    k = int(min(k, m))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k == m:
        return np.arange(m, dtype=np.int64)
    return np.argpartition(-s, k - 1)[:k].astype(np.int64)


def forced_idx(m: int, n_sink: int = 0, window: int = 0) -> np.ndarray:
    parts = []
    if n_sink > 0:
        parts.append(np.arange(0, min(n_sink, m), dtype=np.int64))
    if window > 0:
        parts.append(np.arange(max(0, m - window), m, dtype=np.int64))
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def select_set(cand_idx: np.ndarray, m: int, n_sink: int = 0, window: int = 0) -> np.ndarray:
    f = forced_idx(m, n_sink, window)
    if cand_idx.size == 0:
        return f
    if f.size == 0:
        return np.unique(cand_idx.astype(np.int64))
    return np.unique(np.concatenate([cand_idx.astype(np.int64), f]))


def restricted_attention(s_true: np.ndarray, V: np.ndarray, sel_idx: np.ndarray):
    s_sel = s_true[sel_idx]
    a = softmax(s_sel)
    o = a @ V[sel_idx].astype(np.float64)
    return o, a


def rel_l2(o_hat: np.ndarray, o_ref: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.linalg.norm(o_hat - o_ref) / (np.linalg.norm(o_ref) + eps))


def cosine(o_hat: np.ndarray, o_ref: np.ndarray, eps: float = 1e-12) -> float:
    a = np.linalg.norm(o_hat) + eps
    b = np.linalg.norm(o_ref) + eps
    return float(np.dot(o_hat, o_ref) / (a * b))


def ladder(q, K, V, scale, k, s_hat, V_quant=None, n_sink=0, window=0):
    m = K.shape[0]
    o_full, a_true, s_true = full_attention(q, K, V, scale)
    if V_quant is None:
        V_quant = V

    exact_c = select_set(topk_idx(s_true, k), m, n_sink, window)
    approx_c = select_set(topk_idx(s_hat, k), m, n_sink, window)

    o2, _ = restricted_attention(s_true, V, exact_c)
    o3, _ = restricted_attention(s_true, V_quant, exact_c)
    o4, _ = restricted_attention(s_true, V, approx_c)
    o5, _ = restricted_attention(s_true, V_quant, approx_c)

    d2, d3, d4, d5 = (rel_l2(o, o_full) for o in (o2, o3, o4, o5))
    interaction = d5 - (d3 + d4)
    return {
        "o_full": o_full, "a_true": a_true, "s_true": s_true,
        "exact_cand": exact_c, "approx_cand": approx_c,
        "err_ceiling": d2,
        "err_value_only": d3,
        "err_key_only": d4,
        "err_joint": d5,
        "err_interaction": interaction,
        "cos_key_only": cosine(o4, o_full),
        "cos_joint": cosine(o5, o_full),
    }
