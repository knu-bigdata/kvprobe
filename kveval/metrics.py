from __future__ import annotations
import numpy as np
from .attention import topk_idx, softmax


def recall_at_k(s_true, s_hat, k):
    k = int(min(k, s_true.shape[0]))
    if k <= 0:
        return 1.0
    T = set(topk_idx(s_true, k).tolist())
    H = set(topk_idx(s_hat, k).tolist())
    return len(T & H) / k


def mass_recall(a_true, sel_idx):
    if sel_idx.size == 0:
        return 0.0
    return float(a_true[sel_idx].sum())


def content_mass_recall(a_true, cand_idx, forced):
    m = a_true.shape[0]
    is_forced = np.zeros(m, dtype=bool)
    if forced.size:
        is_forced[forced] = True
    content_total = a_true[~is_forced].sum()
    if content_total <= 1e-12:
        return 1.0
    cand = cand_idx[~is_forced[cand_idx]] if cand_idx.size else cand_idx
    captured = a_true[cand].sum() if cand.size else 0.0
    return float(captured / content_total)


def attention_geometry(a_true, s_true):
    a = a_true + 1e-12
    H = float(-(a * np.log(a)).sum())
    eff = float(np.exp(H))
    srt = np.sort(a_true)[::-1]
    return {
        "att_entropy": H,
        "eff_keys": eff,
        "eff_keys_frac": eff / a_true.shape[0],
        "top1_mass": float(srt[0]),
        "top8_mass": float(srt[:8].sum()),
        "top32_mass": float(srt[:32].sum()),
        "gini": _gini(a_true),
        "m_keys": int(a_true.shape[0]),
    }


def key_geometry(q, K, c=None):
    m, d = K.shape
    norms = np.linalg.norm(K, axis=1)
    nz = norms > 1e-9
    norm_cv = float(norms.std() / (norms.mean() + 1e-12))
    sq = K ** 2
    outlier = float((sq.max(axis=1) / (sq.sum(axis=1) + 1e-12)).mean())
    Kc = K - K.mean(0, keepdims=True)
    cov = (Kc.T @ Kc) / max(m - 1, 1)
    ev = np.linalg.eigvalsh(cov)
    ev = np.clip(ev, 0, None)
    pr = float((ev.sum() ** 2) / ((ev ** 2).sum() + 1e-12))
    qn = q / (np.linalg.norm(q) + 1e-12)
    Kn = K / (norms[:, None] + 1e-12)
    cqk = Kn @ qn
    return {
        "key_norm_cv": norm_cv,
        "outlier_dim_energy": outlier,
        "intrinsic_dim_pr": pr,
        "intrinsic_dim_frac": pr / d,
        "qk_cos_mean": float(cqk[nz].mean()) if nz.any() else 0.0,
        "qk_cos_max": float(cqk.max()),
        "qk_cos_gap": float(cqk.max() - cqk.mean()),
    }


def _gini(x):
    x = np.sort(np.abs(x).astype(np.float64))
    n = x.shape[0]
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)
