from __future__ import annotations
import numpy as np

try:
    from scipy.ndimage import maximum_filter1d
except ImportError:
    def maximum_filter1d(x, size, mode="nearest"):
        pad = size // 2
        xp = np.pad(x, pad, mode="edge")
        return np.array([xp[i:i + size].max() for i in range(len(x))])


def _softmax(s):
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


def _topm(score, m):
    score = np.asarray(score, dtype=np.float64)
    m = int(max(0, min(m, np.isfinite(score).sum())))
    if m == 0:
        return np.array([], dtype=np.int64)
    return np.argpartition(-score, m - 1)[:m].astype(np.int64)


def observed_attention(K, obsQ, obs_pos, m, scaling):
    if len(obsQ) == 0:
        return np.zeros((0, m))
    S = scaling * (np.asarray(obsQ, dtype=np.float64) @ K[:m].T)
    future = np.arange(m)[None, :] > np.asarray(obs_pos)[:, None]
    S[future] = -np.inf
    return _softmax(S)


def h2o_scores(att):
    return att.sum(axis=0)


def snapkv_scores(att, obs_window=32, pool=7):
    m = att.shape[1]
    if att.shape[0] == 0:
        return np.zeros(m)
    imp = att[-obs_window:].sum(axis=0)
    if pool > 1 and m > pool:
        imp = maximum_filter1d(imp, size=pool, mode="nearest")
    return imp


def quest_page_scores(K, q, m, scaling, page=16):
    Kc = K[:m]
    npg = int(np.ceil(m / page))
    padded = np.full((npg * page, K.shape[1]), np.nan)
    padded[:m] = Kc
    P3 = padded.reshape(npg, page, -1)
    pmin = np.nanmin(P3, axis=1); pmax = np.nanmax(P3, axis=1)
    return np.maximum(q * pmin, q * pmax).sum(axis=1) * scaling, npg


def streamingllm(m, k):
    return np.arange(max(0, m - k), m, dtype=np.int64)


def h2o(acc, k):
    return _topm(acc, k)


def snapkv(imp, k):
    return _topm(imp, k)


def quest(K, q, m, k, scaling, page=16):
    ub, npg = quest_page_scores(K, q, m, scaling, page)
    n_pages = min(npg, (k + page - 1) // page)
    pages = _topm(ub, n_pages)
    sel = np.concatenate([np.arange(p * page, min((p + 1) * page, m)) for p in pages])
    return sel.astype(np.int64)


def adakv_layer(imp_by_head, k, alpha=0.2):
    heads = sorted(imp_by_head)
    H = len(heads)
    scores = np.stack([np.asarray(imp_by_head[g], dtype=np.float64) for g in heads])
    m = scores.shape[1]
    total = min(k * H, scores.size)
    top = _topm(scores.reshape(-1), total)
    f = np.bincount(top // m, minlength=H).astype(np.float64)
    raw = (1.0 - alpha) * f + alpha * k
    budget = np.floor(raw).astype(int)
    rest = int(round(raw.sum())) - int(budget.sum())
    if rest > 0:
        order = np.argsort(-(raw - budget), kind="stable")[:rest]
        budget[order] += 1
    return {g: _topm(scores[i], int(min(budget[i], m))) for i, g in enumerate(heads)}
