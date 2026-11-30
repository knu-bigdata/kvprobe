from __future__ import annotations
import numpy as np
import numba as nb
import faiss


@nb.njit(cache=True, fastmath=False)
def _dot(K, a, b):
    s = 0.0
    for j in range(K.shape[1]):
        s += K[a, j] * K[b, j]
    return s


@nb.njit(cache=True)
def _acquire(K, x, cand, ncand, M, out):
    ids = np.empty(ncand, np.int64)
    sims = np.empty(ncand, np.float64)
    n = 0
    for i in range(ncand):
        c = cand[i]
        if c == x:
            continue
        dup = False
        for j in range(n):
            if ids[j] == c:
                dup = True
                break
        if dup:
            continue
        ids[n] = c
        sims[n] = _dot(K, x, c)
        n += 1
    order = np.argsort(-sims[:n], kind="mergesort")
    taken = np.zeros(n, np.bool_)
    cnt = 0
    for oi in range(n):
        if cnt >= M:
            break
        i = order[oi]
        c = ids[i]
        ok = True
        for j in range(cnt):
            if _dot(K, c, out[j]) >= sims[i]:
                ok = False
                break
        if ok:
            out[cnt] = c
            taken[i] = True
            cnt += 1
    for oi in range(n):
        if cnt >= M:
            break
        i = order[oi]
        if not taken[i]:
            out[cnt] = ids[i]
            taken[i] = True
            cnt += 1
    return cnt


@nb.njit(cache=True)
def _add_reverse(K, adj, deg, p, x, M, buf, out):
    d = deg[p]
    for j in range(d):
        if adj[p, j] == x:
            return
    if d < M:
        adj[p, d] = x
        deg[p] = d + 1
        return
    for j in range(d):
        buf[j] = adj[p, j]
    buf[d] = x
    cnt = _acquire(K, p, buf, d + 1, M, out)
    for j in range(cnt):
        adj[p, j] = out[j]
    deg[p] = cnt


@nb.njit(cache=True)
def _project(K, knn, piv_order, piv_start, M, L):
    n = K.shape[0]
    adj = np.full((n, M), -1, np.int64)
    deg = np.zeros(n, np.int64)
    cand = np.empty(L + knn.shape[1], np.int64)
    out = np.empty(M, np.int64)
    buf = np.empty(M + 1, np.int64)
    out2 = np.empty(M, np.int64)
    npiv = piv_start.shape[0] - 1
    for pi in range(npiv):
        a, b = piv_start[pi], piv_start[pi + 1]
        if a == b:
            continue
        x = knn[piv_order[a], 0]
        nc = 0
        for t in range(a, b):
            row = knn[piv_order[t]]
            for j in range(1, row.shape[0]):
                c = row[j]
                dup = False
                for u in range(nc):
                    if cand[u] == c:
                        dup = True
                        break
                if not dup and c != x:
                    cand[nc] = c
                    nc += 1
            if nc >= L:
                break
        for j in range(deg[x]):
            cand[nc] = adj[x, j]
            nc += 1
            if nc >= cand.shape[0]:
                break
        cnt = _acquire(K, x, cand, nc, M, out)
        for j in range(cnt):
            adj[x, j] = out[j]
        deg[x] = cnt
        for j in range(cnt):
            _add_reverse(K, adj, deg, out[j], x, M, buf, out2)
    return adj, deg


@nb.njit(cache=True)
def _search(K, adj, deg, ep, q, Ls, valid_n, visited, stamp):
    ids = np.empty(Ls, np.int64)
    sc = np.empty(Ls, np.float64)
    exp = np.zeros(Ls, np.bool_)
    d = K.shape[1]
    s0 = 0.0
    for j in range(d):
        s0 += K[ep, j] * q[j]
    ids[0] = ep; sc[0] = s0; exp[0] = False
    size = 1
    visited[ep] = stamp
    nscored = 1
    cur = 0
    while cur < size:
        if exp[cur]:
            cur += 1
            continue
        exp[cur] = True
        v = ids[cur]
        nxt = size
        for jj in range(deg[v]):
            u = adj[v, jj]
            if u < 0 or u >= valid_n or visited[u] == stamp:
                continue
            visited[u] = stamp
            s = 0.0
            for j in range(d):
                s += K[u, j] * q[j]
            nscored += 1
            if size == Ls and s <= sc[size - 1]:
                continue
            pos = size if size < Ls else Ls - 1
            while pos > 0 and sc[pos - 1] < s:
                if pos < Ls:
                    ids[pos] = ids[pos - 1]; sc[pos] = sc[pos - 1]; exp[pos] = exp[pos - 1]
                pos -= 1
            ids[pos] = u; sc[pos] = s; exp[pos] = False
            if size < Ls:
                size += 1
            if pos < nxt:
                nxt = pos
        cur = nxt if nxt < cur else cur + 1
    return ids[:size].copy(), sc[:size].copy(), nscored


@nb.njit(cache=True)
def _prune_nofill(K, x, cand, ncand, M, out, excl, nexcl):
    ids = np.empty(ncand, np.int64)
    sims = np.empty(ncand, np.float64)
    n = 0
    for i in range(ncand):
        c = cand[i]
        if c == x or c < 0:
            continue
        skip = False
        for j in range(nexcl):
            if excl[j] == c:
                skip = True
                break
        if skip:
            continue
        for j in range(n):
            if ids[j] == c:
                skip = True
                break
        if skip:
            continue
        ids[n] = c
        sims[n] = _dot(K, x, c)
        n += 1
    order = np.argsort(-sims[:n], kind="mergesort")
    cnt = 0
    for oi in range(n):
        if cnt >= M:
            break
        i = order[oi]
        c = ids[i]
        ok = True
        for j in range(cnt):
            if _dot(K, c, out[j]) >= sims[i]:
                ok = False
                break
        if ok:
            out[cnt] = c
            cnt += 1
    return cnt


@nb.njit(cache=True)
def _expand_pool(K, adj, deg, ep, x, L, visited, stamp, pool):
    ids = np.empty(L, np.int64)
    sc = np.empty(L, np.float64)
    exp = np.zeros(L, np.bool_)
    ids[0] = ep; sc[0] = _dot(K, ep, x); exp[0] = False
    size = 1
    visited[ep] = stamp
    npool = 0
    cur = 0
    while cur < size:
        if exp[cur]:
            cur += 1
            continue
        exp[cur] = True
        v = ids[cur]
        if npool < pool.shape[0]:
            pool[npool] = v
            npool += 1
        nxt = size
        for jj in range(deg[v]):
            u = adj[v, jj]
            if u < 0 or u == x or visited[u] == stamp:
                continue
            visited[u] = stamp
            s = _dot(K, u, x)
            if size == L and s <= sc[size - 1]:
                continue
            pos = size if size < L else L - 1
            while pos > 0 and sc[pos - 1] < s:
                if pos < L:
                    ids[pos] = ids[pos - 1]; sc[pos] = sc[pos - 1]; exp[pos] = exp[pos - 1]
                pos -= 1
            ids[pos] = u; sc[pos] = s; exp[pos] = False
            if size < L:
                size += 1
            if pos < nxt:
                nxt = pos
        cur = nxt if nxt < cur else cur + 1
    return npool


@nb.njit(cache=True)
def _connect(K, adj_pj, deg_pj, ep, M, L):
    n = K.shape[0]
    M2 = 2 * M
    sup = np.full((n, M2), -1, np.int64)
    sdeg = np.zeros(n, np.int64)
    for x in range(n):
        for j in range(deg_pj[x]):
            sup[x, j] = adj_pj[x, j]
        sdeg[x] = deg_pj[x]
    visited = np.zeros(n, np.int64)
    pool = np.empty(4 * L + 1, np.int64)
    out = np.empty(M, np.int64)
    buf = np.empty(M2 + 1, np.int64)
    out2 = np.empty(M, np.int64)
    for x in range(n):
        npool = _expand_pool(K, sup, sdeg, ep, x, L, visited, x + 1, pool)
        cnt = _prune_nofill(K, x, pool, npool, M, out, adj_pj[x], deg_pj[x])
        for j in range(cnt):
            sup[x, j] = out[j]
        for j in range(cnt, M2):
            sup[x, j] = -1
        sdeg[x] = cnt
        for j in range(cnt):
            p = out[j]
            dup = False
            for t in range(sdeg[p]):
                if sup[p, t] == x:
                    dup = True
                    break
            if dup:
                continue
            if sdeg[p] < M2:
                sup[p, sdeg[p]] = x
                sdeg[p] += 1
            else:
                for t in range(sdeg[p]):
                    buf[t] = sup[p, t]
                buf[sdeg[p]] = x
                c2 = _prune_nofill(K, p, buf, sdeg[p] + 1, M, out2, buf, 0)
                for t in range(c2):
                    sup[p, t] = out2[t]
                for t in range(c2, M2):
                    sup[p, t] = -1
                sdeg[p] = c2
    for x in range(n):
        if sdeg[x] > M:
            for t in range(sdeg[x]):
                buf[t] = sup[x, t]
            c2 = _prune_nofill(K, x, buf, sdeg[x], M, out2, buf, 0)
            for t in range(c2):
                sup[x, t] = out2[t]
            for t in range(c2, M2):
                sup[x, t] = -1
            sdeg[x] = c2
    fin = np.full((n, M2), -1, np.int64)
    fdeg = np.zeros(n, np.int64)
    for x in range(n):
        c = 0
        for j in range(deg_pj[x]):
            fin[x, c] = adj_pj[x, j]; c += 1
        for j in range(sdeg[x]):
            u = sup[x, j]
            dup = False
            for t in range(c):
                if fin[x, t] == u:
                    dup = True
                    break
            if not dup and c < M2:
                fin[x, c] = u; c += 1
        fdeg[x] = c
    return fin, fdeg


@nb.njit(cache=True, parallel=True)
def _connect_batched(K, adj_pj, deg_pj, ep, M, L, batch):
    n = K.shape[0]
    M2 = 2 * M
    sup = np.full((n, M2), -1, np.int64)
    sdeg = np.zeros(n, np.int64)
    for x in range(n):
        for j in range(deg_pj[x]):
            sup[x, j] = adj_pj[x, j]
        sdeg[x] = deg_pj[x]
    visited = np.zeros((batch, n), np.int64)
    pools = np.empty((batch, 4 * L + 1), np.int64)
    npools = np.zeros(batch, np.int64)
    out = np.empty(M, np.int64)
    buf = np.empty(M2 + 1, np.int64)
    out2 = np.empty(M, np.int64)
    nb_ = (n + batch - 1) // batch
    for bt in range(nb_):
        s0 = bt * batch
        cnt_b = min(batch, n - s0)
        for bi in nb.prange(cnt_b):
            npools[bi] = _expand_pool(K, sup, sdeg, ep, s0 + bi, L, visited[bi], bt + 1, pools[bi])
        for bi in range(cnt_b):
            x = s0 + bi
            cnt = _prune_nofill(K, x, pools[bi], npools[bi], M, out, adj_pj[x], deg_pj[x])
            for j in range(cnt):
                sup[x, j] = out[j]
            for j in range(cnt, M2):
                sup[x, j] = -1
            sdeg[x] = cnt
            for j in range(cnt):
                p = out[j]
                dup = False
                for t in range(sdeg[p]):
                    if sup[p, t] == x:
                        dup = True
                        break
                if dup:
                    continue
                if sdeg[p] < M2:
                    sup[p, sdeg[p]] = x
                    sdeg[p] += 1
                else:
                    for t in range(sdeg[p]):
                        buf[t] = sup[p, t]
                    buf[sdeg[p]] = x
                    c2 = _prune_nofill(K, p, buf, sdeg[p] + 1, M, out2, buf, 0)
                    for t in range(c2):
                        sup[p, t] = out2[t]
                    for t in range(c2, M2):
                        sup[p, t] = -1
                    sdeg[p] = c2
    for x in range(n):
        if sdeg[x] > M:
            for t in range(sdeg[x]):
                buf[t] = sup[x, t]
            c2 = _prune_nofill(K, x, buf, sdeg[x], M, out2, buf, 0)
            for t in range(c2):
                sup[x, t] = out2[t]
            for t in range(c2, M2):
                sup[x, t] = -1
            sdeg[x] = c2
    fin = np.full((n, M2), -1, np.int64)
    fdeg = np.zeros(n, np.int64)
    for x in range(n):
        c = 0
        for j in range(deg_pj[x]):
            fin[x, c] = adj_pj[x, j]; c += 1
        for j in range(sdeg[x]):
            u = sup[x, j]
            dup = False
            for t in range(c):
                if fin[x, t] == u:
                    dup = True
                    break
            if not dup and c < M2:
                fin[x, c] = u; c += 1
        fdeg[x] = c
    return fin, fdeg


class QAGraph:

    def __init__(self, Nq=100, M=35, L=500, batch=0):
        self.Nq, self.M, self.L, self.batch = Nq, M, L, batch

    def fit(self, K, Qtr, ep_limit=None):
        K = np.ascontiguousarray(K, dtype=np.float64)
        Kf = np.ascontiguousarray(K, dtype=np.float32)
        self.K = K
        n = K.shape[0]
        ix = faiss.IndexFlatIP(K.shape[1]); ix.add(Kf)
        nq = min(self.Nq, n)
        _, I = ix.search(np.ascontiguousarray(Qtr, dtype=np.float32), nq)
        knn = I.astype(np.int64)
        piv = knn[:, 0]
        order = np.argsort(piv, kind="stable")
        uniq, start = np.unique(piv[order], return_index=True)
        piv_start = np.append(start, len(order)).astype(np.int64)
        lim = n if ep_limit is None else ep_limit
        mu = K[:lim].mean(0)
        self.ep = int(np.argmin(((K[:lim] - mu) ** 2).sum(1)))
        adj_pj, deg_pj = _project(K, knn, order.astype(np.int64), piv_start, self.M, self.L)
        if self.batch > 1:
            self.adj, self.deg = _connect_batched(K, adj_pj, deg_pj, self.ep, self.M, self.L, self.batch)
        else:
            self.adj, self.deg = _connect(K, adj_pj, deg_pj, self.ep, self.M, self.L)
        self.deg_pj = deg_pj
        self._visited = np.zeros(n, np.int64)
        self._stamp = 0
        return self

    def search(self, q, Ls, valid_n):
        self._stamp += 1
        ids, sc, ns = _search(self.K, self.adj, self.deg, self.ep, np.asarray(q, np.float64), int(Ls),
                              int(valid_n), self._visited, self._stamp)
        return ids, sc, ns

    def mean_degree(self):
        return float(self.deg.mean())
