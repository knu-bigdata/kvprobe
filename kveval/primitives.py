from __future__ import annotations
import numpy as np
import faiss

_F32 = lambda X: np.ascontiguousarray(np.asarray(X, dtype=np.float32))

MAX_TRAIN = 16384


def _train_sample(Kf, seed=0):
    if Kf.shape[0] <= MAX_TRAIN:
        return Kf
    idx = np.random.default_rng(seed).choice(Kf.shape[0], MAX_TRAIN, replace=False)
    return np.ascontiguousarray(Kf[np.sort(idx)])


class Primitive:
    name = "base"; family = "base"
    def fit(self, K, scale):
        self.scale = float(scale); self.n, self.d = K.shape; return self
    def estimate_scores(self, q, k=None):
        raise NotImplementedError
    def bytes_per_vector(self):
        return self.d * 4.0
    def n_distance_comps(self, k):
        return int(k)


class Exact(Primitive):
    name = "exact"; family = "oracle"
    def fit(self, K, scale):
        super().fit(K, scale); self.K = K.astype(np.float64); return self
    def estimate_scores(self, q, k=None):
        return self.scale * (self.K @ q)
    def bytes_per_vector(self):
        return self.d * 4.0
    def n_distance_comps(self, k):
        return self.n


class Random(Primitive):
    name = "random"; family = "baseline"
    def __init__(self, seed=0): self.seed = seed
    def fit(self, K, scale):
        super().fit(K, scale)
        self._s = np.random.default_rng(self.seed).standard_normal(self.n); return self
    def estimate_scores(self, q, k=None): return self._s
    def bytes_per_vector(self): return 0.0
    def n_distance_comps(self, k): return 0


class RecentWindow(Primitive):
    name = "recent"; family = "baseline"
    def fit(self, K, scale):
        super().fit(K, scale); self._pos = np.arange(self.n, dtype=np.float64); return self
    def estimate_scores(self, q, k=None): return self._pos
    def bytes_per_vector(self): return 0.0
    def n_distance_comps(self, k): return 0


class _ReconCodec(Primitive):
    family = "codec"
    def fit(self, K, scale):
        super().fit(K, scale)
        Kf = _F32(K)
        self.Khat = self._reconstruct(Kf).astype(np.float64)
        return self
    def estimate_scores(self, q, k=None):
        return self.scale * (self.Khat @ q)
    def bytes_per_vector(self):
        return float(getattr(self, "_cs", self.d * 4))


class PQ(_ReconCodec):
    def __init__(self, M=8, nbits=8): self.M, self.nbits = M, nbits; self.name = f"pq_M{M}_b{nbits}"
    def _reconstruct(self, K):
        pq = faiss.ProductQuantizer(self.d, self.M, self.nbits); pq.train(_train_sample(K))
        self._cs = pq.code_size
        return pq.decode(pq.compute_codes(K))


class OPQ(_ReconCodec):
    def __init__(self, M=8, nbits=8): self.M, self.nbits = M, nbits; self.name = f"opq_M{M}_b{nbits}"
    def _reconstruct(self, K):
        opq = faiss.OPQMatrix(self.d, self.M); opq.train(_train_sample(K)); Y = opq.apply_py(K)
        pq = faiss.ProductQuantizer(self.d, self.M, self.nbits); pq.train(_train_sample(Y))
        self._cs = pq.code_size
        return opq.reverse_transform(pq.decode(pq.compute_codes(Y)))


class ScalarQuant(_ReconCodec):
    _QT = {8: faiss.ScalarQuantizer.QT_8bit, 6: faiss.ScalarQuantizer.QT_6bit,
           4: faiss.ScalarQuantizer.QT_4bit}
    def __init__(self, bits=8): self.bits = bits; self.name = f"sq{bits}"
    def _reconstruct(self, K):
        sq = faiss.ScalarQuantizer(self.d, self._QT[self.bits]); sq.train(_train_sample(K))
        self._cs = sq.code_size
        return sq.decode(sq.compute_codes(K))


class RaBitQ(_ReconCodec):
    name = "rabitq"
    def _reconstruct(self, K):
        rq = faiss.RaBitQuantizer(self.d); rq.train(_train_sample(K)); self._cs = rq.code_size
        return rq.decode(rq.compute_codes(K))


class ResidualVQ(_ReconCodec):
    def __init__(self, M=8, nbits=4): self.M, self.nbits = M, nbits; self.name = f"rvq_M{M}_b{nbits}"
    def _reconstruct(self, K):
        rq = faiss.ResidualQuantizer(self.d, self.M, self.nbits); rq.train(_train_sample(K))
        self._cs = rq.code_size
        return rq.decode(rq.compute_codes(K))


class PCALowRank(_ReconCodec):
    def __init__(self, r=32): self.r = r; self.name = f"pca_r{r}"
    def _reconstruct(self, K):
        self._cs = self.r * 4
        pca = faiss.PCAMatrix(self.d, self.r); pca.train(_train_sample(K))
        return pca.reverse_transform(pca.apply_py(K))


def n_candidates(topn, k):
    return max(topn, int(k or 0))


class _CandIndex(Primitive):
    family = "index"
    def fit(self, K, scale):
        super().fit(K, scale); self.K = K.astype(np.float64); self._build(_F32(K)); return self
    def _prepare(self, nc):
        pass
    def estimate_scores(self, q, k=None):
        s = np.full(self.n, -np.inf)
        nc = n_candidates(self.topn, k)
        self._prepare(nc)
        try:
            I = self._search(_F32(q[None, :]), min(nc, self.n))
            I = I[I >= 0]
            if I.size:
                s[I] = self.scale * (self.K[I] @ q)
        except RuntimeError:
            pass
        return s


class LSH(_CandIndex):
    def __init__(self, nbits=256, topn=128): self.nbits, self.topn = nbits, topn; self.name = f"lsh_{nbits}"
    def _build(self, Kf):
        self.idx = faiss.IndexLSH(self.d, self.nbits); self.idx.train(Kf); self.idx.add(Kf)
    def _search(self, q, k):
        return self.idx.search(q, k)[1][0]
    def bytes_per_vector(self):
        return self.d * 4.0 + self.nbits / 8.0


class IVF(_CandIndex):
    def __init__(self, nlist=64, nprobe=8, topn=128):
        self.nlist, self.nprobe, self.topn = nlist, nprobe, topn; self.name = f"ivf_l{nlist}_p{nprobe}"
    def _build(self, Kf):
        quant = faiss.IndexFlatIP(self.d)
        self.idx = faiss.IndexIVFFlat(quant, self.d, min(self.nlist, max(self.n // 4, 1)),
                                      faiss.METRIC_INNER_PRODUCT)
        self.idx.train(_train_sample(Kf)); self.idx.add(Kf); self.idx.nprobe = self.nprobe
    def _search(self, q, k):
        return self.idx.search(q, k)[1][0]
    def bytes_per_vector(self): return self.d * 4.0
    def n_distance_comps(self, k): return int(self.n * self.nprobe / max(self.nlist, 1))


DETERMINISTIC_GRAPH = False


def _graph_add(idx, X):
    if not DETERMINISTIC_GRAPH:
        idx.add(X)
        return
    n = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        idx.add(X)
    finally:
        faiss.omp_set_num_threads(n)


class HNSW(_CandIndex):
    def __init__(self, M=32, ef=128, topn=128): self.M, self.ef, self.topn = M, ef, topn; self.name = f"hnsw_M{M}_ef{ef}"
    def _build(self, Kf):
        self.idx = faiss.IndexHNSWFlat(self.d, self.M, faiss.METRIC_INNER_PRODUCT)
        self.idx.hnsw.efConstruction = max(self.ef * 2, 200); _graph_add(self.idx, Kf)
        self.idx.hnsw.efSearch = max(self.ef, self.topn + 16)
    def _prepare(self, nc):
        self.idx.hnsw.efSearch = max(self.ef, nc + 16)
    def _search(self, q, k):
        return self.idx.search(q, k)[1][0]
    def bytes_per_vector(self): return self.d * 4.0 + self.M * 2 * 4.0
    def n_distance_comps(self, k):
        return int(max(self.ef, n_candidates(self.topn, k) + 16))


class _CompressedIndex(Primitive):
    family = "index"
    def fit(self, K, scale):
        super().fit(K, scale); self.scale = scale; self._build(_F32(K)); return self
    def _prepare(self, nc):
        pass
    def estimate_scores(self, q, k=None):
        s = np.full(self.n, -np.inf)
        nc = n_candidates(self.topn, k)
        self._prepare(nc)
        try:
            D, I = self.idx.search(_F32(q[None, :]), min(nc, self.n))
            D, I = D[0], I[0]
            m = I >= 0
            s[I[m]] = self.scale * D[m]
        except RuntimeError:
            pass
        return s


class IVFPQ(_CompressedIndex):
    def __init__(self, nlist=64, nprobe=8, M=8, nbits=8, topn=128):
        self.nlist, self.nprobe, self.M, self.nbits, self.topn = nlist, nprobe, M, nbits, topn
        self.name = f"ivfpq_l{nlist}_p{nprobe}_M{M}"
    def _build(self, Kf):
        quant = faiss.IndexFlatIP(self.d)
        nl = min(self.nlist, max(self.n // 4, 1))
        self.idx = faiss.IndexIVFPQ(quant, self.d, nl, self.M, self.nbits,
                                    faiss.METRIC_INNER_PRODUCT)
        self.idx.train(_train_sample(Kf)); self.idx.add(Kf); self.idx.nprobe = self.nprobe
    def bytes_per_vector(self): return self.M * self.nbits / 8.0
    def n_distance_comps(self, k): return int(k)


class HNSWSQ(_CompressedIndex):
    def __init__(self, M=32, ef=128, topn=128):
        self.M, self.ef, self.topn = M, ef, topn
        self.name = f"hnswsq_M{M}_ef{ef}"
    def _build(self, Kf):
        self.idx = faiss.IndexHNSWSQ(self.d, faiss.ScalarQuantizer.QT_8bit, self.M,
                                     faiss.METRIC_INNER_PRODUCT)
        self.idx.hnsw.efConstruction = max(self.ef * 2, 200)
        self.idx.train(Kf); _graph_add(self.idx, Kf)
        self.idx.hnsw.efSearch = max(self.ef, self.topn + 16)
    def _prepare(self, nc):
        self.idx.hnsw.efSearch = max(self.ef, nc + 16)
    def bytes_per_vector(self): return self.d * 1.0 + self.M * 2 * 4.0
    def n_distance_comps(self, k): return int(k)


class Sampled(Primitive):
    family = "sampling"
    def __init__(self, proposal="norm", nbits=64, seed=0):
        self.proposal, self.nbits, self.seed = proposal, nbits, seed
        self.name = f"sample_{proposal}"
    def fit(self, K, scale):
        super().fit(K, scale)
        self.K = K.astype(np.float64)
        rng = np.random.default_rng(self.seed)
        if self.proposal == "simhash":
            self.H = rng.standard_normal((self.d, self.nbits))
            self.Kb = (self.K @ self.H) > 0
        else:
            self.logp = np.log(np.linalg.norm(self.K, axis=1) + 1e-9)
        self._rng = rng
        return self
    def estimate_scores(self, q, k=None):
        if self.proposal == "simhash":
            qb = (q @ self.H) > 0
            coll = (self.Kb == qb).sum(axis=1).astype(np.float64)
            logp = np.log1p(coll)
        else:
            logp = self.logp
        g = -np.log(-np.log(self._rng.uniform(1e-12, 1.0, size=self.n)))
        return logp + g
    def bytes_per_vector(self):
        return (self.nbits / 8.0) if self.proposal == "simhash" else 0.0
    def n_distance_comps(self, k):
        return int(k)


def build(spec):
    s = dict(spec); name = s.pop("name")
    table = {
        "exact": Exact, "random": Random, "recent": RecentWindow,
        "pq": PQ, "opq": OPQ, "scalar": ScalarQuant, "rabitq": RaBitQ,
        "rvq": ResidualVQ, "pca": PCALowRank,
        "lsh": LSH, "ivf": IVF, "hnsw": HNSW,
        "ivfpq": IVFPQ, "hnswsq": HNSWSQ, "sample": Sampled,
    }
    return table[name](**s)
