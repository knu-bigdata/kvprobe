import argparse, os, sys, time, json
import numpy as np, pandas as pd, faiss, h5py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kveval import qagraph as QG


def augment(K):
    n2 = (K.astype(np.float64) ** 2).sum(1)
    return np.ascontiguousarray(np.hstack([K, np.sqrt(np.maximum(n2.max() - n2, 0))[:, None]]).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hdf5"); ap.add_argument("--out", required=True)
    ap.add_argument("--efs", default="100,128,192,256,384,512,768,1024")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    faiss.omp_set_num_threads(a.threads)
    name = os.path.basename(a.hdf5).replace(".hdf5", "")
    with h5py.File(a.hdf5, "r") as h:
        K = np.ascontiguousarray(h["train"][:], dtype=np.float32)
        Q = np.ascontiguousarray(h["test"][:], dtype=np.float32)
        gt = h["neighbors"][:, :100].astype(np.int64)
        L = np.ascontiguousarray(h["learn"][:], dtype=np.float32)
    n, d = K.shape; k = 100
    S = (Q.astype(np.float64) @ K.T.astype(np.float64)) / np.sqrt(d)
    S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
    top = np.argpartition(-S, k, axis=1)[:, :k]
    best_mass = np.take_along_axis(P, top, 1).sum(1)
    rows = []

    def evaluate(method, ef, I, ndis):
        rec = np.mean([len(set(I[i, :k].tolist()) & set(gt[i].tolist())) / k for i in range(len(Q))])
        mass = np.mean([P[i, I[i, :k][I[i, :k] >= 0]].sum() / best_mass[i] for i in range(len(Q))])
        rows.append(dict(dataset=name, n=n, method=method, ef=ef, recall=rec, mass_recall=mass, scored=ndis))
        print(f"{name} {method:16s} ef={ef:5d} recall@100 {rec:.3f} mass {mass:.3f} scored {ndis:8.0f}", flush=True)

    Ka = augment(K); Qa = np.ascontiguousarray(np.hstack([Q, np.zeros((len(Q), 1), np.float32)]))
    for method, X, Xq, metric in (("hnsw_ip", K, Q, faiss.METRIC_INNER_PRODUCT), ("hnsw_eucl", Ka, Qa, faiss.METRIC_L2)):
        t0 = time.time()
        ix = faiss.IndexHNSWFlat(X.shape[1], 32, metric); ix.hnsw.efConstruction = 256; ix.add(X)
        print(f"{name} {method} built in {time.time() - t0:.0f}s", flush=True)
        for ef in map(int, a.efs.split(",")):
            ix.hnsw.efSearch = ef
            faiss.cvar.hnsw_stats.reset()
            I = ix.search(Xq, k)[1]
            evaluate(method, ef, I, faiss.cvar.hnsw_stats.ndis / len(Q))
        del ix
    for method, X, Xq, Lq in (("roargraph_eucl", Ka.astype(np.float64), Qa,
                               np.hstack([L, np.zeros((len(L), 1), np.float32)])),
                              ("roargraph_ip", K.astype(np.float64), Q, L)):
        t0 = time.time()
        G = QG.QAGraph().fit(X, Lq)
        print(f"{name} {method} built in {time.time() - t0:.0f}s, mean degree {G.mean_degree():.1f}", flush=True)
        for ef in map(int, a.efs.split(",")):
            I = np.full((len(Q), k), -1, np.int64); tot = 0
            for i in range(len(Q)):
                ids, _, ns = G.search(Xq[i].astype(np.float64), ef, n)
                I[i, :min(k, len(ids))] = ids[:k]; tot += ns
            evaluate(method, ef, I, tot / len(Q))
        del G
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("->", a.out)


if __name__ == "__main__":
    main()
