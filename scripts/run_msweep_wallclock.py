import argparse, os, sys, time
import numpy as np, pandas as pd
import faiss

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

faiss.omp_set_num_threads(1)


def augment(K):
    nrm2 = (K.astype(np.float64) ** 2).sum(1)
    ext = np.sqrt(np.maximum(nrm2.max() - nrm2, 0.0)).astype(np.float32)[:, None]
    return np.ascontiguousarray(np.hstack([K, ext]))


def build_configured(K, d):
    n = K.shape[0]
    out = {}
    t0 = time.time()
    h = faiss.IndexHNSWFlat(d + 1, 32, faiss.METRIC_L2)
    h.hnsw.efConstruction = 256; h.add(augment(K)); h.hnsw.efSearch = 144
    out["hnsw_aug_M32_ef144"] = (h, d * 4.0 + 32 * 2 * 4.0, time.time() - t0)
    t0 = time.time()
    nl = int(round(4 * np.sqrt(n)))
    v = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nl, faiss.METRIC_INNER_PRODUCT)
    v.cp.min_points_per_centroid = 1
    v.train(K); v.add(K); v.nprobe = max(1, int(round(nl / 8)))
    out["ivf_sqrt_p8th"] = (v, d * 4.0, time.time() - t0)
    return out


def build_indexes(K, d, configured=False):
    n = K.shape[0]
    out = {}
    t0 = time.time(); ix = faiss.IndexFlatIP(d); ix.add(K)
    out["flat_exact"] = (ix, d * 4.0, time.time() - t0)
    if configured:
        out.update(build_configured(K, d))
        return out
    t0 = time.time()
    pq = faiss.IndexPQ(d, 8, 8, faiss.METRIC_INNER_PRODUCT)
    pq.train(K); pq.add(K)
    out["pq_M8_b8"] = (pq, pq.pq.code_size, time.time() - t0)
    t0 = time.time()
    sq8 = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    sq8.train(K); sq8.add(K)
    out["sq8"] = (sq8, d * 1.0, time.time() - t0)
    t0 = time.time()
    sq4 = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_4bit, faiss.METRIC_INNER_PRODUCT)
    sq4.train(K); sq4.add(K)
    out["sq4"] = (sq4, d * 0.5, time.time() - t0)
    t0 = time.time()
    lsh = faiss.IndexLSH(d, 256); lsh.train(K); lsh.add(K)
    out["lsh_256"] = (lsh, 32.0, time.time() - t0)
    t0 = time.time()
    nlist = max(4, min(64, n // 4))
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(K); ivf.add(K); ivf.nprobe = 8
    out["ivf_l64_p8"] = (ivf, d * 4.0, time.time() - t0)
    t0 = time.time()
    hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 200; hnsw.add(K); hnsw.hnsw.efSearch = 144
    out["hnsw_M32_ef128"] = (hnsw, d * 4.0 + 32 * 2 * 4.0, time.time() - t0)
    t0 = time.time()
    opq = faiss.index_factory(d, "OPQ8_128,PQ8", faiss.METRIC_INNER_PRODUCT)
    opq.train(K); opq.add(K)
    out["opq_M8_b8"] = (opq, 8.0, time.time() - t0)
    t0 = time.time()
    rvq = faiss.index_factory(d, "RQ4x8", faiss.METRIC_INNER_PRODUCT)
    rvq.train(K); rvq.add(K)
    out["rvq_M4_b8"] = (rvq, 4.0, time.time() - t0)
    t0 = time.time()
    pca = faiss.index_factory(d, "PCA32,Flat", faiss.METRIC_INNER_PRODUCT)
    pca.train(K); pca.add(K)
    out["pca_r32"] = (pca, 32 * 4.0, time.time() - t0)
    t0 = time.time()
    lsh128 = faiss.IndexLSH(d, 128); lsh128.train(K); lsh128.add(K)
    out["lsh_128"] = (lsh128, 16.0, time.time() - t0)
    t0 = time.time()
    ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, 8, 8,
                             faiss.METRIC_INNER_PRODUCT)
    ivfpq.train(K); ivfpq.add(K); ivfpq.nprobe = 8
    out["ivfpq_l64_p8_M8"] = (ivfpq, 8.0, time.time() - t0)
    t0 = time.time()
    hsq = faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, 32, faiss.METRIC_INNER_PRODUCT)
    hsq.hnsw.efConstruction = 200; hsq.train(K); hsq.add(K); hsq.hnsw.efSearch = 144
    out["hnswsq_M32_ef128"] = (hsq, d * 1.0 + 32 * 2 * 4.0, time.time() - t0)
    t0 = time.time()
    rb = faiss.IndexRaBitQ(d, faiss.METRIC_INNER_PRODUCT)
    rb.train(K); rb.add(K)
    out["rabitq"] = (rb, d / 8.0, time.time() - t0)
    t0 = time.time()
    rvq84 = faiss.index_factory(d, "RQ8x4", faiss.METRIC_INNER_PRODUCT)
    rvq84.train(K); rvq84.add(K)
    out["rvq_M8_b4"] = (rvq84, 4.0, time.time() - t0)
    t0 = time.time()
    pca16 = faiss.index_factory(d, "PCA16,Flat", faiss.METRIC_INNER_PRODUCT)
    pca16.train(K); pca16.add(K)
    out["pca_r16"] = (pca16, 16 * 4.0, time.time() - t0)
    return out


def require_quiet_machine(force=False):
    import subprocess
    others = ("run_e2e_full", "run_experiments", "kveval.harness", "run_drift",
              "run_value_oracle", "run_value_quant", "run_kvmethods", "run_index_ndis",
              "run_trace_checks", "analyze_fullstudy", "scripts/capture.py", "capture_hybrid")
    try:
        ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    except OSError:
        ps = ""
    busy = [l.strip() for l in ps.splitlines()
            if any(o in l for o in others) and "grep" not in l]
    if busy and not force:
        raise SystemExit(
            "REFUSING TO TIME: %d other run(s) of this study are active, and wall-clock is "
            "not reproducible under load.\n  %s\nRe-run in an exclusive window, or pass "
            "--force to accept a contaminated timing table."
            % (len(busy), busy[0][:100]))
    if not force:
        try:
            apps = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            apps = ""
        others = [l for l in apps.splitlines()
                  if l.strip() and not l.startswith(str(os.getpid()))]
        if others:
            raise SystemExit(
                "REFUSING TO TIME: %d other process(es) are resident on the GPU, so the dense "
                "GPU reference would be measured under contention.\n  %s"
                % (len(others), others[0]))


def require_true_fp32():
    import torch
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") not in ("", "0"):
        sys.exit("REFUSING TO TIME: TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=%s enables TF32 matmuls"
                 % os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    g = torch.Generator().manual_seed(0)
    A_ = torch.randn(256, 128, generator=g); B_ = torch.randn(128, 4096, generator=g)
    ref = (A_.double() @ B_.double())
    got = (A_.cuda() @ B_.cuda()).double().cpu()
    rel = float((got - ref).abs().max() / ref.abs().max())
    if rel > 1e-5:
        sys.exit("REFUSING TO TIME: GPU matmul deviates %.1e from float64 (TF32 active?)" % rel)
    label = "fp32 (TF32 off, max rel dev %.1e vs float64)" % rel
    print("GPU dense reference precision:", label, flush=True)
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--layers", default="7,14,21")
    ap.add_argument("--n_q", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="results/full/msweep_wallclock.csv")
    ap.add_argument("--configured", action="store_true",
                    help="time only the configured indexes of the two-tier sweep (and the flat reference)")
    ap.add_argument("--force", action="store_true",
                    help="time even on a busy machine (produces a contaminated table)")
    a = ap.parse_args()
    require_quiet_machine(a.force)
    z = np.load(a.fixture, allow_pickle=True)
    keys, queries = z["keys"], z["queries"]
    import json; meta = json.loads(str(z["meta"]))
    L, Hkv, T, d = keys.shape
    groups = int(z["groups"])
    ms = [m for m in (1024, 2048, 4096, 8192, 16384, 32768, 65536) if m <= T]
    if T > ms[-1]:
        ms.append(T)
    rows = []
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except ImportError:
        has_gpu = False
    gpu_precision = require_true_fp32() if has_gpu else "no GPU"
    for l in [int(x) for x in a.layers.split(",")]:
        g = Hkv // 2
        Kh = np.ascontiguousarray(keys[l, g].astype(np.float32))
        h = g * groups
        Q = np.ascontiguousarray(queries[l, h, -a.n_q:].astype(np.float32))
        for m in ms:
            K = Kh[:m]
            idxs = build_indexes(K, d, a.configured)
            Qa = np.ascontiguousarray(np.hstack([Q, np.zeros((len(Q), 1), np.float32)]))
            _, I_true = idxs["flat_exact"][0].search(Q, a.k)
            if has_gpu and not a.configured:
                import torch
                Kg = torch.tensor(K, device="cuda"); Qg = torch.tensor(Q, device="cuda")
                for _ in range(3):
                    S = Qg @ Kg.T; torch.topk(S, a.k, dim=-1); torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(a.reps):
                    S = Qg @ Kg.T; torch.topk(S, a.k, dim=-1)
                torch.cuda.synchronize()
                rows.append(dict(model=meta["model"], layer=l, m=m, method="gpu_dense",
                                 gpu_precision=gpu_precision,
                                 bytes_per_vec=d * 2.0, build_s=0.0,
                                 search_us=(time.time() - t0) / (a.reps * len(Q)) * 1e6,
                                 recall=1.0))
                del Kg, Qg
            for name, (ix, bpv, bt) in idxs.items():
                Qx = Qa if "_aug" in name else Q
                ix.search(Qx[:8], a.k)
                t0 = time.time()
                for _ in range(a.reps):
                    _, I = ix.search(Qx, a.k)
                dt = (time.time() - t0) / (a.reps * len(Q)) * 1e6
                rec = np.mean([len(np.intersect1d(I[i], I_true[i])) / a.k
                               for i in range(len(Q))])
                rows.append(dict(model=meta["model"], layer=l, m=m, method=name,
                                 bytes_per_vec=bpv, build_s=bt, search_us=dt, recall=rec))
            print(f"layer {l} m={m} done", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"saved {a.out}  (GPU dense reference: {gpu_precision})")
    piv = df.groupby(["m", "method"]).search_us.mean().unstack().round(1)
    print(piv)


if __name__ == "__main__":
    main()
