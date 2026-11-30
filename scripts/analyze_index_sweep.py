import os, glob, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "full")
KEY = ["layer", "kv_head", "q_head", "qpos", "k"]
BYTES = {"ivf_aug": 8, "ivf_sqrt": 27, "hnsw_aug": 256, "slsh_256": 48, "hnswpq_rr": 280,
         "ivfpq_rr_p8": 32, "ivfpq_rr_p16": 32, "ivfpq_rr_p32": 32,
         "hnswsq_aug_rr": 385, "hnswsq4_aug_rr": 321}


def load(sub, prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, sub, prefix + "__*.csv"))):
        if f.endswith("__build.csv"):
            continue
        m = re.match(prefix + r"__(?P<model>.+?)__(?P<kind>.+)__L(?P<L>\d+)\.csv", os.path.basename(f))
        d = pd.read_csv(f)
        d["model"], d["L"], d["trace"] = m.group("model"), int(m.group("L")), m.group("kind")
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def builds(sub):
    fs = glob.glob(os.path.join(RES, sub, "*__build.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def check_oracle(a, b, keys):
    x = a[a.method == "oracle"].set_index(keys).err
    y = b[b.method == "oracle"].set_index(keys).err
    common = x.index.intersection(y.index)
    assert len(common) == len(x), (len(common), len(x))
    return float((x.loc[common] - y.loc[common]).abs().max())


def main():
    from analyze_rerank_sweep import BYTES as CODEC_BYTES
    new = load("index_sweep", "index")
    codes = load("index_sweep_codes", "index")
    if len(codes):
        new = pd.concat([new, codes[codes.method != "oracle"]], ignore_index=True)
    old = load("rerank", "rerank")
    diff = check_oracle(new, old, KEY + ["trace"])
    print(f"7B/8K: {new.trace.nunique()} traces; oracle errors of the two sweeps differ by at most {diff:.1e}")
    bd = builds("index_sweep")
    deg = bd.groupby("method").mean_degree.mean() if len(bd) else pd.Series(dtype=float)
    bytes_ = dict(CODEC_BYTES, **BYTES)
    for mth in ("qag", "qag_aug"):
        if mth in deg:
            bytes_[mth] = round(4 * float(deg[mth]))
    old["scanned"] = np.where(old.method.isin(["ivf_l64", "hnsw_M32", "oracle"]), 0, old.m)
    d = pd.concat([old, new[new.method != "oracle"]], ignore_index=True)
    g = (d.groupby(["k", "method", "param"])
         .agg(err=("err", "mean"), fetched=("fetched", "mean"), scanned=("scanned", "mean"),
              n=("err", "size")).reset_index())
    ceil = g[g.method == "oracle"].set_index("k").err
    g["ceiling"] = g.k.map(ceil)
    g["gap"] = g.err - g.ceiling
    g["bytes"] = g.method.map(bytes_)
    out = os.path.join(RES, "summary", "fr_index_sweep.csv")
    g.to_csv(out, index=False)
    if len(bd):
        print(bd.groupby("method")[["build_s", "mean_degree"]].describe().round(2).to_string())
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(g[g.k == 64].round(4).to_string(index=False))
    parts = []
    for sub, codec_sub in (("index_models", "rerank_models"), ("index_len", "rerank_len")):
        a = load(sub, "index")
        if not len(a):
            continue
        b = load(codec_sub, "rerank")
        b = b[b.k == 64]
        print(f"{sub}: {a.groupby(['model', 'L']).ngroups} model-length settings, "
              f"oracle difference {check_oracle(a, b, KEY + ['trace', 'model', 'L']):.1e}")
        parts.append(pd.concat([b, a[a.method != "oracle"]], ignore_index=True))
    base = d[d.k == 64].assign(model="Qwen2.5-7B-Instruct", L=8192)
    parts.append(base)
    allm = pd.concat(parts, ignore_index=True)
    cell = ["model", "L", "trace", "layer", "kv_head", "q_head", "qpos", "k"]
    orc = allm[allm.method == "oracle"].drop_duplicates(cell).set_index(cell).err.rename("oracle_err")
    allm = allm.join(orc, on=cell)
    assert allm.oracle_err.notna().all()
    allm["gap"] = allm.err - allm.oracle_err
    gm = (allm.groupby(["model", "L", "method", "param"])
          .agg(err=("err", "mean"), gap=("gap", "mean"), fetched=("fetched", "mean"),
               n=("err", "size")).reset_index())
    gm.to_csv(os.path.join(RES, "summary", "fr_index_models.csv"), index=False)
    print(f"-> {out} and summary/fr_index_models.csv")


if __name__ == "__main__":
    main()
