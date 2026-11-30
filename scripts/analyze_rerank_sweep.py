import os, glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "full")
BYTES = {"sq8": 128, "sq4": 64, "opq_M8_b8": 32, "pq_M8_b8": 24, "rvq_M8_b4": 12, "rvq_M4_b8": 69,
         "pca_r32": 130, "pca_r16": 65, "rabitq": 32, "rabitq2": 60, "rabitq4": 92,
         "ivf_l64": 8, "hnsw_M32": 256, "lsh_256": 48, "oracle": 0}


def main():
    fs = sorted(glob.glob(os.path.join(RES, "rerank", "rerank__*.csv")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    g = (d.groupby(["k", "method", "param"])
         .agg(err=("err", "mean"), fetched=("fetched", "mean"), n=("err", "size")).reset_index())
    ceil = g[g.method == "oracle"].set_index("k").err
    g["ceiling"] = g.k.map(ceil)
    g["gap"] = g.err - g.ceiling
    g["bytes"] = g.method.map(BYTES)
    out = os.path.join(RES, "summary", "fr_rerank_sweep.csv")
    g.to_csv(out, index=False)
    print(f"{len(fs)} traces, {len(d)} rows -> {out}")
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
