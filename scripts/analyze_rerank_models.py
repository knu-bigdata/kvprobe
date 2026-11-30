import os, glob, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "full")


def load(sub):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, sub, "rerank__*.csv"))):
        m = re.match(r"rerank__(?P<model>.+?)__(?P<kind>.+)__L(?P<L>\d+)\.csv", os.path.basename(f))
        d = pd.read_csv(f)
        d["model"], d["L"] = m.group("model"), int(m.group("L"))
        out.append(d[d.k == 64])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    d = pd.concat([load("rerank_models"), load("rerank_len"),
                   load("rerank").assign(model="Qwen2.5-7B-Instruct", L=8192)], ignore_index=True)
    g = (d.groupby(["model", "L", "method", "param"])
         .agg(err=("err", "mean"), fetched=("fetched", "mean"), n=("err", "size")).reset_index())
    ceil = g[g.method == "oracle"].set_index(["model", "L"]).err
    g["gap"] = g.err - [ceil[(m, L)] for m, L in zip(g.model, g.L)]
    out = os.path.join(RES, "summary", "fr_rerank_models.csv")
    g.to_csv(out, index=False)
    keep = [("pq_M8_b8", 1), ("pq_M8_b8", 4), ("sq4", 1), ("ivf_l64", 8), ("ivf_l64", 32),
            ("hnsw_M32", 2), ("hnsw_M32", 8)]
    rows = []
    for (m, L), s in g.groupby(["model", "L"]):
        r = {"model": m, "L": L}
        for meth, p in keep:
            x = s[(s.method == meth) & (s.param == p)]
            if len(x):
                r[f"{meth}@{p}"] = round(float(x.gap.iloc[0]), 4)
                if meth in ("ivf_l64", "hnsw_M32"):
                    r[f"{meth}@{p}_n"] = int(round(float(x.fetched.iloc[0])))
        rows.append(r)
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
