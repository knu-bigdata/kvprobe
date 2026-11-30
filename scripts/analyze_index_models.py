import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "full")
INDEXES = ["hnsw_M32", "ivf_l64", "hnsw_aug", "qag_aug", "ivf_sqrt", "qag"]


def main():
    g = pd.read_csv(os.path.join(RES, "summary", "fr_index_models.csv"))
    rows = []
    for (m, L), s in g.groupby(["model", "L"]):
        pq = s[(s.method == "pq_M8_b8") & (s.param == 4)]
        if pq.empty:
            continue
        ref = float(pq.gap.iloc[0]); reads = float(pq.fetched.iloc[0])
        r = {"model": m, "L": L, "pq4k_gap": round(ref, 4)}
        sq4 = s[(s.method == "sq4") & (s.param == 1)]
        if len(sq4):
            r["sq4_gap"] = round(float(sq4.gap.iloc[0]), 4)
        for ix in INDEXES:
            t = s[s.method == ix].sort_values("fetched")
            if t.empty:
                continue
            best = t.loc[t.gap.idxmin()]
            r[f"{ix}_best"] = round(float(best.gap), 4)
            r[f"{ix}_bestreads"] = int(round(best.fetched))
            hit = t[t.gap <= ref]
            r[f"{ix}_x"] = round(float(hit.fetched.iloc[0]) / reads, 1) if len(hit) else None
        rows.append(r)
    t = pd.DataFrame(rows)
    out = os.path.join(RES, "summary", "fr_index_models_table.csv")
    t.to_csv(out, index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(t.to_string(index=False))
        for ix in INDEXES:
            c = f"{ix}_x"
            if c in t:
                v = t[c].dropna()
                print(f"{ix}: reads to match PQ pool 4k, min ratio {v.min() if len(v) else None}, "
                      f"settings that never match: {int(t[c].isna().sum())} of {t[c].notna().sum() + t[c].isna().sum()}")


if __name__ == "__main__":
    main()


def reads_to_reach(th=0.005):
    g = pd.read_csv(os.path.join(RES, "summary", "fr_index_models.csv"))
    codecs = {"sq8", "sq4", "pq_M8_b8", "opq_M8_b8", "rvq_M8_b4", "rvq_M4_b8", "pca_r32", "pca_r16", "rabitq"}
    rows = []
    for (m, L), s in g.groupby(["model", "L"]):
        ok = s[s.gap <= th]
        c = ok[ok.method.isin(codecs)]
        r = {"model": m, "L": L}
        if len(c):
            b = c.loc[c.fetched.idxmin()]
            r.update(codec=b.method, codec_param=int(b.param), codec_reads=int(round(b.fetched)))
        for ix in INDEXES:
            t = ok[ok.method == ix]
            r[ix] = int(round(t.fetched.min())) if len(t) else None
        idx = [r[i] for i in ("hnsw_aug", "qag_aug", "ivf_sqrt") if r.get(i) is not None]
        r["best_cfg_index"] = min(idx) if idx else None
        r["ratio"] = round(r["best_cfg_index"] / r["codec_reads"], 1) if idx and r.get("codec_reads") else None
        rows.append(r)
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(f"--- fewest reads to come within {th} of the ceiling (k=64)")
        print(t.to_string(index=False))
    return t


if __name__ == "__main__":
    reads_to_reach(0.005)
    reads_to_reach(0.01)
