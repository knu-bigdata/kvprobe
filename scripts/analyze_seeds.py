import glob, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "full")
CELL = ["layer", "kv_head", "q_head", "qpos"]
RERANKED = ["exact", "pq_M8_b8", "opq_M8_b8", "sq8", "sq4", "rabitq", "rvq_M8_b4", "rvq_M4_b8", "pca_r16",
            "pca_r32", "lsh_128", "lsh_256", "ivf_l64_p8", "hnsw_M32_ef128"]
RULES = ["streamingllm", "h2o", "snapkv", "quest", "adakv"]


def auc(score, label):
    r = pd.Series(score).rank().values
    pos = np.asarray(label, bool); n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def summarize(intr, kvm=None):
    i = intr[intr.budget_k == 64]
    ex = i[i.primitive == "exact"]
    out = dict(ceiling=ex.err_ceiling.mean(), median=ex.err_ceiling.median())
    for p in ("sq8", "sq4", "pq_M8_b8", "opq_M8_b8"):
        x = i[i.primitive == p]
        out[f"gap_{p}"] = x.err_key_only.mean() - x.err_ceiling.mean()
    r = i[i.primitive.isin(RERANKED)]
    out["rho_mass"] = abs(spearmanr(r.mass_recall, r.err_key_only).statistic)
    out["rho_recall"] = abs(spearmanr(r.recall, r.err_key_only).statistic)
    cells = ex.drop_duplicates(CELL)
    hi = cells.err_ceiling > cells.err_ceiling.median()
    out["auc_gini"] = auc(-cells.gini.values, hi.values)
    if kvm is not None and len(kvm):
        k = kvm[kvm.budget_k == 64]
        w = k.pivot_table(index=CELL, columns="method", values="err_keyonly").reset_index()
        w = w.merge(cells[CELL + ["gini"]], on=CELL)
        for m in RULES:
            out[f"ratio_{m}"] = w[m].mean() / w.oracle.mean()
        c = w[w.gini > w.gini.median()]
        out["conc_min_ratio"] = min(c[m].mean() / c.oracle.mean() for m in RULES if m != "streamingllm")
        out["conc_min_ratio_all"] = min(c[m].mean() / c.oracle.mean() for m in RULES)
    return out


def main():
    rows = []
    base = sorted(glob.glob(os.path.join(RES, "intrinsic__Qwen2.5-7B-Instruct__*__L8192.csv")))
    seeds = sorted(glob.glob(os.path.join(RES, "seeds", "intrinsic__*__s*.csv")))
    if not base or not seeds:
        print("analyze_seeds: per-cell intrinsic files of Qwen2.5-7B at 8K and of its further instances are "
              "absent; keeping the shipped summary/fs_seeds.csv and summary/fs_decode.csv")
        return
    for f in base:
        kind = re.search(r"__Qwen2.5-7B-Instruct__(.+)__L8192", f).group(1)
        if kind == "multiturn":
            continue
        kv = os.path.join(RES, f"kvmethods__Qwen2.5-7B-Instruct__{kind}__L8192.csv")
        rows.append(dict(seed=0, kind=kind, **summarize(pd.read_csv(f), pd.read_csv(kv))))
    for f in seeds:
        m = re.search(r"intrinsic__Qwen2.5-7B-Instruct__(.+)__L8192__s(\d+)\.csv", f)
        kind, s = m.group(1), int(m.group(2))
        kv = f.replace("intrinsic__", "kvmethods__")
        rows.append(dict(seed=s, kind=kind, **summarize(pd.read_csv(f),
                                                        pd.read_csv(kv) if os.path.exists(kv) else None)))
    t = pd.DataFrame(rows)
    os.makedirs(os.path.join(RES, "summary"), exist_ok=True)
    t.to_csv(os.path.join(RES, "summary", "fs_seeds.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(t.round(3).to_string(index=False))
        g = t.groupby("kind").ceiling.agg(["mean", "min", "max", "std"])
        print("\nceiling over instances per workload:\n", g.round(3))
        print("max range of the mean ceiling within a workload:", round(float((g["max"] - g["min"]).max()), 3))
        print("rank-order checks per instance: rho_mass > rho_recall:",
              int((t.rho_mass > t.rho_recall).sum()), "of", len(t),
              "| int8 gap < 0.001:", int((t.gap_sq8.abs() < 0.001).sum()), "of", len(t))
        if "conc_min_ratio" in t:
            print("min ratio of a rule (without StreamingLLM) on the concentrated half:", round(t.conc_min_ratio.min(), 3),
                  "| with StreamingLLM:", round(t.conc_min_ratio_all.min(), 3))
        print("instances per workload:", t.groupby("kind").seed.nunique().to_dict())
    dec = sorted(glob.glob(os.path.join(RES, "decode", "intrinsic__*.csv")))
    if dec:
        drows = []
        for f in dec:
            kind = re.search(r"__Qwen2.5-7B-Instruct__(.+)__L8192", f).group(1)
            drows.append(dict(kind=kind, **summarize(pd.read_csv(f))))
        d = pd.DataFrame(drows)
        d.to_csv(os.path.join(RES, "summary", "fs_decode.csv"), index=False)
        print("\ndecoding queries:\n", d.round(3).to_string(index=False))
        print("mean over workloads:\n", d.mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
