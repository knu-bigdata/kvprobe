import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import analyze_fullstudy as AF

ORDER = [("Qwen2.5-0.5B", "Qwen2.5-0.5B-Instruct"), ("Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct"),
         ("Qwen2.5-3B", "Qwen2.5-3B-Instruct"), ("Qwen2.5-7B", "Qwen2.5-7B-Instruct"),
         ("Qwen2.5-14B", "Qwen2.5-14B-Instruct"), ("Qwen1.5-7B", "Qwen1.5-7B-Chat"),
         ("Qwen3-8B", "Qwen3-8B"), ("Qwen3.5-9B", "Qwen3.5-9B"),
         ("Mistral-7B-v0.3", "Mistral-7B-Instruct-v0.3"),
         ("SmolLM2-1.7B", "SmolLM2-1.7B-Instruct"), ("Granite-4.2-8B", "granite-4.2-8b")]
NA = "--"
L = 8192
EXTRA = {}


CODECS = ["sq8", "sq4", "opq_M8_b8", "pq_M8_b8", "rvq_M4_b8", "rvq_M8_b4", "pca_r32", "pca_r16", "rabitq"]
INDEXES = ["ivf_l64_p8", "hnsw_M32_ef128", "lsh_256", "lsh_128", "ivfpq_l64_p8_M8", "hnswsq_M32_ef128"]


def rows(res):
    S = lambda n: pd.read_csv(os.path.join(res, "summary", n))
    fa = S("fa_ceiling.csv"); fa = fa[fa.L == L]
    f5 = S("f5_acrosshead.csv"); f5 = f5[(f5.L == L) & (f5.budget_k == 64)]
    fc = S("fc_costquality.csv"); fc = fc[fc.ctx_L == L]
    gap = S("fg_models_gap.csv").set_index("model")
    fv = S("fv_valuequant.csv"); fv = fv[(fv.ctx_L == L) & (fv.budget_k == 64)].set_index("model")
    out = []
    for name, tag in ORDER:
        attn = AF.MODEL_META.get(tag, (np.nan, tag, NA))[2]
        a = fa[(fa.model == tag) & (fa.budget_k == 64)]
        r = f5[f5.model == tag]
        c64 = fc[(fc.model_tag == tag) & (fc.budget_k == 64)].merge(
            a[["kind", "ceiling_mean"]], left_on="kind_tag", right_on="kind")
        pq = c64[c64.primitive == "pq_M8_b8"]
        pq_ratio = pq.err.mean() / pq.ceiling_mean.mean()
        pq_gap = pq.err.mean() - pq.ceiling_mean.mean()
        wins = 0
        for k, s_ in fc[fc.model_tag == tag].groupby("budget_k"):
            e = s_.groupby("primitive").err.mean()
            wins += int(e[[c for c in CODECS if c in e.index]].min() < e[[c for c in INDEXES if c in e.index]].min())
        nb = fc[fc.model_tag == tag].budget_k.nunique()
        best = gap.loc[tag, "ratio"]
        v = fv.loc[tag]
        out.append([name, attn, "%.2f" % a.ceiling_mean.mean(), "%.2f" % a.ceiling_concentrated.mean(),
                    "%.2f" % a.ceiling_diffuse.mean(), "%.2f" % a.oos_auc.mean(),
                    "%.2f--%.2f" % (r.rho_err_mass.abs().min(), r.rho_err_mass.abs().max()),
                    "%.2f--%.2f" % (r.rho_err_recall.abs().min(), r.rho_err_recall.abs().max()),
                    "%.2f" % pq_ratio, "%.2f" % best,
                    "%.1f" % (v.inc_sq4_dim / pq_gap), "%.2f" % (v.inc_tok4_fx / pq_gap)])
        EXTRA[name] = dict(ceil=a.ceiling_mean.mean(), best=best, pq_ratio=pq_ratio,
                           vpq_naive=v.inc_sq4_dim / pq_gap, vpq_careful=v.inc_tok4_fx / pq_gap)
    return out


def ranges():
    E = pd.DataFrame(EXTRA).T.astype(float)
    rr = lambda c, f: (f + "--" + f) % (E[c].min(), E[c].max())
    lines = [("mean ceiling at k=64, 8K", rr("ceil", "%.2f")), ("best-rule ratio", rr("best", "%.2f")),
             ("PQ / ceiling", rr("pq_ratio", "%.2f")), ("value / PQ, int4 per dimension", rr("vpq_naive", "%.1f")),
             ("value / PQ, int4 per token with exact forced tokens", rr("vpq_careful", "%.2f"))]
    return "\n".join("- %s: %s" % l for l in lines)


def tex(rs):
    return "\n".join(" & ".join(r) + r" \\" for r in rs) + "\n"


def markdown(rs):
    head = ["model", "attn", "mean ceiling k=64", "conc. half", "diff. half", "mean AUC",
            "|rho| mass", "|rho| recall@k", "PQ/ceiling", "codec beats index", "best rule/ceiling",
            "value/PQ naive", "value/PQ careful"]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(r) + " |" for r in rs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "full"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = os.path.abspath(a.results)
    out = a.out or os.path.join(res, "summary", "models_table.tex")
    rs = rows(res)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w").write(tex(rs))
    print(markdown(rs)); print(); print(ranges())
    print("wrote", os.path.abspath(out))


if __name__ == "__main__":
    main()
