import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

SUM = os.path.join(HERE, "..", "results", "full", "summary")
fe = pd.read_csv(os.path.join(SUM, "fe_e2e.csv"))
cal = pd.read_csv(os.path.join(SUM, "fe_calibration.csv"))
fg = pd.read_csv(os.path.join(SUM, "fg_methods.csv"))
fc = pd.read_csv(os.path.join(SUM, "fc_costquality.csv"))

S.setup()

d = fe[(fe.model_tag == "Qwen2.5-7B-Instruct") & (fe.ctx_L == 8192)]
pool = d.groupby(["method", "budget_k"]).em.mean().reset_index()
full_em = pool[pool.method == "full"].em.mean()
ORDER = ["oracle", "sq8", "pq_M8_b8", "rabitq", "pca_r32", "ivf_l64_p8",
         "hnsw_M32_ef128", "quest", "snapkv", "adakv", "h2o", "streamingllm"]
fig, ax = plt.subplots(figsize=(1.641, 1.4))
ax.axhline(full_em, color="0.0", lw=1.0, ls=(0, (1, 1)))
present = [m for m in ORDER if not pool[(pool.method == m) & (pool.budget_k > 0)].empty]
DODGE = 0.095
for i, m in enumerate(present):
    s = pool[(pool.method == m) & (pool.budget_k > 0)].sort_values("budget_k")
    st = S.sget(m); st["ms"] = max(3.1, st["ms"] - 2.6); st["lw"] = 1.1
    st.pop("label")
    off = (i - (len(present) - 1) / 2) * DODGE
    ax.plot(s.budget_k * (2.0 ** off), s.em, **st)
ax.set_xscale("log", base=2)
ax.set_ylim(-0.04, 1.06)
ax.margins(x=0.08)
ax.set_xlabel("budget $k$", labelpad=1)
ax.set_ylabel("exact match", labelpad=1)
S.save(fig, os.path.join(HERE, "fig_e2e_em.pdf"))

RULES = ("oracle", "streamingllm", "h2o", "snapkv", "quest", "adakv")

def intrinsic_err(m, L, meth, b, kinds):
    if meth in RULES:
        d = fg[(fg.model_tag == m) & (fg.ctx_L == L) & (fg.budget_k == b) &
               (fg.method == meth) & (fg.kind_tag.isin(kinds))]
    else:
        d = fc[(fc.model_tag == m) & (fc.ctx_L == L) & (fc.budget_k == b) &
               (fc.primitive == meth) & (fc.kind_tag.isin(kinds))]
    return d.err.mean()

rows = []
for (m, L), sub in cal.groupby(["model_tag", "ctx_L"]):
    ikinds = set(fg[(fg.model_tag == m) & (fg.ctx_L == L)].kind_tag.unique())
    shared = sorted(set(sub.kind.unique()) & ikinds)
    if not shared:
        continue
    y = (sub[sub.kind.isin(shared)]
         .groupby(["method", "budget_k"]).em_drop.mean().reset_index())
    for _, r in y.iterrows():
        x = intrinsic_err(m, L, r.method, r.budget_k, shared)
        if np.isfinite(x):
            rows.append(dict(model=m, L=L, method=r.method, budget_k=r.budget_k,
                             err=x, em_drop=r.em_drop, n_kinds=len(shared)))
cd = pd.DataFrame(rows)

main_cfg = cd[(cd.model == "Qwen2.5-7B-Instruct") & (cd.L == 8192)]
fig, ax = plt.subplots(figsize=(1.641, 1.4))
for m in main_cfg.method.unique():
    s = main_cfg[main_cfg.method == m]
    st = S.sget(m)
    ax.scatter(s.err, s.em_drop, s=(st["ms"] + 1) ** 2, marker=st["marker"] or "o",
               c=st["mfc"], edgecolors=st["mec"], linewidths=0.8, zorder=3, alpha=0.85)
ax.margins(x=0.10, y=0.12)
ax.set_xlabel(r"intrinsic error $\delta$", labelpad=1)
ax.set_ylabel("EM drop vs. full", labelpad=1)
S.save(fig, os.path.join(HERE, "fig_e2e_cal.pdf"))

print("matched-workload Spearman rho (intrinsic error vs EM drop):")
for (m, L), g in cd.groupby(["model", "L"]):
    if len(g) >= 8:
        print("  %-26s L=%-6d n=%-3d kinds=%d rho=%.3f"
              % (m, L, len(g), g.n_kinds.iloc[0], spearmanr(g.err, g.em_drop).statistic))

S.legend_strip_rows([["oracle", "sq8", "pq_M8_b8", ("rabitq", "RaBitQ")],
                     ["pca_r32", "ivf_l64_p8", "hnsw_M32_ef128"],
                     ["quest", "snapkv", "adakv", "h2o", "streamingllm"]],
                    os.path.join(HERE, "fig_e2e_legend.pdf"),
                    width=3.3, row_h=0.175, fontsize=7.4, columnspacing=0.45, handlelength=1.1)
print("saved fig_e2e_{em,cal,legend}.pdf  (n=%d calibration cells)" % len(cd))
