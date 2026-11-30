import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S
import matplotlib.pyplot as plt

S.STYLE["ivf_sqrt"] = S._e("0.0", "P", "-", "IVF, $4\\sqrt{m}$ lists", mfc="white", mec="0.0", ms=8)
S.STYLE["hnsw_aug"] = S._e("0.4", "v", "-", "HNSW, Euclidean", mfc="white", mec="0.4")
S.STYLE["qag"] = S._e("0.2", "h", "--", "RoarGraph", mfc="0.2", ms=7)
S.STYLE["qag_aug"] = S._e("0.2", "h", "-", "RoarGraph, Euclidean", mfc="white", mec="0.2", ms=7)
S.STYLE["ivfpq_rr_p32"] = S._e("0.55", "X", "-", "IVFPQ, rerank", mfc="white", mec="0.55", ms=6)
S.STYLE["hnswsq_aug_rr"] = S._e("0.0", ">", "-", "HNSW on int8 codes, rerank", mfc="0.8", mec="0.0", ms=6)
S.STYLE["rabitq2"] = S._e("0.55", "p", "-", "RaBitQ (2-bit)", mfc="0.85", mec="0.55", ms=7)
S.STYLE["rabitq4"] = S._e("0.55", "p", "-", "RaBitQ (4-bit)", mfc="white", mec="0.55", ms=7)
S.STYLE["bf16keys"] = S._e("0.0", "*", "-", "bf16 keys", mfc="white", mec="0.0", ms=9)
S.PAGE_PT["fig_pareto_comps.pdf"] = S.PAGE_PT["fig_pareto_recall.pdf"]
ALIAS = {"ivf_l64": "ivf_l64_p8", "hnsw_M32": "hnsw_M32_ef128"}

RES = os.path.join(HERE, "..", "results", "full")
g = pd.read_csv(os.path.join(RES, "summary", "fr_index_sweep.csv"))
g = g[g.k == 64]
ceil = float(g[g.method == "oracle"].err.iloc[0])

S.setup()

CODECS = ["sq8", "sq4", "pq_M8_b8", "opq_M8_b8", "rvq_M4_b8", "rvq_M8_b4", "pca_r32", "pca_r16", "rabitq",
          "rabitq2", "rabitq4"]
fig, ax = plt.subplots(figsize=(1.641, 1.42))
for name in CODECS:
    r = g[(g.method == name) & (g.param == 1)]
    if r.empty:
        continue
    r = r.iloc[0]
    st = S.sget(ALIAS.get(name, name))
    ax.scatter(r.bytes, r.err, s=(st["ms"] + 3) ** 2, marker=st["marker"] or "o",
               c=st["mfc"], edgecolors=st["mec"], linewidths=1.2, zorder=3)
st = S.sget("bf16keys")
ax.scatter(256, ceil, s=(st["ms"] + 3) ** 2, marker=st["marker"], c=st["mfc"], edgecolors=st["mec"],
           linewidths=1.2, zorder=3)
ax.axhline(ceil, color="0.0", lw=0.9, ls=(0, (3, 2)), zorder=1)
ax.set_xscale("log", base=2)
ax.margins(x=0.16, y=0.16)
ax.set_xlabel("bytes per key", labelpad=1)
ax.set_ylabel(r"error $\delta$ at $k{=}64$", labelpad=1)
ax.set_xticks([2**4, 2**6, 2**8])
ax.set_xticklabels(["16", "64", "256"])
S.save(fig, os.path.join(HERE, "fig_pareto_bytes.pdf"))

CURVES = ["ivfpq_rr_p32", "opq_M8_b8", "pq_M8_b8", "ivf_l64", "hnsw_M32", "qag", "ivf_sqrt", "hnsw_aug", "qag_aug",
          "hnswsq_aug_rr"]
fig, ax = plt.subplots(figsize=(1.641, 1.42))
for name in CURVES:
    r = g[g.method == name].sort_values("fetched")
    if r.empty:
        continue
    st = S.sget(ALIAS.get(name, name))
    ax.plot(r.fetched, r.err, color=st["color"], ls=st["ls"], lw=1.0, zorder=2)
    ax.scatter(r.fetched, r.err, s=(st["ms"] - 0.5) ** 2, marker=st["marker"] or "o",
               c=st["mfc"], edgecolors=st["mec"], linewidths=0.9, zorder=3)
r = g[(g.method == "sq8") & (g.param == 1)].iloc[0]
st = S.sget("sq8")
ax.scatter(r.fetched, r.err, s=(st["ms"] + 1) ** 2, marker=st["marker"], c=st["mfc"],
           edgecolors=st["mec"], linewidths=1.0, zorder=4)
ax.axhline(ceil, color="0.0", lw=0.9, ls=(0, (3, 2)), zorder=1)
ax.set_xscale("log", base=2)
ax.set_xticks([2**6, 2**8, 2**10, 2**12])
ax.set_xticklabels(["64", "256", "1K", "4K"])
ax.set_ylim(0.2345, 0.30)
ax.margins(x=0.08, y=0.12)
ax.set_xlabel("full-precision reads", labelpad=1)
ax.set_ylabel(r"error $\delta$ at $k{=}64$", labelpad=1)
S.save(fig, os.path.join(HERE, "fig_pareto_comps.pdf"))

S.legend_strip_rows([["sq8", "sq4", "pq_M8_b8", "opq_M8_b8", "rvq_M8_b4", "rvq_M4_b8"],
                     ["pca_r32", "pca_r16", ("rabitq", "RaBitQ 1-bit"), ("rabitq2", "RaBitQ 2-bit"),
                      ("rabitq4", "RaBitQ 4-bit")],
                     ["bf16keys", "ivfpq_rr_p32", "hnswsq_aug_rr"],
                     [("ivf_l64_p8", "IVF"), "ivf_sqrt", ("hnsw_M32_ef128", "HNSW"), "hnsw_aug"],
                     ["qag", "qag_aug"]],
                    os.path.join(HERE, "fig_pareto_legend.pdf"),
                    width=3.4, row_h=0.145, marker_only=True, fontsize=6.7,
                    columnspacing=0.45, handletextpad=0.12)
print("saved fig_pareto_{bytes,comps,legend}.pdf; ceiling %.4f" % ceil)
