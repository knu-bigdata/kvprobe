import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S
import matplotlib.pyplot as plt

SUM = os.path.join(HERE, "..", "results", "full", "summary")
T = pd.read_csv(os.path.join(SUM, "fg_rulegap_bins.csv"))
T = T[T.n_cells >= 20]
S.setup()
fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.5), sharey=True)
for ax, meth, title in zip(axs, ["h2o", "snapkv"], ["H2O", "SnapKV"]):
    for tag, g in T[(T.method == meth) & (T.model_tag != "POOLED")].groupby("model_tag"):
        g = g.sort_values("bin_lo")
        ax.plot(g.mean_ceiling, g.ratio, color="0.62", lw=0.7, marker="o", ms=1.6, zorder=2)
    g = T[(T.method == meth) & (T.model_tag == "POOLED")].sort_values("bin_lo")
    ax.plot(g.mean_ceiling, g.ratio, color="0.0", lw=1.5, marker="o", ms=3, zorder=3)
    ax.axhline(1.0, color="0.25", lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_xticks([0.03, 0.1, 0.3, 1]); ax.set_xticklabels(["0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    ax.set_ylim(0.42, 11); ax.set_xlim(0.022, 2.6)
    ax.set_xlabel("selection ceiling of the cell", labelpad=1)
    ax.text(0.96, 0.93, title, transform=ax.transAxes, ha="right", va="top")
axs[0].set_ylabel("error / ceiling", labelpad=1)
S.save(fig, os.path.join(HERE, "fig_rulegap.pdf"))
print("saved fig_rulegap.pdf")
