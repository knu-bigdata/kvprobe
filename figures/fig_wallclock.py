import sys, os
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "full", "msweep_wallclock.csv")
here = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(csv)
cfg = csv.replace(".csv", "_cfg.csv")
if os.path.exists(cfg):
    c = pd.read_csv(cfg)
    df = pd.concat([df, c[c.method != "flat_exact"]], ignore_index=True)
S.STYLE["hnsw_aug_M32_ef144"] = S._e("0.4", "v", "-", "HNSW, Euclidean", mfc="white", mec="0.4")
S.STYLE["ivf_sqrt_p8th"] = S._e("0.0", "P", "-", "IVF, $4\\sqrt{m}$ lists", mfc="white", mec="0.0", ms=8)
g = df.groupby(["m", "method"]).agg(us=("search_us", "mean"),
                                    rec=("recall", "mean")).reset_index()
ORDER = ["gpu_dense", "flat_exact", "sq8", "pq_M8_b8", "opq_M8_b8",
         "ivf_l64_p8", "hnsw_M32_ef128", "ivf_sqrt_p8th", "hnsw_aug_M32_ef144"]

S.setup()
for name, col, ylab, logy in (("fig_wallclock_lat.pdf", "us", r"latency ($\mu$s)", True),
                              ("fig_wallclock_rec.pdf", "rec", "recall@64", False)):
    fig, ax = plt.subplots(figsize=(1.641, 1.18))
    shown = [m for m in ORDER
             if not (col == "rec" and m in ("gpu_dense", "flat_exact"))
             and not g[g.method == m].empty]
    DODGE = 0.080
    for i, m in enumerate(shown):
        s = g[g.method == m].sort_values("m")
        off = (i - (len(shown) - 1) / 2) * DODGE
        S.plot_series(ax, s.m * (2.0 ** off), s[col], m)
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
        ax.margins(x=0.05, y=0.12)
    else:
        ax.set_ylim(0, 1.07)
        ax.margins(x=0.05)
    ax.set_xlabel(r"per-head keys $m$", labelpad=1)
    ax.set_ylabel(ylab, labelpad=2)
    S.save(fig, os.path.join(here, name))
S.legend_strip_rows([["gpu_dense", "flat_exact", "sq8", "pq_M8_b8", "opq_M8_b8"],
                     ["ivf_l64_p8", "hnsw_M32_ef128", "ivf_sqrt_p8th", "hnsw_aug_M32_ef144"]],
                    os.path.join(here, "fig_wallclock_legend.pdf"),
                    width=3.3, row_h=0.185, fontsize=7.4)
print("saved fig_wallclock_{lat,rec,legend}.pdf")
