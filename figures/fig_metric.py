import glob, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S
import matplotlib.pyplot as plt

RES = os.path.join(HERE, "..", "results", "full")
S.setup()

kinds = ["needle", "multikey", "aggregation", "vt"]
dfs = []
for k in kinds:
    f = os.path.join(RES, f"intrinsic__Qwen2.5-7B-Instruct__{k}__L8192.csv")
    d = pd.read_csv(f)
    dfs.append(d[(d.budget_k == 64) & d.family.isin(["codec", "index"])])
df = pd.concat(dfs, ignore_index=True)
samp = df.sample(min(6000, len(df)), random_state=0)

for name, col, xlab in (("fig_metric_recall.pdf", "recall", "recall@$k$"),
                        ("fig_metric_mass.pdf", "mass_recall", "mass recall $\\mathrm{M}$")):
    fig, ax = plt.subplots(figsize=(2.15, 1.55))
    ax.scatter(samp[col], samp.err_key_only.clip(upper=1.5), s=3, c="0.25", alpha=0.18,
               linewidths=0)
    if col == "mass_recall":
        xs = np.linspace(0, 1, 50)
        ax.plot(xs, 1.5 * (1 - xs), ls="--", lw=1.0, color="0.0")
    ax.set_xlabel(xlab, labelpad=1)
    ax.set_ylabel(r"error $\delta$", labelpad=1)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.03, 1.6)
    S.save(fig, os.path.join(HERE, name))

fb = pd.read_csv(os.path.join(RES, "summary", "fb_withincell.csv"))
q = fb[(fb.model == "Qwen2.5-7B-Instruct") & (fb.L == 8192)]
g = q.groupby("budget_k")[["within_rho_mass", "within_rho_recall"]].mean()
fig, ax = plt.subplots(figsize=(2.15, 1.55))
x = np.arange(len(g))
w = 0.36
ax.bar(x - w / 2, g.within_rho_mass, width=w, color="0.0", label="mass recall")
ax.bar(x + w / 2, g.within_rho_recall, width=w, color="white", edgecolor="0.0",
       lw=0.8, label="recall@$k$")
ax.set_xticks(x); ax.set_xticklabels(g.index)
ax.set_xlabel("budget $k$", labelpad=1)
ax.set_ylabel(r"within-cell $|\rho|$", labelpad=1)
ax.set_ylim(0, 1.0)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
          fontsize=7.6, handletextpad=0.35, columnspacing=1.0)
S.save(fig, os.path.join(HERE, "fig_metric_within.pdf"))
print("saved fig_metric_{recall,mass,within}.pdf")
