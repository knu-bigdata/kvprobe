import glob, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S
import matplotlib.pyplot as plt

RES = os.path.join(HERE, "..", "results", "full")
fa = pd.read_csv(os.path.join(RES, "summary", "fa_ceiling.csv"))
S.setup()

KINDS = ["needle", "multikey", "vt", "kvretrieve", "hotpotqa_long", "fwe", "aggregation", "plain"]
KLAB = {"needle": "needle", "multikey": "multi-key", "vt": "var-track", "kvretrieve": "KV-retr",
        "hotpotqa_long": "HotpotQA", "fwe": "freq-words", "aggregation": "aggregation",
        "plain": "prose"}
WSTYLE = {"needle": dict(color="0.0", marker="o", ms=4.5, lw=1.4),
          "aggregation": dict(color="0.45", marker="^", ms=4.5, lw=1.4),
          "hotpotqa_long": dict(color="0.25", marker="s", ms=4.0, lw=1.4),
          "plain": dict(color="0.62", marker="x", ms=5, lw=1.4)}

fig, ax = plt.subplots(figsize=(2.15, 1.55))
d = fa[(fa.model == "Qwen2.5-7B-Instruct") & (fa.L == 8192)]
mat = d.pivot_table(index="budget_k", columns="kind", values="ceiling_mean").sort_index()
ax.fill_between(mat.index, mat.min(1), mat.max(1), color="0.88", lw=0, zorder=1)
for k in KINDS:
    if k in mat.columns:
        ax.plot(mat.index, mat[k], color="0.68", lw=0.7, zorder=2)
ax.plot(mat.index, mat.median(1), color="0.0", lw=2.4, zorder=3)
ax.set_xscale("log", base=2)
ax.set_xlabel("budget $k$", labelpad=1)
ax.set_ylabel(r"ceiling $\Delta_{\rm ceil}$", labelpad=1)
ax.set_ylim(0, 0.47)
ax.margins(x=0.06)
S.save(fig, os.path.join(HERE, "fig_ceiling_k.pdf"))

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
figL, axL = plt.subplots(figsize=(6.3, 0.30))
axL.axis("off")
hs = [mlines.Line2D([], [], **WSTYLE[k]) for k in ("needle", "aggregation", "hotpotqa_long", "plain")]
labs = [KLAB[k] for k in ("needle", "aggregation", "hotpotqa_long", "plain")]
hs += [mpatches.Patch(fc="0.88", ec="none"),
       mlines.Line2D([], [], color="0.0", lw=2.4)]
labs += ["range over 8 workloads", "median"]
axL.legend(hs, labs, loc="center", ncol=6, frameon=False, columnspacing=0.9,
           handletextpad=0.35, handlelength=1.4, fontsize=7.6)
S.save_strip(figL, os.path.join(HERE, "fig_ceiling_legend.pdf"))
plt.close(figL)

fig, ax = plt.subplots(figsize=(2.15, 1.55))
for k in ("needle", "aggregation", "plain"):
    f = os.path.join(RES, f"intrinsic__Qwen2.5-7B-Instruct__{k}__L8192.csv")
    df = pd.read_csv(f)
    cell = df[(df.primitive == "exact") & (df.budget_k == 64)].drop_duplicates(
        ["layer", "kv_head", "q_head", "qpos"])
    ax.scatter(cell.gini, cell.err_ceiling.clip(upper=1.2), s=7,
               marker=WSTYLE[k]["marker"], c=WSTYLE[k]["color"], alpha=0.5, linewidths=0.7)
ax.set_ylim(-0.02, 1.30)
ax.margins(x=0.05)
ax.set_xlabel("attention Gini", labelpad=1)
ax.set_ylabel(r"ceiling $\Delta_{\rm ceil}$", labelpad=1)
S.save(fig, os.path.join(HERE, "fig_ceiling_gini.pdf"))

fig, ax = plt.subplots(figsize=(2.15, 1.55))
d = fa[(fa.model == "Qwen2.5-7B-Instruct") & fa.kind.isin(["needle", "aggregation", "hotpotqa_long"])]
for k in ("needle", "aggregation", "hotpotqa_long"):
    for b, ls in ((64, "-"), (256, "--")):
        s = d[(d.kind == k) & (d.budget_k == b)].sort_values("L")
        st = dict(WSTYLE[k]); st["ls"] = ls
        ax.plot(s.L, s.ceiling_mean, **st)
dm = fa[(fa.model == "Qwen2.5-7B-Instruct-1M") & fa.kind.isin(["needle", "aggregation"])]
for k in ("needle", "aggregation"):
    for b in (64, 256):
        s = dm[(dm.kind == k) & (dm.budget_k == b)].sort_values("L")
        if s.empty:
            continue
        st = dict(WSTYLE[k])
        mk = st.pop("marker"); col = st.pop("color")
        ax.plot(s.L, s.ceiling_mean, ls=("-" if b == 64 else "--"), lw=1.0, color=col,
                marker=mk, ms=st["ms"] + 0.5, mfc=("white" if b == 64 else "0.75"),
                mec=col, mew=1.1, zorder=4)
ax.set_xscale("log", base=2)
ax.set_xlabel("context length $T$", labelpad=1)
ax.set_ylabel(r"ceiling $\Delta_{\rm ceil}$", labelpad=1)
ax.set_ylim(0, 0.4)
ax.margins(x=0.06)
S.save(fig, os.path.join(HERE, "fig_ceiling_len.pdf"))
print("saved fig_ceiling_{k,gini,len,legend}.pdf")
