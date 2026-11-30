import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S
import matplotlib.pyplot as plt

RES = os.path.join(HERE, "..", "results", "full", "summary")
fc = pd.read_csv(os.path.join(RES, "fc_costquality.csv"))
fa = pd.read_csv(os.path.join(RES, "fa_ceiling.csv"))
KINDS = ["needle", "aggregation", "hotpotqa_long"]
LS = [4096, 8192, 16384, 32768]
c = fc[(fc.model_tag == "Qwen2.5-7B-Instruct") & fc.kind_tag.isin(KINDS) & fc.ctx_L.isin(LS) & (fc.budget_k == 64)]
a = fa[(fa.model == "Qwen2.5-7B-Instruct") & fa.kind.isin(KINDS) & fa.L.isin(LS) & (fa.budget_k == 64)][["kind", "L", "ceiling_mean"]]
j = c.merge(a, left_on=["kind_tag", "ctx_L"], right_on=["kind", "L"])
j["gap"] = j.err - j.ceiling_mean
g = j.groupby(["primitive", "ctx_L"]).gap.mean().unstack()
CODECS = ["pq_M8_b8", "pca_r32", "opq_M8_b8", "sq4", "sq8"]
INDEXES = ["hnsw_M32_ef128", "ivf_l64_p8"]
S.setup()
fig, ax = plt.subplots(figsize=(3.003, 1.52))
x = np.log2(LS)
handles, labels = {}, {}
for p in CODECS + INDEXES:
    st = S.sget(p); labels[p] = st.pop("label")
    (handles[p],) = ax.plot(x, g.loc[p, LS].values, **st)
ax.axhline(0, color="0.6", lw=0.7)
ax.set_xticks(x); ax.set_xticklabels(["4K", "8K", "16K", "32K"])
ax.margins(x=0.06, y=0.10)
ax.set_xlabel("context length", labelpad=1)
ax.set_ylabel(r"estimation gap at $k{=}64$", labelpad=1)
PITCH_IN, FONT_PT = 10.60 / 72 / 1.0226, 8.0 * 0.933 / 1.018
S.legend_rows_above(ax, [
    ([handles[p] for p in CODECS], [labels[p] for p in CODECS]),
    ([handles[p] for p in INDEXES], [labels[p] for p in INDEXES]),
], dy_in=PITCH_IN, fontsize=FONT_PT, columnspacing=0.8, handletextpad=0.3, handlelength=1.3)
S.save(fig, os.path.join(HERE, "fig_gaplen.pdf"))
print("saved fig_gaplen.pdf"); print(g.loc[CODECS + INDEXES, LS].round(3).to_string())
