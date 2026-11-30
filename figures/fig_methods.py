import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S
import matplotlib.pyplot as plt

RES = os.path.join(HERE, "..", "results", "full")
fg = pd.read_csv(os.path.join(RES, "summary", "fg_methods.csv"))
g = fg[(fg.model_tag == "Qwen2.5-7B-Instruct") & (fg.ctx_L == 8192) & (fg.budget_k == 64)]
KINDS = ["needle", "multikey", "vt", "kvretrieve", "hotpotqa_long", "fwe", "aggregation", "plain"]
KL = ["needle", "multi-key", "var-track", "KV-retr", "HotpotQA", "freq-w", "aggreg.", "prose"]
METH = ["h2o", "snapkv", "adakv", "quest", "streamingllm"]
ML = ["H2O", "SnapKV", "Ada-KV", "Quest", "StreamingLLM"]
M = np.array([[g[(g.kind_tag == k) & (g.method == m)].gap_over_oracle.mean()
               for k in KINDS] for m in METH])

S.setup()
fig, ax = plt.subplots(figsize=(3.003, 1.55))
im = ax.imshow(M, cmap="Greys", vmin=1.0, vmax=2.4, aspect="auto")
for i in range(len(METH)):
    for j in range(len(KINDS)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.1,
                color=("white" if M[i, j] > 1.8 else "0.05"))
ax.set_xticks(range(len(KINDS))); ax.set_xticklabels(KL, fontsize=6.8, rotation=32, ha="right")
ax.set_yticks(range(len(METH))); ax.set_yticklabels(ML, fontsize=7.4)
ax.set_xticks(np.arange(-0.5, len(KINDS)), minor=True)
ax.set_yticks(np.arange(-0.5, len(METH)), minor=True)
ax.grid(which="minor", color="white", linewidth=0.8)
ax.grid(which="major", visible=False)
ax.tick_params(which="both", length=0)
S.save(fig, os.path.join(HERE, "fig_methods.pdf"))
print("saved fig_methods.pdf")
