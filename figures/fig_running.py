import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import style as S
import matplotlib.pyplot as plt
from kveval import attention as A

FX = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "fixtures"), "Qwen2.5-7B-Instruct__needle__L8192.npz")
K_BUDGET = 64

z = np.load(FX, allow_pickle=True)
keys, values, queries = z["keys"], z["values"], z["queries"]
scaling = float(z["scaling"]); groups = int(z["groups"])
L, Hkv, T, d = keys.shape
P = queries.shape[2]
pi = P - 1

cands = []
for l in range(L):
    for g in range(Hkv):
        for hh in range(groups):
            h = g * groups + hh
            q = queries[l, h, pi].astype(np.float64)
            Kh = keys[l, g].astype(np.float64)
            s = scaling * (Kh @ q)
            a = A.softmax(s)
            o_full = a @ values[l, g].astype(np.float64)
            sel = A.select_set(A.topk_idx(s, K_BUDGET), len(s), 4, 8)
            o_orc, _ = A.restricted_attention(s, values[l, g].astype(np.float64), sel)
            ceil = A.rel_l2(o_orc, o_full)
            mass = float(a[sel].sum())
            cands.append((l, g, h, ceil, mass, a))
cands.sort(key=lambda x: x[3])
conc = cands[len(cands) // 20]
diff = cands[int(len(cands) * 0.85)]
print(f"concentrated: layer {conc[0]} kv {conc[1]} qh {conc[2]} ceil={conc[3]:.4f} mass@64={conc[4]:.3f}")
print(f"diffuse:      layer {diff[0]} kv {diff[1]} qh {diff[2]} ceil={diff[3]:.4f} mass@64={diff[4]:.3f}")

S.setup()
here = os.path.dirname(os.path.abspath(__file__))
for tag, (l, g, h, ceil, mass, a) in (("conc", conc), ("diff", diff)):
    fig, ax = plt.subplots(figsize=S.COL_HALF)
    aw = np.sort(a)[::-1]
    x = np.arange(1, len(aw) + 1)
    ax.plot(x, aw, color="0.1", lw=1.6)
    ax.fill_between(x[:K_BUDGET], aw[:K_BUDGET], 1e-9, color="0.75", alpha=0.9,
                    label=f"top-{K_BUDGET}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-7, 1.0)
    ax.set_xlabel("token rank", labelpad=1)
    ax.set_ylabel("attn. weight", labelpad=1)
    S.save(fig, os.path.join(here, f"fig_running_{tag}.pdf"))
json.dump({"conc": {"layer": int(conc[0]), "kv": int(conc[1]), "qh": int(conc[2]),
                    "ceil": round(conc[3], 4), "mass": round(conc[4], 4)},
           "diff": {"layer": int(diff[0]), "kv": int(diff[1]), "qh": int(diff[2]),
                    "ceil": round(diff[3], 4), "mass": round(diff[4], 4)},
           "k": K_BUDGET},
          open(os.path.join(here, "fig_running_data.json"), "w"), indent=1)
print("saved fig_running_{conc,diff}.pdf + fig_running_data.json")
