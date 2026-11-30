import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
Q7 = "Qwen2.5-7B-Instruct"
M1 = "Qwen2.5-7B-Instruct-1M"
Q14 = "Qwen2.5-14B-Instruct"
MIS = "Mistral-7B-Instruct-v0.3"
GRAN = "granite-4.2-8b"
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
         8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
         14: "fourteen", 15: "fifteen", 16: "sixteen"}
NUMBER = {w: n for n, w in WORDS.items()}
FRACTIONS = [(1 / 5, "a fifth"), (1 / 4, "a quarter"), (1 / 3, "a third"), (1 / 2, "half"),
             (2 / 3, "two thirds"), (3 / 4, "three quarters")]
FRACTION_VALUES = [("two thirds", "0.667"), ("three fifths", "0.6"), ("one third", "0.333"), ("a third", "0.333"),
                   ("one fifth", "0.2"), ("a fifth", "0.2"), ("a quarter", "0.25"), ("half", "0.5")]
SIZE = {"Qwen2.5-0.5B-Instruct": 0.5, "Qwen2.5-1.5B-Instruct": 1.5, "Qwen2.5-3B-Instruct": 3,
        "Qwen2.5-7B-Instruct": 7, "Qwen2.5-14B-Instruct": 14, "Qwen1.5-7B-Chat": 7,
        "Qwen3-8B": 8, "Qwen3.5-9B": 9, "Mistral-7B-Instruct-v0.3": 7,
        "SmolLM2-1.7B-Instruct": 1.7, "granite-4.2-8b": 8, "Qwen2.5-7B-Instruct-1M": 7}
FAMILY = {"Qwen2.5-0.5B-Instruct": "Qwen2.5", "Qwen2.5-1.5B-Instruct": "Qwen2.5",
          "Qwen2.5-3B-Instruct": "Qwen2.5", "Qwen2.5-7B-Instruct": "Qwen2.5",
          "Qwen2.5-14B-Instruct": "Qwen2.5", "Qwen1.5-7B-Chat": "Qwen1.5", "Qwen3-8B": "Qwen3",
          "Qwen3.5-9B": "Qwen3.5", "Mistral-7B-Instruct-v0.3": "Mistral",
          "SmolLM2-1.7B-Instruct": "SmolLM2", "granite-4.2-8b": "Granite"}
TABLE_ROWS = [("Qwen2.5-0.5B", "Qwen2.5-0.5B-Instruct"), ("Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct"),
              ("Qwen2.5-3B", "Qwen2.5-3B-Instruct"), ("Qwen2.5-7B", "Qwen2.5-7B-Instruct"),
              ("Qwen2.5-14B", "Qwen2.5-14B-Instruct"), ("Qwen1.5-7B", "Qwen1.5-7B-Chat"),
              ("Qwen3-8B", "Qwen3-8B"), ("Qwen3.5-9B", "Qwen3.5-9B"),
              ("Mistral-7B-v0.3", "Mistral-7B-Instruct-v0.3"),
              ("SmolLM2-1.7B", "SmolLM2-1.7B-Instruct"), ("Granite-4.2-8B", "granite-4.2-8b")]
RULES = ("streamingllm", "h2o", "snapkv", "quest", "adakv")
MAIN_RULES = ["h2o", "snapkv", "adakv", "quest"]
FAMILY_OF = [("ivfpq", "ivfpq"), ("hnswsq", "hnswsq"), ("pq", "pq"), ("opq", "opq"),
             ("rvq", "rvq"), ("sq", "sq"), ("rabitq", "rabitq"), ("pca", "pca"),
             ("lsh", "lsh"), ("ivf", "ivf"), ("hnsw", "hnsw")]
RULE_NAME = {"h2o": "H2O", "snapkv": "SnapKV", "quest": "Quest", "adakv": "Ada-KV",
             "streamingllm": "StreamingLLM"}
E2E_TABLE = ["full", "oracle", "sq8", "h2o", "snapkv", "adakv", "quest", "streamingllm"]
SHORT = {t: n for n, t in TABLE_ROWS}
PROSE = {**SHORT, MIS: "Mistral-7B"}
CODEC_LIST = ["sq8", "sq4", "opq_M8_b8", "pq_M8_b8", "rvq_M4_b8", "rvq_M8_b4", "pca_r32", "pca_r16", "rabitq"]
INDEX_LIST = ["ivf_l64_p8", "hnsw_M32_ef128", "lsh_256", "lsh_128", "ivfpq_l64_p8_M8", "hnswsq_M32_ef128"]
CODEC_NAME = {"rvq_M8_b4": "RVQ", "rvq_M4_b8": "RVQ", "pq_M8_b8": "PQ", "opq_M8_b8": "OPQ", "sq4": "int4",
              "sq8": "int8", "rabitq": "RaBitQ", "pca_r16": "PCA", "pca_r32": "PCA"}
INDEX_NAME = {"ivf_l64_p8": "IVF", "hnsw_M32_ef128": "HNSW", "lsh_128": "LSH", "lsh_256": "LSH"}
KEY_INDEXES = ["hnsw_M32", "hnsw_aug", "ivf_l64", "ivf_aug", "ivf_sqrt", "qag", "qag_aug"]
PRUNING = ["hnsw_M32_ef128", "ivf_l64_p8", "ivfpq_l64_p8_M8", "hnswsq_M32_ef128", "lsh_128", "lsh_256"]
LEN3 = ["needle", "aggregation", "hotpotqa_long"]
REACH = 0.001
CLOSE = 0.004
MODELS_REACH = 0.005
QUEST_PAGE = 16


class Tables:
    def __init__(self, res):
        self.res = res
        self.sum = os.path.join(res, "summary")
        self.cache = {}

    def __call__(self, name):
        if name not in self.cache:
            self.cache[name] = pd.read_csv(os.path.join(self.sum, name + ".csv"))
        return self.cache[name]

    def top(self, name):
        if ("top", name) not in self.cache:
            self.cache[("top", name)] = pd.read_csv(os.path.join(self.res, name + ".csv"))
        return self.cache[("top", name)]

    def files(self, pattern, cols=None):
        key = (pattern, tuple(cols or ()))
        if key not in self.cache:
            fs = sorted(glob.glob(os.path.join(self.res, pattern)))
            self.cache[key] = pd.concat([pd.read_csv(f, usecols=cols) for f in fs], ignore_index=True)
        return self.cache[key]


REGISTRY = {}


def reg(key, source):
    def wrap(fn):
        REGISTRY[key] = (fn, source)
        return fn
    return wrap


def rng(a, b, f="%.10g"):
    return (f + "--" + f) % (a, b)


def srng(s, f="%.10g"):
    return rng(s.min(), s.max(), f)


def word(n):
    return WORDS.get(int(n), str(int(n)))


def words_range(a, b):
    a, b = int(round(a)), int(round(b))
    return word(a) if a == b else "%s to %s" % (word(a), word(b))


def frac(x):
    return min(FRACTIONS, key=lambda f: abs(f[0] - x))[1]


def join_and(xs):
    xs = list(xs)
    if len(xs) < 2:
        return "".join(xs)
    return ", ".join(xs[:-1]) + (", and " if len(xs) > 2 else " and ") + xs[-1]


def fa(S, m=Q7, L=8192, k=64):
    t = S("fa_ceiling")
    return t[(t.model == m) & (t.L == L) & (t.budget_k == k)]


def fa_all(S, m, L, w):
    t = S("fa_ceiling")
    return t[(t.model == m) & (t.L == L) & (t.kind == w)].set_index("budget_k").ceiling_mean.sort_index()


def main_models(S):
    return sorted(m for m in S("fa_ceiling").model.unique() if not m.endswith("-1M"))


def model_ceiling(S, k=64):
    t = S("fa_ceiling")
    t = t[(t.L == 8192) & (t.budget_k == k) & t.model.isin(main_models(S))]
    return t.groupby("model").ceiling_mean.mean()


def q7_lengths(S):
    t = S("fa_ceiling")
    return sorted(t[t.model == Q7].L.unique())


def fc7(S, k=128, m=Q7, L=8192):
    t = S("fc_costquality")
    d = t[(t.model_tag == m) & (t.ctx_L == L) & (t.budget_k == k)]
    return d.groupby("primitive")[["err", "recall", "bytes", "bytes_code", "ndc"]].mean()


def cx(S, k=128):
    t = S("fc_compressed")
    return t[t.budget_k == k].set_index("primitive")


def fg7(S, m=Q7, L=8192, k=64):
    t = S("fg_methods")
    return t[(t.model_tag == m) & (t.ctx_L == L) & (t.budget_k == k) & (t.method != "oracle")]


def sweep(S, source):
    t = S("msweep_summary")
    t = t[t.source == source]
    return t[t.m == t.m.max()].set_index("method")


def running(S, role):
    return S("running_example").set_index("role").loc[role]


def e2e(S, m=Q7, L=8192):
    t = S("fe_e2e")
    return t[(t.model_tag == m) & (t.ctx_L == L)]


def pooled(S, m=Q7, L=8192):
    t = S("fe_e2e_pooled")
    return t[(t.model_tag == m) & (t.ctx_L == L)]


def pooled_em(S, method, k, m=Q7, L=8192):
    p = pooled(S, m, L)
    if method == "full":
        return p[p.method == "full"].em.mean()
    return p[(p.method == method) & (p.budget_k == k)].em.iloc[0]


def calib_pairs(S, m, L):
    cal, fg, fc = S("fe_calibration"), S("fg_methods"), S("fc_costquality")
    sub = cal[(cal.model_tag == m) & (cal.ctx_L == L)]
    ik = set(fg[(fg.model_tag == m) & (fg.ctx_L == L)].kind_tag.unique())
    shared = sorted(set(sub.kind.unique()) & ik)
    y = sub[sub.kind.isin(shared)].groupby(["method", "budget_k"]).em_drop.mean().reset_index()
    rows = []
    for _, r in y.iterrows():
        if r.method in ("oracle",) + RULES:
            d = fg[(fg.model_tag == m) & (fg.ctx_L == L) & (fg.budget_k == r.budget_k)
                   & (fg.method == r.method) & (fg.kind_tag.isin(shared))]
        else:
            d = fc[(fc.model_tag == m) & (fc.ctx_L == L) & (fc.budget_k == r.budget_k)
                   & (fc.primitive == r.method) & (fc.kind_tag.isin(shared))]
        x = d.err.mean()
        if np.isfinite(x):
            rows.append((r.budget_k, x, r.em_drop))
    return pd.DataFrame(rows, columns=["budget_k", "err", "drop"])


def calib_rho(S, m, L):
    p = calib_pairs(S, m, L)
    return spearmanr(p.err, p["drop"]).statistic, len(p)


def model_row(S, name, tag, L=8192):
    t = S("fa_ceiling")
    a = t[(t.model == tag) & (t.L == L) & (t.budget_k == 64)]
    f5 = S("f5_acrosshead")
    r = f5[(f5.model == tag) & (f5.L == L) & (f5.budget_k == 64)]
    fc = S("fc_costquality")
    fc = fc[(fc.model_tag == tag) & (fc.ctx_L == L) & (fc.budget_k == 64)]
    pq = fc[fc.primitive == "pq_M8_b8"].merge(a[["kind", "ceiling_mean"]], left_on="kind_tag", right_on="kind")
    pq_ratio = pq.err.mean() / pq.ceiling_mean.mean()
    pq_gap = pq.err.mean() - pq.ceiling_mean.mean()
    gap = S("fg_models_gap").set_index("model")
    vq = S("fv_valuequant")
    v = vq[(vq.model == tag) & (vq.ctx_L == L) & (vq.budget_k == 64)].iloc[0]
    lay = S("f0_invariance")
    lay = lay[lay.model == tag].attn.iloc[0]
    cells = [name, lay, "%.10g" % a.ceiling_mean.mean(), "%.10g" % a.ceiling_concentrated.mean(),
             "%.10g" % a.ceiling_diffuse.mean(), "%.10g" % a.oos_auc.mean(),
             srng(r.rho_err_mass.abs()), srng(r.rho_err_recall.abs()), "%.10g" % pq_ratio,
             "%.10g" % gap.loc[tag, "ratio"], "%.10g" % (v.inc_sq4_dim / pq_gap), "%.10g" % (v.inc_tok4_fx / pq_gap)]
    return " & ".join(cells)


for _name, _tag in TABLE_ROWS:
    reg("table_models_" + _name, "fa_ceiling, f5_acrosshead, fc_costquality, fg_models_gap, "
        "fv_valuequant [%s, 8K, k=64]" % _tag)(
        (lambda n, t: lambda S: model_row(S, n, t))(_name, _tag))


@reg("models_count", "fa_ceiling [models outside the long-context variant]")
def _(S):
    return word(len(main_models(S)))


@reg("models_size_range", "fa_ceiling [model sizes]")
def _(S):
    s = [SIZE.get(m, np.nan) for m in main_models(S)]
    return "%gB to %gB" % (min(s), max(s))


@reg("models_series", "fa_ceiling [model series of the base models, Qwen versions as one series]")
def _(S):
    order = ["Qwen", "Mistral", "SmolLM2", "Granite"]
    f = {re.sub(r"^Qwen[\d.]+$", "Qwen", FAMILY.get(m, m)) for m in main_models(S)}
    return join_and([x for x in order if x in f] + sorted(f - set(order)))


@reg("qwen25_sizes", "fa_ceiling [Qwen2.5 sizes]")
def _(S):
    s = sorted(SIZE[m] for m in main_models(S) if FAMILY.get(m) == "Qwen2.5")
    return join_and(["%gB" % x for x in s])


@reg("mha_models", "f0_invariance [models with multi-head attention]")
def _(S):
    f0 = S("f0_invariance")
    f0 = f0[f0.model.isin(main_models(S))].drop_duplicates("model")
    return join_and(sorted(SHORT.get(m, m) for m in f0[f0.attn == "MHA"].model))


@reg("models_length_study", "fa_ceiling [models with lengths other than 8K, the long-context variant counted with its base]")
def _(S):
    t = S("fa_ceiling")
    return word(len({m.replace("-1M", "") for m in t[t.L != 8192].model}))


@reg("arch_qwen35_layers", "capture_logits_check [Qwen3.5-9B, captured softmax-attention layers of all layers]")
def _(S):
    r = S.top("capture_logits_check").set_index("tag").loc["Qwen3.5-9B"]
    return "%d of the %d" % (int(r.hook_layers), int(str(r.layers).split()[0]))


@reg("arch_q7_kv_heads", "capture_logits_check [Qwen2.5-7B, layers x KV heads]")
def _(S):
    r = S.top("capture_logits_check").set_index("tag").loc[Q7]
    return "%d" % (int(r.layers) * int(r.kv_heads))


@reg("arch_mha_heads", "capture_logits_check [query heads of the multi-head models]")
def _(S):
    a = S.top("capture_logits_check")
    h = sorted(a[a.attention == "MHA"].q_heads.unique())
    return ", ".join("%d" % x for x in h)


@reg("grid_lengths_all", "fa_ceiling [context lengths]")
def _(S):
    L = sorted(S("fa_ceiling").L.unique())
    return "%dK to %dK" % (L[0] // 1024, L[-1] // 1024)


@reg("grid_length_max", "fa_ceiling [longest context length]")
def _(S):
    return "%dK" % (S("fa_ceiling").L.max() // 1024)


@reg("grid_lengths_q7", "fa_ceiling [Qwen2.5-7B lengths other than 8K]")
def _(S):
    L = ["%dK" % (x // 1024) for x in q7_lengths(S) if x != 8192]
    return ", ".join(L[:-1]) + ", and " + L[-1] if len(L) > 2 else " and ".join(L)


@reg("grid_lengths_q7_range", "fa_ceiling [shortest and longest length of Qwen2.5-7B]")
def _(S):
    L = q7_lengths(S)
    return "%dK to %dK" % (L[0] // 1024, L[-1] // 1024)


@reg("grid_length_q7_max", "fa_ceiling [longest length of Qwen2.5-7B]")
def _(S):
    return "%dK" % (q7_lengths(S)[-1] // 1024)


@reg("grid_lengths_long", "fa_ceiling [long-context variant lengths]")
def _(S):
    t = S("fa_ceiling")
    return ", ".join("%dK" % (x // 1024) for x in sorted(t[t.model == M1].L.unique()))


@reg("grid_lengths_multiturn", "drift_summary [lengths of the multi-turn traces]")
def _(S):
    return join_and(["%dK" % (x // 1024) for x in sorted(S("drift_summary").L.unique())])


@reg("grid_workloads_8k", "fa_ceiling [workloads per model at 8K]")
def _(S):
    t = S("fa_ceiling")
    n = t[(t.L == 8192) & t.model.isin(main_models(S))].groupby("model").kind.nunique()
    return word(n.min()) if n.min() == n.max() else "%d--%d" % (n.min(), n.max())


@reg("len_workloads_count", "fa_ceiling [workloads of Qwen2.5-7B at the lengths other than 8K]")
def _(S):
    t = S("fa_ceiling")
    return word(t[(t.model == Q7) & (t.L != 8192)].kind.nunique())


@reg("grid_budgets_by_length", "fa_ceiling [budgets per context length]")
def _(S):
    t = S("fa_ceiling")
    g = t.groupby("L").budget_k.agg(["min", "max"])
    parts, cur = [], None
    for L, r in g.iterrows():
        key = (r["min"], r["max"])
        if cur and cur[0] == key:
            cur[1].append(L)
        else:
            cur = [key, [L]]
            parts.append(cur)
    out = ["%d to %d at %s tokens" % (k[0], k[1], " and ".join("%dK" % (x // 1024) for x in Ls)) for k, Ls in parts]
    return ", ".join(out[:-1]) + ", and " + out[-1] if len(out) > 2 else " and ".join(out)


@reg("grid_budget_max_long", "fa_ceiling [largest budget at the longest length]")
def _(S):
    t = S("fa_ceiling")
    return "%d" % t[t.L == t.L.max()].budget_k.max()


@reg("grid_traces", "f0_invariance [traces with intrinsic results]")
def _(S):
    return "%d" % len(S("f0_invariance"))


@reg("grid_cells", "fa_ceiling [evaluated cells, sum over traces and budgets]")
def _(S):
    return "%d" % S("fa_ceiling").n.sum()


@reg("grid_main_traces", "f5_acrosshead [8K, k=64, traces of the base models]")
def _(S):
    t = S("f5_acrosshead")
    return "%d" % len(t[(t.L == 8192) & (t.budget_k == 64) & t.model.isin(main_models(S))])


@reg("zoo_configurations", "fc_costquality, fc_compressed_grid [primitive configurations]")
def _(S):
    p = set(S("fc_costquality").primitive) | set(S("fc_compressed_grid").primitive)
    return word(len(p))


@reg("zoo_families", "fc_costquality, fc_compressed_grid [primitive families]")
def _(S):
    p = set(S("fc_costquality").primitive) | set(S("fc_compressed_grid").primitive)
    fams = set()
    for x in p:
        for pre, f in FAMILY_OF:
            if x.startswith(pre):
                if f not in ("ivfpq", "hnswsq"):
                    fams.add(f)
                break
    return word(len(fams))


@reg("zoo_composites", "fc_compressed_grid [configurations that combine pruning with compression]")
def _(S):
    return word(S("fc_compressed_grid").primitive.nunique())


@reg("rules_count", "fg_methods [published rules]")
def _(S):
    return word(len(set(S("fg_methods").method) - {"oracle"}))


@reg("ceiling_models_k64", "fa_ceiling [8K, k=64, mean over workloads per model]")
def _(S):
    return srng(model_ceiling(S))


@reg("running_conc_mass", "running_example [concentrated]")
def _(S):
    return "%.10g" % running(S, "concentrated").mass_top_k


@reg("running_conc_ceiling", "running_example [concentrated]")
def _(S):
    return "%.10g" % running(S, "concentrated").ceiling


@reg("running_diff_mass", "running_example [diffuse]")
def _(S):
    return "%.10g" % running(S, "diffuse").mass_top_k


@reg("running_diff_ceiling", "running_example [diffuse]")
def _(S):
    return "%.10g" % running(S, "diffuse").ceiling


@reg("running_diff_outside", "running_example [diffuse, mass outside the top 64 and F, nearest simple fraction]")
def _(S):
    return frac(1 - running(S, "diffuse").mass_top_k)


@reg("running_ratio", "running_example [diffuse ceiling / concentrated ceiling, nearest hundred]")
def _(S):
    r = running(S, "diffuse").ceiling / running(S, "concentrated").ceiling
    return "about a hundred" if 50 <= r < 150 else "%.10g" % r


@reg("subceiling_primitives", "subceiling_summary [primitives]")
def _(S):
    return "%.10g%%" % (100 * S("subceiling_summary").set_index("population").loc["primitives", "frac_below"])


@reg("subceiling_rules", "subceiling_summary [rules]")
def _(S):
    return "%.10g%%" % (100 * S("subceiling_summary").set_index("population").loc["rules", "frac_below"])


@reg("capture_median_dev", "capture_validation [median over the traces of the largest deviation]")
def _(S):
    return "%.3e" % S("capture_validation").max_dev.median()


@reg("capture_max_dev_all", "capture_validation [largest deviation over all traces]")
def _(S):
    return "%.3e" % S("capture_validation").max_dev.max()


@reg("oracle_identity", "oracle_identity [all traces]")
def _(S):
    return "%.3e" % S("oracle_identity").dev.max()


@reg("ceiling_q7_k64", "fa_ceiling [7B/8K, k=64]")
def _(S):
    return srng(fa(S).ceiling_mean)


@reg("ceiling_q7_vs_pq_gap", "fa_ceiling, fc_costquality [7B/8K, k=64, mean ceiling / PQ gap]")
def _(S):
    c = fc7(S, k=64).loc["pq_M8_b8", "err"]
    ce = fa(S).ceiling_mean.mean()
    return "about %s times" % word(round(ce / (c - ce)))


@reg("budget_frac_k256", "k/m at 8K")
def _(S):
    return "%.10g%%" % (100 * 256 / 8192)


def variants(S, k=64):
    t = S("fc_ceiling_variants")
    return t[t.k == k]


@reg("ceiling_outside_f", "fc_ceiling_variants [7B/8K, k=64, 1 - mean ceiling of an oracle outside F / mean ceiling]")
def _(S):
    v = variants(S)
    return "%.10g%%" % (100 * (1 - v.ceil_outF.mean() / v.ceil_head.mean()))


@reg("ceiling_per_group", "fc_ceiling_variants [7B/8K, k=64, mean ceiling of one set per KV group / mean ceiling - 1]")
def _(S):
    v = variants(S)
    return frac(v.ceil_group.mean() / v.ceil_head.mean() - 1)


@reg("ceiling_first_layer_highest", "fc_ceiling_variants [7B/8K, k=64, layer with the highest mean ceiling]")
def _(S):
    v = variants(S).groupby("layer").ceil_head.mean()
    return "highest" if v.idxmax() == v.index.min() else "layer %d is highest" % v.idxmax()


@reg("ceiling_without_first_layer", "fc_ceiling_variants [7B/8K, k=64, mean ceiling with and without the first layer]")
def _(S):
    v = variants(S)
    return "%.10g to %.10g" % (v.ceil_head.mean(), v[v.layer > v.layer.min()].ceil_head.mean())


@reg("ceiling_cell_median", "fc_ceiling_variants [7B/8K, k=64, median ceiling over cells]")
def _(S):
    return "%.10g" % variants(S).ceil_head.median()


@reg("ceiling_q7_split", "fa_ceiling [7B/8K, k=64, diffuse / concentrated half, range over workloads]")
def _(S):
    r = fa(S).ratio
    return words_range(r.min(), r.max()) + " times"


@reg("ceiling_q7_heads_02", "fa_headfrac [7B/8K, k=64]")
def _(S):
    h = S("fa_headfrac")
    v = h[(h.model == Q7) & (h.L == 8192) & (h.budget_k == 64)].frac_gt_02.iloc[0]
    return "more than half" if v > 0.5 else "%.10g" % v


@reg("ceiling_growth_k64", "fa_ceiling [Qwen2.5-7B, k=64, longest / shortest length - 1, three workloads, nearest simple fraction]")
def _(S):
    L = q7_lengths(S)
    g = [fa_all(S, Q7, L[-1], w)[64] / fa_all(S, Q7, L[0], w)[64] - 1 for w in LEN3]
    return "about %s to %s" % (frac(min(g)), frac(max(g)))


@reg("budget_frac_len", "k/m in the length study [k=64 at the shortest length of Qwen2.5-7B]")
def _(S):
    return "%.10g%%" % (100 * 64 / q7_lengths(S)[0])


@reg("ceiling_frac_decreases", "fa_ceiling [Qwen2.5-7B, k/m=1.6%: 4K k=64 vs 32K k=512, three workloads]")
def _(S):
    n = sum(fa(S, Q7, 32768, 512).set_index("kind").ceiling_mean[w] < fa(S, Q7, 4096, 64).set_index("kind").ceiling_mean[w]
            for w in LEN3)
    return "all three" if n == 3 else "%d of 3" % n


@reg("len_fold", "fa_ceiling [longest / shortest length of Qwen2.5-7B]")
def _(S):
    L = q7_lengths(S)
    return word(L[-1] // L[0]) + "fold"


def budget_factors(S):
    out = []
    for w in LEN3:
        a4 = fa_all(S, Q7, 4096, w)
        a32 = fa_all(S, Q7, 32768, w)
        y, x = a4.values[::-1], np.log2(a4.index.values.astype(float))[::-1]
        for k32, c in a32.items():
            if y.min() <= c <= y.max():
                out.append(k32 / 2 ** np.interp(c, y, x))
    return pd.Series(out)


@reg("budget_factor", "fa_ceiling [Qwen2.5-7B, three workloads: for each 32K budget, 32K budget / 4K budget with the same ceiling, log2-linear interpolation]")
def _(S):
    f = budget_factors(S)
    return "%.10g to %.10g" % (f.min(), f.max())


@reg("predict_auc_min_model", "fa_ceiling [smallest per-model mean AUC]")
def _(S):
    t = S("fa_ceiling")
    t = t[t.model.isin(main_models(S)) & (t.L == 8192) & (t.budget_k == 64)]
    return "%.10g" % t.groupby("model").oos_auc.mean().min()


@reg("cross_workload_auc_min", "fg_cross_workload_auc [8K, k=64, smallest per-model mean over ordered workload pairs]")
def _(S):
    return "%.10g" % S("fg_cross_workload_auc").cross_auc_mean.min()


@reg("value_greedy_p90", "value_oracle_summary [all budgets, 90th percentile]")
def _(S):
    v = S("value_oracle_summary")
    p = v[v.budget_k == 0].recov_p90.iloc[0]
    return "more than half" if p > 0.5 else "%.10g" % p


def _hc(S, src, col):
    t = S("fh_high_ceiling")
    return t[t.source == src][col].iloc[0]


@reg("high_ceiling_mass_third", "fh_high_ceiling [intrinsic, 8K, k=64, cells with ceiling > 0.9, mean mass]")
def _(S):
    v = _hc(S, "intrinsic", "mass_topk")
    return "less than a third" if v < 1 / 3 else "%.10g" % v


@reg("high_ceiling_oracle", "fh_high_ceiling [value-aware sample, k=64, cells with ceiling > 0.9, mean oracle error]")
def _(S):
    return "%.10g" % _hc(S, "value_oracle", "ceiling_mean")


@reg("high_ceiling_greedy", "fh_high_ceiling [value-aware sample, k=64, cells with ceiling > 0.9, mean greedy error]")
def _(S):
    return "%.10g" % _hc(S, "value_oracle", "greedy_mean")


@reg("metric_recall09_spread", "recall_band_spread [cells with recall 0.88-0.92]")
def _(S):
    r = S("recall_band_spread").set_index("level").loc["cell"]
    return ("almost zero to above %s" % word(int(r.hi))) if r.lo < 0.01 else "%.10g to %.10g" % (r.lo, r.hi)


@reg("metric_q7_rho_recall", "f5_acrosshead [7B/8K, k=64]")
def _(S):
    t = S("f5_acrosshead")
    q = t[(t.model == Q7) & (t.L == 8192) & (t.budget_k == 64)]
    return srng(q.rho_err_recall.abs())


@reg("metric_q7_rho_mass", "f5_acrosshead [7B/8K, k=64]")
def _(S):
    t = S("f5_acrosshead")
    q = t[(t.model == Q7) & (t.L == 8192) & (t.budget_k == 64)]
    return srng(q.rho_err_mass.abs())


def within(S):
    t = S("fb_withincell")
    return t[(t.model == Q7) & (t.L == 8192)]


@reg("metric_within_mass", "fb_withincell [7B/8K, mean per budget]")
def _(S):
    return srng(within(S).groupby("budget_k").within_rho_mass.mean())


@reg("metric_within_recall", "fb_withincell [7B/8K, mean per budget]")
def _(S):
    return srng(within(S).groupby("budget_k").within_rho_recall.mean())


@reg("metric_within_win", "fb_withincell [7B/8K, share of cells where mass recall ranks the methods better, in fifths]")
def _(S):
    t = within(S)
    return "about %s of five" % word(round(5 * (t.mass_win_frac * t.n_cells).sum() / t.n_cells.sum()))


def frontier(S, k):
    g = fc7(S, k=k)
    c = g.loc[[p for p in g.index if not p.startswith(("lsh", "ivf", "hnsw"))]].sort_values("bytes")
    best, out = np.inf, []
    for p, r in c.iterrows():
        if r.err < best:
            out.append(p)
            best = r.err
    return out


@reg("zoo_frontier", "fc_costquality [7B/8K, k=64, codecs on the error-bytes frontier]")
def _(S):
    return ", ".join(CODEC_NAME.get(p, p) for p in frontier(S, 64))


@reg("zoo_frontier_count", "fc_costquality [7B/8K, k=64, codecs on the error-bytes frontier]")
def _(S):
    return word(len(frontier(S, 64)))


@reg("zoo_frontier_first_bytes", "fc_costquality [7B/8K, k=64, bytes of the smallest codec on the frontier]")
def _(S):
    return "%.10g" % fc7(S, k=64).loc[frontier(S, 64)[0], "bytes"]


@reg("zoo_frontier_last_bytes", "fc_costquality [7B/8K, k=64, bytes of the largest codec on the frontier]")
def _(S):
    return "%.10g" % fc7(S, k=64).loc[frontier(S, 64)[-1], "bytes"]


@reg("zoo_frontier_every_budget", "fc_costquality [7B/8K, same codecs on the error-bytes frontier at every budget]")
def _(S):
    t = S("fc_costquality")
    ks = sorted(t[(t.model_tag == Q7) & (t.ctx_L == 8192)].budget_k.unique())
    ref = frontier(S, ks[0])
    for k in ks[1:]:
        if frontier(S, k) != ref:
            return "not at k=%d" % k
    return "every budget"


def q7_dev(S, prim, k=64):
    return abs(fc7(S, k=k).loc[prim, "err"] - fa(S, k=k).ceiling_mean.mean())


reg("zoo_int8_vs_ceiling_q7", "fc_costquality vs fa_ceiling [7B/8K, k=64, |int8 - ceiling|]")(lambda S: "%.10g" % q7_dev(S, "sq8"))
reg("zoo_int4_vs_ceiling_q7", "fc_costquality vs fa_ceiling [7B/8K, k=64, |int4 - ceiling|]")(lambda S: "%.10g" % q7_dev(S, "sq4"))


@reg("int4_half_bytes", "fc_costquality [7B/8K, int4 bytes / int8 bytes]")
def _(S):
    g = fc7(S, k=64)
    return frac(g.loc["sq4", "bytes"] / g.loc["sq8", "bytes"])


@reg("bf16_bytes", "fc_costquality [7B/8K, two bytes per dimension, dimensions = int8 code bytes]")
def _(S):
    return "%.10g" % (2 * fc7(S, k=64).loc["sq8", "bytes_code"])


@reg("rabitq4_vs_int4", "fr_rerank_sweep [7B/8K, no rerank, 4-bit RaBitQ vs int4 at every budget]")
def _(S):
    t = S("fr_rerank_sweep")
    t = t[t.param == 1].pivot(index="k", columns="method", values="err")
    return "higher" if (t.rabitq4 > t.sq4).all() else "not higher"


def _ratio_to_ceiling(S, prim, L=8192, k=64):
    fa_, fc_ = S("fa_ceiling"), S("fc_costquality")
    out = {}
    for m in sorted(fc_.model_tag.unique()):
        if m.endswith("-1M"):
            continue
        a = fa_[(fa_.model == m) & (fa_.L == L) & (fa_.budget_k == k)]
        c = fc_[(fc_.model_tag == m) & (fc_.ctx_L == L) & (fc_.budget_k == k) & (fc_.primitive == prim)].merge(
            a[["kind", "ceiling_mean"]], left_on="kind_tag", right_on="kind")
        out[m] = c.err.mean() / c.ceiling_mean.mean()
    return pd.Series(out)


def _codec_dev(S, prim):
    fa_, fc_ = S("fa_ceiling"), S("fc_costquality")
    ce = fa_.rename(columns={"model": "model_tag", "L": "ctx_L"}).groupby(["model_tag", "ctx_L", "budget_k"]).ceiling_mean.mean()
    e = fc_[fc_.primitive == prim].groupby(["model_tag", "ctx_L", "budget_k"]).err.mean()
    return (e - ce).abs().dropna()


@reg("pq_ceiling_models", "fc_costquality / fa_ceiling [PQ / ceiling, 8K, k=64, range over models]")
def _(S):
    return srng(_ratio_to_ceiling(S, "pq_M8_b8"))


@reg("codecs_within_ceiling_models", "fc_costquality vs fa_ceiling [8K, k=64, largest |int4 - ceiling| and |int8 - ceiling| over models]")
def _(S):
    return "%.10g" % max(_codec_dev(S, "sq4").xs((8192, 64), level=[1, 2]).max(),
                         _codec_dev(S, "sq8").xs((8192, 64), level=[1, 2]).max())


@reg("int8_within_ceiling_models", "fc_costquality vs fa_ceiling [8K, k=64, largest |int8 - ceiling| over models]")
def _(S):
    return "%.10g" % _codec_dev(S, "sq8").xs((8192, 64), level=[1, 2]).max()


@reg("int8_within_ceiling_max", "fc_costquality / fa_ceiling [largest |int8 - ceiling| over models, lengths, budgets]")
def _(S):
    return "%.10g" % _codec_dev(S, "sq8").max()


@reg("int8_best_codec", "fc_costquality [best codec per (model, length, budget)]")
def _(S):
    fc_ = S("fc_costquality")
    m = fc_[fc_.family_prim == "codec"].groupby(["model_tag", "ctx_L", "budget_k", "primitive"]).err.mean().reset_index()
    b = m.loc[m.groupby(["model_tag", "ctx_L", "budget_k"]).err.idxmin()]
    return "every combination" if (b.primitive == "sq8").all() else "%d of %d" % ((b.primitive == "sq8").sum(), len(b))


def _bytes(p):
    return lambda S: "%.10g" % fc7(S).loc[p, "bytes"]


for _k, _p in [("pq", "pq_M8_b8"), ("opq", "opq_M8_b8"), ("rabitq", "rabitq")]:
    reg("table_bytes_" + _k, "fc_costquality [7B/8K, k=128, %s]" % _p)(_bytes(_p))
for _k, (_a, _b) in [("rvq", ("rvq_M8_b4", "rvq_M4_b8")), ("sq", ("sq8", "sq4")), ("pca", ("pca_r16", "pca_r32"))]:
    reg("table_bytes_" + _k, "fc_costquality [7B/8K, k=128, %s / %s]" % (_a, _b))(
        (lambda a, b: lambda S: "%.10g / %.10g" % (fc7(S).loc[a, "bytes"], fc7(S).loc[b, "bytes"]))(_a, _b))
reg("table_bytes_composite", "fc_compressed [k=128, ivfpq / hnswsq]")(
    lambda S: "%.10g / %.10g" % (cx(S).loc["ivfpq_l64_p8_M8", "bytes"], cx(S).loc["hnswsq_M32_ef128", "bytes"]))
reg("table_comps_hnsw", "fc_costquality [7B/8K, k=128, measured]")(lambda S: "%.10g" % fc7(S).loc["hnsw_M32_ef128", "ndc"])
reg("table_comps_composite", "fc_compressed [k=128]")(
    lambda S: "%.10g" % max(cx(S).loc["ivfpq_l64_p8_M8", "ndc"], cx(S).loc["hnswsq_M32_ef128", "ndc"]))


@reg("table_comps_codecs", "fc_costquality [7B/8K, k=128, reads of every codec configuration]")
def _(S):
    return " / ".join("%.10g" % x for x in sorted(fc7(S).loc[CODEC_LIST, "ndc"].unique()))


@reg("table_comps_lsh", "fc_costquality [7B/8K, k=128, reads of LSH 128 and 256 bits]")
def _(S):
    return " / ".join("%.10g" % x for x in sorted(fc7(S).loc[["lsh_128", "lsh_256"], "ndc"].unique()))


@reg("table_bytes_lsh", "fc_costquality [7B/8K, k=128, LSH 128 / 256 bits, bytes minus the float32 key (4 x int8 code bytes) on the slower tier]")
def _(S):
    g = fc7(S)
    d = 4 * g.loc["sq8", "bytes_code"]
    return "%.10g / %.10g" % (g.loc["lsh_128", "bytes"] - d, g.loc["lsh_256", "bytes"] - d)


def isw(S, k=64):
    t = S("fr_index_sweep")
    return t[t.k == k]


def isw_row(S, method, param, k=128):
    t = isw(S, k)
    return t[(t.method == method) & (t.param == param)].iloc[0]


for _k, _m, _p in [("ivf", "ivf_l64", 8), ("hnsw", "hnsw_M32", 1), ("hnsw_aug", "hnsw_aug", 1),
                   ("ivf_sqrt", "ivf_sqrt", 64), ("ivfpq_rr", "ivfpq_rr_p32", 2), ("hnswsq_aug", "hnswsq_aug_rr", 2)]:
    reg("table_bytes_" + _k, "fr_index_sweep [7B/8K, %s, resident bytes]" % _m)(
        (lambda m, p: lambda S: "%.10g" % isw_row(S, m, p).bytes)(_m, _p))
    if _k != "hnsw":
        reg("table_comps_" + _k, "fr_index_sweep [7B/8K, k=128, %s at setting %d, full-precision reads]" % (_m, _p))(
            (lambda m, p: lambda S: "%.10g" % isw_row(S, m, p).fetched)(_m, _p))
reg("table_bytes_qag", "fr_index_sweep [7B/8K, RoarGraph on inner products / after the reduction, resident bytes]")(
    lambda S: "%.10g / %.10g" % (isw_row(S, "qag", 1).bytes, isw_row(S, "qag_aug", 1).bytes))
reg("table_comps_qag", "fr_index_sweep [7B/8K, k=128, RoarGraph on inner products / after the reduction, setting 1]")(
    lambda S: "%.10g / %.10g" % (isw_row(S, "qag", 1).fetched, isw_row(S, "qag_aug", 1).fetched))


def reach(S, method, th=REACH, k=64):
    t = isw(S, k)
    x = t[(t.method == method) & (t.gap <= th)]
    return x.fetched.min() if len(x) else np.inf


def cfg_end(S, method, last, k=64):
    t = isw(S, k)
    return t[t.method == method].sort_values("param").iloc[-1 if last else 0]


def code_reach(S):
    return max(reach(S, "opq_M8_b8"), reach(S, "hnswsq_aug_rr"))


def key_index_reach(S):
    return min(reach(S, m) for m in KEY_INDEXES)


@reg("reads_pool4k", "fr_index_sweep [7B/8K, k=64, reads of a codec with a pool of 4k]")
def _(S):
    return "%.10g" % isw_row(S, "pq_M8_b8", 4, 64).fetched


@reg("opq_pool4k_reaches", "fr_index_sweep [7B/8K, k=64, OPQ with a pool of 4k, gap <= 0.001]")
def _(S):
    g = isw_row(S, "opq_M8_b8", 4, 64).gap
    return "reaches the ceiling" if g <= REACH else "%.10g above the ceiling" % g


@reg("pq_pool4k_gap", "fr_index_sweep [7B/8K, k=64, PQ with a pool of 4k, gap]")
def _(S):
    return "%.10g" % isw_row(S, "pq_M8_b8", 4, 64).gap


@reg("index_reads_factor", "fr_index_sweep [7B/8K, k=64, fewest reads with gap <= 0.001: indexes over the keys / OPQ and HNSW over int8 codes]")
def _(S):
    return "%.10g times" % (key_index_reach(S) / code_reach(S))


@reg("reads_codes_vs_index", "fr_index_sweep [7B/8K, k=64, fewest reads with gap <= 0.001: OPQ and HNSW over int8 codes / indexes over the keys]")
def _(S):
    return "%.10g" % (code_reach(S) / key_index_reach(S))


@reg("hnsw_ip_last_gap", "fr_index_sweep [7B/8K, k=64, HNSW on inner products at its largest search setting, gap]")
def _(S):
    return "%.10g" % cfg_end(S, "hnsw_M32", True).gap


@reg("hnsw_ip_last_reads", "fr_index_sweep [7B/8K, k=64, HNSW on inner products at its largest search setting, reads]")
def _(S):
    return "%.10g" % cfg_end(S, "hnsw_M32", True).fetched


@reg("hnsw_aug_first_gap", "fr_index_sweep [7B/8K, k=64, HNSW after the reduction at its smallest search setting, gap]")
def _(S):
    return "%.10g" % cfg_end(S, "hnsw_aug", False).gap


@reg("hnsw_aug_first_reads", "fr_index_sweep [7B/8K, k=64, HNSW after the reduction at its smallest search setting, reads]")
def _(S):
    return "%.10g" % cfg_end(S, "hnsw_aug", False).fetched


@reg("qag_aug_reach_reads", "fr_index_sweep [7B/8K, k=64, RoarGraph after the reduction, fewest reads with gap <= 0.001]")
def _(S):
    return "%.10g" % reach(S, "qag_aug")


@reg("ivf_half_lists", "fr_index_sweep [7B/8K, k=64, fewest probed lists of IVF-64 with gap <= 0.004 / 64; IVF with 4 sqrt(m) lists also within 0.004]")
def _(S):
    t = isw(S)
    p = t[(t.method == "ivf_l64") & (t.gap <= CLOSE)].param.min()
    q = t[(t.method == "ivf_sqrt") & (t.gap <= CLOSE)]
    return frac(p / 64) if len(q) else "IVF with 4 sqrt(m) lists does not come within %g" % CLOSE


@reg("hnswsq_aug_reach_reads", "fr_index_sweep [7B/8K, k=64, HNSW over int8 codes after the reduction, fewest reads with gap <= 0.001]")
def _(S):
    return "%.10g" % reach(S, "hnswsq_aug_rr")


@reg("hnswsq_aug_scored", "fr_index_sweep [7B/8K, k=64, HNSW over int8 codes, codes scored / keys at the fewest reads with gap <= 0.001]")
def _(S):
    t = isw(S)
    r = t[(t.method == "hnswsq_aug_rr") & (t.fetched == reach(S, "hnswsq_aug_rr"))].iloc[0]
    m = t[t.method == "sq8"].scanned.max()
    return frac(r.scanned / m)


@reg("hnsw_links_bytes", "fr_index_sweep [7B/8K, HNSW after the reduction, resident bytes of the graph links]")
def _(S):
    return "%.10g" % isw_row(S, "hnsw_aug", 1, 64).bytes


@reg("ivfpq_hnswsq_gap", "fc_compressed [7B/8K, k=64, IVFPQ and HNSWSQ, error - ceiling]")
def _(S):
    c = cx(S, 64).loc[["ivfpq_l64_p8_M8", "hnswsq_M32_ef128"]]
    g = c.err - c.ceiling
    return "%.10g to %.10g" % (g.min(), g.max())


@reg("lsh_pool8k_gap", "fr_index_sweep [7B/8K, k=64, LSH 256 bits with a pool of 8k, gap]")
def _(S):
    return "%.10g" % isw_row(S, "lsh_256", 8, 64).gap


def vibe(S):
    return S.files("vibe/vibe__*.csv")


def vibe_recall_at(S, method, share):
    out = []
    for _, s in vibe(S)[vibe(S).method == method].groupby("dataset"):
        s = s.assign(scored_share=s.scored / s.n).sort_values("scored_share")
        out.append(np.interp(share, s.scored_share, s.recall))
    return min(out)


@reg("vibe_datasets", "vibe [attention datasets]")
def _(S):
    return word(vibe(S).dataset.nunique())


@reg("vibe_keys", "vibe [keys per head of each dataset, thousands]")
def _(S):
    return " and ".join("%dK" % round(n / 1000) for n in sorted(vibe(S).n.unique()))


@reg("vibe_max_keys", "vibe [keys per head of the largest dataset, thousands]")
def _(S):
    return "%dK" % round(vibe(S).n.max() / 1000)


@reg("vibe_hnsw_ip_recall", "vibe [HNSW on inner products, largest recall@100 over datasets and search settings]")
def _(S):
    v = vibe(S)
    return "%.10g" % v[v.method == "hnsw_ip"].recall.max()


@reg("vibe_hnsw_eucl_recall", "vibe [HNSW after the reduction, recall@100 at 5% of the keys scored, interpolated, smaller dataset value]")
def _(S):
    return "%.10g%%" % (100 * vibe_recall_at(S, "hnsw_eucl", 0.05))


@reg("vibe_roar_eucl_recall", "vibe [RoarGraph after the reduction, recall@100 at 2.5% of the keys scored, interpolated, smaller dataset value]")
def _(S):
    return "%.10g%%" % (100 * vibe_recall_at(S, "roargraph_eucl", 0.025))


@reg("wall_m_max", "msweep_summary [32K sweep, largest m]")
def _(S):
    t = S("msweep_summary")
    return "%dK" % round(t[t.source == "msweep_wallclock"].m.max() / 1024)


@reg("wall_hnsw_aug_recall", "msweep_summary [32K sweep, configured HNSW after the reduction, recall@64 at the largest m]")
def _(S):
    return "%.10g%%" % (100 * sweep(S, "msweep_wallclock_cfg").loc["hnsw_aug_M32_ef144", "recall"])


@reg("wall_hnsw_aug_time", "msweep_summary [32K sweep, largest m, HNSW after the reduction / exact scan of both timing runs]")
def _(S):
    h = sweep(S, "msweep_wallclock_cfg").loc["hnsw_aug_M32_ef144", "search_us"]
    r = [h / sweep(S, s).loc["flat_exact", "search_us"] for s in ("msweep_wallclock", "msweep_wallclock_cfg")]
    return "a quarter to a third" if 1 / 4 <= min(r) and max(r) <= 1 / 3 else "%.10g to %.10g" % (min(r), max(r))


@reg("wall_build_range", "msweep_summary [32K sweep, largest m, build time of OPQ, both RVQ, HNSW]")
def _(S):
    b = sweep(S, "msweep_wallclock").build_s[["opq_M8_b8", "rvq_M4_b8", "rvq_M8_b4", "hnsw_M32_ef128"]]
    return "%.10g to %.10g s" % (b.min(), b.max())


@reg("wall_build_ms", "msweep_summary [32K sweep, largest m, build time of int8, int4, IVF, LSH below 1 s]")
def _(S):
    b = sweep(S, "msweep_wallclock").build_s[["sq8", "sq4", "ivf_l64_p8", "lsh_128", "lsh_256"]]
    return "milliseconds" if b.max() < 1 else "%.10g s" % b.max()


def drift(S, L, codec):
    d = S("drift_summary")
    return d[(d.L == L) & (d.codec == codec)].iloc[0]


@reg("drift_ivf_largest", "drift_summary [8K, codec with the largest mean staleness penalty]")
def _(S):
    d = S("drift_summary")
    d = d[d.L == 8192].set_index("codec").mean_tax
    return "largest" if d.idxmax() == "ivf" else "%s is largest" % d.idxmax()


@reg("drift_ivf_late", "drift_summary [IVF, 8K, largest error of the stale primitive on the last turns]")
def _(S):
    return "%.10g" % drift(S, 8192, "ivf").stale_late_max


@reg("drift_ivf_lsh", "drift_summary [8K, last turns: largest IVF error within 0.01 of the LSH range]")
def _(S):
    i, l = drift(S, 8192, "ivf").stale_late_max, drift(S, 8192, "lsh256")
    d = max(l.stale_late_min - i, i - l.stale_late_max, 0)
    return "about that of LSH" if d <= 0.01 else "%.10g from LSH" % d


@reg("drift_data_independent", "drift_summary [RaBitQ and LSH, all lengths]")
def _(S):
    d = S("drift_summary")
    v = d[d.codec.isin(["rabitq", "lsh256"])].max_tax.abs().max()
    return "zero" if v == 0 else "%g" % v


@reg("drift_sq", "drift_summary [int8, all lengths, largest |penalty| below 0.001]")
def _(S):
    d = S("drift_summary")
    v = d[d.codec == "sq8"].max_tax.abs().max()
    return "negligible" if v < 0.001 else "%.10g" % v


for _v in ("sq4_dim", "sq4_dim_sx", "sq4_dim_fx", "tok4", "tok4_fx", "sq8_dim"):
    def _mk(v):
        def ref(S):
            t = S("fv_value_table")
            return "%.10g" % t[t.variant == v].ref_increment.iloc[0]

        def span(S):
            t = S("fv_value_table").set_index("variant").loc[v]
            return rng(t["min"], t["max"])

        def below(S):
            t = S("fv_value_table").set_index("variant").loc[v]
            return "%d of %d" % (t.below_pq_gap, t.models)
        reg("value_table_%s_ref" % v, "fv_value_table [%s, Qwen2.5-7B, 8K, k=64]" % v)(ref)
        reg("value_table_%s_range" % v, "fv_value_table [%s, 8K, k=64, range over models]" % v)(span)
        reg("value_table_%s_below" % v, "fv_value_table [%s, models below the PQ key gap]" % v)(below)
    _mk(_v)


def fv8(S):
    v = S("fv_valuequant")
    return v[(v.ctx_L == 8192) & (v.budget_k == 64) & ~v.model.str.endswith("-1M")].set_index("model")


def pq_gap_models(S):
    return pd.Series({m: fc7(S, k=64, m=m).loc["pq_M8_b8", "err"] - fa(S, m).ceiling_mean.mean() for m in main_models(S)})


@reg("value_naive_over_pq_count", "fv_valuequant, fc_costquality [8K, k=64, models where int4 per dimension exceeds the PQ gap]")
def _(S):
    r = (fv8(S).inc_sq4_dim / pq_gap_models(S)).dropna()
    return "%s of the %s" % (word((r > 1).sum()), word(len(r)))


@reg("ladder_forced_mass", "fv_valuequant [8K, k=64, mass of the forced tokens per model, in fifths]")
def _(S):
    v = fv8(S).mass_forced
    names = {1: "one fifth", 2: "two fifths", 3: "three fifths", 4: "four fifths"}
    lo, hi = int(round(5 * v.min())), int(round(5 * v.max()))
    return "%s to %s" % (names.get(lo, "%.2f" % v.min()), names.get(hi, "%.2f" % v.max()))


@reg("value_forced_exact_below", "fv_valuequant, fc_costquality [8K, k=64, models where int4 per dimension with exact forced tokens is below the PQ gap]")
def _(S):
    return word((fv8(S).inc_sq4_dim_fx < pq_gap_models(S)).sum())


@reg("value_forced_not_sufficient", "fv_valuequant, fc_costquality [8K, k=64, models where exact forced tokens leave more than the PQ gap]")
def _(S):
    return word((fv8(S).inc_sq4_dim_fx >= pq_gap_models(S)).sum())


@reg("value_careful_below", "fv_valuequant, fc_costquality [8K, k=64, per-token int4 with exact forced tokens below the PQ gap]")
def _(S):
    b = fv8(S).inc_tok4_fx < pq_gap_models(S)
    return "every model" if b.all() else "%d of %d" % (b.sum(), len(b))


@reg("value_int8_every_model", "fv_valuequant, fc_costquality [8K, k=64, int8 per dimension below the PQ gap]")
def _(S):
    b = fv8(S).inc_sq8_dim < pq_gap_models(S)
    return "every model" if b.all() else "%d of %d" % (b.sum(), len(b))


@reg("value_least_forced_model", "fv_valuequant [8K, k=64, model with the least forced mass]")
def _(S):
    return SHORT.get(fv8(S).mass_forced.idxmin())


@reg("ladder_iota_share", "fd_interaction [POOLED]")
def _(S):
    t = S("fd_interaction")
    return "%.10g%%" % (100 * t[t.model_tag == "POOLED"].iota_frac_of_joint.iloc[0])


@reg("ladder_iota_sign", "fd_interaction [POOLED, mean interaction]")
def _(S):
    t = S("fd_interaction")
    return "negative" if t[t.model_tag == "POOLED"].mean_iota.iloc[0] < 0 else "not negative"


@reg("rules_q7_ratio_min", "fg_methods [7B/8K, k=64, all rules]")
def _(S):
    return "%.10g" % fg7(S).gap_over_oracle.min()


@reg("rules_pq_rule_cells", "fg_rule_cell_ratios [7B/8K, k=64, PQ on the rule cells, mean over the eight workloads]")
def _(S):
    t = S("fg_rule_cell_ratios")
    return "%.10g" % t[(t.method == "pq_M8_b8") & (t.kind == "MEAN")].ratio.iloc[0]


@reg("rules_q7_best_count", "fg_methods [7B/8K, k=64, workloads on which H2O and on which SnapKV is the best rule]")
def _(S):
    q = fg7(S)
    lead = q.loc[q.groupby("kind_tag").gap_over_oracle.idxmin()].method.value_counts()
    a, b = lead.get("h2o", 0), lead.get("snapkv", 0)
    return word(a) if a == b else "%s and %s" % (word(a), word(b))


@reg("rules_q7_h2o_snapkv_close", "fg_methods [7B/8K, k=64, workloads where the H2O and SnapKV ratios differ by at most 0.1]")
def _(S):
    q = fg7(S).pivot(index="kind_tag", columns="method", values="gap_over_oracle")
    d = (q.h2o - q.snapkv).abs()
    return "all %s" % word(len(d)) if (d <= 0.1).all() else "%d of %d" % ((d <= 0.1).sum(), len(d))


@reg("quest_page_share", "Quest page / budget [16-token pages, k=64]")
def _(S):
    return frac(QUEST_PAGE / 64)


@reg("rules_q7_streaming_last", "fg_methods [7B/8K, k=64, weakest rule per workload]")
def _(S):
    q = fg7(S)
    worst = q.loc[q.groupby("kind_tag").gap_over_oracle.idxmax()]
    return "every workload" if (worst.method == "streamingllm").all() else "%d of %d" % (
        (worst.method == "streamingllm").sum(), len(worst))


@reg("rules_conc_min_ratio", "fg_models [8K, k=64, concentrated half, smallest ratio of the five rules over the base models]")
def _(S):
    m = S("fg_models")
    m = m[(m.L == 8192) & m.model.isin(main_models(S))]
    return "%.10g" % np.minimum(m.conc4_min, m.conc_stream).min()


@reg("rules_best_mistral_granite", "fg_models_gap [Mistral-7B, Granite-4.2-8B]")
def _(S):
    g = S("fg_models_gap")
    return srng(g[g.model.isin([MIS, GRAN])].ratio)


@reg("rules_highest_ceiling", "fa_ceiling [8K, k=64, the two models with the highest mean ceiling]")
def _(S):
    c = model_ceiling(S).sort_values(ascending=False)
    return " and ".join(PROSE.get(m, m) for m in c.index[:2])


@reg("rules_best_others", "fg_models_gap [best-rule ratio, models other than Mistral-7B and Granite-4.2-8B]")
def _(S):
    g = S("fg_models_gap")
    return srng(g[~g.model.isin([MIS, GRAN])].ratio)


@reg("rules_best_max_model", "fg_models_gap [model with the highest best-rule ratio]")
def _(S):
    g = S("fg_models_gap").set_index("model").ratio
    return SHORT.get(g.idxmax(), g.idxmax())


@reg("rules_best_abs_err", "fg_models_gap [mean error of the best rule, all models]")
def _(S):
    b = S("fg_models_gap").best4
    return "%.10g and %.10g" % (b.min(), b.max())


@reg("rules_estimation_share_qwen", "fg_models_gap [1 - 1/ratio, Qwen and SmolLM2 models, nearest simple fraction]")
def _(S):
    g = S("fg_models_gap")
    g = g[g.model.map(lambda m: FAMILY.get(m, m)).isin(["Qwen2.5", "Qwen1.5", "Qwen3", "Qwen3.5", "SmolLM2"])]
    s = 1 - 1 / g.ratio
    lo, hi = frac(s.min()), frac(s.max())
    return "%s to %s" % (re.sub(r"^a ", "one ", lo), hi)


@reg("rules_ceiling_share_mistral_granite", "fg_models_gap [1/ratio, Mistral-7B and Granite-4.2-8B]")
def _(S):
    g = S("fg_models_gap")
    s = 1 / g[g.model.isin([MIS, GRAN])].ratio
    return "almost nine tenths" if s.between(0.85, 0.9).all() else srng(s, "%.10g")


def adakv_snapkv(S):
    g = S("fg_methods")
    return g[(g.ctx_L == 8192) & g.model_tag.isin(main_models(S)) & g.method.isin(["adakv", "snapkv"])]


@reg("adakv_vs_snapkv", "fg_methods [8K, mean error of Ada-KV / SnapKV - 1, per budget, range]")
def _(S):
    p = adakv_snapkv(S).groupby(["budget_k", "method"]).err.mean().unstack()
    return srng(100 * (p.adakv / p.snapkv - 1)) + "%"


@reg("adakv_lower_share", "fg_methods [8K, (model, workload) where Ada-KV has the lower mean error]")
def _(S):
    p = adakv_snapkv(S).groupby(["model_tag", "kind_tag", "method"]).err.mean().unstack()
    v = (p.adakv < p.snapkv).mean()
    return "fewer than one third" if v < 1 / 3 else "%.10g" % v


@reg("adakv_budget_floor", "kvmethods__*.csv [Ada-KV, every per-head budget at least floor(0.2k)]")
def _(S):
    k = S.files("kvmethods__*.csv", ["method", "budget_k", "n_cand"])
    a = k[k.method == "adakv"]
    return "every head" if (a.n_cand >= np.floor(0.2 * a.budget_k)).all() else "not every head"


@reg("e2e_configs", "fe_e2e [model and length configurations of the decoding loop]")
def _(S):
    return word(S("fe_e2e").groupby(["model_tag", "ctx_L"]).ngroups)


@reg("e2e_workloads_q7", "fe_e2e [7B/8K, workloads]")
def _(S):
    return word(e2e(S).kind.nunique())


@reg("e2e_examples_q7", "fe_e2e [7B/8K, examples per workload]")
def _(S):
    return "%d" % e2e(S).n.max()


@reg("e2e_methods", "fe_e2e [7B/8K, methods other than full attention]")
def _(S):
    return word(len(set(e2e(S).method) - {"full"}))


@reg("e2e_method_mix", "fe_e2e [7B/8K, methods in the decoding loop by kind]")
def _(S):
    m = set(e2e(S).method) - {"full"}
    ix = [p for p in INDEX_LIST if p in m]
    names = join_and([INDEX_NAME.get(p, p) for p in ix])
    grid = " as configured in the full grid" if ix else ""
    return "the oracle, %s codecs, %s%s, and the %s published rules" % (
        word(len(m & set(CODEC_LIST))), names, grid, word(len(m & set(RULES))))


@reg("e2e_index_count", "fe_e2e [7B/8K, indexes in the decoding loop]")
def _(S):
    return word(len(set(e2e(S).method) & set(INDEX_LIST)))


def e2e_grid(S, pairs):
    fe = S("fe_e2e")
    out = set()
    for m, L in pairs:
        d = fe[(fe.model_tag == m) & (fe.ctx_L == L)]
        out.add("%s workloads with %d examples each" % (word(d.kind.nunique()), d.n.max()))
    return " / ".join(sorted(out))


reg("e2e_grid_large", "fe_e2e [7B/8K and Mistral-7B/8K]")(lambda S: e2e_grid(S, [(Q7, 8192), (MIS, 8192)]))
reg("e2e_grid_small", "fe_e2e [14B/8K and 7B/32K]")(lambda S: e2e_grid(S, [(Q14, 8192), (Q7, 32768)]))


@reg("e2e_calib_pairs_q7", "fe_calibration [7B/8K, method-budget pairs]")
def _(S):
    return "%d" % calib_rho(S, Q7, 8192)[1]


@reg("e2e_calib_rho_q7", "fe_calibration, fg_methods, fc_costquality [7B/8K]")
def _(S):
    return "%.10g" % calib_rho(S, Q7, 8192)[0]


@reg("e2e_calib_rho_budget_min", "fe_calibration, fg_methods, fc_costquality [7B/8K, smallest Spearman within one budget]")
def _(S):
    p = calib_pairs(S, Q7, 8192)
    return "%.10g" % min(spearmanr(s.err, s["drop"]).statistic for _, s in p.groupby("budget_k"))


@reg("e2e_calib_rho_32k", "fe_calibration, fg_methods, fc_costquality [7B/32K]")
def _(S):
    return "%.10g" % calib_rho(S, Q7, 32768)[0]


@reg("e2e_calib_rho_14b", "fe_calibration, fg_methods, fc_costquality [14B/8K]")
def _(S):
    return "%.10g" % calib_rho(S, Q14, 8192)[0]


@reg("e2e_calib_rho_mistral", "fe_calibration, fg_methods, fc_costquality [Mistral-7B/8K]")
def _(S):
    return "%.10g" % calib_rho(S, MIS, 8192)[0]


def mistral_calib(S, k=64):
    cal, fg, fc = S("fe_calibration"), S("fg_methods"), S("fc_costquality")
    sub = cal[(cal.model_tag == MIS) & (cal.ctx_L == 8192) & (cal.budget_k == k)]
    shared = sorted(set(sub.kind) & set(fg[(fg.model_tag == MIS) & (fg.ctx_L == 8192)].kind_tag))
    drop = sub[sub.kind.isin(shared)].groupby("method").em_drop.mean()
    err = {}
    for m in drop.index:
        if m in RULES or m == "oracle":
            d = fg[(fg.model_tag == MIS) & (fg.ctx_L == 8192) & (fg.budget_k == k) & (fg.method == m) & fg.kind_tag.isin(shared)]
        else:
            d = fc[(fc.model_tag == MIS) & (fc.ctx_L == 8192) & (fc.budget_k == k) & (fc.primitive == m) & fc.kind_tag.isin(shared)]
        err[m] = d.err.mean()
    return pd.Series(err), drop


MIS_PRIMS = ["pq_M8_b8", "pca_r32", "rabitq", "ivf_l64_p8", "hnsw_M32_ef128"]


@reg("e2e_mistral_prims_vs_rules", "fe_calibration, fg_methods, fc_costquality [Mistral-7B, k=64, shared workloads: PQ, PCA, RaBitQ, IVF, HNSW vs H2O, SnapKV, Ada-KV, Quest]")
def _(S):
    e, _ = mistral_calib(S)
    return "higher" if e[MIS_PRIMS].min() > e[MAIN_RULES].max() else "not higher"


@reg("e2e_int8_oracle_maxdiff", "fe_e2e_pooled [7B/8K, |int8 - oracle| over budgets]")
def _(S):
    p = pooled(S)
    a = p[p.method == "sq8"].set_index("budget_k").em
    b = p[p.method == "oracle"].set_index("budget_k").em
    return "%.10g" % (a - b).abs().max()


def in_oracle_ci(S, method, m=Q7, L=8192):
    p = pooled(S, m, L)
    o = p[p.method == "oracle"].set_index("budget_k")
    s = p[p.method == method].set_index("budget_k").em
    return {b: bool(o.loc[b, "em_lo"] <= s[b] <= o.loc[b, "em_hi"]) for b in s.index}


@reg("e2e_in_oracle_ci_k64", "fe_e2e_pooled [7B/8K, codecs and indexes in the loop inside the oracle interval at every budget from 64]")
def _(S):
    m = sorted(set(pooled(S).method) - {"full", "oracle"} - set(RULES))
    ok = [x for x in m if all(v for b, v in in_oracle_ci(S, x).items() if b >= 64)]
    return "every codec and index" if len(ok) == len(m) else join_and(ok)


@reg("rule_cells_em_rabitq", "fe_e2e_pooled [Qwen2.5-7B, 8K, k=64, RaBitQ]")
def _(S):
    return "%.10g" % pooled_em(S, "rabitq", 64)


@reg("rule_cells_em_rules", "fe_e2e_pooled [Qwen2.5-7B, 8K, k=64, H2O, SnapKV, Ada-KV, Quest]")
def _(S):
    p = pooled(S)
    return srng(p[(p.budget_k == 64) & p.method.isin(MAIN_RULES)].em)


@reg("e2e_best_rule_k64", "fe_e2e_pooled [7B/8K, k=64, best rule]")
def _(S):
    p = pooled(S)
    r = p[p.method.isin(RULES) & (p.budget_k == 64)].sort_values("em").iloc[-1]
    return RULE_NAME[r.method]


for _kind, _lab in [("needle", "needle"), ("multikey", "multi-key"), ("kvretrieve", "KV-retrieval"),
                    ("hotpotqa_long", "HotpotQA"), ("aggregation", "aggregation")]:
    reg("table_e2e_" + _kind, "fe_e2e [7B/8K, k=64, %s]" % _kind)(
        (lambda kd, lab: lambda S: " & ".join([lab] + [
            "%.10g" % (e2e(S)[(e2e(S).kind == kd) & (e2e(S).method == "full")].em.mean() if m == "full" else
                      e2e(S)[(e2e(S).kind == kd) & (e2e(S).method == m) & (e2e(S).budget_k == 64)].em.iloc[0])
            for m in E2E_TABLE]))(_kind, _lab))


@reg("e2e_aggregation_oracle_loss", "fe_e2e [7B/8K, k=64, aggregation: (full - oracle) / full]")
def _(S):
    d = e2e(S)
    d = d[d.kind == "aggregation"]
    f = d[d.method == "full"].em.mean()
    return "%.10g" % ((f - d[(d.method == "oracle") & (d.budget_k == 64)].em.iloc[0]) / f)


@reg("e2e_aggregation_int8_in_ci", "fe_e2e [7B/8K, k=64, aggregation: int8 vs the oracle interval]")
def _(S):
    d = e2e(S)
    d = d[(d.kind == "aggregation") & (d.budget_k == 64)].set_index("method")
    return "within" if d.loc["oracle", "em_lo"] <= d.loc["sq8", "em"] <= d.loc["oracle", "em_hi"] else "outside"


@reg("e2e_other_workloads", "fe_e2e [7B/8K, workloads other than aggregation]")
def _(S):
    return word(len(set(e2e(S).kind) - {"aggregation"}))


@reg("e2e_oracle_matches_full_other", "fe_e2e [7B/8K, k=64, oracle vs full on the workloads other than aggregation]")
def _(S):
    d = e2e(S)
    f = d[d.method == "full"].groupby("kind").em.mean()
    o = d[(d.method == "oracle") & (d.budget_k == 64)].set_index("kind").em
    k = [w for w in o.index if w != "aggregation"]
    return "matches" if all(abs(o[w] - f[w]) < 1e-9 for w in k) else "differs"


def rules_fail(S, m, L=8192, kind="kvretrieve", k=64):
    d = e2e(S, m, L)
    v = d[(d.kind == kind) & d.method.isin(RULES) & (d.budget_k == k)].em
    return "fails" if v.nunique() == 1 and v.max() == 0 and len(v) == len(RULES) else "%.10g" % v.max()


reg("e2e_q7_rules_kvretrieve", "fe_e2e [7B/8K, k=64, KV-retrieval, EM of every rule is zero]")(lambda S: rules_fail(S, Q7))
reg("e2e_14b_rules_kvretrieve", "fe_e2e [Qwen2.5-14B 8K, k=64, KV-retrieval, EM of every rule is zero]")(lambda S: rules_fail(S, Q14))


@reg("e2e_mistral_within_full", "fe_e2e_pooled [Mistral-7B 8K, oracle and int8 within 0.01 EM of full attention at every budget from 64]")
def _(S):
    p = pooled(S, MIS)
    d = (pooled_em(S, "full", 0, MIS) - p[p.method.isin(["oracle", "sq8"]) & (p.budget_k >= 64)].em).abs().max()
    return "match" if d <= 0.01 else "%.10g" % d


@reg("e2e_mistral_streaming_last", "fe_e2e_pooled [Mistral-7B/8K, lowest EM at every budget]")
def _(S):
    p = pooled(S, MIS)
    p = p[p.method != "full"]
    last = p.loc[p.groupby("budget_k").em.idxmin()].method
    return "last" if (last == "streamingllm").all() else "not last"


@reg("e2e_14b_below_full", "fe_e2e_pooled [Qwen2.5-14B 8K, k=64, full - oracle and full - int8]")
def _(S):
    f = pooled_em(S, "full", 0, Q14)
    a, b = f - pooled_em(S, "oracle", 64, Q14), f - pooled_em(S, "sq8", 64, Q14)
    return "%.10g" % a if abs(a - b) < 1e-9 else "%.10g and %.10g" % (a, b)


@reg("e2e_32k_budget_fraction", "fe_e2e [k/m at the longest length / k/m at 8K]")
def _(S):
    L = sorted(S("fe_e2e").ctx_L.unique())
    return frac(L[0] / L[-1])


@reg("e2e_32k_k64", "fe_e2e_pooled [7B/32K, k=64, int8 within 0.01 EM of the oracle]")
def _(S):
    d = abs(pooled_em(S, "sq8", 64, Q7, 32768) - pooled_em(S, "oracle", 64, Q7, 32768))
    return "matches" if d <= 0.01 else "%.10g" % d


@reg("e2e_32k_pq_k64", "fe_e2e_pooled [7B/32K, k=64, PQ / oracle, nearest simple fraction]")
def _(S):
    return "about " + frac(pooled_em(S, "pq_M8_b8", 64, Q7, 32768) / pooled_em(S, "oracle", 64, Q7, 32768))


def long_pooled(S):
    t = S("fc_costquality")
    t = t[(t.model_tag == M1) & (t.ctx_L == 65536)]
    c = S("fc_compressed_grid")
    c = c[(c.model_tag == M1) & (c.ctx_L == 65536)]
    a = t.groupby(["budget_k", "primitive"]).err.mean().unstack()
    b = c.groupby(["budget_k", "primitive"]).err.mean().unstack()
    return a.join(b)


@reg("long_int8_lowest", "fc_costquality, fc_compressed_grid [64K, mean over workloads, primitive with the lowest error per budget]")
def _(S):
    p = long_pooled(S)
    return "every budget" if (p.idxmin(axis=1) == "sq8").all() else "not every budget"


@reg("long_int8_vs_ceiling", "fc_costquality vs fa_ceiling [64K, largest |int8 - ceiling| over budgets]")
def _(S):
    return "%.10g" % _codec_dev(S, "sq8").xs(M1, level=0).max()


@reg("long_rules_min", "fg_methods [long-context variant, 64K, smallest ratio over rules, workloads, and budgets]")
def _(S):
    g = S("fg_methods")
    g = g[(g.model_tag == M1) & (g.ctx_L == 65536) & (g.method != "oracle")]
    return "%.10g" % g.gap_over_oracle.min()


def gap_by_length(S, prim, k=64):
    t = S("fc_costquality")
    out = {}
    for L in q7_lengths(S):
        e = t[(t.model_tag == Q7) & (t.ctx_L == L) & (t.budget_k == k) & (t.primitive == prim) & t.kind_tag.isin(LEN3)]
        c = fa(S, Q7, L, k)
        c = c[c.kind.isin(LEN3)]
        out[L] = e.err.mean() - c.ceiling_mean.mean()
    return pd.Series(out)


@reg("gap_pq_doubles", "fc_costquality, fa_ceiling [Qwen2.5-7B, k=64, three workloads, PQ gap at the longest / shortest length]")
def _(S):
    g = gap_by_length(S, "pq_M8_b8")
    r = g.iloc[-1] / g.iloc[0]
    return "more than doubles" if r > 2 else "%.10g times" % r


@reg("gap_growth_others", "fc_costquality, fa_ceiling [Qwen2.5-7B, k=64, gap at the longest / shortest length of OPQ and PCA]")
def _(S):
    r = [gap_by_length(S, p).iloc[-1] / gap_by_length(S, p).iloc[0] for p in ("opq_M8_b8", "pca_r16", "pca_r32")]
    return "a factor of " + words_range(min(r), max(r))


@reg("wall64_m", "msweep_summary [64K sweep, largest m]")
def _(S):
    t = S("msweep_summary")
    return "%dK" % round(t[t.source == "msweep_wallclock_64k"].m.max() / 1024)


@reg("wall64_pruning_faster", "msweep_summary [64K sweep, largest m, fastest pruning index vs fastest codec scan]")
def _(S):
    w = sweep(S, "msweep_wallclock_64k").search_us
    return "faster" if w[PRUNING].min() < w[CODEC_LIST].min() else "not faster"


@reg("long_hnsw_ivfpq_vs_int8", "fc_costquality, fc_compressed_grid [64K, HNSW and IVFPQ vs int8 at every budget]")
def _(S):
    p = long_pooled(S)
    ok = (p.hnsw_M32_ef128 > p.sq8).all() and (p.ivfpq_l64_p8_M8 > p.sq8).all()
    return "higher" if ok else "not higher"


@reg("wall64_hnsw_aug_recall", "msweep_summary [64K sweep, configured HNSW after the reduction, recall@64 at the largest m]")
def _(S):
    return "%.10g%%" % (100 * sweep(S, "msweep_wallclock_64k_cfg").loc["hnsw_aug_M32_ef144", "recall"])


@reg("wall64_hnsw_aug_vs_pq", "msweep_summary [64K sweep, largest m, HNSW after the reduction / PQ scan within 10%]")
def _(S):
    r = (sweep(S, "msweep_wallclock_64k_cfg").loc["hnsw_aug_M32_ef144", "search_us"]
         / sweep(S, "msweep_wallclock_64k").loc["pq_M8_b8", "search_us"])
    return "about the time" if abs(r - 1) <= 0.1 else "%.10g times the time" % r


def long_index(S):
    g = S("fr_index_models")
    return g[(g.model == M1) & (g.L == 65536)]


@reg("long_graph_gap", "fr_index_models [64K, k=64, HNSW and RoarGraph after the reduction, best gap with fewer than 3,000 reads, larger of the two]")
def _(S):
    g = long_index(S)
    return "%.10g" % max(g[(g.method == m) & (g.fetched < 3000)].gap.min() for m in ("hnsw_aug", "qag_aug"))


@reg("long_graph_reads", "fr_index_models [64K, k=64, HNSW and RoarGraph after the reduction, fewest reads with gap <= 0.004, larger of the two]")
def _(S):
    g = long_index(S)
    return "%.10g" % max(g[(g.method == m) & (g.gap <= CLOSE)].fetched.min() for m in ("hnsw_aug", "qag_aug"))


@reg("mass_better_every_trace", "f5_acrosshead [8K, base models, every trace and budget: |rho| with mass recall above that with recall@k]")
def _(S):
    t = S("f5_acrosshead")
    t = t[(t.L == 8192) & t.model.isin(main_models(S))]
    return "every trace" if (t.rho_err_mass.abs() > t.rho_err_recall.abs()).all() else "not every trace"


def acrosshead64(S):
    t = S("f5_acrosshead")
    return t[(t.L == 8192) & (t.budget_k == 64) & t.model.isin(main_models(S))]


@reg("invariance_k64_mass", "f5_acrosshead [8K, k=64, base models, |rho| with mass recall]")
def _(S):
    return srng(acrosshead64(S).rho_err_mass.abs())


@reg("invariance_k64_recall", "f5_acrosshead [8K, k=64, base models, |rho| with recall@k]")
def _(S):
    return srng(acrosshead64(S).rho_err_recall.abs())


@reg("invariance_no_overlap", "f5_acrosshead [8K, k=64, base models, smallest |rho| with mass recall vs largest with recall@k]")
def _(S):
    t = acrosshead64(S)
    return "never overlap" if t.rho_err_mass.abs().min() > t.rho_err_recall.abs().max() else "overlap"


@reg("ceiling_split_min_models", "fa_ceiling [8K, k=64, base models, smallest diffuse / concentrated ratio over models and workloads]")
def _(S):
    t = S("fa_ceiling")
    return "%.10g" % t[(t.L == 8192) & (t.budget_k == 64) & t.model.isin(main_models(S))].ratio.min()


def index_models(S, th=MODELS_REACH):
    g = S("fr_index_models")
    rows = []
    for (m, L), s in g.groupby(["model", "L"]):
        q = s[(s.method == "sq4") & (s.param <= 2)]
        r = {"model": m, "L": L, "sq4_gap": q.gap.min(), "sq4": q[q.gap <= th].fetched.min()}
        for ix in ("hnsw_M32", "qag", "hnsw_aug", "qag_aug"):
            r[ix] = s[(s.method == ix) & (s.gap <= th)].fetched.min()
        rows.append(r)
    return pd.DataFrame(rows)


def combo_names(t):
    return [PROSE.get(m, m) + ("" if L == 8192 else " at %dK" % (L // 1024)) for m, L in zip(t.model, t.L)]


@reg("int4_pool_gap", "fr_index_models [k=64, int4 with a pool of at most 2k, largest best gap over model-length combinations]")
def _(S):
    return "%.10g" % index_models(S).sq4_gap.max()


@reg("int4_pool_reads", "fr_index_models [k=64, int4 with a pool of at most 2k, fewest reads with gap <= 0.005, largest over combinations]")
def _(S):
    return "%.10g" % index_models(S).sq4.max()


@reg("index_combos", "fr_index_models [model-length combinations]")
def _(S):
    return word(len(index_models(S)))


@reg("qag_aug_reach_all", "fr_index_models [k=64, combinations where RoarGraph after the reduction comes within 0.005]")
def _(S):
    t = index_models(S)
    n = t.qag_aug.notna().sum()
    return "all %s" % word(n) if n == len(t) else "%d of %d" % (n, len(t))


@reg("hnsw_aug_reach_except", "fr_index_models [k=64, combinations where HNSW after the reduction does not come within 0.005]")
def _(S):
    t = index_models(S)
    return "all but " + join_and(combo_names(t[t.hnsw_aug.isna()])) if t.hnsw_aug.isna().any() else "all"


@reg("index_reads_ratio_models", "fr_index_models [k=64, fewest reads within 0.005: HNSW and RoarGraph after the reduction / int4, smallest over combinations]")
def _(S):
    t = index_models(S)
    r = pd.concat([t.hnsw_aug / t.sq4, t.qag_aug / t.sq4]).dropna()
    return "%.10g times as many reads" % r.min()


@reg("hnsw_ip_reach_only", "fr_index_models [k=64, combinations where HNSW on inner products comes within 0.005]")
def _(S):
    t = index_models(S)
    return join_and(combo_names(t[t.hnsw_M32.notna()])) or "none"


@reg("index_reach_models", "fr_index_models [k=64, combinations where both graph indexes after the reduction come within 0.005]")
def _(S):
    t = index_models(S)
    n = (t.hnsw_aug.isna() | t.qag_aug.isna()).sum()
    return "every model" if n == 0 else "nearly every model" if n == 1 else "%d of %d" % (len(t) - n, len(t))


@reg("hnsw_ip_reach_models", "fr_index_models [k=64, combinations where a graph index on inner products comes within 0.005]")
def _(S):
    t = index_models(S)
    n = (t.hnsw_M32.notna() | t.qag.notna()).sum()
    return "all models" if n == 0 else "all models but %s" % word(n)


@reg("hnsw_aug_needs_queries", "fr_index_models [k=64, combinations where only RoarGraph after the reduction comes within 0.005]")
def _(S):
    t = index_models(S)
    n = (t.hnsw_aug.isna() & t.qag_aug.notna()).sum()
    return "%s model%s" % (word(n), "" if n == 1 else "s")


@reg("index_keys_range", "fr_index_models, vibe [keys per head: shortest context with index results to the largest VIBE dataset]")
def _(S):
    return "%dK to %dK" % (S("fr_index_models").L.min() // 1024, round(vibe(S).n.max() / 1000))


def seeds(S):
    return S("fs_seeds")


@reg("seeds_more", "fs_seeds [7B/8K, further instances per workload besides the grid instance]")
def _(S):
    t = seeds(S)
    n = t[t.seed != 0].groupby("kind").seed.nunique()
    if t.kind.nunique() != fa(S).kind.nunique():
        return "not every workload"
    return word(n.min()) if n.min() == n.max() else "%d--%d" % (n.min(), n.max())


@reg("seeds_instances", "fs_seeds [7B/8K, instances per workload]")
def _(S):
    n = seeds(S).groupby("kind").seed.nunique()
    return word(n.min()) if n.min() == n.max() else "%d--%d" % (n.min(), n.max())


@reg("seeds_ceiling_range", "fs_seeds [7B/8K, k=64, largest range of the mean ceiling of a workload over its instances]")
def _(S):
    g = seeds(S).groupby("kind").ceiling
    return "%.10g" % (g.max() - g.min()).max()


@reg("seeds_int8", "fs_seeds [7B/8K, k=64, largest |int8 - ceiling| over instances]")
def _(S):
    return "%.10g" % seeds(S).gap_sq8.abs().max()


@reg("seeds_mass_better", "fs_seeds [7B/8K, k=64, every instance: |rho| with mass recall above that with recall@k]")
def _(S):
    t = seeds(S)
    return "better" if (t.rho_mass > t.rho_recall).all() else "not better"


@reg("seeds_rules_conc", "fs_seeds [7B/8K, k=64, concentrated half, smallest ratio of the five rules over instances]")
def _(S):
    return "%.10g" % seeds(S).conc_min_ratio_all.min()


@reg("decode_ceiling", "fs_decode [7B/8K, k=64, queries of generated tokens, mean ceiling over workloads]")
def _(S):
    return "%.10g" % S("fs_decode").ceiling.mean()


@reg("decode_int8", "fs_decode [7B/8K, k=64, queries of generated tokens, largest |int8 - ceiling| at most 0.001]")
def _(S):
    v = S("fs_decode").gap_sq8.abs().max()
    return "the error of the oracle" if v <= 0.001 else "%.10g" % v


@reg("decode_mass_better", "fs_decode [7B/8K, k=64, queries of generated tokens, every workload: |rho| with mass recall above that with recall@k]")
def _(S):
    t = S("fs_decode")
    return "better" if (t.rho_mass > t.rho_recall).all() else "not better"


_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def normalize(s):
    s = str(s).replace("--", " to ").replace("{,}", "")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return re.sub(r"\s+", " ", s).strip()


def numeric(s):
    for w, v in FRACTION_VALUES:
        s = re.sub(r"\b%s\b" % w, v, s)
    return re.sub(r"\b(%s)\b" % "|".join(NUMBER), lambda m: str(NUMBER[m.group(1)]), s)


BOUNDS = [("at least", lambda c, p: c >= p, True), ("at most", lambda c, p: c <= p, True),
          ("within", lambda c, p: c <= p, True), ("more than", lambda c, p: c > p, False),
          ("less than", lambda c, p: c < p, False), ("fewer than", lambda c, p: c < p, False),
          ("below", lambda c, p: c < p, False), ("above", lambda c, p: c > p, False),
          ("under", lambda c, p: c < p, False)]


def rounded(c, p):
    if "e" in p.lower():
        mant, ex = p.lower().split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return float("%se%s" % (round(c / 10.0 ** int(ex), dec), ex))
    dec = len(p.split(".")[1]) if "." in p else 0
    q = 10.0 ** dec
    return np.floor(abs(c) * q + 0.5) / q * np.sign(c)


def bound(p, c):
    if p.lower().endswith(" or more"):
        p = "at least " + p[:-len(" or more")]
    for word_, op, inclusive in BOUNDS:
        if p.lower().startswith(word_ + " "):
            rest, cc = numeric(p[len(word_) + 1:]), numeric(c)
            pn, cn = _NUM.findall(rest), _NUM.findall(cc)
            if len(pn) == 1 and len(cn) == 1 and _NUM.sub("#", rest).lower() == _NUM.sub("#", cc).lower():
                v = float(cn[0])
                return op(rounded(v, pn[0]) if inclusive else v, float(pn[0]))
    return None


def agrees(paper, computed):
    p, c = normalize(paper), normalize(computed)
    b = bound(p, c)
    if b is not None:
        return b
    approx = re.match(r"(about|almost|nearly) (?=[-+]?\d)", p.lower())
    if approx:
        p = p[approx.end():]
    pn, cn = _NUM.findall(p), _NUM.findall(c)
    if len(pn) == 1 and len(cn) == 2 and _NUM.sub("#", c).replace("# to #", "#").lower() == _NUM.sub("#", p).lower():
        pn = pn * 2
    elif not pn or len(pn) != len(cn):
        return p.lower() == c.lower()
    elif _NUM.sub("#", p).lower() != _NUM.sub("#", c).lower():
        return False
    for a, b in zip(pn, cn):
        fa_, fb = float(a), float(b)
        if "e" in a.lower():
            mant, ex = a.lower().split("e")
            dec = len(mant.split(".")[1]) if "." in mant else 0
            if round(fb / 10.0 ** int(ex), dec) != float(mant):
                return False
            continue
        if approx and "." not in a and a.rstrip("0") != a:
            q = 10.0 ** (len(a) - len(a.rstrip("0")))
            if abs(np.floor(abs(fb) / q + 0.5) * q * np.sign(fb) - fa_) > 1e-9:
                return False
            continue
        dec = len(a.split(".")[1]) if "." in a else 0
        q = 10.0 ** dec
        if abs(np.floor(abs(fb) * q + 0.5) / q * np.sign(fb) - fa_) > 1e-9:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "full"))
    ap.add_argument("--expected", default=os.path.join(HERE, "paper_numbers_expected.csv"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    S = Tables(os.path.abspath(a.results))
    exp = pd.read_csv(a.expected, dtype=str, keep_default_na=False)
    rows = []
    for r in exp.itertuples():
        if r.key not in REGISTRY:
            rows.append(dict(key=r.key, section=r.section, description=r.description, paper=r.paper,
                             computed="", source="", status="NO COMPUTATION", tex_line=r.tex_line))
            continue
        fn, src = REGISTRY[r.key]
        try:
            v = fn(S)
            st = "ok" if agrees(r.paper, v) else "DIFFERS"
        except Exception as e:
            v, st = "%s: %s" % (type(e).__name__, e), "ERROR"
        rows.append(dict(key=r.key, section=r.section, description=r.description, paper=r.paper,
                         computed=v, source=src, status=st, tex_line=r.tex_line))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(S.sum, "paper_numbers.csv"), index=False)
    w = max(len(k) for k in df.key)
    ws = max(len(x) for x in df.section)
    wl = max(len(x) for x in df.tex_line)
    for r in df.itertuples():
        print("%-*s %-*s %-*s %-34s %-34s %s" % (wl, r.tex_line, ws, r.section, w, r.key, r.paper[:34],
                                                str(r.computed)[:34], "" if r.status == "ok" else r.status))
    bad = int((df.status != "ok").sum())
    unused = sorted(set(REGISTRY) - set(exp.key))
    print("%d numbers checked, %d agree, %d do not (%s)" % (
        len(df), len(df) - bad, bad, ", ".join("%s %d" % (s, n) for s, n in df.status.value_counts().items()
                                               if s != "ok") or "none"))
    if unused:
        print("computations without an expected value: %s" % ", ".join(unused))
    print("table written to %s" % os.path.join(S.sum, "paper_numbers.csv"))
    if a.check and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
