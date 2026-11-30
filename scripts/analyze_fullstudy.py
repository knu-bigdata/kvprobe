import glob, json, os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "full")
SUM = os.path.join(RES, "summary")
FIXDIRS = [os.path.join(ROOT, "fixtures")]


def configure(results=None, fixtures=None):
    global RES, SUM, FIXDIRS
    if results:
        RES = os.path.abspath(results)
        SUM = os.path.join(RES, "summary")
    if fixtures:
        FIXDIRS = [os.path.abspath(fixtures)]
COMPOSITE = ("ivfpq", "hnswsq")

MODEL_META = {
    "Qwen2.5-0.5B-Instruct": (0.5, "Qwen2.5", "GQA"),
    "Qwen2.5-1.5B-Instruct": (1.5, "Qwen2.5", "GQA"),
    "Qwen2.5-3B-Instruct": (3.0, "Qwen2.5", "GQA"),
    "Qwen2.5-7B-Instruct": (7.0, "Qwen2.5", "GQA"),
    "Qwen2.5-14B-Instruct": (14.0, "Qwen2.5", "GQA"),
    "Qwen2.5-7B-Instruct-1M": (7.0, "Qwen2.5-1M", "GQA"),
    "Mistral-7B-Instruct-v0.3": (7.0, "Mistral", "GQA"),
    "Qwen1.5-7B-Chat": (7.0, "Qwen1.5", "MHA"),
    "SmolLM2-1.7B-Instruct": (1.7, "SmolLM2", "MHA"),
    "Qwen3-8B": (8.0, "Qwen3", "GQA"),
    "granite-4.2-8b": (8.0, "Granite", "GQA"),
    "Qwen3.5-9B": (9.0, "Qwen3.5", "GQA"),
}


def _fixtures():
    fs = [f for d in FIXDIRS for f in glob.glob(os.path.join(d, "*.npz"))]
    return sorted(fs, key=os.path.basename)


def _npz_shape(f, key):
    import zipfile
    with zipfile.ZipFile(f) as z:
        with z.open(key + ".npy") as fh:
            v = np.lib.format.read_magic(fh)
            rd = (np.lib.format.read_array_header_1_0 if v == (1, 0)
                  else np.lib.format.read_array_header_2_0)
            return rd(fh)[0]


def _attn_from_fixture(model):
    for f in _fixtures():
        if os.path.basename(f).startswith(model + "__"):
            return "MHA" if _npz_shape(f, "keys")[1] == _npz_shape(f, "queries")[1] else "GQA"
    return "?"


_HEAD_DIM = {}
_KNOWN_HEAD_DIM = {"Qwen2.5-0.5B-Instruct": 64, "SmolLM2-1.7B-Instruct": 64, "Qwen3.5-9B": 256}


def head_dim(model):
    if model not in _HEAD_DIM:
        _HEAD_DIM[model] = _KNOWN_HEAD_DIM.get(model, 128)
        for f in _fixtures():
            if os.path.basename(f).startswith(model + "__"):
                _HEAD_DIM[model] = int(_npz_shape(f, "keys")[3]); break
    return _HEAD_DIM[model]


def _shared_per_row(d):
    return pd.Series([_shared_bytes(p, head_dim(m)) for p, m in zip(d.primitive, d.model_tag)],
                     index=d.index)


def _parse(f):
    m = re.match(r".*__(?P<model>[^_].*?)__(?P<kind>[a-z_]+)__L(?P<L>\d+)\.csv$",
                 os.path.basename(f))
    return m.group("model"), m.group("kind"), int(m.group("L"))


def load_all(prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, f"{prefix}__*.csv"))):
        model, kind, L = _parse(f)
        if model not in MODEL_META:
            continue
        df = pd.read_csv(f)
        df["model_tag"], df["kind_tag"], df["ctx_L"] = model, kind, L
        sz, fam, attn = MODEL_META.get(model, (np.nan, model, "?"))
        if attn is None:
            attn = _attn_from_fixture(model)
        df["size_b"], df["model_family"], df["attn"] = sz, fam, attn
        out.append(df)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def f0_invariance(df):
    rows = []
    d = df[df.family_prim.isin(["codec", "index"])]
    for (m, k, L), sub in d.groupby(["model_tag", "kind_tag", "ctx_L"]):
        if len(sub) < 100:
            continue
        r_mass = spearmanr(sub.err_key_only, 1 - sub.mass_recall).statistic
        r_rec = spearmanr(sub.err_key_only, 1 - sub.recall).statistic
        rows.append(dict(model=m, kind=k, L=L, size_b=sub.size_b.iloc[0],
                         family=sub.model_family.iloc[0], attn=sub.attn.iloc[0],
                         rho_err_mass=abs(r_mass), rho_err_recall=abs(r_rec),
                         n=len(sub)))
    return pd.DataFrame(rows)


def fb_withincell(df):
    rows = []
    d = df[df.family_prim.isin(["codec", "index"])]
    for (m, k, L, b), sub in d.groupby(["model_tag", "kind_tag", "ctx_L", "budget_k"]):
        vals_m, vals_r = [], []
        for _, cell in sub.groupby(["layer", "kv_head", "q_head", "qpos"]):
            if cell.primitive.nunique() < 5:
                continue
            rm = spearmanr(cell.err_key_only, 1 - cell.mass_recall).statistic
            rr = spearmanr(cell.err_key_only, 1 - cell.recall).statistic
            if np.isfinite(rm) and np.isfinite(rr):
                vals_m.append(abs(rm)); vals_r.append(abs(rr))
        if len(vals_m) >= 10:
            rows.append(dict(model=m, kind=k, L=L, budget_k=b,
                             within_rho_mass=float(np.mean(vals_m)),
                             within_rho_recall=float(np.mean(vals_r)),
                             mass_win_frac=float(np.mean(np.array(vals_m) > np.array(vals_r))),
                             n_cells=len(vals_m)))
    return pd.DataFrame(rows)


def fa_ceiling(df):
    try:
        from sklearn.metrics import roc_auc_score
    except Exception:
        roc_auc_score = None
    cell = df[df.primitive == "exact"].drop_duplicates(
        ["model_tag", "kind_tag", "ctx_L", "layer", "kv_head", "q_head", "qpos", "budget_k"])
    rows = []
    for (m, k, L, b), sub in cell.groupby(["model_tag", "kind_tag", "ctx_L", "budget_k"]):
        s = sub.dropna(subset=["gini", "err_ceiling"])
        if len(s) < 30:
            continue
        med = s.gini.median()
        conc = s[s.gini > med].err_ceiling.mean()
        diff = s[s.gini <= med].err_ceiling.mean()
        rho = spearmanr(s.gini, s.err_ceiling).statistic
        qps = sorted(s.qpos.unique())
        oos_rho, auc = np.nan, np.nan
        if len(qps) >= 4:
            tr = (s[s.qpos.isin(qps[::2])].groupby(["layer", "kv_head"])
                  .gini.mean().rename("g"))
            te = (s[s.qpos.isin(qps[1::2])].groupby(["layer", "kv_head"])
                  .err_ceiling.mean().rename("c"))
            mm = pd.concat([tr, te], axis=1).dropna()
            if len(mm) >= 15 and mm.c.nunique() > 1:
                oos_rho = spearmanr(mm.g, mm.c).statistic
                if roc_auc_score is not None:
                    y = (mm.c > mm.c.median()).astype(int)
                    if y.nunique() > 1:
                        auc = roc_auc_score(y, -mm.g)
        rows.append(dict(model=m, kind=k, L=L, budget_k=b, ceiling_mean=s.err_ceiling.mean(),
                         ceiling_concentrated=conc, ceiling_diffuse=diff,
                         ratio=diff / (conc + 1e-9), rho_gini=rho,
                         oos_rho=oos_rho, oos_auc=auc, n=len(s)))
    return pd.DataFrame(rows)


def _shared_bytes(prim, d=128):
    f = 4
    if prim.startswith("pq_M8_b8"):        return 8 * 2**8 * (d // 8) * f
    if prim.startswith("opq_M8_b8"):       return 8 * 2**8 * (d // 8) * f + d * d * f
    if prim.startswith("rvq_M8_b4"):       return 8 * 2**4 * d * f
    if prim.startswith("rvq_M4_b8"):       return 4 * 2**8 * d * f
    if prim.startswith("rabitq"):          return d * d * f
    if prim.startswith("pca_r16"):         return d * 16 * f
    if prim.startswith("pca_r32"):         return d * 32 * f
    if prim.startswith("lsh_128"):         return d * 128 * f
    if prim.startswith("lsh_256"):         return d * 256 * f
    if prim.startswith("ivfpq"):           return 64 * d * f + 8 * 2**8 * (d // 8) * f
    if prim.startswith("ivf"):             return 64 * d * f
    if prim.startswith("hnswsq"):          return 2 * d * f
    return 0.0


def fc_costquality(df):
    d = df[df.family_prim.isin(["codec", "index"])].copy()
    m = d["m"] if "m" in d.columns else d["m_keys"]
    code = d.bytes_per_vec.copy()
    lsh = d.primitive.str.startswith("lsh") & (code < 128)
    code = code.where(~lsh, code + 128 * 4.0)
    d["bytes_per_vec"] = code
    d["bytes_total"] = code + _shared_per_row(d) / m
    d.loc[d.primitive.str.startswith("hnsw_"), "ndc"] = np.maximum(144, d.budget_k + 16)
    g = (d.groupby(["model_tag", "kind_tag", "ctx_L", "budget_k", "primitive", "family_prim"])
         .agg(err=("err_key_only", "mean"), errj=("err_joint", "mean"),
              recall=("recall", "mean"), mass=("mass_recall", "mean"),
              bytes=("bytes_total", "mean"), bytes_code=("bytes_per_vec", "mean"),
              ndc=("ndc", "mean")).reset_index())
    meas = _measured_ndis()
    if meas is not None:
        g["n_cand"] = np.maximum(128, g.budget_k)
        g = g.rename(columns={"ndc": "ndc_formula"}).merge(
            meas, on=["model_tag", "kind_tag", "ctx_L", "primitive", "n_cand"], how="left")
        g = g.drop(columns="n_cand")
        g["ndc"] = g.ndc_measured.fillna(g.ndc_formula)
    return g


def _measured_ndis():
    f = os.path.join(RES, "index_ndis.csv")
    if not os.path.exists(f):
        return None
    n = pd.read_csv(f)
    n["model_tag"] = n.model.str.split("/").str[-1]
    n = n[n.model_tag.isin(MODEL_META)]
    if "n_cand" not in n.columns:
        n["n_cand"] = 128
    return (n.groupby(["model_tag", "kind", "ctx_L", "primitive", "n_cand"]).ndis_total.mean()
            .rename("ndc_measured").reset_index().rename(columns={"kind": "kind_tag"}))


def index_ndis_summary():
    f = os.path.join(RES, "index_ndis.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    n = pd.read_csv(f)
    n["model_tag"] = n.model.str.split("/").str[-1]
    n = n[n.model_tag.isin(MODEL_META)]
    if "n_cand" not in n.columns:
        n["n_cand"] = 128
    return (n.groupby(["model_tag", "kind", "ctx_L", "primitive", "n_cand"])
            .agg(T=("T", "first"), ndis_search=("ndis_search", "mean"),
                 ndis_coarse=("ndis_coarse", "mean"), ndis_total=("ndis_total", "mean"),
                 ndis_total_min=("ndis_total", "min"), ndis_total_max=("ndis_total", "max"),
                 ndc_formula=("ndc_formula", "first"), n_queries=("ndis_total", "size"))
            .reset_index())


def fd_interaction(df):
    d = df[df.family_prim == "codec"].copy()
    d["key_inc"] = d.err_key_only - d.err_ceiling
    d["val_inc"] = d.err_value_only - d.err_ceiling
    d["iota"] = d.err_joint - d.err_value_only - d.err_key_only + d.err_ceiling
    g = (d.groupby(["model_tag", "kind_tag", "ctx_L", "budget_k"])
         .agg(mean_ceiling=("err_ceiling", "mean"),
              mean_key_inc=("key_inc", "mean"),
              mean_val_inc=("val_inc", "mean"),
              mean_joint=("err_joint", "mean"),
              mean_iota=("iota", "mean")).reset_index())
    g["val_over_key"] = g.mean_val_inc / g.mean_key_inc
    g["iota_frac_of_joint"] = g.mean_iota.abs() / g.mean_joint
    g["naive_overstates"] = ((g.mean_val_inc + g.mean_key_inc + 2 * g.mean_ceiling)
                             / g.mean_joint - 1)
    pooled = pd.DataFrame([{
        "model_tag": "POOLED", "kind_tag": "ALL", "ctx_L": 0, "budget_k": 0,
        "mean_ceiling": d.err_ceiling.mean(), "mean_key_inc": d.key_inc.mean(),
        "mean_val_inc": d.val_inc.mean(), "mean_joint": d.err_joint.mean(),
        "mean_iota": d.iota.mean(),
        "val_over_key": d.val_inc.mean() / d.key_inc.mean(),
        "iota_frac_of_joint": abs(d.iota.mean()) / d.err_joint.mean(),
        "naive_overstates": (d.err_value_only.mean() + d.err_key_only.mean()) / d.err_joint.mean() - 1,
    }])
    return pd.concat([g, pooled], ignore_index=True)


def fc_compressed(comp_rows=None):
    fs = sorted(glob.glob(os.path.join(RES, "compressed__Qwen2.5-7B-Instruct__*__L8192.csv")))
    if fs:
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    elif comp_rows is not None and len(comp_rows):
        d = comp_rows[(comp_rows.model_tag == "Qwen2.5-7B-Instruct") & (comp_rows.ctx_L == 8192)]
        if d.empty:
            return None
    else:
        return None
    d = d[d.primitive != "exact"]
    m = d.groupby(["primitive", "budget_k"]).m.mean().rename("m")
    g = (d.groupby(["primitive", "budget_k"])
         .agg(err=("err_key_only", "mean"), ceiling=("err_ceiling", "mean"),
              recall=("recall", "mean"), bytes_code=("bytes_per_vec", "mean"),
              ndc=("ndc", "mean")).join(m).reset_index())
    g["bytes"] = g.bytes_code + g.primitive.map(_shared_bytes) / g.m
    g["stores_exact_key"] = g.primitive.isin(["ivf_l64_p8", "hnsw_M32_ef128"])
    return g[["primitive", "budget_k", "bytes", "bytes_code", "err", "ceiling", "recall",
              "ndc", "stores_exact_key"]]


def fc_compressed_grid(comp_rows):
    parts = [comp_rows] if comp_rows is not None and len(comp_rows) else []
    for f in sorted(glob.glob(os.path.join(RES, "compressed__*.csv"))):
        model, kind, L = _parse(f)
        if model not in MODEL_META:
            continue
        d = pd.read_csv(f)
        d["model_tag"], d["kind_tag"], d["ctx_L"] = model, kind, L
        parts.append(d.rename(columns={"family": "family_prim"}))
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d = d[d.primitive.str.startswith(COMPOSITE)].copy()
    d["bytes_total"] = d.bytes_per_vec + _shared_per_row(d) / d.m
    g = (d.groupby(["model_tag", "kind_tag", "ctx_L", "budget_k", "primitive"])
         .agg(err=("err_key_only", "mean"), ceiling=("err_ceiling", "mean"),
              recall=("recall", "mean"), mass=("mass_recall", "mean"),
              bytes=("bytes_total", "mean"), bytes_code=("bytes_per_vec", "mean"),
              ndc_formula=("ndc", "mean"), n=("err_key_only", "size")).reset_index())
    meas = _measured_ndis()
    if meas is not None:
        g["n_cand"] = np.maximum(128, g.budget_k)
        g = g.merge(meas, on=["model_tag", "kind_tag", "ctx_L", "primitive", "n_cand"],
                    how="left").drop(columns="n_cand")
    return g


def subceiling_summary(df, kdf):
    rows = []
    if df is not None and not df.empty:
        d = df[df.family_prim.isin(["codec", "index"])]
        gap = d.err_key_only - d.err_ceiling
        big = d.err_ceiling > d.err_ceiling.median()
        rows.append(dict(population="primitives", frac_below=float((gap < -1e-9).mean()),
                         frac_below_diffuse=float((gap[big] < -1e-9).mean()),
                         frac_below_concentrated=float((gap[~big] < -1e-9).mean()),
                         n=int(len(d))))
    if kdf is not None and not kdf.empty:
        if "err_oracle" in kdf.columns:
            r = kdf[kdf.method != "oracle"]
            g = r.err_keyonly - r.err_oracle
        else:
            key = ["model", "kind", "layer", "kv_head", "q_head", "qpos", "budget_k"]
            o = kdf[kdf.method == "oracle"].set_index(key).err_keyonly.rename("ceil")
            r = kdf[kdf.method != "oracle"].join(o, on=key)
            g = r.err_keyonly - r.ceil
        rows.append(dict(population="rules", frac_below=float((g < -1e-9).mean()),
                         frac_below_diffuse=float("nan"),
                         frac_below_concentrated=float("nan"), n=int(len(r))))
    return pd.DataFrame(rows)


def subceiling_by_model(df, kdf):
    rows = []
    if df is not None and not df.empty:
        d = df[df.family_prim.isin(["codec", "index"])]
        for m, sub in d.groupby("model_tag"):
            gap = sub.err_key_only - sub.err_ceiling
            rows.append(dict(model=m, population="primitives",
                             frac_below=float((gap < -1e-9).mean()), n=int(len(sub))))
    if kdf is not None and not kdf.empty and "err_oracle" in kdf.columns:
        r = kdf[kdf.method != "oracle"]
        for m, sub in r.groupby("model_tag"):
            g = sub.err_keyonly - sub.err_oracle
            rows.append(dict(model=m, population="rules",
                             frac_below=float((g < -1e-9).mean()), n=int(len(sub))))
    return pd.DataFrame(rows)


RULEGAP_EDGES = [0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.65, 0.9, np.inf]
RULES5 = ["streamingllm", "h2o", "snapkv", "adakv", "quest"]
CELL = ["layer", "kv_head", "q_head", "qpos"]


def _base_grid(tag, L):
    return "-1M" not in tag and L == 8192


def fg_rulegap_bins(kdf):
    if kdf.empty or "err_oracle" not in kdf.columns:
        return pd.DataFrame()
    r = kdf[(kdf.budget_k == 64) & (kdf.method != "oracle")]
    r = r[[_base_grid(t, L) for t, L in zip(r.model_tag, r.ctx_L)]].copy()
    r["bin"] = pd.cut(r.err_oracle, RULEGAP_EDGES, right=False)
    r = r.dropna(subset=["bin"])

    def agg(g):
        return pd.Series(dict(n_cells=len(g), mean_err=g.err_keyonly.mean(),
                              mean_ceiling=g.err_oracle.mean(),
                              frac_below=(g.err_keyonly < g.err_oracle).mean()))
    a = r.groupby(["model_tag", "method", "bin"], observed=True).apply(
        agg, include_groups=False).reset_index()
    p = r.groupby(["method", "bin"], observed=True).apply(agg, include_groups=False).reset_index()
    p.insert(0, "model_tag", "POOLED")
    t = pd.concat([a, p])
    t["bin_lo"] = t.bin.apply(lambda b: b.left).astype(float)
    t["bin_hi"] = t.bin.apply(lambda b: b.right).astype(float)
    t["ratio"] = t.mean_err / t.mean_ceiling
    return t.drop(columns="bin").reset_index(drop=True)


def fg_models(kdf, df):
    if kdf.empty or df.empty or "err_oracle" not in kdf.columns:
        return pd.DataFrame(), pd.DataFrame(), np.nan
    r = kdf[kdf.budget_k == 64]
    i = df[df.budget_k == 64]
    W, C = [], []
    for (tag, kind, L), rr in r.groupby(["model_tag", "kind_tag", "ctx_L"]):
        ii = i[(i.model_tag == tag) & (i.kind_tag == kind) & (i.ctx_L == L)]
        if ii.empty:
            continue
        cells = ii.drop_duplicates(CELL)[CELL + ["gini", "err_ceiling"]]
        rnd = ii[ii.primitive == "random"][CELL + ["err_key_only"]].rename(
            columns={"err_key_only": "random"})
        sq8 = ii[ii.primitive == "sq8"][CELL + ["err_key_only"]].rename(
            columns={"err_key_only": "sq8"})
        allc = cells.merge(rnd, on=CELL).merge(sq8, on=CELL)
        w = (rr.pivot_table(index=CELL, columns="method", values="err_keyonly").reset_index()
             .merge(cells, on=CELL))
        w["half"] = np.where(w.gini > w.gini.median(), "c", "d")
        for x in (w, allc):
            x["tag"], x["kind"], x["L"] = tag, kind, L
        W.append(w); C.append(allc)
    if not W:
        return pd.DataFrame(), pd.DataFrame(), np.nan
    W, C = pd.concat(W), pd.concat(C)
    rows = []
    for (tag, L), g in W.groupby(["tag", "L"], sort=False):
        pw = g.groupby("kind")[["oracle"] + RULES5].mean()
        rat = pw[RULES5].div(pw.oracle, axis=0)
        rat4 = rat.drop(columns="streamingllm")
        best = rat.min(axis=1)
        h = g.groupby("half")[["oracle"] + RULES5].mean()
        hr = h[RULES5].div(h.oracle, axis=0)
        c = C[(C.tag == tag) & (C.L == L)]
        hi = c[c.err_ceiling > 0.9]
        lead = rat.idxmin(axis=1).value_counts()
        rows.append(dict(
            model=tag, L=L, n_workloads=len(pw), n_rule_cells=len(g),
            ceil_min=pw.oracle.min(), ceil_max=pw.oracle.max(),
            ratio_all_min=rat.values.min(), ratio_all_max=rat.values.max(),
            ratio_nostream_min=rat4.values.min(), ratio_nostream_max=rat4.values.max(),
            best_min=best.min(), best_max=best.max(),
            conc4_min=hr.loc["c"].drop("streamingllm").min(),
            conc4_max=hr.loc["c"].drop("streamingllm").max(),
            diff4_min=hr.loc["d"].drop("streamingllm").min(),
            diff4_max=hr.loc["d"].drop("streamingllm").max(),
            conc_stream=hr.loc["c", "streamingllm"], diff_stream=hr.loc["d", "streamingllm"],
            ceil_conc=h.loc["c", "oracle"], ceil_diff=h.loc["d", "oracle"],
            frac_below=(g[RULES5].lt(g.oracle, axis=0)).mean().mean(),
            leaders=",".join(f"{k}:{v}" for k, v in lead.items()),
            hi_cells_frac=len(hi) / len(c), hi_ceiling_share=hi.err_ceiling.sum() / c.err_ceiling.sum(),
            random_beats_exact_hi=(hi.random < hi.err_ceiling).mean() if len(hi) else np.nan,
            sq8_over_ceiling=c.sq8.mean() / c.err_ceiling.mean()))
    T = pd.DataFrame(rows).sort_values(["L", "model"]).reset_index(drop=True)
    B = W[[_base_grid(t, L) for t, L in zip(W.tag, W.L)]]
    M = B.groupby("tag").agg(ceil=("oracle", "mean"), **{m: (m, "mean") for m in RULES5})
    M["best4"] = M[["h2o", "snapkv", "adakv", "quest"]].min(axis=1)
    M["best4_rule"] = M[["h2o", "snapkv", "adakv", "quest"]].idxmin(axis=1)
    M["ratio"] = M.best4 / M.ceil
    M["gap"] = M.best4 - M.ceil
    rho = float(spearmanr(M.ceil, M.ratio).statistic) if len(M) > 2 else np.nan
    gap = M.reset_index().rename(columns={"tag": "model"})[
        ["model", "ceil", "best4", "best4_rule", "ratio", "gap"]].sort_values("ceil")
    return T, gap, rho


VQ_COLS = ["sq4_dim", "sq8_dim", "tok4", "tok8", "sq4_dim_sx", "sq4_dim_fx", "tok4_fx"]


def _auc(score, label):
    r = pd.Series(score).rank().values
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fg_cross_workload_auc(df, k=64, L=8192):
    import itertools
    e = df[(df.ctx_L == L) & (df.budget_k == k) & (df.primitive == "exact") & ~df.model_tag.str.endswith("-1M")]
    out = []
    for tag, s in e.groupby("model_tag"):
        h = (s.groupby(["kind_tag", "layer", "kv_head", "q_head"])
             .agg(g=("gini", "mean"), c=("err_ceiling", "mean")).reset_index())
        kinds = sorted(h.kind_tag.unique())
        aucs = []
        for x, y in itertools.permutations(kinds, 2):
            X = h[h.kind_tag == x].set_index(["layer", "kv_head", "q_head"])
            Y = h[h.kind_tag == y].set_index(["layer", "kv_head", "q_head"])
            j = X.join(Y, lsuffix="_a", rsuffix="_b").dropna()
            aucs.append(_auc(-j.g_a.values, (j.c_b > j.c_b.median()).values))
        out.append(dict(model=tag, heads=len(h) // len(kinds), pairs=len(aucs),
                        cross_auc_mean=np.mean(aucs), cross_auc_min=np.min(aucs)))
    return pd.DataFrame(out)


def fc_exceptions_by_ceiling(df, fc, threshold=0.9):
    key = ["kind_tag", "layer", "kv_head", "q_head", "qpos"]
    m = (fc.groupby(["model_tag", "ctx_L", "budget_k", "family_prim", "primitive"])
         .err.mean().reset_index())
    best = m.loc[m.groupby(["model_tag", "ctx_L", "budget_k", "family_prim"]).err.idxmin()]
    pv = best.pivot_table(index=["model_tag", "ctx_L", "budget_k"], columns="family_prim",
                          values=["err", "primitive"], aggfunc="first").dropna()
    rows = []
    for (tag, L, k), r in pv.iterrows():
        if r[("err", "index")] > r[("err", "codec")]:
            continue
        pc, pi = r[("primitive", "codec")], r[("primitive", "index")]
        s = df[(df.model_tag == tag) & (df.ctx_L == L) & (df.budget_k == k)]
        j = s[s.primitive == pc][key + ["err_key_only", "err_ceiling"]].merge(
            s[s.primitive == pi][key + ["err_key_only"]], on=key, suffixes=("_codec", "_index"))
        hi = j.err_ceiling > threshold
        d = j.err_key_only_index - j.err_key_only_codec
        rows.append(dict(model=tag, ctx_L=L, budget_k=k, best_codec=pc, best_index=pi,
                         margin_all=float(d.mean()), margin_low_ceiling=float(d[~hi].mean()),
                         margin_high_ceiling=float(d[hi].mean()), share_high_ceiling=float(hi.mean()),
                         n=len(j)))
    return pd.DataFrame(rows)


def fe_rule_cell_ratios(df, kdf, tag="Qwen2.5-7B-Instruct", L=8192, k=64,
                        kinds=("needle", "multikey", "aggregation", "kvretrieve", "hotpotqa_long"),
                        primitives=("sq8", "pq_M8_b8", "pca_r32", "rabitq", "hnsw_M32_ef128", "ivf_l64_p8")):
    key = ["kind_tag", "layer", "kv_head", "q_head", "qpos"]
    if kinds is None:
        kinds = tuple(sorted(kdf[(kdf.model_tag == tag) & (kdf.ctx_L == L)].kind_tag.unique()))
    K = kdf[(kdf.model_tag == tag) & (kdf.ctx_L == L) & (kdf.budget_k == k) & kdf.kind_tag.isin(kinds)]
    Q = df[(df.model_tag == tag) & (df.ctx_L == L) & (df.budget_k == k) & df.kind_tag.isin(kinds)]
    cells = K[K.method == "oracle"][key].drop_duplicates()
    rows = []
    for w in kinds:
        for meth in sorted(set(K.method) - {"oracle"}):
            s = K[(K.kind_tag == w) & (K.method == meth)]
            rows.append(dict(method=meth, kind=w, err=s.err_keyonly.mean(), ceiling=s.err_oracle.mean(), n=len(s)))
        for p in primitives:
            s = Q[(Q.kind_tag == w) & (Q.primitive == p)].merge(cells[cells.kind_tag == w], on=key)
            rows.append(dict(method=p, kind=w, err=s.err_key_only.mean(), ceiling=s.err_ceiling.mean(), n=len(s)))
    t = pd.DataFrame(rows)
    t["ratio"] = t.err / t.ceiling
    mean = t.groupby("method").agg(err=("err", "mean"), ceiling=("ceiling", "mean"), ratio=("ratio", "mean"),
                                   n=("n", "sum")).reset_index().assign(kind="MEAN")
    return pd.concat([t, mean], ignore_index=True).assign(model=tag, ctx_L=L, budget_k=k)


def fh_high_ceiling(df, k=64, L=8192, threshold=0.9):
    rows = []
    e = df[(df.ctx_L == L) & (df.budget_k == k) & (df.primitive == "exact") & ~df.model_tag.str.endswith("-1M")]
    h = e[e.err_ceiling > threshold]
    rows.append(dict(source="intrinsic", n=len(e), share=len(h) / len(e), mass_topk=h.mass_recall.mean(),
                     ceiling_mean=h.err_ceiling.mean()))
    vo = _value_oracle()
    if not vo.empty:
        v = vo[vo.budget_k == k]
        g = v[v.err_score_oracle > threshold]
        rows.append(dict(source="value_oracle", n=len(v), share=len(g) / len(v),
                         ceiling_mean=g.err_score_oracle.mean(), greedy_mean=g.err_greedy_value.mean()))
    return pd.DataFrame(rows)


def fv_value_table(tv, fc, fa, k=64, L=8192, ref="Qwen2.5-7B-Instruct",
                   variants=("sq4_dim", "sq4_dim_sx", "sq4_dim_fx", "tok4", "tok4_fx", "sq8_dim")):
    v = tv[(tv.ctx_L == L) & (tv.budget_k == k) & ~tv.model.str.endswith("-1M")].set_index("model")
    gap = {}
    for m in v.index:
        a = fa[(fa.model == m) & (fa.L == L) & (fa.budget_k == k)]
        c = fc[(fc.model_tag == m) & (fc.ctx_L == L) & (fc.budget_k == k) & (fc.primitive == "pq_M8_b8")].merge(
            a[["kind", "ceiling_mean"]], left_on="kind_tag", right_on="kind")
        gap[m] = c.err.mean() - c.ceiling_mean.mean()
    gap = pd.Series(gap)
    rows = []
    for var in variants:
        x = v["inc_" + var]
        rows.append(dict(variant=var, ref_model=ref, ref_increment=x.get(ref, np.nan), min=x.min(), max=x.max(),
                         below_pq_gap=int((x < gap.reindex(x.index)).sum()), models=len(x)))
    return pd.DataFrame(rows)


def fg_forced_mass(df, kdf, k=64, L=8192, min_cells=40):
    bins = [0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.65, 0.9]
    key = ["kind_tag", "layer", "kv_head", "q_head", "qpos"]
    rules = ["h2o", "snapkv", "adakv", "quest", "streamingllm"]
    rows = []
    for tag in sorted(kdf.model_tag.unique()):
        if tag.endswith("-1M"):
            continue
        R = kdf[(kdf.model_tag == tag) & (kdf.ctx_L == L) & (kdf.budget_k == k) & kdf.method.isin(rules)]
        I = df[(df.model_tag == tag) & (df.ctx_L == L) & (df.budget_k == k) & (df.primitive == "exact")]
        if R.empty or I.empty:
            continue
        f = (I.mass_recall - I.content_mass_recall) / (1 - I.content_mass_recall).clip(lower=1e-12)
        J = R[key + ["method", "err_keyonly", "err_oracle"]].merge(I[key].assign(forced=f.values), on=key)
        J["bin"] = pd.cut(J.err_oracle, bins)
        J = J.dropna(subset=["bin"])
        for meth, s in J.groupby("method"):
            for b, sb in s.groupby("bin", observed=True):
                if len(sb) < min_cells:
                    continue
                med = sb.forced.median()
                lo, hi = sb[sb.forced <= med], sb[sb.forced > med]
                rl = lo.err_keyonly.mean() / lo.err_oracle.mean()
                rh = hi.err_keyonly.mean() / hi.err_oracle.mean()
                rows.append(dict(model=tag, method=meth, ceiling_bin=str(b), n=len(sb),
                                 forced_median=med, ratio_low_forced=rl, ratio_high_forced=rh,
                                 low_forced_higher=int(rl > rh), forced_mean_rule=s.forced.mean()))
    t = pd.DataFrame(rows)
    if len(t):
        t = pd.concat([t, pd.DataFrame([dict(model="ALL", method="ALL", ceiling_bin="ALL", n=len(t),
                                             low_forced_higher=int(t.low_forced_higher.sum()))])],
                      ignore_index=True)
    return t


def fv_valuequant(df):
    vq = load_all("valuequant")
    if vq.empty:
        return pd.DataFrame()
    vq["vnorm_ratio"] = vq.vnorm_sinks / vq.vnorm_median
    for c in VQ_COLS:
        vq["inc_" + c] = vq["err_" + c] - vq.err_ceiling
    keyinc = pd.DataFrame()
    if df is not None and not df.empty:
        d = df[df.family_prim == "codec"]
        keyinc = (d.assign(key_inc=d.err_key_only - d.err_ceiling)
                  .groupby(["model_tag", "ctx_L", "budget_k"]).key_inc.mean())

    def agg(g, key=None):
        r = dict(n=len(g), ceiling=g.err_ceiling.mean(), mass_sinks=g.mass_sinks.mean(),
                 mass_forced=g.mass_forced.mean(), vnorm_sinks_over_median=g.vnorm_ratio.mean())
        for c in VQ_COLS:
            r["inc_" + c] = g["inc_" + c].mean()
        return r
    rows = []
    for (m, L, b), g in vq.groupby(["model_tag", "ctx_L", "budget_k"]):
        r = dict(model=m, ctx_L=L, budget_k=b, **agg(g))
        r["key_inc_codecs"] = keyinc.get((m, L, b), np.nan) if len(keyinc) else np.nan
        rows.append(r)
    for m, g in vq.groupby("model_tag"):
        r = dict(model=m, ctx_L=0, budget_k=0, **agg(g))
        if len(keyinc):
            k = keyinc[keyinc.index.get_level_values(0) == m]
            r["key_inc_codecs"] = k.mean() if len(k) else np.nan
        rows.append(r)
    r = dict(model="ALL", ctx_L=0, budget_k=0, **agg(vq))
    r["key_inc_codecs"] = keyinc.mean() if len(keyinc) else np.nan
    rows.append(r)
    t = pd.DataFrame(rows)
    for c in VQ_COLS:
        t["ratio_" + c] = t["inc_" + c] / t.key_inc_codecs
    t["fx_removes"] = 1 - t.inc_sq4_dim_fx / t.inc_sq4_dim
    return t


def rq4_negative(df):
    rows = []
    d = df[df.family_prim.isin(["codec", "index"])]
    for (m, k, L), sub in d.groupby(["model_tag", "kind_tag", "ctx_L"]):
        b = sorted(sub.budget_k.unique())[len(sub.budget_k.unique()) // 2]
        s = sub[sub.budget_k == b]
        cell = s.groupby(["layer", "kv_head", "primitive"]).err_key_only.mean().reset_index()
        best = cell.loc[cell.groupby(["layer", "kv_head"]).err_key_only.idxmin()]
        glob = cell.groupby("primitive").err_key_only.mean()
        rows.append(dict(model=m, kind=k, L=L, budget_k=b,
                         assign_err=best.err_key_only.mean(),
                         global_best=glob.idxmin(), global_err=glob.min(),
                         headroom_rel=(glob.min() - best.err_key_only.mean()) / (glob.min() + 1e-12),
                         n_winners=best.primitive.nunique()))
    return pd.DataFrame(rows)


PERHEAD_CODECS = ["sq8", "sq4", "opq_M8_b8", "pq_M8_b8", "rvq_M4_b8", "rvq_M8_b4", "pca_r32", "pca_r16", "rabitq"]


def fc_perhead_codec(df, k=64, L=8192, threshold=0.9):
    head = ["layer", "kv_head", "q_head"]
    d = df[(df.ctx_L == L) & (df.budget_k == k) & df.primitive.isin(PERHEAD_CODECS)
           & ~df.model_tag.str.endswith("-1M")]
    rows = []
    for (m, kind), s in d.groupby(["model_tag", "kind_tag"]):
        h = s.groupby(head + ["primitive"]).err_key_only.mean().unstack()
        ceil = s.groupby(head).err_ceiling.mean().reindex(h.index)
        single = h.mean().idxmin()
        saving = h[single] - h.min(axis=1)
        high = ceil > threshold
        rows.append(dict(model=m, kind=kind, single_codec=single, single_err=h[single].mean(),
                         assign_err=h.min(axis=1).mean(),
                         gain=(h[single].mean() - h.min(axis=1).mean()) / h[single].mean(),
                         winners=h.idxmin(axis=1).nunique(), heads=len(h), heads_high=int(high.sum()),
                         saving=saving.sum(), saving_high=saving[high].sum()))
    return pd.DataFrame(rows)


def fg_adakv_budgets(kdf, lo=0.8, hi=1.4):
    a = kdf[kdf.method == "adakv"].drop_duplicates(
        ["model_tag", "kind_tag", "ctx_L", "layer", "kv_head", "qpos", "budget_k"])
    if a.empty:
        return pd.DataFrame()
    a = a.assign(share=a.n_cand / a.budget_k, floor_gap=a.n_cand - np.floor(0.2 * a.budget_k))
    rows = []
    for m, s in list(a.groupby("model_tag")) + [("ALL", a)]:
        rows.append(dict(model=m, n=len(s), within=float(s.share.between(lo, hi).mean()),
                         share_min=s.share.min(), share_max=s.share.max(),
                         floor_gap_min=int(s.floor_gap.min())))
    return pd.DataFrame(rows)


def fg_methods(kdf):
    if kdf.empty:
        return pd.DataFrame(), pd.DataFrame()
    g = (kdf.groupby(["model_tag", "kind_tag", "ctx_L", "budget_k", "method"])
         .agg(err=("err_keyonly", "mean"), mass=("mass_recall", "mean"),
              recall=("recall", "mean"), n_sel=("n_sel", "mean")).reset_index())
    orc = g[g.method == "oracle"][["model_tag", "kind_tag", "ctx_L", "budget_k", "err"]] \
        .rename(columns={"err": "err_oracle"})
    g = g.merge(orc, on=["model_tag", "kind_tag", "ctx_L", "budget_k"], how="left")
    g["gap_over_oracle"] = g.err / (g.err_oracle + 1e-12)
    rows = []
    for (m, k, L), sub in kdf.groupby(["model_tag", "kind_tag", "ctx_L"]):
        s = sub[sub.method != "oracle"]
        if len(s) < 200:
            continue
        rows.append(dict(model=m, kind=k, L=L,
                         rho_err_mass=abs(spearmanr(s.err_keyonly, 1 - s.mass_recall).statistic),
                         rho_err_recall=abs(spearmanr(s.err_keyonly, 1 - s.recall).statistic)))
    return g, pd.DataFrame(rows)


def fa_headfrac(df):
    cell = df[df.primitive == "exact"].drop_duplicates(
        ["model_tag", "kind_tag", "ctx_L", "layer", "kv_head", "q_head", "qpos", "budget_k"])
    rows = []
    for (m, L, b), sub in cell.groupby(["model_tag", "ctx_L", "budget_k"]):
        h = sub.groupby(["layer", "kv_head", "q_head"]).err_ceiling.mean()
        rows.append(dict(model=m, L=L, budget_k=b, frac_gt_02=float((h > 0.2).mean()),
                         n_heads=len(h)))
    return pd.DataFrame(rows)


def recall_band_spread(df):
    d = df[(df.family_prim.isin(["codec", "index"])) &
           (df.model_tag == "Qwen2.5-7B-Instruct") & (df.ctx_L == 8192) &
           (df.budget_k == 64)]
    g = (d.groupby(["kind_tag", "primitive"])
         .agg(recall=("recall", "mean"), err=("err_key_only", "mean")).reset_index())
    band = g[(g.recall >= 0.85) & (g.recall <= 0.95)]
    per_cell = d[(d.recall >= 0.88) & (d.recall <= 0.92)]
    return pd.DataFrame([dict(level="workload_mean", lo=float(band.err.min()),
                              hi=float(band.err.max()), n=int(len(band))),
                         dict(level="cell", lo=float(per_cell.err_key_only.min()),
                              hi=float(per_cell.err_key_only.max()),
                              n=int(len(per_cell)))])


def f5_acrosshead(df):
    rows = []
    d = df[df.family_prim.isin(["codec", "index"])]
    for (m, k, L, b), sub in d.groupby(["model_tag", "kind_tag", "ctx_L", "budget_k"]):
        if len(sub) < 100:
            continue
        rows.append(dict(model=m, kind=k, L=L, budget_k=b,
                         rho_err_mass=abs(spearmanr(sub.err_key_only, 1 - sub.mass_recall).statistic),
                         rho_err_recall=abs(spearmanr(sub.err_key_only, 1 - sub.recall).statistic),
                         n=len(sub)))
    return pd.DataFrame(rows)


def _value_oracle():
    fs = sorted(glob.glob(os.path.join(RES, "value_oracle*.csv")))
    if not fs:
        return pd.DataFrame()
    vo = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "model" in vo.columns:
        vo = vo[vo.model.str.split("/").str[-1].isin(MODEL_META)]
    return vo


def value_oracle_by_model():
    vo = _value_oracle()
    if vo.empty:
        return vo
    vo["model_tag"] = vo.model.str.split("/").str[-1]
    vo["recov"] = (vo.err_score_oracle - vo.err_greedy_value) / (vo.err_score_oracle + 1e-12)
    vo["heur_rel"] = (vo.err_score_oracle - vo.err_value_heur) / (vo.err_score_oracle + 1e-12)
    return (vo.groupby(["model_tag", "budget_k"])
            .agg(n=("recov", "size"), recov_median=("recov", "median"),
                 recov_p90=("recov", lambda x: x.quantile(0.9)),
                 heur_rel_median=("heur_rel", "median"),
                 err_oracle_mean=("err_score_oracle", "mean"),
                 err_greedy_mean=("err_greedy_value", "mean"),
                 err_heur_mean=("err_value_heur", "mean")).reset_index())


def value_oracle_summary():
    vo = _value_oracle()
    if vo.empty:
        return pd.DataFrame()
    vo["recov"] = (vo.err_score_oracle - vo.err_greedy_value) / (vo.err_score_oracle + 1e-12)
    rows = []
    for b, g in vo.groupby("budget_k"):
        rows.append(dict(budget_k=b, n=len(g), recov_median=g.recov.median(),
                         recov_p90=g.recov.quantile(0.9),
                         err_oracle_mean=g.err_score_oracle.mean(),
                         err_greedy_mean=g.err_greedy_value.mean(),
                         err_heur_mean=g.err_value_heur.mean()))
    rows.append(dict(budget_k=0, n=len(vo), recov_median=vo.recov.median(),
                     recov_p90=vo.recov.quantile(0.9),
                     err_oracle_mean=vo.err_score_oracle.mean(),
                     err_greedy_mean=vo.err_greedy_value.mean(),
                     err_heur_mean=vo.err_value_heur.mean()))
    return pd.DataFrame(rows)


def running_example():
    from kveval import attention as A
    fs = [f for f in _fixtures()
          if os.path.basename(f) == "Qwen2.5-7B-Instruct__needle__L8192.npz"]
    if not fs:
        return pd.DataFrame()
    f = fs[0]
    z = np.load(f, allow_pickle=True, mmap_mode="r")
    keys, values, queries = z["keys"], z["values"], z["queries"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    L, Hkv, T, _ = keys.shape
    pi = queries.shape[2] - 1
    K = 64
    cands = []
    for l in range(L):
        for g in range(Hkv):
            Kh = keys[l, g].astype(np.float64)
            Vh = values[l, g].astype(np.float64)
            for hh in range(groups):
                h = g * groups + hh
                q = queries[l, h, pi].astype(np.float64)
                sc = scaling * (Kh @ q)
                a = A.softmax(sc)
                o_full = a @ Vh
                sel = A.select_set(A.topk_idx(sc, K), len(sc), 4, 8)
                o_orc, _ = A.restricted_attention(sc, Vh, sel)
                cands.append(dict(layer=l, kv_head=g, q_head=h, k=K,
                                  mass_top_k=float(a[sel].sum()),
                                  ceiling=float(A.rel_l2(o_orc, o_full))))
    d = pd.DataFrame(cands).sort_values("ceiling").reset_index(drop=True)
    conc = d.iloc[len(d) // 20]
    diff = d.iloc[int(len(d) * 0.85)]
    return pd.DataFrame([dict(conc, role="concentrated"), dict(diff, role="diffuse")])


def oracle_identity():
    rows = []
    for f in _fixtures()[:8]:
        z = np.load(f, allow_pickle=True, mmap_mode="r")
        keys, values, queries = z["keys"], z["values"], z["queries"]
        scaling, groups = float(z["scaling"]), int(z["groups"])
        li = keys.shape[0] // 2
        g = 0
        Kl = keys[li, g].astype(np.float64); Vl = values[li, g].astype(np.float64)
        q = queries[li, g * groups, -1].astype(np.float64)
        sc = scaling * (Kl @ q)
        a = np.exp(sc - sc.max()); a /= a.sum()
        o_full = a @ Vl
        top = np.argsort(-sc)
        aw = a[top] / a[top].sum()
        o_k = aw @ Vl[top]
        rows.append(dict(fixture=os.path.basename(f),
                         dev=float(np.linalg.norm(o_k - o_full) / np.linalg.norm(o_full))))
    return pd.DataFrame(rows)


def sampling_summary():
    fs = sorted(glob.glob(os.path.join(RES, "sampling__*.csv")))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return (d.groupby(["primitive", "budget_k"])
            .agg(err=("err_key_only", "mean"), mass=("mass_recall", "mean"),
                 content_mass=("content_mass_recall", "mean"),
                 n=("err_key_only", "size")).reset_index())


def drift_summary():
    fs = sorted(glob.glob(os.path.join(RES, "drift__*.csv")))
    rows = []
    for f in fs:
        model, kind, L = _parse(f)
        d = pd.read_csv(f)
        p = d.pivot_table(index=["codec", "turn"], columns="mode",
                          values="err_keyonly").reset_index()
        p["tax"] = p.stale - p.refit
        for c, g in p.groupby("codec"):
            late = g[g.turn >= 2]
            rel = (g.tax / g.refit).replace([np.inf, -np.inf], np.nan)
            rel_late = (late.tax / late.refit).replace([np.inf, -np.inf], np.nan)
            rows.append(dict(L=L, codec=c, mean_tax=g.tax.mean(), max_tax=g.tax.max(),
                             tax_rel_mean=float(rel.mean()),
                             tax_rel_late_mean=float(rel_late.mean()),
                             stale_late_min=late.stale.min(), stale_late_max=late.stale.max(),
                             refit_late_min=late.refit.min(), refit_late_max=late.refit.max()))
    return pd.DataFrame(rows)


def msweep_summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "msweep_wallclock*.csv"))):
        d = pd.read_csv(f)
        d.loc[d.method == "gpu_dense", "bytes_per_vec"] = 512.0
        g = (d.groupby(["m", "method"])
             .agg(search_us=("search_us", "mean"), recall=("recall", "mean"),
                  bytes_per_vec=("bytes_per_vec", "mean"),
                  build_s=("build_s", "mean")).reset_index())
        g["source"] = os.path.basename(f).replace(".csv", "")
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def capture_validation():
    pat_v = re.compile(r"shapes keys=\((\d+), (\d+), (\d+), (\d+)\).*?max\|.softmax\|=([0-9.e+-]+)")
    recs = {}
    pend = None
    for lf in sorted(glob.glob(os.path.join(RES, "*.log"))):
        try:
            for line in open(lf, errors="ignore"):
                mv = pat_v.search(line)
                if mv:
                    pend = (int(mv.group(3)), float(mv.group(5)))
                elif "saved" in line and ".npz" in line and pend is not None:
                    name = os.path.basename(line.split(".npz")[0].split()[-1] + ".npz")
                    recs[name] = pend
                    pend = None
        except OSError:
            continue
    for f in _fixtures():
        name = os.path.basename(f)
        if name in recs:
            if int(_npz_shape(f, "keys")[2]) == recs[name][0]:
                continue
            del recs[name]
        z = np.load(f, allow_pickle=True, mmap_mode="r")
        keys, queries, val = z["keys"], z["queries"], z["val_lastrow"]
        scaling, groups = float(z["scaling"]), int(z["groups"])
        L = keys.shape[0]
        dev = 0.0
        for li in range(L):
            Kl = keys[li].astype(np.float64)
            for h in range(queries.shape[1]):
                q = queries[li, h, -1].astype(np.float64)
                s = scaling * (Kl[h // groups] @ q)
                a = np.exp(s - s.max()); a /= a.sum()
                dev = max(dev, float(np.abs(a - val[li, h].astype(np.float64)).max()))
        recs[name] = (int(keys.shape[2]), dev)
    return pd.DataFrame([dict(fixture=k, T_tokens=v[0], max_dev=v[1])
                         for k, v in sorted(recs.items())])


def fe_e2e_pooled():
    rows = []
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(os.path.join(RES, "e2e__*.csv"))):
        try:
            e = pd.read_csv(f, on_bad_lines="skip")
        except Exception:
            continue
        mm = re.match(r"e2e__(?P<model>.+?)__L(?P<L>\d+)\.csv", os.path.basename(f))
        for (meth, b), sub in e.groupby(["method", "budget_k"]):
            kinds = sorted(sub.kind.unique())
            vals = [sub[sub.kind == k].em.values for k in kinds]
            bs = np.mean([rng.choice(v, size=(1000, len(v)), replace=True).mean(axis=1)
                          for v in vals], axis=0)
            rows.append(dict(model_tag=mm.group("model"), ctx_L=int(mm.group("L")),
                             method=meth, budget_k=b, n_kinds=len(kinds),
                             n=int(sum(len(v) for v in vals)),
                             em=float(np.mean([v.mean() for v in vals])),
                             em_lo=float(np.quantile(bs, 0.025)),
                             em_hi=float(np.quantile(bs, 0.975))))
    return pd.DataFrame(rows)


def trace_checks_tables():
    f = os.path.join(RES, "trace_checks.csv")
    if not os.path.exists(f):
        return None
    t = pd.read_csv(f)
    t = t[t.fixture.str.split("__").str[0].isin(MODEL_META)]
    cv = t.rename(columns={"val_max_dev": "max_dev"})[
        ["fixture", "T_tokens", "max_dev", "val_median_head_dev", "val_heads_checked"]]
    oi = t.rename(columns={"oracle_identity_max": "dev"})[["fixture", "dev", "oracle_cells"]]
    return cv, oi


def fe_e2e():
    fs = sorted(glob.glob(os.path.join(RES, "e2e__*.csv")))
    if not fs:
        return pd.DataFrame(), pd.DataFrame()
    out = []
    for f in fs:
        try:
            d = pd.read_csv(f, on_bad_lines="skip")
        except Exception as e:
            print("fe_e2e: skipping", os.path.basename(f), "-", e)
            continue
        m = re.match(r"e2e__(?P<model>.+?)__L(?P<L>\d+)\.csv", os.path.basename(f))
        d["model_tag"], d["ctx_L"] = m.group("model"), int(m.group("L"))
        out.append(d)
    if not out:
        return pd.DataFrame(), pd.DataFrame()
    e = pd.concat(out, ignore_index=True)
    g = (e.groupby(["model_tag", "ctx_L", "kind", "method", "budget_k"])
         .agg(em=("em", "mean"), f1=("f1", "mean"), n=("em", "size")).reset_index())
    cis = []
    rng = np.random.default_rng(0)
    for key, sub in e.groupby(["model_tag", "ctx_L", "kind", "method", "budget_k"]):
        v = sub.em.values
        bs = rng.choice(v, size=(1000, len(v)), replace=True).mean(axis=1)
        cis.append(dict(zip(["model_tag", "ctx_L", "kind", "method", "budget_k"], key),
                        em_lo=float(np.quantile(bs, 0.025)), em_hi=float(np.quantile(bs, 0.975))))
    g = g.merge(pd.DataFrame(cis), on=["model_tag", "ctx_L", "kind", "method", "budget_k"])
    full = (e[e.method == "full"].groupby(["model_tag", "ctx_L", "kind", "example"])
            .em.mean().rename("em_full").reset_index())
    j = e[e.method != "full"].merge(full, on=["model_tag", "ctx_L", "kind", "example"])
    cal = (j.groupby(["model_tag", "ctx_L", "kind", "method", "budget_k"])
           .agg(em=("em", "mean"), em_full=("em_full", "mean"), n=("em", "size")).reset_index())
    cal["em_drop"] = cal.em_full - cal.em
    return g, cal


def main():
    os.makedirs(SUM, exist_ok=True)
    df = load_all("intrinsic")
    comp_rows = None
    if not df.empty:
        df = df.rename(columns={"family": "family_prim"})
        is_comp = df.primitive.str.startswith(COMPOSITE)
        comp_rows, df = df[is_comp], df[~is_comp].reset_index(drop=True)
    findings = {}
    checks = trace_checks_tables()
    if not df.empty:
        t = f0_invariance(df); t.to_csv(f"{SUM}/f0_invariance.csv", index=False)
        findings["f0_n"] = len(t)
        t2 = fb_withincell(df); t2.to_csv(f"{SUM}/fb_withincell.csv", index=False)
        t3 = fa_ceiling(df); t3.to_csv(f"{SUM}/fa_ceiling.csv", index=False)
        t4 = fc_costquality(df); t4.to_csv(f"{SUM}/fc_costquality.csv", index=False)
        t5 = fd_interaction(df); t5.to_csv(f"{SUM}/fd_interaction.csv", index=False)
        re_ = running_example()
        if len(re_):
            re_.to_csv(f"{SUM}/running_example.csv", index=False)
        oi = oracle_identity() if checks is None else checks[1]
        if len(oi):
            oi.to_csv(f"{SUM}/oracle_identity.csv", index=False)
            print("oracle at k=m, max deviation from full attention: %.2e" % oi.dev.max())
        tc = fc_compressed(comp_rows)
        if tc is not None:
            tc.to_csv(f"{SUM}/fc_compressed.csv", index=False)
            print("compressed-index rows:", len(tc))
        tg = fc_compressed_grid(comp_rows)
        if len(tg):
            tg.to_csv(f"{SUM}/fc_compressed_grid.csv", index=False)
        tv = fv_valuequant(df)
        if len(tv):
            tv.to_csv(f"{SUM}/fv_valuequant.csv", index=False)
        tw = fg_cross_workload_auc(df)
        if len(tw):
            tw.to_csv(f"{SUM}/fg_cross_workload_auc.csv", index=False)
        te = fc_exceptions_by_ceiling(df, t4)
        if len(te):
            te.to_csv(f"{SUM}/fc_exceptions_by_ceiling.csv", index=False)
        th = fh_high_ceiling(df)
        if len(th):
            th.to_csv(f"{SUM}/fh_high_ceiling.csv", index=False)
        if len(tv):
            fv_value_table(tv, t4, t3).to_csv(f"{SUM}/fv_value_table.csv", index=False)
        tn = index_ndis_summary()
        if len(tn):
            tn.to_csv(f"{SUM}/index_ndis_summary.csv", index=False)
        t6 = rq4_negative(df); t6.to_csv(f"{SUM}/rq4_negative.csv", index=False)
        tp = fc_perhead_codec(df)
        if len(tp):
            tp.to_csv(f"{SUM}/fc_perhead_codec.csv", index=False)
        fa_headfrac(df).to_csv(f"{SUM}/fa_headfrac.csv", index=False)
        recall_band_spread(df).to_csv(f"{SUM}/recall_band_spread.csv", index=False)
        f5_acrosshead(df).to_csv(f"{SUM}/f5_acrosshead.csv", index=False)
        print("intrinsic rows:", len(df))
        print(t.round(3).to_string())
    kdf = load_all("kvmethods")
    if not kdf.empty:
        g, pred = fg_methods(kdf)
        g.to_csv(f"{SUM}/fg_methods.csv", index=False)
        pred.to_csv(f"{SUM}/fg_predictiveness.csv", index=False)
        ta = fg_adakv_budgets(kdf)
        if len(ta):
            ta.to_csv(f"{SUM}/fg_adakv_budgets.csv", index=False)
        print("kvmethods rows:", len(kdf))
    if not df.empty:
        sc = subceiling_summary(df, kdf if not kdf.empty else None)
        if len(sc):
            sc.to_csv(f"{SUM}/subceiling_summary.csv", index=False)
        sm = subceiling_by_model(df, kdf if not kdf.empty else None)
        if len(sm):
            sm.to_csv(f"{SUM}/subceiling_by_model.csv", index=False)
    if not kdf.empty:
        rb = fg_rulegap_bins(kdf)
        if len(rb):
            rb.to_csv(f"{SUM}/fg_rulegap_bins.csv", index=False)
        if not df.empty:
            fm, fgap, rho = fg_models(kdf, df)
            if len(fm):
                fm.to_csv(f"{SUM}/fg_models.csv", index=False)
                fgap.to_csv(f"{SUM}/fg_models_gap.csv", index=False)
                findings["spearman_models_ceiling_vs_best4_ratio"] = rho
                print("Spearman over models (mean ceiling, best-rule ratio): %.2f" % rho)
            tr = fe_rule_cell_ratios(df, kdf)
            if len(tr):
                tr.to_csv(f"{SUM}/fe_rule_cell_ratios.csv", index=False)
            tra = fe_rule_cell_ratios(df, kdf, kinds=None, primitives=("sq8", "pq_M8_b8"))
            if len(tra):
                tra.to_csv(f"{SUM}/fg_rule_cell_ratios.csv", index=False)
            ff = fg_forced_mass(df, kdf)
            if len(ff):
                ff.to_csv(f"{SUM}/fg_forced_mass.csv", index=False)
    for name, tbl in [("value_oracle_summary", value_oracle_summary()),
                      ("sampling_summary", sampling_summary()),
                      ("drift_summary", drift_summary()),
                      ("msweep_summary", msweep_summary()),
                      ("value_oracle_by_model", value_oracle_by_model()),
                      ("fe_e2e_pooled", fe_e2e_pooled()),
                      ("capture_validation",
                       capture_validation() if checks is None else checks[0])]:
        if not tbl.empty:
            tbl.to_csv(f"{SUM}/{name}.csv", index=False)
            print(name, "rows:", len(tbl))
    ge, cal = fe_e2e()
    if not ge.empty:
        ge.to_csv(f"{SUM}/fe_e2e.csv", index=False)
        cal.to_csv(f"{SUM}/fe_calibration.csv", index=False)
        print("e2e summary rows:", len(ge))
    if findings:
        json.dump(findings, open(f"{SUM}/findings_meta.json", "w"), indent=2)
    print("summary tables ->", SUM)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    ap.add_argument("--fixtures", default=None)
    a = ap.parse_args()
    configure(a.results, a.fixtures)
    main()
