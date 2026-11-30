import argparse, csv, datetime, gc, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kveval import capture as C, workloads, attention as A

KINDS = ["needle", "multikey", "vt", "aggregation", "fwe", "kvretrieve", "hotpotqa_long", "plain"]
Q7 = "Qwen/Qwen2.5-7B-Instruct"
MODELS = [Q7, "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
          "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen1.5-7B-Chat", "mistralai/Mistral-7B-Instruct-v0.3",
          "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-8B", "ibm-granite/granite-4.2-8b"]
HYBRID = ["Qwen/Qwen3.5-9B"]
PLAN = [(m, k, 8192, 96) for m in MODELS for k in KINDS]
PLAN += [(Q7, k, L, 96) for L in (4096, 16384, 32768) for k in ("needle", "aggregation", "hotpotqa_long")]
PLAN += [(Q7, "multiturn", L, 384) for L in (8192, 32768)]
PLAN += [("Qwen/Qwen2.5-7B-Instruct-1M", k, 65536, 96) for k in ("needle", "aggregation", "hotpotqa_long")]


def tag(m):
    return m.split("/")[-1]


def tol(k):
    return 0.03 if k.startswith("hotpotqa") else 0.02


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def validate_file(path):
    z = np.load(path, allow_pickle=True)
    keys, values, queries, val = z["keys"], z["values"], z["queries"], z["val_lastrow"]
    scaling, groups = float(z["scaling"]), int(z["groups"])
    L, Hkv, T, d = keys.shape
    Hq = queries.shape[1]
    dev_a, devs, dev_b, dev_b_sorted, dev_same, smax = 0.0, [], 0.0, 0.0, 0.0, 0.0
    dev_dev = "cuda" if torch.cuda.is_available() else "cpu"
    for l in range(L):
        Vl = values[l].astype(np.float64)
        Kl = keys[l].astype(np.float64)
        Kt = torch.tensor(keys[l], device=dev_dev)[None]
        last = torch.tensor(queries[l, :, -1], device=dev_dev)[None, None].transpose(1, 2)
        ks = C._repeat_kv(Kt, groups)
        st = torch.matmul(last, ks.transpose(2, 3)) * scaling
        p32 = F.softmax(st, dim=-1, dtype=torch.float32)[0, :, 0, :].cpu().numpy()
        dev_same = max(dev_same, float(np.abs(p32 - val[l]).max()))
        del Kt, ks, st
        for h in range(Hq):
            g = h // groups
            q = queries[l, h, -1].astype(np.float64)
            s = A.true_scores(q, Kl[g], scaling)
            smax = max(smax, float(np.abs(s).max()))
            p = A.softmax(s)
            e = float(np.abs(p - val[l, h].astype(np.float64)).max())
            devs.append(e); dev_a = max(dev_a, e)
            o_full = p @ Vl[g]
            sel = A.select_set(A.topk_idx(s, T), T, 4, 8)
            o_k, _ = A.restricted_attention(s, Vl[g], sel)
            dev_b = max(dev_b, A.rel_l2(o_k, o_full))
            top = np.argsort(-s)
            aw = p[top] / p[top].sum()
            dev_b_sorted = max(dev_b_sorted, float(np.linalg.norm(aw @ Vl[g][top] - o_full)
                                                   / np.linalg.norm(o_full)))
    return dict(layers=L, kv_heads=Hkv, q_heads=Hq, head_dim=d, T=T, n_query=queries.shape[2],
                scaling=scaling, max_dev_attention_rows=dev_a,
                median_dev_attention_rows=float(np.median(devs)),
                max_dev_attention_rows_f32_same_op=dev_same, max_abs_score=smax,
                max_dev_oracle_k_m_harness=dev_b, max_dev_oracle_k_m_sorted=dev_b_sorted,
                layer_idx=" ".join(map(str, z["layer_idx"].tolist())) if "layer_idx" in z.files
                else "all")


def finish_trace(val_dir, m, k, L, path, cap_s):
    v = validate_file(path)
    dev_pct = 100.0 * (v["T"] - L) / L
    ok = v["max_dev_attention_rows_f32_same_op"] == 0.0 and v["max_dev_oracle_k_m_harness"] <= 1e-9 \
        and v["max_dev_oracle_k_m_sorted"] <= 1e-9 and abs(dev_pct) <= 100 * tol(k)
    append_csv(os.path.join(val_dir, "traces.csv"), dict(
        model=m, workload=k, nominal_L=L, actual_T=v["T"], length_dev_pct=round(dev_pct, 3),
        layers=v["layers"], layer_idx=v["layer_idx"], kv_heads=v["kv_heads"], q_heads=v["q_heads"],
        head_dim=v["head_dim"], n_query=v["n_query"], scaling=v["scaling"],
        max_dev_attention_rows=v["max_dev_attention_rows"],
        median_dev_attention_rows=v["median_dev_attention_rows"],
        max_dev_attention_rows_f32_same_op=v["max_dev_attention_rows_f32_same_op"],
        max_abs_score=v["max_abs_score"], max_dev_oracle_k_m_harness=v["max_dev_oracle_k_m_harness"],
        max_dev_oracle_k_m_sorted=v["max_dev_oracle_k_m_sorted"], capture_s=round(cap_s, 1),
        status="ok" if ok else "failed", file=os.path.basename(path)))
    log(f"{'ok' if ok else 'FAILED'} {os.path.basename(path)} T={v['T']} ({dev_pct:+.2f}%) "
        f"same_op={v['max_dev_attention_rows_f32_same_op']:.1e} oracle={v['max_dev_oracle_k_m_harness']:.1e}")
    return ok


def model_facts(m, model):
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return dict(model=m, tag=tag(m), model_type=c.model_type, layers=c.num_hidden_layers,
                kv_heads=c.num_key_value_heads, q_heads=c.num_attention_heads, head_dim=hd,
                attention="GQA" if c.num_key_value_heads < c.num_attention_heads else "MHA",
                hub_revision=getattr(c, "_commit_hash", None) or "",
                default_attn_impl=C.DEFAULT_IMPL, transformers=__import__("transformers").__version__)


def capture_standard(fx_dir, val_dir, plan):
    by_model = {}
    for p in plan:
        by_model.setdefault(p[0], []).append(p)
    for m, block in by_model.items():
        pending = [p for p in block if not os.path.exists(os.path.join(fx_dir, f"{tag(m)}__{p[1]}__L{p[2]}.npz"))]
        if not pending:
            continue
        log(f"loading {m}")
        tok, model = C.load_model(m, device="cuda")
        w = workloads.BUILDERS["needle"](tok, target_len=8192, seed=0)
        r = C.check_logits(model, w["input_ids"], device="cuda")
        h = r[C.HOOK]
        append_csv(os.path.join(os.path.dirname(val_dir), "capture_logits_check.csv"), dict(
            model_facts(m, model), check_input="needle L8192", n_pos=r["n_pos"],
            hook_layers=r["hook_layers"][C.HOOK], hook_max_abs_logit_diff=h["max_abs_logit_diff"],
            hook_max_abs_hidden_diff=h["max_abs_hidden_diff"], hook_argmax_agree=h["argmax_agree"],
            max_abs_logit=h["max_abs_logit"], tf32=bool(torch.backends.cuda.matmul.allow_tf32)))
        log(f"logits check {tag(m)}: max |logit difference| hooked vs default = {h['max_abs_logit_diff']:.3g}")
        for m_, k, L, nq in pending:
            path = os.path.join(fx_dir, f"{tag(m_)}__{k}__L{L}.npz")
            w = workloads.BUILDERS[k](tok, target_len=L, seed=0)
            T = len(w["input_ids"])
            if abs(T - L) / L > tol(k):
                log(f"length {tag(m_)} {k} L={L}: T={T} outside tolerance, not captured")
                continue
            t0 = time.time()
            cap = C.capture(model, w["input_ids"], device="cuda", n_query=nq)
            cap_s = time.time() - t0
            C.save_fixture(path, cap, {"model": m_, "kind": k, "T": int(cap["T"]), "nominal_L": L,
                                       "answer": w.get("answer"), "query_region": w["query_region"],
                                       "capture": "exact hook, float32, TF32 off",
                                       **{kk: v for kk, v in w.get("meta", {}).items()
                                          if isinstance(v, (int, float, str, list, tuple))}})
            del cap; gc.collect()
            finish_trace(val_dir, m_, k, L, path, cap_s)
        del model; gc.collect(); torch.cuda.empty_cache()


def capture_hybrid(fx_dir, val_dir, hybrid_path):
    for m in HYBRID:
        pending = [k for k in KINDS if not os.path.exists(os.path.join(fx_dir, f"{tag(m)}__{k}__L8192.npz"))]
        if not pending:
            continue
        env = dict(os.environ, PYTHONPATH=hybrid_path)
        t0 = time.time()
        subprocess.run([sys.executable, os.path.join(ROOT, "kveval", "capture_hybrid.py"), "--model", m,
                        "--kinds", ",".join(pending), "--len", "8192", "--nq", "96", "--device", "cuda",
                        "--outdir", fx_dir, "--check_logits",
                        "--logits_csv", os.path.join(os.path.dirname(val_dir), "capture_logits_check.csv")],
                       cwd=ROOT, env=env, check=True)
        for k in pending:
            finish_trace(val_dir, m, k, 8192, os.path.join(fx_dir, f"{tag(m)}__{k}__L8192.npz"),
                         (time.time() - t0) / len(pending))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "fixtures"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "full"))
    ap.add_argument("--hybrid_path", default="/opt/hybrid")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    val_dir = os.path.join(a.results, "validation")
    os.makedirs(a.fixtures, exist_ok=True); os.makedirs(val_dir, exist_ok=True)
    C.assert_no_tf32()
    plan = [p for p in PLAN if not a.only or a.only in f"{tag(p[0])}__{p[1]}__L{p[2]}"]
    capture_standard(a.fixtures, val_dir, plan)
    if not a.only or any(a.only in f"{tag(m)}__{k}__L8192" for m in HYBRID for k in KINDS):
        capture_hybrid(a.fixtures, val_dir, a.hybrid_path)
    log("capture done")


if __name__ == "__main__":
    main()
