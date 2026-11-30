from __future__ import annotations
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kveval import capture as C
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def _capture_exact(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    C._capture_attn(module, query, key, value, attention_mask, scaling, dropout, **kw)
    eager = sys.modules[type(module).__module__].eager_attention_forward
    T = key.shape[-2]
    causal = torch.full((T, T), float("-inf"), device=query.device,
                        dtype=query.dtype).triu(1)[None, None]
    return eager(module, query, key, value, causal, scaling=scaling, dropout=0.0)


ALL_ATTENTION_FUNCTIONS.register("kveval_capture_exact", _capture_exact)
HOOK = "kveval_capture_exact"


def load_model(model_id, device="cpu", dtype=torch.float32):
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        raise SystemExit("set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0: float32 matmuls would run in TF32")
    tok = AutoTokenizer.from_pretrained(model_id)
    model, info = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation=HOOK,
        device_map=device, output_loading_info=True)
    model.eval()
    return tok, model, info


def capture(model, input_ids, device="cpu", n_query=64):
    C._BUF.clear()
    C._BUF.update(key={}, value={}, query={}, val_lastrow={}, n_query=n_query)
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        base = getattr(model, "model", model)
        base(input_ids=ids, use_cache=False)
    layers = sorted(C._BUF["key"])
    keys = torch.stack([C._BUF["key"][i][0] for i in layers]).numpy()
    values = torch.stack([C._BUF["value"][i][0] for i in layers]).numpy()
    queries = torch.stack([C._BUF["query"][i][0] for i in layers]).numpy()
    val_lastrow = torch.stack([C._BUF["val_lastrow"][i] for i in layers]).numpy()
    return dict(keys=keys, values=values, queries=queries, val_lastrow=val_lastrow,
                scaling=np.float64(C._BUF["scaling"]), groups=np.int64(C._BUF["groups"]),
                T=np.int64(keys.shape[2]), n_query=np.int64(n_query),
                layer_idx=np.array(layers, dtype=np.int64))


def _set_impl(model, impl):
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(impl)
    else:
        model.config._attn_implementation = impl
    return model.config._attn_implementation


def check_logits(model, input_ids, device="cpu", chunk=512):
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    hs, fired = {}, {}
    for impl in (HOOK, "sdpa"):
        got = _set_impl(model, impl)
        C._BUF.clear()
        C._BUF.update(key={}, value={}, query={}, val_lastrow={}, n_query=1)
        with torch.no_grad():
            hs[impl] = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        fired[impl] = len(C._BUF["key"])
        print(f"  forward with attn_implementation={got}: hook called on "
              f"{len(C._BUF['key'])} layers", flush=True)
    _set_impl(model, HOOK)
    a, b = hs[HOOK], hs["sdpa"]
    dh = float((a - b).abs().max())
    dl, lmax = 0.0, 0.0
    agree = 0
    with torch.no_grad():
        for s in range(0, a.shape[0], chunk):
            la, lb = model.lm_head(a[s:s + chunk]), model.lm_head(b[s:s + chunk])
            dl = max(dl, float((la - lb).abs().max()))
            lmax = max(lmax, float(lb.abs().max()))
            agree += int((la.argmax(-1) == lb.argmax(-1)).sum())
    return dict(max_abs_logit_diff=dl, max_abs_logit=lmax, max_abs_hidden_diff=dh,
                argmax_agree=agree, n_pos=int(a.shape[0]), hook_layers=fired[HOOK])


def _revision(model_id, config):
    rev = getattr(config, "_commit_hash", None)
    if rev:
        return rev
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(model_id, "config.json")
        return os.path.basename(os.path.dirname(path)) if isinstance(path, str) else ""
    except ImportError:
        return ""


def logits_row(model_id, model, check_input, r):
    c = model.config
    return dict(model=model_id, tag=model_id.split("/")[-1], model_type=c.model_type,
                layers=c.num_hidden_layers, kv_heads=c.num_key_value_heads,
                q_heads=c.num_attention_heads, head_dim=c.head_dim,
                attention="GQA" if c.num_key_value_heads < c.num_attention_heads else "MHA",
                hub_revision=_revision(model_id, c), default_attn_impl="sdpa",
                transformers=__import__("transformers").__version__, check_input=check_input,
                n_pos=r["n_pos"], hook_layers=r["hook_layers"],
                hook_max_abs_logit_diff=r["max_abs_logit_diff"],
                hook_max_abs_hidden_diff=r["max_abs_hidden_diff"], hook_argmax_agree=r["argmax_agree"],
                max_abs_logit=r["max_abs_logit"], tf32=bool(torch.backends.cuda.matmul.allow_tf32))


if __name__ == "__main__":
    import argparse
    from kveval import workloads
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="needle", choices=list(workloads.BUILDERS))
    ap.add_argument("--kinds", default=None, help="comma list; overrides --kind")
    ap.add_argument("--len", type=int, default=8192)
    ap.add_argument("--nq", type=int, default=96)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--check_logits", action="store_true")
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--logits_csv", default=None)
    a = ap.parse_args()
    tag = a.model.split("/")[-1]
    tok, model, info = load_model(a.model, device=a.device)
    cfg = model.config
    print(f"model={a.model} class={type(model).__name__} transformers="
          f"{__import__('transformers').__version__} layers={cfg.num_hidden_layers} "
          f"Hq={cfg.num_attention_heads} Hkv={cfg.num_key_value_heads} d={cfg.head_dim} "
          f"impl={cfg._attn_implementation}")
    print("loading info: missing=%d unexpected=%d mismatched=%d" % (
        len(info.get("missing_keys", [])), len(info.get("unexpected_keys", [])),
        len(info.get("mismatched_keys", []))))
    if info.get("missing_keys"):
        print("  MISSING:", sorted(info["missing_keys"])[:20])
    lt = list(getattr(cfg, "layer_types", []))
    full = [i for i, t in enumerate(lt) if t == "full_attention"]
    print("full_attention layers per config:", full)
    kinds = a.kinds.split(",") if a.kinds else [a.kind]
    for k in kinds:
        w = workloads.BUILDERS[k](tok, target_len=a.len, seed=0)
        print(f"workload={k} tokens={len(w['input_ids'])} answer={w.get('answer')}", flush=True)
        if a.check_logits:
            t0 = time.time()
            r = check_logits(model, w["input_ids"], device=a.device)
            print(f"LOGITS_CHECK kind={k} {json.dumps(r)} ({time.time()-t0:.0f}s)", flush=True)
            if a.logits_csv and k == kinds[0]:
                import csv
                row = logits_row(a.model, model, f"{k} L{a.len}", r)
                new = not os.path.exists(a.logits_csv)
                with open(a.logits_csv, "a", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(row))
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
            if a.check_only:
                continue
        out = os.path.join(a.outdir, f"{tag}__{k}__L{a.len}.npz")
        if os.path.exists(out):
            print("exists, skipping", out); continue
        t0 = time.time()
        cap = capture(model, w["input_ids"], device=a.device, n_query=a.nq)
        assert cap["layer_idx"].tolist() == full, (cap["layer_idx"].tolist(), full)
        err = C.validate_capture(cap)
        print(f"capture {time.time()-t0:.1f}s  layer_idx={cap['layer_idx'].tolist()}  shapes "
              f"keys={cap['keys'].shape} queries={cap['queries'].shape}  "
              f"VALIDATION max|Δsoftmax|={err:.2e}", flush=True)
        assert err < 5e-2, f"capture validation failed: {err}"
        C.save_fixture(out, cap, {"model": a.model, "kind": k, "T": int(cap["T"]),
                                  "answer": w.get("answer"), "query_region": w["query_region"],
                                  "n_layers_model": int(cfg.num_hidden_layers),
                                  "layer_idx": cap["layer_idx"].tolist(),
                                  **{kk: v for kk, v in w.get("meta", {}).items()
                                     if isinstance(v, (int, float, str, list, tuple))}})
        print(f"saved {out}  ({os.path.getsize(out)/1e6:.1f} MB)  validation OK", flush=True)
