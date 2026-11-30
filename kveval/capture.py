from __future__ import annotations
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward

_BUF = {}
HOOK = "kveval_capture"
DEFAULT_IMPL = "sdpa"


def assert_no_tf32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0":
        raise SystemExit("refusing to capture: TORCH_ALLOW_TF32_CUBLAS_OVERRIDE is set, "
                         "float32 cuBLAS matmuls would run in TF32; set it to 0")


def _repeat_kv(x, n):
    if n == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n, t, d).reshape(b, h * n, t, d)


def _record(module, query, key, scaling, value):
    li = int(module.layer_idx)
    P = _BUF["n_query"]
    out = _BUF.get("out")
    if out is not None:
        out["keys"][li] = key[0].detach().to("cpu", torch.float32).numpy()
        out["values"][li] = value[0].detach().to("cpu", torch.float32).numpy()
        out["queries"][li] = query[0, :, -P:, :].detach().to("cpu", torch.float32).numpy()
        _BUF["key"][li] = True
    else:
        _BUF["key"][li] = key.detach().to("cpu", torch.float32)
        _BUF["value"][li] = value.detach().to("cpu", torch.float32)
        _BUF["query"][li] = query[:, :, -P:, :].detach().to("cpu", torch.float32)
    _BUF["scaling"] = float(scaling)
    _BUF["groups"] = int(module.num_key_value_groups)
    ks = _repeat_kv(key, module.num_key_value_groups)
    last = query[:, :, -1:, :]
    sc = torch.matmul(last, ks.transpose(2, 3)) * scaling
    aw_last = F.softmax(sc, dim=-1, dtype=torch.float32)
    del ks
    if out is not None:
        out["val_lastrow"][li] = aw_last[0, :, 0, :].detach().to("cpu", torch.float32).numpy()
    else:
        _BUF["val_lastrow"][li] = aw_last[0, :, 0, :].detach().to("cpu", torch.float32)


def _capture_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    _record(module, query, key, scaling, value)
    return sdpa_attention_forward(module, query, key, value, attention_mask,
                                  dropout=dropout, scaling=scaling, **kw)


ALL_ATTENTION_FUNCTIONS.register(HOOK, _capture_attn)
try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    ALL_MASK_ATTENTION_FUNCTIONS.register(HOOK, sdpa_mask)
except ImportError:
    pass


def load_model(model_id, device="mps", dtype=torch.float32):
    assert_no_tf32()
    tok = AutoTokenizer.from_pretrained(model_id)
    if device == "cpu":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, attn_implementation=HOOK, low_cpu_mem_usage=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, attn_implementation=HOOK, device_map=device)
    model.eval()
    return tok, model


def capture(model, input_ids, device="mps", n_query=64):
    c = model.config
    L, Hq, Hkv = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads
    d = getattr(c, "head_dim", None) or c.hidden_size // Hq
    T = len(input_ids)
    P = min(n_query, T)
    out = dict(keys=np.empty((L, Hkv, T, d), np.float32), values=np.empty((L, Hkv, T, d), np.float32),
               queries=np.empty((L, Hq, P, d), np.float32), val_lastrow=np.empty((L, Hq, T), np.float32))
    _BUF.clear()
    _BUF.update(key={}, value={}, query={}, val_lastrow={}, n_query=n_query, out=out)
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        base = getattr(model, "model", model)
        base(input_ids=ids, use_cache=False)
    assert sorted(_BUF["key"]) == list(range(L)), "hook did not fire on every layer"
    _BUF.pop("out")
    return dict(**out, scaling=np.float64(_BUF["scaling"]), groups=np.int64(_BUF["groups"]),
                T=np.int64(T), n_query=np.int64(n_query))


def _set_impl(model, impl):
    model.set_attn_implementation(impl)
    return model.config._attn_implementation


def check_logits(model, input_ids, device="cuda", impls=(HOOK, DEFAULT_IMPL), chunk=512):
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    hs, fired = {}, {}
    for impl in impls:
        _set_impl(model, impl)
        _BUF.clear()
        _BUF.update(key={}, value={}, query={}, val_lastrow={}, n_query=1)
        with torch.no_grad():
            hs[impl] = getattr(model, "model", model)(input_ids=ids, use_cache=False).last_hidden_state[0]
        fired[impl] = len(_BUF["key"])
    _set_impl(model, HOOK)
    ref = hs[impls[-1]]
    out = {"n_pos": int(ref.shape[0]), "hook_layers": fired}
    with torch.no_grad():
        lm = model.get_output_embeddings()
        for impl in impls[:-1]:
            dl, agree, lmax = 0.0, 0, 0.0
            for s in range(0, ref.shape[0], chunk):
                la, lb = lm(hs[impl][s:s + chunk]), lm(ref[s:s + chunk])
                dl = max(dl, float((la - lb).abs().max()))
                lmax = max(lmax, float(lb.abs().max()))
                agree += int((la.argmax(-1) == lb.argmax(-1)).sum())
            out[impl] = dict(max_abs_logit_diff=dl, max_abs_hidden_diff=float(
                (hs[impl] - ref).abs().max()), argmax_agree=agree, max_abs_logit=lmax)
    return out


def validate_capture(cap, n_heads=4, n_layers=4, tol=2e-2):
    keys, queries = cap["keys"].astype(np.float64), cap["queries"].astype(np.float64)
    val, scaling, groups = cap["val_lastrow"].astype(np.float64), float(cap["scaling"]), int(cap["groups"])
    L, Hq, T = val.shape
    max_err = 0.0
    for l in np.linspace(0, L - 1, n_layers, dtype=int):
        for h in np.linspace(0, Hq - 1, n_heads, dtype=int):
            g = h // groups
            s = scaling * (keys[l, g] @ queries[l, h, -1])
            a = np.exp(s - s.max()); a /= a.sum()
            max_err = max(max_err, float(np.abs(a - val[l, h]).max()))
    return max_err


def save_fixture(path, cap, meta):
    np.savez_compressed(path, meta=json.dumps(meta), **cap)
