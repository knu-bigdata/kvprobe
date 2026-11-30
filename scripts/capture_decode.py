import argparse, os, sys, time, gc
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from kveval import capture as C, workloads
import capture as CAP

Q7 = "Qwen/Qwen2.5-7B-Instruct"
_S = {}


def _record(module, query, key, scaling, value):
    li = int(module.layer_idx)
    if query.shape[2] == 1:
        _S["q"].setdefault(li, []).append(query[0, :, 0, :].detach().to("cpu", torch.float32))
        _S["k"][li] = key[0].detach().to("cpu", torch.float32)
        _S["v"][li] = value[0].detach().to("cpu", torch.float32)
        ks = C._repeat_kv(key, module.num_key_value_groups)
        sc = torch.matmul(query[:, :, -1:, :], ks.transpose(2, 3)) * scaling
        _S["val"][li] = torch.nn.functional.softmax(sc, dim=-1, dtype=torch.float32)[0, :, 0, :].detach().cpu()
    _S["scaling"] = float(scaling)
    _S["groups"] = int(module.num_key_value_groups)


def decode_trace(model, input_ids, G, device="cuda"):
    _S.clear(); _S.update(q={}, k={}, v={}, val={})
    eos = set()
    for name in ("eos_token_id",):
        v = getattr(model.generation_config, name, None) or getattr(model.config, name, None)
        if v is not None:
            eos.update(v if isinstance(v, (list, tuple)) else [v])
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    out_tokens = []
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].clone()
        for _ in range(G):
            for e in eos:
                logits[e] = -float("inf")
            tok = int(torch.argmax(logits))
            out_tokens.append(tok)
            out = model(input_ids=torch.tensor([[tok]], device=device), past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1].clone()
    L = model.config.num_hidden_layers
    assert sorted(_S["k"]) == list(range(L)) and all(len(_S["q"][l]) == G for l in range(L))
    keys = torch.stack([_S["k"][l] for l in range(L)]).numpy()
    values = torch.stack([_S["v"][l] for l in range(L)]).numpy()
    queries = torch.stack([torch.stack(_S["q"][l], dim=1) for l in range(L)]).numpy()
    T = keys.shape[2]
    g = _S["groups"]; sc = _S["scaling"]
    val = torch.stack([_S["val"][l] for l in range(L)]).numpy()
    return dict(keys=keys, values=values, queries=queries, val_lastrow=val, scaling=np.float64(sc),
                groups=np.int64(g), T=np.int64(T), n_query=np.int64(G)), out_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--len", type=int, default=8192)
    a = ap.parse_args()
    C.assert_no_tf32()
    C._record = _record
    os.makedirs(a.out, exist_ok=True)
    val_dir = os.path.join(a.out, "validation"); os.makedirs(val_dir, exist_ok=True)
    todo = [k for k in CAP.KINDS if not os.path.exists(os.path.join(a.out, f"{CAP.tag(Q7)}__{k}__L{a.len}.npz"))]
    if not todo:
        return
    CAP.log(f"loading {Q7}")
    tok, model = C.load_model(Q7, device="cuda")
    for k in todo:
        w = workloads.BUILDERS[k](tok, target_len=a.len, seed=0)
        path = os.path.join(a.out, f"{CAP.tag(Q7)}__{k}__L{a.len}.npz")
        t0 = time.time()
        cap, toks = decode_trace(model, w["input_ids"], a.steps)
        cap_s = time.time() - t0
        P = len(w["input_ids"])
        C.save_fixture(path, cap, {"model": Q7, "kind": k, "T": int(cap["T"]), "nominal_L": a.len,
                                   "prompt_len": P, "decode_steps": a.steps,
                                   "generated": tok.decode(toks), "answer": w.get("answer"),
                                   "query_region": [P, int(cap["T"])],
                                   "capture": "decoding queries, exact hook, float32, TF32 off"})
        del cap; gc.collect()
        CAP.finish_trace(val_dir, Q7, k, a.len, path, cap_s)
        CAP.log(f"{k}: generated {tok.decode(toks)!r}")
    del model; gc.collect(); torch.cuda.empty_cache()
    CAP.log("decode traces done")


if __name__ == "__main__":
    main()
