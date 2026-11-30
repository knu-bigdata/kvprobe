import argparse, datetime, gc, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kveval import capture as C, workloads

KINDS = ["needle", "multikey", "vt", "aggregation", "fwe", "kvretrieve", "hotpotqa_long", "plain"]
Q7 = "Qwen/Qwen2.5-7B-Instruct"
OTHERS = ["mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen1.5-7B-Chat", "Qwen/Qwen2.5-0.5B-Instruct",
          "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-14B-Instruct",
          "Qwen/Qwen3-8B", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "ibm-granite/granite-4.2-8b"]
HYBRID = "Qwen/Qwen3.5-9B"
LEN3 = ("needle", "aggregation", "hotpotqa_long")
PLAN = [(Q7, k, 8192) for k in KINDS]
PLAN += [(Q7, k, 32768) for k in LEN3]
PLAN += [("Qwen/Qwen2.5-7B-Instruct-1M", k, 65536) for k in LEN3]
PLAN += [(m, k, 8192) for m in OTHERS for k in KINDS]
PLAN_HYBRID = [(HYBRID, k, 8192) for k in KINDS]

_Q = {}


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def tag(m):
    return m.split("/")[-1]


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


def eval_groups(hkv, max_kv=4):
    return list(range(hkv)) if hkv <= max_kv else [int(g) for g in np.linspace(0, hkv - 1, max_kv, dtype=int)]


def _record(module, query, key, scaling, value):
    li = int(module.layer_idx)
    if li in _Q["want"]:
        _Q["q"][li] = query[0].detach().to("cpu", torch.float32).numpy()
    _Q["groups"] = int(module.num_key_value_groups)
    _Q["seen"].add(li)


def sample_pairs(n_pos, gsize, n_max, seed):
    total = n_pos * gsize
    n = min(n_max, total)
    idx = np.sort(np.random.default_rng(seed).choice(total, n, replace=False))
    return (idx // gsize).astype(np.int32), (idx % gsize).astype(np.int32)


def npz_shape(path, name):
    import zipfile
    with zipfile.ZipFile(path) as zf, zf.open(name + ".npy") as f:
        version = np.lib.format.read_magic(f)
        return np.lib.format._read_array_header(f, version)[0]


def run_one(model, input_ids, fx_path, out_path, device, layer_map):
    z = np.load(fx_path, allow_pickle=True)
    T = int(z["T"])
    assert len(input_ids) == T, (len(input_ids), T)
    stored = z["queries"]
    Pn = int(stored.shape[2])
    n_layers, hkv = npz_shape(fx_path, "keys")[:2]
    sel = spaced_layers(int(n_layers))
    _Q.clear(); _Q.update(q={}, seen=set(), want={layer_map[i] for i in sel})
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    t0 = time.time()
    with torch.no_grad():
        getattr(model, "model", model)(input_ids=ids, use_cache=False)
    fwd = time.time() - t0
    gs = _Q["groups"]
    groups = eval_groups(hkv)
    n_ctx = T - Pn
    d = stored.shape[-1]
    nmax = min(T, n_ctx * gs)
    qtrain = np.empty((len(sel), len(groups), nmax, d), np.float32)
    pos = np.empty((len(sel), len(groups), nmax), np.int32)
    head = np.empty((len(sel), len(groups), nmax), np.int32)
    max_diff = 0.0
    for a, i in enumerate(sel):
        q = _Q["q"][layer_map[i]]
        max_diff = max(max_diff, float(np.abs(q[:, T - Pn:, :] - stored[i]).max()))
        for b, g in enumerate(groups):
            p, h = sample_pairs(n_ctx, gs, nmax, seed=1000 * i + g)
            h = h + g * gs
            qtrain[a, b] = q[h, p, :]
            pos[a, b], head[a, b] = p, h
    np.savez(out_path, qtrain=qtrain, pos=pos, head=head, layers=np.array(sel, np.int64),
             groups=np.array(groups, np.int64), T=np.int64(T), n_query=np.int64(Pn),
             max_diff=np.float64(max_diff), meta=json.dumps({"fixture": os.path.basename(fx_path)}))
    del _Q["q"]; gc.collect()
    return fwd, max_diff, nmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hybrid", action="store_true", help="capture Qwen3.5-9B (run with PYTHONPATH=/opt/hybrid)")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C.assert_no_tf32()
    C._record = _record
    plan = PLAN_HYBRID if a.hybrid else PLAN
    plan = [p for p in plan if not a.only or a.only in f"{tag(p[0])}__{p[1]}__L{p[2]}"]
    by_model = {}
    for p in plan:
        by_model.setdefault(p[0], []).append(p)
    for m, block in by_model.items():
        todo = [(k, L) for _, k, L in block
                if not os.path.exists(os.path.join(a.out, f"{tag(m)}__{k}__L{L}__qtrain.npz"))]
        if not todo:
            continue
        log(f"loading {m}")
        if a.hybrid:
            from kveval import capture_hybrid as CH
            tok, model, _ = CH.load_model(m, device="cuda")
        else:
            tok, model = C.load_model(m, device="cuda")
        for k, L in todo:
            fx = os.path.join(a.fixtures, f"{tag(m)}__{k}__L{L}.npz")
            out = os.path.join(a.out, f"{tag(m)}__{k}__L{L}__qtrain.npz")
            w = workloads.BUILDERS[k](tok, target_len=L, seed=0)
            if a.hybrid:
                lidx = np.load(fx, allow_pickle=True)["layer_idx"].tolist()
                layer_map = {i: int(li) for i, li in enumerate(lidx)}
            else:
                layer_map = {i: i for i in range(model.config.num_hidden_layers)}
            fwd, diff, n = run_one(model, w["input_ids"], fx, out + ".tmp.npz", "cuda", layer_map)
            os.replace(out + ".tmp.npz", out)
            log(f"{tag(m)} {k} L{L}: forward {fwd:.1f}s, {n} training queries per KV head, "
                f"max |recomputed - stored| on the last positions = {diff:.3g}")
        del model; gc.collect(); torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
