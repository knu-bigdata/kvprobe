import argparse, os, sys, time, gc
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from kveval import capture as C, workloads
import capture as CAP

Q7 = "Qwen/Qwen2.5-7B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--len", type=int, default=8192)
    ap.add_argument("--kinds", default=None, help="comma list of workloads (default: all eight)")
    a = ap.parse_args()
    C.assert_no_tf32()
    seeds = [int(s) for s in a.seeds.split(",")]
    kinds = a.kinds.split(",") if a.kinds else CAP.KINDS
    todo = [(s, k) for s in seeds for k in kinds
            if not os.path.exists(os.path.join(a.out, f"s{s}", f"{CAP.tag(Q7)}__{k}__L{a.len}.npz"))]
    if not todo:
        return
    CAP.log(f"loading {Q7}")
    tok, model = C.load_model(Q7, device="cuda")
    for s, k in todo:
        d = os.path.join(a.out, f"s{s}"); os.makedirs(d, exist_ok=True)
        val_dir = os.path.join(d, "validation"); os.makedirs(val_dir, exist_ok=True)
        path = os.path.join(d, f"{CAP.tag(Q7)}__{k}__L{a.len}.npz")
        w = workloads.BUILDERS[k](tok, target_len=a.len, seed=s)
        T = len(w["input_ids"])
        if abs(T - a.len) / a.len > CAP.tol(k):
            CAP.log(f"length {k} seed {s}: T={T} outside tolerance, not captured")
            continue
        t0 = time.time()
        cap = C.capture(model, w["input_ids"], device="cuda", n_query=96)
        cap_s = time.time() - t0
        C.save_fixture(path, cap, {"model": Q7, "kind": k, "T": int(cap["T"]), "nominal_L": a.len, "seed": s,
                                   "answer": w.get("answer"), "query_region": w["query_region"],
                                   "capture": "exact hook, float32, TF32 off",
                                   **{kk: v for kk, v in w.get("meta", {}).items()
                                      if isinstance(v, (int, float, str, list, tuple))}})
        del cap; gc.collect()
        CAP.finish_trace(val_dir, Q7, k, a.len, path, cap_s)
    del model; gc.collect(); torch.cuda.empty_cache()
    CAP.log("seeds done")


if __name__ == "__main__":
    main()
