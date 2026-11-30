import argparse, collections, glob, json, os, re, subprocess, sys, time, zipfile
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
SAMPLING_ZOO = json.dumps([{"name": "exact"}, {"name": "sample", "proposal": "norm"},
                           {"name": "sample", "proposal": "simhash", "nbits": 64}])
KINDS = ("harness", "kvmethods", "value_oracle", "index_ndis", "valuequant", "sampling",
         "trace_checks", "drift")


def npz_shape(f, key):
    with zipfile.ZipFile(f) as z, z.open(key + ".npy") as fh:
        v = np.lib.format.read_magic(fh)
        rd = (np.lib.format.read_array_header_1_0 if v == (1, 0)
              else np.lib.format.read_array_header_2_0)
        return rd(fh)[0]


def spaced_layers(nl, n=8):
    return sorted(set(round(i * (nl - 1) / (n - 1)) for i in range(n)))


def ctx_of(name):
    return int(re.search(r"__L(\d+)", name).group(1))


def budgets_for(L):
    if L >= 65536:
        return "64,128,256,512,1024,2048"
    return "16,32,64,128,256" if L <= 8192 else "16,32,64,128,256,512,1024"


def grid_args(fx, L):
    layers = ",".join(map(str, spaced_layers(npz_shape(fx, "keys")[0])))
    return ["--layers", layers, "--n_pos", "8", "--max_kv_heads", "8", "--budgets", budgets_for(L)]


def harness_cmd(fx, L, out, zoo=None, stream=False):
    c = [PY, "-m", "kveval.harness", "--fixture", fx, "--qheads_per_group", "2",
         "--out", out] + grid_args(fx, L)
    return c + (["--zoo", zoo] if zoo else []) + (["--stream_layers"] if stream else [])


def trace_jobs(b, fx, res):
    parts = os.path.join(res, "parts")
    L = ctx_of(b); long_ = L >= 65536
    fsize = os.path.getsize(os.path.realpath(fx)) / 1e9
    nl = npz_shape(fx, "keys")[0]
    jobs = []

    def add(kind, cmd, threads, out, mem_factor=1.1):
        if not os.path.exists(out):
            jobs.append(dict(name=f"{kind}:{b}", cmd=cmd, threads=threads, long=long_, out=out,
                             kind=kind, mem=fsize * mem_factor + 1.0))

    if "multiturn" in b:
        o = os.path.join(res, f"drift__{b}.csv")
        add("drift", [PY, "scripts/run_drift.py", fx, "--out", o]
            + (["--layers", "0,9,18,27"] if L >= 32768 else []), 12, o)
    else:
        o = os.path.join(res, f"intrinsic__{b}.csv")
        add("harness", harness_cmd(fx, L, o, stream=long_), 8 if long_ else 2, o,
            min(1.0, 8.0 / nl) * 1.1 if long_ else 1.1)
        o = os.path.join(res, f"kvmethods__{b}.csv")
        add("kvmethods", [PY, "scripts/run_kvmethods.py", fx, "--qpg", "2", "--out", o]
            + grid_args(fx, L), 1, o)
        o = os.path.join(parts, f"value_oracle__{b}.csv")
        add("value_oracle", [PY, "scripts/run_value_oracle.py", fx, "--out", o,
                             "--check_bruteforce", "16"], 1, o)
        o = os.path.join(parts, f"index_ndis__{b}.csv")
        add("index_ndis", [PY, "scripts/run_index_ndis.py", fx, "--out", o], 1, o, 0.55)
        o = os.path.join(res, f"valuequant__{b}.csv")
        add("valuequant", [PY, "scripts/run_value_quant.py", fx, "--qpg", "2", "--out", o]
            + grid_args(fx, L), 1, o)
        if b.startswith("Qwen2.5-7B-Instruct__") and L == 8192:
            o = os.path.join(res, f"sampling__{b}.csv")
            add("sampling", harness_cmd(fx, L, o, SAMPLING_ZOO), 1, o)
    o = os.path.join(parts, f"trace_checks__{b}.csv")
    add("trace_checks", [PY, "scripts/run_trace_checks.py", fx, "--out", o], 1, o)
    return jobs


def merge(res):
    parts = os.path.join(res, "parts")
    for prefix, out in (("value_oracle", "value_oracle.csv"), ("index_ndis", "index_ndis.csv"),
                        ("trace_checks", "trace_checks.csv")):
        fs = sorted(f for f in glob.glob(os.path.join(parts, f"{prefix}__*.csv"))
                    if "bruteforce_check" not in f)
        if fs:
            pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).to_csv(
                os.path.join(res, out), index=False)
            print(f"{out}: {len(fs)} traces")
    fs = sorted(glob.glob(os.path.join(parts, "value_oracle__*__bruteforce_check.csv")))
    if fs:
        pd.concat([pd.read_csv(f).assign(trace=os.path.basename(f).split("__bruteforce")[0])
                   for f in fs], ignore_index=True).to_csv(
            os.path.join(res, "check_value_greedy_bruteforce.csv"), index=False)


def run(a):
    logs = os.path.join(a.results, "logs")
    for d in (a.results, os.path.join(a.results, "parts"), logs):
        os.makedirs(d, exist_ok=True)
    pending = collections.deque()
    for fx in sorted(glob.glob(os.path.join(a.fixtures, "*.npz"))):
        b = os.path.basename(fx)[:-4]
        if a.only and a.only not in b:
            continue
        pending.extend(j for j in trace_jobs(b, fx, a.results)
                       if not a.kinds or j["kind"] in a.kinds.split(","))
    running, failed = {}, []
    while pending or running:
        for p, j in list(running.items()):
            if p.poll() is not None:
                with open(os.path.join(logs, f"{j['kind']}.log"), "a") as f:
                    f.write(f"[{time.strftime('%F %T')}] {j['name']} rc={p.returncode} "
                            f"{time.time() - j['t0']:.0f}s\n")
                if p.returncode:
                    failed.append(j["name"])
                j["fh"].close(); del running[p]
        used = sum(j["threads"] for j in running.values())
        mem = sum(j["mem"] for j in running.values())
        long_busy = sum(j["long"] for j in running.values()) >= a.max_long
        for _ in range(len(pending)):
            j = pending.popleft()
            fits = (used + j["threads"] <= a.threads and mem + j["mem"] <= a.mem_gb) or not running
            if fits and not (j["long"] and long_busy):
                env = dict(os.environ, OMP_NUM_THREADS=str(j["threads"]),
                           OPENBLAS_NUM_THREADS=str(j["threads"]), MKL_NUM_THREADS=str(j["threads"]))
                j["fh"] = open(os.path.join(logs, f"{j['kind']}.log"), "a")
                j["fh"].write(f"\n$ {' '.join(j['cmd'])}\n"); j["fh"].flush()
                j["t0"] = time.time()
                running[subprocess.Popen(j["cmd"], cwd=ROOT, env=env, stdout=j["fh"],
                                         stderr=subprocess.STDOUT)] = j
                used += j["threads"]; mem += j["mem"]
                long_busy = sum(x["long"] for x in running.values()) >= a.max_long
            else:
                pending.append(j)
        time.sleep(a.poll)
    merge(a.results)
    print("experiments done; failed:", failed)
    if failed:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "fixtures"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "full"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mem_gb", type=float, default=55.0)
    ap.add_argument("--max_long", type=int, default=1)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--kinds", default="", help="comma list of job kinds: " + ",".join(KINDS))
    ap.add_argument("--only", default=None, help="only traces whose name contains this string")
    ap.add_argument("--merge", action="store_true", help="only merge the per-trace parts")
    a = ap.parse_args()
    if a.merge:
        merge(a.results)
    else:
        run(a)


if __name__ == "__main__":
    main()
