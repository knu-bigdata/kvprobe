import argparse, glob, os, sys
import pandas as pd

CELL = ["layer", "kv_head", "q_head", "qpos", "budget_k"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("--tol", type=float, default=1e-12)
    a = ap.parse_args()
    rows, bad = [], 0
    for f in sorted(glob.glob(os.path.join(a.results, "kvmethods__*.csv"))):
        b = os.path.basename(f)[len("kvmethods__"):-4]
        ip = os.path.join(a.results, f"intrinsic__{b}.csv")
        if not os.path.exists(ip):
            rows.append(dict(trace=b, status="no intrinsic file")); continue
        r = pd.read_csv(f, usecols=CELL + ["method", "err_keyonly", "err_oracle"])
        i = pd.read_csv(ip, usecols=CELL + ["primitive", "err_ceiling"])
        i = i[i.primitive == "exact"].drop_duplicates(CELL)
        m = r.merge(i, on=CELL, how="left")
        o = m[m.method == "oracle"]
        d1 = (o.err_keyonly - o.err_oracle).abs().max()
        d2 = (m.err_oracle - m.err_ceiling).abs().max()
        unmatched = int(m.err_ceiling.isna().sum())
        ok = unmatched == 0 and d1 <= a.tol and d2 <= a.tol
        bad += not ok
        rows.append(dict(trace=b, rule_rows=len(r), unmatched=unmatched, oracle_vs_col=d1,
                         col_vs_harness=d2, status="ok" if ok else "MISMATCH"))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t[t.status != "ok"].to_string(index=False) if (t.status != "ok").any() else "all traces ok")
    print(f"{len(t)} rule files checked; {int((t.status == 'ok').sum())} ok; "
          f"max |oracle row - err_oracle| {t.oracle_vs_col.max():.2e}; "
          f"max |err_oracle - harness err_ceiling| {t.col_vs_harness.max():.2e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
