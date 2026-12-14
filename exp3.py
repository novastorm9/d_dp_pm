#!/usr/bin/env python3
"""
Experiment 3 = Fig. 3 of the paper: D-DP-PM's error and delta against the number of iterations at eps = 5, on Wine,
Breast Cancer and Diabetes, each at its Fig. 2 setting for eps = 5. The settings are in config.toml ([exp3]). For each
T = 2, ..., 14 this script reruns D-DP-PM on the 20 reported draws and audits it on 20 pairs x 20 draws (400 audits),
draws the two panels, and compares every number with reference/ (the numbers behind the paper's figure).

    python exp3.py                       # Wine, Breast Cancer and Diabetes
    python exp3.py --datasets wine --workers 8
    python exp3.py --quick               # 2 draws and 2 pairs per T: a smoke test of a few minutes
    python exp3.py --T 2,8,14            # only these T (no panels are drawn)

The audits at large T are most of the time (see the README). Every run seeds NumPy's generator from its own seed, so the
results do not depend on --workers.

Output (--out, a new folder; default outputs/exp3_<date>_<time>):
    convergnce_n.png           the paper's left panel: the error against the number of iterations (T - 1)
    delta_v_T.png              the paper's right panel: the worst audit delta against the number of iterations
    fig3_<dataset>.json        every number: per-draw errors and every audit delta at each T
    fig3.csv                   one row per dataset and T
    check.md                   every number against reference/
    run.log
"""
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")          # small matrices: one BLAS thread per process is fastest

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import tomllib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ddppm import plotting, pool  # noqa: E402

TOL = {"error": 1e-6, "log_delta": 1e-3}   # the check's tolerances (see check.md)


def seeds(rng):
    return list(range(int(rng[0]), int(rng[1]) + 1))


class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def run_dataset(name, cfg, ex, Ts, draws, pairs, log):
    """Every T of one dataset's curves. Returns its results dict."""
    e3 = cfg["exp3"]
    spec = e3["datasets"][name]
    d = spec["ddppm"]
    eps, cap = float(e3["eps"]), float(e3["delta_cap"])
    t0 = time.time()
    log(f"\n{spec['title']}: ridge {d['ridge']}, schedule {d['schedule']}, alpha x{d['alpha_mult']}, "
        f"sigma_q x{d['sigma_q_mult']}; eps {eps:g}")
    key = (name, float(d["ridge"]), float(d["alpha_mult"]), float(d["sigma_q_mult"]), d["schedule"])
    jobs = []                                               # every T goes to the pool first
    for T in Ts:
        errs = [ex.submit(pool.task, ("error",) + key + (T, ns)) for ns in draws]
        auds = [[ex.submit(pool.task, ("audit",) + key + (T, s, ns, eps)) for ns in draws] for s in pairs]
        jobs.append((T, errs, auds))
    rows = []
    for T, errs, auds in jobs:
        t1 = time.time()
        e = [f.result() for f in errs]
        got = [[f.result() for f in row] for row in auds]
        audit = [[g[0] for g in row] for row in got]
        flat = [v for row in audit for v in row]            # pair by pair, each over the draws
        i = int(np.argmax(flat))
        worst = float(flat[i])
        rec = {"T": T, "iterations": T - 1, "errors": e, "error": float(np.mean(e)), "error_sd": float(np.std(e)),
               "error_median": float(np.median(e)), "audit_log_deltas": audit, "log_delta_max": worst,
               "delta_max": float(np.exp(worst)) if np.isfinite(worst) else 0.0,
               "worst_pair": pairs[i // len(draws)], "worst_draw": draws[i % len(draws)],
               "cases_over_cap": int(sum(v > np.log(cap) for v in flat)), "cases": len(flat),
               "quadrature_fallbacks": int(sum(g[1] for row in got for g in row))}
        rows.append(rec)
        log(f"  T={T:2d} (iterations {T - 1:2d}): error {rec['error']:.4f} (median {rec['error_median']:.4f}), worst "
            f"audit delta {rec['delta_max']:.2e} (pair {rec['worst_pair']}, draw {rec['worst_draw']}), "
            f"{rec['cases_over_cap']}/{len(flat)} over the cap"
            + (f" ({rec['quadrature_fallbacks']} quadrature fallback(s))" if rec["quadrature_fallbacks"] else "")
            + f"  [{time.time() - t1:.0f} s]")
    return {"dataset": name, "title": spec["title"], "eps": eps, "cap": cap, "ddppm": dict(d),
            "reported_draws": draws, "pair_seeds": pairs, "rows": rows, "seconds": time.time() - t0}


def write_outputs(results, cfg, out, log):
    """fig3.csv and, when every T ran, the panels (the datasets in the config's order)."""
    with open(os.path.join(out, "fig3.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "T", "iterations", "error", "error_sd", "error_median", "delta_max", "log_delta_max",
                    "worst_pair", "worst_draw", "cases_over_cap"])
        for res in results:
            for r in res["rows"]:
                w.writerow([res["dataset"], r["T"], r["iterations"], f"{r['error']:.6f}", f"{r['error_sd']:.6f}",
                            f"{r['error_median']:.6f}", f"{r['delta_max']:.4e}", f"{r['log_delta_max']:.4f}",
                            r["worst_pair"], r["worst_draw"], r["cases_over_cap"]])
    T_all = seeds(cfg["exp3"]["T"])
    if any([r["T"] for r in res["rows"]] != T_all for res in results):
        log("  (panels not drawn: not every T ran)")
        return
    for name, key, ylabel in (("convergnce_n", "error", "Error"), ("delta_v_T", "delta_max", "Delta")):
        series = [(res["title"], [r["iterations"] for r in res["rows"]], [r[key] for r in res["rows"]])
                  for res in results]
        plotting.vs_iterations(series, os.path.join(out, name + ".png"), ylabel)
    log("panels: convergnce_n.png, delta_v_T.png")


def compare(res, ref, full):
    """Rows (T, quantity, |difference|, tolerance, ok) of this run against the reference: the per-draw errors draw by
    draw (on the draws that ran), the worst audit delta only when every pair and draw ran."""
    rows = []
    byT = {int(r["T"]): r for r in ref["rows"]}
    n = len(res["reported_draws"])
    for r in res["rows"]:
        q = byT[r["T"]]
        diff = float(np.max(np.abs(np.asarray(r["errors"]) - np.asarray(q["errors"][:n]))))
        rows.append((r["T"], "D-DP-PM errors", diff, TOL["error"], diff <= TOL["error"]))
        if full:
            mine, theirs = r["log_delta_max"], q["log_delta_max"]
            diff = 0.0 if mine == theirs else abs(mine - theirs)
            rows.append((r["T"], "worst audit log delta", diff, TOL["log_delta"], diff <= TOL["log_delta"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.toml"))
    ap.add_argument("--datasets", default=None,
                    help="comma-separated (diabetes, wine, breast_cancer); default: all three")
    ap.add_argument("--T", default=None, help="only these T, comma-separated (no panels are drawn)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="the first 2 reported draws and the first 2 pairs only")
    ap.add_argument("--out", default=None, help="a new folder (default outputs/exp3_<date>_<time>)")
    ap.add_argument("--reference", default=os.path.join(HERE, "reference"))
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    e3 = cfg["exp3"]
    names = list(e3["datasets"]) if args.datasets is None else args.datasets.split(",")
    unknown = [n for n in names if n not in e3["datasets"]]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; the config has {', '.join(e3['datasets'])}")
    names = [n for n in e3["datasets"] if n in names]       # the config's order is the curves' order
    Ts = seeds(e3["T"])
    if args.T is not None:
        keep = {int(x) for x in args.T.split(",")}
        if keep - set(Ts):
            sys.exit(f"--T: {sorted(keep - set(Ts))} not in the config's range {Ts[0]}-{Ts[-1]}")
        Ts = [T for T in Ts if T in keep]
    draws, pairs = seeds(e3["reported_draws"]), seeds(e3["pair_seeds"])
    if args.quick:
        draws, pairs = draws[:2], pairs[:2]
    out = os.path.abspath(args.out or os.path.join(HERE, "outputs", time.strftime("exp3_%Y%m%d_%H%M%S")))
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} already holds files; pass --out with a new folder")
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "run.log"))
    log(f"Experiment 3 (Fig. 3), {time.strftime('%Y-%m-%d %H:%M')}: {', '.join(names)}; T {Ts[0]}-{Ts[-1]} "
        f"({len(Ts)} values)")
    log(f"draws {draws[0]}-{draws[-1]} ({len(draws)}), pairs {pairs[0]}-{pairs[-1]} ({len(pairs)})"
        + (" [--quick]" if args.quick else "") + f"; {args.workers} worker(s); Python {platform.python_version()}, "
        f"NumPy {np.__version__}, SciPy {scipy.__version__}, {platform.platform()}")
    if cfg["common"]["topology"] != "ring":
        sys.exit("only the ring topology is implemented")
    settings = {"m": int(cfg["common"]["agents"]), "split_seed": int(cfg["common"]["split_seed"]),
                "consensus_steps": int(cfg["common"]["consensus_steps"]),
                "final_drop": float(cfg["ddppm"]["final_drop"]), "front_offset": float(cfg["ddppm"]["front_offset"])}

    t0 = time.time()
    results, checks = [], {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=pool.init_worker,
                             initargs=(settings,)) as ex:
        for name in names:
            res = run_dataset(name, cfg, ex, Ts, draws, pairs, log)
            results.append(res)
            with open(os.path.join(out, f"fig3_{name}.json"), "w") as f:
                json.dump(res, f, indent=1)
            ref_path = os.path.join(args.reference, f"fig3_{name}.json")
            if os.path.exists(ref_path):
                with open(ref_path) as f:
                    rows = compare(res, json.load(f), full=not args.quick)
                checks[name] = rows
                bad = [r for r in rows if not r[4]]
                diffs = {}
                for r in rows:
                    diffs[r[1]] = max(diffs.get(r[1], 0.0), r[2])
                log("  check against reference: " + ("every number matches" if not bad else
                    f"{len(bad)} of {len(rows)} OUTSIDE the tolerance") + " (largest differences: "
                    + "; ".join(f"{k} {v:.1e}" for k, v in diffs.items()) + ")")
            log(f"  [{res['seconds']:.0f} s]")
    write_outputs(results, cfg, out, log)
    with open(os.path.join(out, "check.md"), "w") as f:
        f.write("# Experiment 3 against reference/\n\nTolerances: errors (sine of the angle, per draw) "
                f"{TOL['error']:g}; log delta {TOL['log_delta']:g}. The worst deltas are compared only when every pair "
                "and draw ran (not with --quick).\n")
        for name, rows in checks.items():
            f.write(f"\n## {e3['datasets'][name]['title']}\n\n| T | quantity | difference | tolerance | ok |\n"
                    "|---|---|---|---|---|\n")
            for T, label, diff, tol, ok in rows:
                f.write(f"| {T} | {label} | {diff:.2e} | {tol:g} | {'yes' if ok else 'NO'} |\n")
    n_bad = sum(not r[4] for rows in checks.values() for r in rows)
    log(f"\n{'every check passed' if not n_bad else f'{n_bad} check(s) FAILED'} (check.md); saved {out} "
        f"({time.time() - t0:.0f} s)")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
