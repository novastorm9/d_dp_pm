#!/usr/bin/env python3
"""
Experiment 1 = Fig. 2 of the paper: the error of the first eigenvector against epsilon for LDP, D-DP-PM, LDP-PM and
LDP-PM (certified), every method at delta <= 1e-5, on Wine, Breast Cancer and Diabetes. The settings are in
config.toml ([exp1]). This script reruns them, recomputes each method's delta on the reported draws, draws the panels,
and compares every number with reference/ (the numbers behind the paper's figure).

    python exp1.py                                    # Wine, Breast Cancer and Diabetes
    python exp1.py --datasets wine --workers 8
    python exp1.py --quick                            # 2 draws and 2 pairs per point: a smoke test of under a minute

Each point reruns D-DP-PM on the 20 reported draws and audits it on 20 pairs x 20 draws (400 audits); the audits are
most of the time (see the README). Every run seeds NumPy's generator from its own seed, so the results do not depend on
--workers.

Output (--out, a new folder; default outputs/exp1_<date>_<time>):
    <file>_grid.png            the paper's panel (error against epsilon, log x axis), under its file name
    fig2_<dataset>.json        every number: per-draw errors, every audit delta
    fig2_<dataset>.csv         one row per epsilon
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
from ddppm import data, methods, plotting, pool, privacy  # noqa: E402

TOL = {"error": 1e-6, "log_delta": 1e-3, "rel": 1e-12}  # the check's tolerances (see check.md)


def seeds(rng):
    return list(range(int(rng[0]), int(rng[1]) + 1))


class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def run_dataset(name, cfg, ex, draws, pairs, eps_keep, log):
    """Every point of one dataset's panel. Returns its results dict."""
    com, e1 = cfg["common"], cfg["exp1"]
    spec = e1["datasets"][name]
    cap, c = float(e1["delta_cap"]), int(com["consensus_steps"])
    t0 = time.time()
    ds = data.load_dataset(name, int(com["agents"]), int(com["split_seed"]))
    log(f"\n{spec['title']}: {ds.X.shape[0]} rows x {ds.X.shape[1]} features, {ds.m} agents of {ds.n_per} rows")
    points = [p for p in spec["points"] if eps_keep is None or float(p["eps"]) in eps_keep]

    # D-DP-PM's runs and audits go to the pool first, so the workers stay busy while LDP and LDP-PM run here
    jobs = []
    for p in points:
        d, e = p["ddppm"], float(p["eps"])
        key = (name, float(d["ridge"]), float(d["alpha_mult"]), float(d["sigma_q_mult"]), d["schedule"], int(d["T"]))
        errs = [ex.submit(pool.task, ("error",) + key + (ns,)) for ns in draws]
        auds = [[ex.submit(pool.task, ("audit",) + key + (s, ns, e)) for ns in draws] for s in pairs]
        jobs.append((errs, auds))

    out = []
    for p, (errs, auds) in zip(points, jobs):
        e, d, lp, lc = float(p["eps"]), p["ddppm"], p["ldppm"], p["ldppm_certified"]
        t1 = time.time()
        ldp_errs, sigma = methods.ldp_errors(ds, e, cap, draws)
        psi = privacy.psi_cert(int(lp["T"]), e, cap) * float(e1["ldppm"]["psi_grid_factor"]) ** int(lp["psi_steps"])
        lp_errs = [methods.ldppm_error(ds, int(lp["T"]), ns, psi, c) for ns in draws]
        lp_final = methods.ldppm_final_check(ds, int(lp["T"]), psi, e, pairs, draws)
        psi_c = privacy.psi_cert(int(lc["T"]), e, cap)
        lc_errs = [methods.ldppm_error(ds, int(lc["T"]), ns, psi_c, c) for ns in draws]
        dd_errs = [f.result() for f in errs]
        got = [[f.result() for f in row] for row in auds]
        audit = [[g[0] for g in row] for row in got]
        worst = max(max(row) for row in audit)
        fallbacks = sum(g[1] for row in got for g in row)
        rec = {"eps": e,
               "ldp": {"sigma": sigma, "errors": ldp_errs, "error": float(np.mean(ldp_errs))},
               "ddppm": dict(d) | {"errors": dd_errs, "error": float(np.mean(dd_errs)),
                                   "error_median": float(np.median(dd_errs)), "audit_log_deltas": audit,
                                   "audit_log_delta_max": worst, "quadrature_fallbacks": fallbacks},
               "ldppm": dict(lp) | {"psi": psi, "errors": lp_errs, "error": float(np.mean(lp_errs)),
                                    "final_check": lp_final},
               "ldppm_certified": dict(lc) | {"psi": psi_c, "errors": lc_errs, "error": float(np.mean(lc_errs))}}
        out.append(rec)
        over = [m for m, v in (("D-DP-PM", worst), ("LDP-PM", lp_final)) if v > np.log(cap)]
        log(f"  eps {e:>5g}: LDP {rec['ldp']['error']:.4f} | D-DP-PM T={d['T']} {rec['ddppm']['error']:.4f}, worst "
            f"audit delta {np.exp(worst):.2e} over {len(pairs)}x{len(draws)}"
            + (f" ({fallbacks} quadrature fallback(s))" if fallbacks else "")
            + f" | LDP-PM T={lp['T']} {rec['ldppm']['error']:.4f}, delta {np.exp(lp_final):.2e}"
            + f" | certified T={lc['T']} {rec['ldppm_certified']['error']:.4f}"
            + (f"  OVER THE CAP: {', '.join(over)}" if over else "") + f"  [{time.time() - t1:.0f} s]")
    return {"dataset": name, "title": spec["title"], "panel": spec["panel"], "file": spec["file"], "cap": cap,
            "reported_draws": draws, "pair_seeds": pairs, "points": out, "seconds": time.time() - t0}


def write_outputs(res, cfg, out, log):
    name = res["dataset"]
    with open(os.path.join(out, f"fig2_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(out, f"fig2_{name}.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["eps", "ldp", "ddppm", "ddppm_T", "ddppm_audit_delta_max", "ldppm", "ldppm_T", "ldppm_delta",
                    "ldppm_certified", "ldppm_certified_T"])
        for r in res["points"]:
            d, p, c = r["ddppm"], r["ldppm"], r["ldppm_certified"]
            w.writerow([f"{r['eps']:g}", f"{r['ldp']['error']:.6f}", f"{d['error']:.6f}", d["T"],
                        f"{np.exp(d['audit_log_delta_max']):.3e}", f"{p['error']:.6f}", p["T"],
                        f"{np.exp(p['final_check']):.3e}", f"{c['error']:.6f}", c["T"]])
    eps_all = [float(e) for e in cfg["exp1"]["epsilons"]]
    eps = [r["eps"] for r in res["points"]]
    if eps != eps_all:
        log(f"  (panels not drawn: only eps {', '.join(f'{e:g}' for e in eps)} ran)")
        return
    curves = [("LDP", [r["ldp"]["error"] for r in res["points"]]),
              ("D-DP-PM", [r["ddppm"]["error"] for r in res["points"]]),
              ("LDP-PM", [r["ldppm"]["error"] for r in res["points"]]),
              ("LDP-PM (certified)", [r["ldppm_certified"]["error"] for r in res["points"]])]
    legend = name in cfg["exp1"]["legend_on"].split(",")
    plotting.panel(curves, eps, os.path.join(out, res["file"] + "_grid.png"), legend)
    log(f"  panel: {res['file']}_grid.png")


def compare(res, ref, full):
    """Rows (eps, quantity, |difference|, tolerance, ok) of this run against the reference. Per-draw errors are compared
    draw by draw (on the draws that ran); the worst deltas only when every pair and draw ran."""
    rows = []
    byeps = {float(p["eps"]): p for p in ref["points"]}
    n = len(res["reported_draws"])
    for r in res["points"]:
        q = byeps[r["eps"]]
        if r["ddppm"]["T"] != q["ddppm"]["T"] or r["ldppm"]["T"] != q["ldppm"]["T"] \
                or r["ldppm_certified"]["T"] != q["ldppm_certified"]["T"]:
            rows.append((r["eps"], "T differs from the reference's", float("nan"), 0.0, False))
            continue
        for label, mine, theirs in (("LDP errors", r["ldp"]["errors"], q["ldp"]["errors"][:n]),
                                    ("D-DP-PM errors", r["ddppm"]["errors"], q["ddppm"]["errors"][:n]),
                                    ("LDP-PM errors", r["ldppm"]["errors"], q["ldppm"]["errors"][:n]),
                                    ("LDP-PM (certified) errors", r["ldppm_certified"]["errors"],
                                     q["ldppm_certified"]["errors"][:n])):
            diff = float(np.max(np.abs(np.asarray(mine) - np.asarray(theirs))))
            rows.append((r["eps"], label, diff, TOL["error"], diff <= TOL["error"]))
        for label, mine, theirs in (("LDP sigma", r["ldp"]["sigma"], q["ldp"]["sigma"]),
                                    ("LDP-PM psi", r["ldppm"]["psi"], q["ldppm"]["psi"]),
                                    ("LDP-PM (certified) psi", r["ldppm_certified"]["psi"], q["ldppm_certified"]["psi"])):
            diff = abs(mine / theirs - 1.0)
            rows.append((r["eps"], label + " (relative)", diff, TOL["rel"], diff <= TOL["rel"]))
        if full:
            for label, mine, theirs in (("D-DP-PM worst audit log delta", r["ddppm"]["audit_log_delta_max"],
                                         q["ddppm"]["audit_log_delta_max"]),
                                        ("LDP-PM log delta", r["ldppm"]["final_check"], q["ldppm"]["final_check"])):
                diff = abs(mine - theirs)
                rows.append((r["eps"], label, diff, TOL["log_delta"], diff <= TOL["log_delta"]))
        for label, v in (("D-DP-PM delta <= cap", r["ddppm"]["audit_log_delta_max"]),
                         ("LDP-PM delta <= cap", r["ldppm"]["final_check"])):
            rows.append((r["eps"], label, float(np.exp(v)), res["cap"], v <= np.log(res["cap"])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.toml"))
    ap.add_argument("--datasets", default=None,
                    help="comma-separated (diabetes, breast_cancer, wine); default: all three")
    ap.add_argument("--eps", default=None, help="only these epsilons, comma-separated (no panels are drawn)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="the first 2 reported draws and the first 2 pairs only")
    ap.add_argument("--out", default=None, help="a new folder (default outputs/exp1_<date>_<time>)")
    ap.add_argument("--reference", default=os.path.join(HERE, "reference"))
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    e1 = cfg["exp1"]
    names = list(e1["datasets"]) if args.datasets is None else args.datasets.split(",")
    unknown = [n for n in names if n not in e1["datasets"]]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; the config has {', '.join(e1['datasets'])}")
    draws, pairs = seeds(e1["reported_draws"]), seeds(e1["pair_seeds"])
    if args.quick:
        draws, pairs = draws[:2], pairs[:2]
    eps_keep = None if args.eps is None else {float(x) for x in args.eps.split(",")}
    out = os.path.abspath(args.out or os.path.join(HERE, "outputs", time.strftime("exp1_%Y%m%d_%H%M%S")))
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} already holds files; pass --out with a new folder")
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "run.log"))
    log(f"Experiment 1 (Fig. 2), {time.strftime('%Y-%m-%d %H:%M')}: {', '.join(names)}")
    log(f"draws {draws[0]}-{draws[-1]} ({len(draws)}), pairs {pairs[0]}-{pairs[-1]} ({len(pairs)})"
        + (" [--quick]" if args.quick else "") + f"; {args.workers} worker(s); Python {platform.python_version()}, "
        f"NumPy {np.__version__}, SciPy {scipy.__version__}, {platform.platform()}")
    settings = {"m": int(cfg["common"]["agents"]), "split_seed": int(cfg["common"]["split_seed"]),
                "consensus_steps": int(cfg["common"]["consensus_steps"]),
                "final_drop": float(cfg["ddppm"]["final_drop"]), "front_offset": float(cfg["ddppm"]["front_offset"])}
    if cfg["common"]["topology"] != "ring":
        sys.exit("only the ring topology is implemented")

    t0 = time.time()
    checks = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=pool.init_worker,
                             initargs=(settings,)) as ex:
        for name in names:
            res = run_dataset(name, cfg, ex, draws, pairs, eps_keep, log)
            write_outputs(res, cfg, out, log)
            ref_path = os.path.join(args.reference, f"fig2_{name}.json")
            if os.path.exists(ref_path):
                with open(ref_path) as f:
                    rows = compare(res, json.load(f), full=not args.quick)
                checks[name] = rows
                bad = [r for r in rows if not r[4]]
                diffs = {}
                for r in rows:
                    if "cap" not in r[1]:
                        diffs[r[1]] = max(diffs.get(r[1], 0.0), r[2])
                log(f"  check against reference: " + ("every number matches" if not bad else
                    f"{len(bad)} of {len(rows)} OUTSIDE the tolerance") + " (largest differences: "
                    + "; ".join(f"{k} {v:.1e}" for k, v in diffs.items()) + ")")
            log(f"  [{res['seconds']:.0f} s]")
    with open(os.path.join(out, "check.md"), "w") as f:
        f.write("# Experiment 1 against reference/\n\nTolerances: errors (sine of the angle, per draw) "
                f"{TOL['error']:g}; log delta {TOL['log_delta']:g}; sigma and psi {TOL['rel']:g} relative. "
                "The worst deltas are compared only when every pair and draw ran (not with --quick).\n")
        for name, rows in checks.items():
            f.write(f"\n## {e1['datasets'][name]['title']}\n\n| eps | quantity | difference | tolerance | ok |\n"
                    "|---|---|---|---|---|\n")
            for eps, label, diff, tol, ok in rows:
                f.write(f"| {eps:g} | {label} | {diff:.2e} | {tol:g} | {'yes' if ok else 'NO'} |\n")
    n_bad = sum(not r[4] for rows in checks.values() for r in rows)
    log(f"\n{'every check passed' if not n_bad else f'{n_bad} check(s) FAILED'} (check.md); saved {out} "
        f"({time.time() - t0:.0f} s)")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
