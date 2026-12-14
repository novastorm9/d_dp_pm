#!/usr/bin/env python3
"""
Experiment 6 = Fig. 7 of the paper: D-DP-PM run for five eigenvectors one after the other on Breast Cancer and Wine,
each pass at (20, 1e-5), the error s_l of each direction averaged over 20 trials, and the last pass for which the paper's
sufficient condition (98) holds. The settings are in config.toml ([exp6]). On each trial this script runs the five
passes, audits every pass on 20 pairs (each trial's running delta total over passes 1..l must stay within l * 1e-5),
measures what condition (98) needs, draws the figure, and compares every number with reference/ (the numbers behind the
paper's figure).

    python exp6.py                       # Breast Cancer and Wine
    python exp6.py --quick               # the first 2 trials and the first 2 pairs: a smoke test of about a minute
    python exp6.py --datasets wine       # one panel

Every run seeds NumPy's generator from its own seed, so the results do not depend on --workers.

Output (--out, a new folder; default outputs/exp6_<date>_<time>):
    rank_eps20_per_pass.png    the paper's figure, under its file name
    rank_<dataset>.json        every number: per-trial errors, Delta_l, condition terms, marks, every audit delta
    rank.csv                   one row per dataset and pass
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
from ddppm import plotting, pool, rank  # noqa: E402

TOL = {"error": 1e-6, "log_delta": 1e-3, "rel": 1e-6}    # the check's tolerances (see check.md)


def seeds(rng):
    return list(range(int(rng[0]), int(rng[1]) + 1))


class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def logdiff(a, b):
    return 0.0 if a == b else abs(a - b)


def log_or_minus_inf(v):
    return float(np.log(v)) if v > 0 else -np.inf


def run_dataset(name, cfg, ex, trials, pairs, log):
    """Every trial of one dataset. Returns its results dict."""
    com, e6 = cfg["common"], cfg["exp6"]
    spec = e6["datasets"][name]
    specs = tuple((p["schedule"], int(p["T"])) for p in spec["pass_settings"])
    r, eps, cap = len(specs), float(e6["eps"]), float(e6["delta_cap"])
    ridge, off = float(e6["ridge"]), int(e6["seed_offset"])
    t0 = time.time()
    rk = rank.rank_data(name, int(com["agents"]), int(com["split_seed"]), ridge, r)
    n = rk.n_rows
    log(f"\n{spec['title']}: {r} passes at (eps, delta) = ({eps:g}, {cap:g}) each, ridge {ridge:g} | "
        + ", ".join(f"pass {l} {sh} T={T} (alpha {rk.alpha[l - 1]:.4g})" for l, (sh, T) in enumerate(specs, start=1)))
    audits = [[[ex.submit(pool.rank_task, ("audit", name, ridge, specs, l, s, ns, eps, off)) for s in pairs]
               for ns in trials] for l in range(1, r + 1)]
    meas = [ex.submit(pool.rank_task, ("measure", name, ridge, specs, ns, off)) for ns in trials]
    got = [[[f.result() for f in row] for row in per_l] for per_l in audits]       # [pass][trial][pair]
    worst = [[max(g[0] for g in row) for row in per_l] for per_l in got]          # [pass][trial], log delta
    running = np.cumsum(np.exp(np.array(worst)), axis=0)                          # [pass][trial], running total
    within = [bool(np.all(running[l] <= (l + 1) * cap)) for l in range(r)]
    fallbacks = int(sum(g[1] for per_l in got for row in per_l for g in row))
    per_trial = []
    for i, f in enumerate(meas):
        per = f.result()
        cond = rank.condition(per, rk.lam, n)
        for j, p in enumerate(per):
            p.update(a=cond["a"][j], B=cond["B"][j], g=cond["g"][j], condition=cond["condition"][j],
                     worst_log_delta=worst[j][i], audit_log_deltas=[g[0] for g in got[j][i]])
        per_trial.append({"trial": trials[i], "mark": cond["mark"], "passes": per})
    s_mean = [float(np.mean([t["passes"][l]["s"] for t in per_trial])) for l in range(r)]
    delta_med = [float(np.median([t["passes"][l]["Delta"] for t in per_trial])) for l in range(r)]
    gaps = [float(rk.lam[l] - rk.lam[l + 1]) for l in range(r)]
    marks = [t["mark"] for t in per_trial]
    mark_median = float(np.median(marks))
    for l in range(r):
        log(f"  pass {l + 1}: error s_l {s_mean[l]:.3f} (mean over {len(trials)} trials), Delta_l {delta_med[l]:.3g} "
            f"(median) against the gap g_l {gaps[l]:.4g}, worst audit delta {np.exp(max(worst[l])):.2e}, running total "
            f"within {(l + 1) * cap:g} on {int(np.sum(running[l] <= (l + 1) * cap))}/{len(trials)} trials")
    log(f"  condition (98): mark (the last pass it holds through) median {mark_median:g}; per trial "
        + ", ".join(f"{v}: {marks.count(v)}" for v in sorted(set(marks)))
        + (f" | {fallbacks} quadrature fallback(s)" if fallbacks else "")
        + ("" if all(within) else "  A RUNNING TOTAL IS OVER ITS CAP"))
    return {"dataset": name, "title": spec["title"], "eps": eps, "cap": cap, "ridge": ridge, "passes": list(specs),
            "alpha": [float(a) for a in rk.alpha], "lambda": [float(x) for x in rk.lam], "gaps": gaps, "rows": n,
            "trials": trials, "pair_seeds": pairs, "per_trial": per_trial, "s_mean": s_mean, "Delta_median": delta_med,
            "mark_median": mark_median, "running_total": running.tolist(), "running_within": within,
            "quadrature_fallbacks": fallbacks, "seconds": time.time() - t0}


def compare(res, ref, full):
    """Rows (quantity, |difference|, tolerance, ok): every trial's s_l, s_l (full) and Delta_l (on the trials that ran)
    and, when every trial and pair ran, each pass's worst delta per trial, every trial's mark and the median mark."""
    rows = []
    n = len(res["trials"])
    mine = {"s": [t["passes"][l]["s"] for t in res["per_trial"] for l in range(5)],
            "s_full": [t["passes"][l]["s_full"] for t in res["per_trial"] for l in range(5)],
            "Delta": [t["passes"][l]["Delta"] for t in res["per_trial"] for l in range(5)]}
    theirs = {k: [t[k][l] for t in ref["trials"][:n] for l in range(5)] for k in mine}
    for label, k in (("s_l per trial", "s"), ("s_l (full) per trial", "s_full")):
        diff = float(np.max(np.abs(np.asarray(mine[k]) - np.asarray(theirs[k]))))
        rows.append((label, diff, TOL["error"], diff <= TOL["error"]))
    diff = max(abs(a - b) / abs(b) if b else abs(a - b) for a, b in zip(mine["Delta"], theirs["Delta"]))   # Delta_1 = 0
    rows.append(("Delta_l per trial (relative)", float(diff), TOL["rel"], diff <= TOL["rel"]))
    if full:
        diff = max(logdiff(t["passes"][l]["worst_log_delta"], log_or_minus_inf(q["worst_delta"][l]))
                   for t, q in zip(res["per_trial"], ref["trials"]) for l in range(5))
        rows.append(("each pass's worst log delta per trial", diff, TOL["log_delta"], diff <= TOL["log_delta"]))
        same = sum(t["mark"] == q["mark"] for t, q in zip(res["per_trial"], ref["trials"]))
        rows.append(("trials whose mark matches", float(len(ref["trials"]) - same), 0.0, same == len(ref["trials"])))
        rows.append(("median mark", abs(res["mark_median"] - ref["mark_median"]), 0.0,
                     res["mark_median"] == ref["mark_median"]))
    rows.append(("running delta total within l * cap, every pass", float(not all(res["running_within"])), 0.0,
                 all(res["running_within"])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.toml"))
    ap.add_argument("--datasets", default=None, help="comma-separated (breast_cancer, wine); default: both")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="the first 2 trials and the first 2 pairs only")
    ap.add_argument("--out", default=None, help="a new folder (default outputs/exp6_<date>_<time>)")
    ap.add_argument("--reference", default=os.path.join(HERE, "reference"))
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    e6 = cfg["exp6"]
    names = list(e6["datasets"]) if args.datasets is None else args.datasets.split(",")
    unknown = [n for n in names if n not in e6["datasets"]]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; the config has {', '.join(e6['datasets'])}")
    names = [n for n in e6["datasets"] if n in names]             # the config's order is the panels' order
    trials, pairs = seeds(e6["reported_draws"]), seeds(e6["pair_seeds"])
    if args.quick:
        trials, pairs = trials[:2], pairs[:2]
    out = os.path.abspath(args.out or os.path.join(HERE, "outputs", time.strftime("exp6_%Y%m%d_%H%M%S")))
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} already holds files; pass --out with a new folder")
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "run.log"))
    log(f"Experiment 6 (Fig. 7), {time.strftime('%Y-%m-%d %H:%M')}: {', '.join(names)}")
    log(f"trials {trials[0]}-{trials[-1]} ({len(trials)}), pairs {pairs[0]}-{pairs[-1]} ({len(pairs)})"
        + (" [--quick]" if args.quick else "") + f"; {args.workers} worker(s); Python {platform.python_version()}, "
        f"NumPy {np.__version__}, SciPy {scipy.__version__}, {platform.platform()}")
    if cfg["common"]["topology"] != "ring":
        sys.exit("only the ring topology is implemented")
    if int(e6["passes"]) != 5 or any(len(e6["datasets"][n]["pass_settings"]) != 5 for n in names):
        sys.exit("the reference holds five passes per dataset")
    settings = {"m": int(cfg["common"]["agents"]), "split_seed": int(cfg["common"]["split_seed"]),
                "consensus_steps": int(cfg["common"]["consensus_steps"]),
                "final_drop": float(cfg["ddppm"]["final_drop"]), "front_offset": float(cfg["ddppm"]["front_offset"])}

    t0 = time.time()
    results, checks = [], {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=pool.init_worker,
                             initargs=(settings,)) as ex:
        for name in names:
            res = run_dataset(name, cfg, ex, trials, pairs, log)
            results.append(res)
            with open(os.path.join(out, f"rank_{name}.json"), "w") as f:
                json.dump(res, f, indent=1)
            ref_path = os.path.join(args.reference, f"rank_{name}.json")
            if os.path.exists(ref_path):
                with open(ref_path) as f:
                    rows = compare(res, json.load(f), full=not args.quick)
                checks[name] = rows
                bad = [r for r in rows if not r[3]]
                diffs = {r[0]: r[1] for r in rows if r[2] > 0}
                log("  check against reference: " + ("every number matches" if not bad else
                    f"{len(bad)} of {len(rows)} OUTSIDE the tolerance") + " (largest differences: "
                    + "; ".join(f"{k} {v:.1e}" for k, v in diffs.items()) + ")")
            log(f"  [{res['seconds']:.0f} s]")
    plotting.rank_figure([(res["dataset"], res["s_mean"], res["mark_median"]) for res in results],
                         os.path.join(out, "rank_eps20_per_pass.png"), e6["mark_label"], e6["legend_on"].split(","))
    log("figure: rank_eps20_per_pass.png")
    with open(os.path.join(out, "rank.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "pass", "schedule", "T", "s_l mean", "Delta_l median", "g_l", "worst audit delta",
                    "mark median"])
        for res in results:
            for l, (sh, T) in enumerate(res["passes"]):
                wl = max(t["passes"][l]["worst_log_delta"] for t in res["per_trial"])
                w.writerow([res["dataset"], l + 1, sh, T, f"{res['s_mean'][l]:.4f}", f"{res['Delta_median'][l]:.4g}",
                            f"{res['gaps'][l]:.4g}", f"{np.exp(wl):.3e}", f"{res['mark_median']:g}"])
    with open(os.path.join(out, "check.md"), "w") as f:
        f.write("# Experiment 6 against reference/\n\nTolerances: errors (per trial) "
                f"{TOL['error']:g}; Delta_l {TOL['rel']:g} relative; log delta {TOL['log_delta']:g}; marks exactly. The "
                "deltas and marks are compared only when every trial and pair ran (not with --quick).\n")
        for name, rows in checks.items():
            f.write(f"\n## {e6['datasets'][name]['title']}\n\n| quantity | difference | tolerance | ok |\n|---|---|---|---|\n")
            for label, diff, tol, ok in rows:
                f.write(f"| {label} | {diff:.2e} | {tol:g} | {'yes' if ok else 'NO'} |\n")
    n_bad = sum(not r[3] for rows in checks.values() for r in rows)
    log(f"\n{'every check passed' if not n_bad else f'{n_bad} check(s) FAILED'} (check.md); saved {out} "
        f"({time.time() - t0:.0f} s)")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
