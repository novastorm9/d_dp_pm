#!/usr/bin/env python3
"""
Experiment 5 = Figs. 5-6 and Table III of the paper: a two-dimensional distance embedding of Wine and Breast Cancer
from the top two eigenvectors, under a total budget of (30, 1e-5) split over the two passes, for D-DP-PM, LDP and LDP-PM.
The settings are in config.toml ([exp5]). On each of the 20 trials this script runs every method's two passes, audits
D-DP-PM's two passes on 20 pairs (the worst pair of each pass, summed, must be within the cap), checks LDP-PM's
bound, draws the paper's panels from each method's median-error trial (the configured shown_trials, checked to be
median trials), writes Table III's numbers, and compares every number with reference/ (the numbers behind the paper's
figures and table).

    python exp5.py                       # Wine and Breast Cancer
    python exp5.py --quick               # the first 2 trials and the first 2 pairs: a smoke test of about a minute
    python exp5.py --datasets wine

Every run seeds NumPy's generator from its own seed, so the results do not depend on --workers.

Output (--out, a new folder; default outputs/exp5_<date>_<time>):
    <ds>_epstot30_ownsig_mds_{true,ddppm,ldp_lim,ldppm}.png    Fig. 5's panels, under the paper's file names
    <ds>_epstot30_ownsig_mds_shepard_nomatched.png            Fig. 6's panel
    table3.csv                 Table III: each method's mean (sd) Procrustes error, and the trial each panel shows
    embedding_<ds>.json        every number: per-trial errors, every audit delta, the final checks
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
from scipy.spatial import procrustes  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ddppm import embedding, methods, plotting, pool, privacy  # noqa: E402

TOL = {"error": 1e-6, "log_delta": 1e-3, "rel": 1e-12}   # the check's tolerances (see check.md)
METHODS = ("ddppm", "ldp_lim", "ldppm")                  # Fig. 5's panel names: D-DP-PM, LDP, LDP-PM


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
    """Every trial of one dataset. Returns (its results dict, the embeddings {method: [per trial]}, the dataset)."""
    com, e5 = cfg["common"], cfg["exp5"]
    spec = e5["datasets"][name]
    e1, e2 = (float(v) for v in spec["eps"])
    cap, off, c = float(e5["delta_cap"]), int(e5["pass2_seed_offset"]), int(com["consensus_steps"])
    cap_pass = cap / 2
    ridge, d1, d2 = float(spec["ddppm_ridge"]), spec["ddppm_pass1"], spec["ddppm_pass2"]
    l1, l2 = spec["ldppm_pass1"], spec["ldppm_pass2"]
    t0 = time.time()
    ed = embedding.embed_data(name, int(com["agents"]), int(com["split_seed"]), ridge)
    log(f"\n{spec['title']}: eps {e1:g} + {e2:g}, each pass at delta {cap_pass:g} | D-DP-PM ridge {ridge:g}, pass 1 "
        f"{d1['schedule']} T={d1['T']}, pass 2 {d2['schedule']} T={d2['T']} | LDP-PM T={l1['T']} and {l2['T']}")
    sh1, T1, sh2, T2 = d1["schedule"], int(d1["T"]), d2["schedule"], int(d2["T"])
    jobs_trial = [ex.submit(pool.embed_task, ("trial", name, ridge, sh1, T1, sh2, T2, ns, off)) for ns in trials]
    jobs_a1 = [[ex.submit(pool.embed_task, ("audit1", name, ridge, sh1, T1, s, ns, e1)) for s in pairs] for ns in trials]
    jobs_a2 = [[ex.submit(pool.embed_task, ("audit2", name, ridge, sh1, T1, sh2, T2, s, ns, e2, off)) for s in pairs]
               for ns in trials]

    # LDP-PM and LDP run here while the pool works on D-DP-PM
    grid = float(e5["psi_grid_factor"])
    psi1 = privacy.psi_cert(int(l1["T"]), e1, cap_pass) * grid ** int(l1["psi_steps"])
    psi2 = privacy.psi_cert(int(l2["T"]), e2, cap_pass) * grid ** int(l2["psi_steps"])
    lp = [embedding.ldppm_trial(ed, int(l1["T"]), psi1, int(l2["T"]), psi2, ns, off, c) for ns in trials]
    fc1 = methods.ldppm_final_check(ed.ds, int(l1["T"]), psi1, e1, pairs, trials)
    fc2 = methods.ldppm_final_check(ed.ds, int(l2["T"]), psi2, e2, pairs, [ns + off for ns in trials])
    eps_tot = float(e5["eps_total"])
    ldp = [embedding.ldp_trial(ed, eps_tot, cap, ns) for ns in trials]
    sigma = privacy.analytic_gaussian_sigma(eps_tot, cap, 1)

    dd = [f.result() for f in jobs_trial]
    a1 = [[f.result() for f in row] for row in jobs_a1]
    a2 = [[f.result() for f in row] for row in jobs_a2]
    w1 = [max(g[0] for g in row) for row in a1]
    w2 = [max(g[0] for g in row) for row in a2]
    total = [float(np.exp(x) + np.exp(y)) for x, y in zip(w1, w2)]
    fallbacks = int(sum(g[1] for rows in (a1, a2) for row in rows for g in row))
    err = {"ddppm": [x[0] for x in dd], "ldp_lim": [x[0] for x in ldp], "ldppm": [x[0] for x in lp]}
    emb = {"ddppm": [x[1] for x in dd], "ldp_lim": [x[1] for x in ldp], "ldppm": [x[1] for x in lp]}
    cfg_shown = {"ddppm": spec["shown_trials"]["ddppm"], "ldp_lim": spec["shown_trials"]["ldp"],
                 "ldppm": spec["shown_trials"]["ldppm"]}
    shown, middle = {}, {}
    for k in METHODS:                                       # the configured trial, which must be a median-error trial
        middle[k] = [trials[j] for j in embedding.middle_trials(err[k], trials)]
        if all(t in trials for t in cfg_shown.values()):
            if cfg_shown[k] not in middle[k]:
                raise RuntimeError(f"{name}: the configured {k} trial {cfg_shown[k]} is not a median trial {middle[k]}")
            shown[k] = trials.index(cfg_shown[k])
        else:                                               # --quick: the configured trials did not run
            shown[k] = embedding.median_trial(err[k], trials)
    over = [ns for ns, t in zip(trials, total) if t > cap]
    lp_total = float(np.exp(fc1) + np.exp(fc2))
    log(f"  Procrustes error, mean (sd) over {len(trials)} trials: D-DP-PM {np.mean(err['ddppm']):.3f} "
        f"({np.std(err['ddppm']):.3f}) | LDP {np.mean(err['ldp_lim']):.3f} ({np.std(err['ldp_lim']):.3f}) | LDP-PM "
        f"{np.mean(err['ldppm']):.3f} ({np.std(err['ldppm']):.3f})")
    log(f"  D-DP-PM audit: the worst pair of each pass, summed, is at most {max(total):.2e} (cap {cap:g}) on "
        f"{len(trials) - len(over)}/{len(trials)} trials" + (f"; OVER on {over}" if over else "")
        + (f" ({fallbacks} quadrature fallback(s))" if fallbacks else "")
        + f" | LDP-PM bound: {np.exp(fc1):.2e} + {np.exp(fc2):.2e} = {lp_total:.2e}"
        + ("  OVER THE CAP" if lp_total > cap else ""))
    log("  panels show trials: " + ", ".join(f"{plotting.EMBED_STYLE[k][0]} {trials[shown[k]]} (median trials "
                                              f"{'/'.join(map(str, middle[k]))})" for k in METHODS))
    res = {"dataset": name, "title": spec["title"], "eps": [e1, e2], "eps_total": eps_tot, "cap": cap,
           "trials": trials, "pair_seeds": pairs, "settings": dict(spec),
           "ddppm": {"errors": err["ddppm"], "audit_log_deltas_pass1": [[g[0] for g in row] for row in a1],
                     "audit_log_deltas_pass2": [[g[0] for g in row] for row in a2], "pass1_worst_log": w1,
                     "pass2_worst_log": w2, "total_delta": total, "quadrature_fallbacks": fallbacks},
           "ldp_lim": {"sigma": sigma, "errors": err["ldp_lim"]},
           "ldppm": {"errors": err["ldppm"], "pass1": {"T": int(l1["T"]), "psi": psi1, "final_check": fc1},
                     "pass2": {"T": int(l2["T"]), "psi": psi2, "final_check": fc2}},
           "shown_trial": {k: trials[shown[k]] for k in METHODS}, "median_trials": middle, "seconds": time.time() - t0}
    return res, emb, ed


def draw(res, emb, ed, cfg, out, log):
    """Fig. 5's four panels and Fig. 6's Shepard plot, from each method's median-error trial."""
    name, trials = res["dataset"], res["trials"]
    stem = f"{name}_epstot{res['eps_total']:g}_ownsig_mds"
    Y = {k: emb[k][trials.index(res["shown_trial"][k])] for k in METHODS}
    for k in METHODS:                                         # the shown trial's error, recomputed from its embedding
        if not np.isclose(procrustes(ed.Y_true, Y[k])[2], res[k]["errors"][trials.index(res["shown_trial"][k])],
                          rtol=1e-10):
            raise RuntimeError(f"{name}: the shown {k} trial's error does not recompute")
    names = plotting.CLASS_NAMES[name]
    panels = [("true", plotting.standardize(ed.Y_true))] + [(k, procrustes(ed.Y_true, Y[k])[1]) for k in METHODS]
    for key, coords in panels:
        plotting.embedding_panel(coords, ed.labels, names, os.path.join(out, f"{stem}_{key}.png"), key == "true")
    plotting.shepard_panel(ed.Y_true, Y, os.path.join(out, f"{stem}_shepard_nomatched.png"))
    log(f"  panels: {stem}_{{true,ddppm,ldp_lim,ldppm}}.png, {stem}_shepard_nomatched.png")


def compare(res, ref, full):
    """Rows (quantity, |difference|, tolerance, ok) against the reference: per-trial errors on the trials that ran;
    sigma and psi; and, when every trial and pair ran, D-DP-PM's per-trial worst deltas and LDP-PM's final checks."""
    rows = []
    n = len(res["trials"])
    for label, mine, theirs in (("D-DP-PM errors", res["ddppm"]["errors"], ref["ddppm"]["errors"][:n]),
                                ("LDP errors", res["ldp_lim"]["errors"], ref["ldp"]["errors"][:n]),
                                ("LDP-PM errors", res["ldppm"]["errors"], ref["ldppm"]["errors"][:n])):
        diff = float(np.max(np.abs(np.asarray(mine) - np.asarray(theirs))))
        rows.append((label, diff, TOL["error"], diff <= TOL["error"]))
    for label, mine, theirs in (("LDP sigma (relative)", res["ldp_lim"]["sigma"], ref["ldp"]["sigma"]),
                                ("LDP-PM pass 1 psi (relative)", res["ldppm"]["pass1"]["psi"], ref["ldppm"]["pass1"]["psi"]),
                                ("LDP-PM pass 2 psi (relative)", res["ldppm"]["pass2"]["psi"], ref["ldppm"]["pass2"]["psi"])):
        diff = abs(mine / theirs - 1.0)
        rows.append((label, diff, TOL["rel"], diff <= TOL["rel"]))
    if full:
        for label, mine, theirs in (("D-DP-PM pass 1 worst log delta per trial", res["ddppm"]["pass1_worst_log"],
                                     [log_or_minus_inf(v) for v in ref["ddppm"]["pass1_worst_delta"]]),
                                    ("D-DP-PM pass 2 worst log delta per trial", res["ddppm"]["pass2_worst_log"],
                                     [log_or_minus_inf(v) for v in ref["ddppm"]["pass2_worst_delta"]])):
            diff = max(logdiff(a, b) for a, b in zip(mine, theirs))
            rows.append((label, diff, TOL["log_delta"], diff <= TOL["log_delta"]))
        for p in ("pass1", "pass2"):
            diff = logdiff(res["ldppm"][p]["final_check"], ref["ldppm"][p]["final_check"])
            rows.append((f"LDP-PM {p[:4]} {p[4]} log delta", diff, TOL["log_delta"], diff <= TOL["log_delta"]))
    rows.append(("D-DP-PM total delta <= cap on every trial", max(res["ddppm"]["total_delta"]), res["cap"],
                 max(res["ddppm"]["total_delta"]) <= res["cap"]))
    lp_total = float(np.exp(res["ldppm"]["pass1"]["final_check"]) + np.exp(res["ldppm"]["pass2"]["final_check"]))
    rows.append(("LDP-PM total delta <= cap", lp_total, res["cap"], lp_total <= res["cap"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.toml"))
    ap.add_argument("--datasets", default=None, help="comma-separated (wine, breast_cancer); default: both")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="the first 2 trials and the first 2 pairs only")
    ap.add_argument("--out", default=None, help="a new folder (default outputs/exp5_<date>_<time>)")
    ap.add_argument("--reference", default=os.path.join(HERE, "reference"))
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    e5 = cfg["exp5"]
    names = list(e5["datasets"]) if args.datasets is None else args.datasets.split(",")
    unknown = [n for n in names if n not in e5["datasets"]]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; the config has {', '.join(e5['datasets'])}")
    names = [n for n in e5["datasets"] if n in names]
    trials, pairs = seeds(e5["reported_draws"]), seeds(e5["pair_seeds"])
    if args.quick:
        trials, pairs = trials[:2], pairs[:2]
    out = os.path.abspath(args.out or os.path.join(HERE, "outputs", time.strftime("exp5_%Y%m%d_%H%M%S")))
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} already holds files; pass --out with a new folder")
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "run.log"))
    log(f"Experiment 5 (Figs. 5-6, Table III), {time.strftime('%Y-%m-%d %H:%M')}: {', '.join(names)}")
    log(f"trials {trials[0]}-{trials[-1]} ({len(trials)}), pairs {pairs[0]}-{pairs[-1]} ({len(pairs)})"
        + (" [--quick]" if args.quick else "") + f"; {args.workers} worker(s); Python {platform.python_version()}, "
        f"NumPy {np.__version__}, SciPy {scipy.__version__}, {platform.platform()}")
    if cfg["common"]["topology"] != "ring":
        sys.exit("only the ring topology is implemented")
    settings = {"m": int(cfg["common"]["agents"]), "split_seed": int(cfg["common"]["split_seed"]),
                "consensus_steps": int(cfg["common"]["consensus_steps"]),
                "final_drop": float(cfg["ddppm"]["final_drop"]), "front_offset": float(cfg["ddppm"]["front_offset"])}

    t0 = time.time()
    table, checks = [], {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=pool.init_worker,
                             initargs=(settings,)) as ex:
        for name in names:
            res, emb, ed = run_dataset(name, cfg, ex, trials, pairs, log)
            draw(res, emb, ed, cfg, out, log)
            with open(os.path.join(out, f"embedding_{name}.json"), "w") as f:
                json.dump(res, f, indent=1)
            table.append(res)
            ref_path = os.path.join(args.reference, f"embedding_{name}.json")
            if os.path.exists(ref_path):
                with open(ref_path) as f:
                    rows = compare(res, json.load(f), full=not args.quick)
                checks[name] = rows
                bad = [r for r in rows if not r[3]]
                diffs = {r[0]: r[1] for r in rows if "<= cap" not in r[0]}
                log("  check against reference: " + ("every number matches" if not bad else
                    f"{len(bad)} of {len(rows)} OUTSIDE the tolerance") + " (largest differences: "
                    + "; ".join(f"{k} {v:.1e}" for k, v in diffs.items()) + ")")
            log(f"  [{res['seconds']:.0f} s]")
    with open(os.path.join(out, "table3.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "D-DP-PM mean", "D-DP-PM sd", "LDP mean", "LDP sd", "LDP-PM mean", "LDP-PM sd",
                    "trial shown: D-DP-PM", "trial shown: LDP", "trial shown: LDP-PM"])
        for res in table:
            w.writerow([res["title"]] + [f"{fn(res[k]['errors']):.3f}" for k in METHODS for fn in (np.mean, np.std)]
                       + [res["shown_trial"][k] for k in METHODS])
    with open(os.path.join(out, "check.md"), "w") as f:
        f.write("# Experiment 5 against reference/\n\nTolerances: Procrustes errors (per trial) "
                f"{TOL['error']:g}; log delta {TOL['log_delta']:g}; sigma and psi {TOL['rel']:g} relative. The deltas are "
                "compared only when every trial and pair ran (not with --quick).\n")
        for name, rows in checks.items():
            f.write(f"\n## {e5['datasets'][name]['title']}\n\n| quantity | difference | tolerance | ok |\n|---|---|---|---|\n")
            for label, diff, tol, ok in rows:
                f.write(f"| {label} | {diff:.2e} | {tol:g} | {'yes' if ok else 'NO'} |\n")
    n_bad = sum(not r[3] for rows in checks.values() for r in rows)
    log(f"\n{'every check passed' if not n_bad else f'{n_bad} check(s) FAILED'} (check.md); saved {out} "
        f"({time.time() - t0:.0f} s)")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
