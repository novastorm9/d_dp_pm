#!/usr/bin/env python3
"""
Experiment 4 = Fig. 4 of the paper: delta against T at eps = 10 for the same D-DP-PM runs under three accountings (the
transcript certificate, per-iteration RDP composition and per-iteration basic composition), plus the transcript
certificate of a single curious agent and of two colluding agents, on Breast Cancer and Wine, each at its Fig. 2 setting
for eps = 10. The settings are in config.toml ([exp4]). For each T = 2, ..., 12 and each of the 20 pairs this script
computes every delta once (none of them depends on the run's noise draw, only on the pair and T), draws the two panels,
and compares every number with reference/ (the numbers behind the paper's figure).

    python exp4.py                       # Breast Cancer and Wine
    python exp4.py --quick               # the first 2 pairs only: a smoke test of about a minute
    python exp4.py --datasets wine --T 2,8,12   # only these T (no panels are drawn)

Every run seeds NumPy's generator from its own seed, so the results do not depend on --workers.

Output (--out, a new folder; default outputs/exp4_<date>_<time>):
    <file>.png                 the paper's panels, under its file names
    fig4_<dataset>.json        every pair's deltas at every T (natural logs)
    fig4.csv                   one row per dataset and T: the worst over the pairs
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

TOL = {"log_delta": 1e-3}                  # the check's tolerance (see check.md)
CURVES = ["transcript", "1 agent", "2 agents", "rdp", "basic"]


def seeds(rng):
    return list(range(int(rng[0]), int(rng[1]) + 1))


class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def delta(ld):
    return float(np.exp(ld)) if np.isfinite(ld) else 0.0


def worst_of(pairs):
    """The worst log delta over the pairs, per curve (for the coalitions: over every coalition of that size)."""
    return {"transcript": max(p["transcript"] for p in pairs),
            "1 agent": max(v for p in pairs for k, v in p["coalitions"].items() if "," not in k),
            "2 agents": max(v for p in pairs for k, v in p["coalitions"].items() if "," in k),
            "rdp": max(p["rdp"] for p in pairs), "basic": max(p["basic"] for p in pairs)}


def run_dataset(name, cfg, ex, Ts, pairs, log):
    """Every T and pair of one dataset's panel. Returns its results dict."""
    e4 = cfg["exp4"]
    spec = e4["datasets"][name]
    d = spec["ddppm"]
    eps, gamma, ns = float(e4["eps"]), float(e4["gamma"]), int(e4["noise_seed"])
    t0 = time.time()
    log(f"\n{spec['title']}: ridge {d['ridge']}, schedule {d['schedule']}, alpha x{d['alpha_mult']}, "
        f"sigma_q x{d['sigma_q_mult']}; eps {eps:g}, gamma {gamma:g}")
    key = (name, float(d["ridge"]), float(d["alpha_mult"]), float(d["sigma_q_mult"]), d["schedule"])
    jobs = [(T, [ex.submit(pool.task, ("fig4",) + key + (T, s, ns, eps, gamma)) for s in pairs]) for T in Ts]
    rows = []
    for T, futures in jobs:
        t1 = time.time()
        got = [f.result() for f in futures]
        prs = [{"pair": s, **g} for s, g in zip(pairs, got)]
        worst = worst_of(prs)
        i = int(np.argmax([p["transcript"] for p in prs]))
        rec = {"T": T, "pairs": prs, "worst_log": worst, "worst_delta": {k: delta(v) for k, v in worst.items()},
               "worst_pair_transcript": prs[i]["pair"], "quadrature_fallbacks": int(sum(p["fallbacks"] for p in prs))}
        rows.append(rec)
        w = rec["worst_delta"]
        log(f"  T={T:2d}: D-DP-PM {w['transcript']:.2e} (pair {rec['worst_pair_transcript']}) | 1 agent "
            f"{w['1 agent']:.2e} | 2 agents {w['2 agents']:.2e} | RDP {w['rdp']:.2e} | Basic {w['basic']:.2e}"
            + (f" ({rec['quadrature_fallbacks']} quadrature fallback(s))" if rec["quadrature_fallbacks"] else "")
            + f"  [{time.time() - t1:.0f} s]")
    return {"dataset": name, "title": spec["title"], "file": spec["file"], "eps": eps, "gamma": gamma,
            "noise_seed": ns, "ddppm": dict(d), "pair_seeds": pairs, "rows": rows, "seconds": time.time() - t0}


def write_panel(res, cfg, out, log):
    if [r["T"] for r in res["rows"]] != seeds(cfg["exp4"]["T"]):
        log("  (panel not drawn: not every T ran)")
        return
    Ts = [r["T"] for r in res["rows"]]
    curves = {k: [r["worst_delta"][k] for r in res["rows"]] for k in CURVES}
    legend = res["dataset"] in cfg["exp4"]["legend_on"].split(",")
    plotting.accounting(Ts, curves, os.path.join(out, res["file"] + ".png"), legend)
    log(f"  panel: {res['file']}.png")


def write_csv(results, out):
    with open(os.path.join(out, "fig4.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "T", "D-DP-PM", "1 agent", "2 agents", "RDP", "Basic", "worst pair (D-DP-PM)"])
        for res in results:
            for r in res["rows"]:
                d = r["worst_delta"]
                w.writerow([res["dataset"], r["T"]] + [f"{d[k]:.4e}" for k in CURVES] + [r["worst_pair_transcript"]])


def logdiff(a, b):
    return 0.0 if a == b else abs(a - b)


def compare(res, ref, full):
    """Rows (T, quantity, |difference|, tolerance, ok): every pair's log deltas (the pairs that ran) and, when every pair
    ran, the worst over the pairs per curve."""
    rows = []
    byT = {int(r["T"]): r for r in ref["rows"]}
    for r in res["rows"]:
        q = byT[r["T"]]
        refp = {int(p["pair"]): p for p in q["pairs"]}
        diff, same_victims = 0.0, True
        for p in r["pairs"]:
            o = refp[p["pair"]]
            same_victims &= p["victim"] == o["victim"] and set(p["coalitions"]) == set(o["coalitions"])
            diff = max([diff, logdiff(p["transcript"], o["transcript"]), logdiff(p["rdp"], o["rdp"]),
                        logdiff(p["basic"], o["basic"])]
                       + [logdiff(v, o["coalitions"][k]) for k, v in p["coalitions"].items() if k in o["coalitions"]])
        rows.append((r["T"], "every pair's log deltas", diff, TOL["log_delta"], same_victims and diff <= TOL["log_delta"]))
        if full:
            diff = max(logdiff(r["worst_log"][k], q["worst"][k]) for k in CURVES)
            rows.append((r["T"], "worst log delta per curve", diff, TOL["log_delta"], diff <= TOL["log_delta"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.toml"))
    ap.add_argument("--datasets", default=None, help="comma-separated (breast_cancer, wine); default: both")
    ap.add_argument("--T", default=None, help="only these T, comma-separated (no panels are drawn)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="the first 2 pairs only")
    ap.add_argument("--out", default=None, help="a new folder (default outputs/exp4_<date>_<time>)")
    ap.add_argument("--reference", default=os.path.join(HERE, "reference"))
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    e4 = cfg["exp4"]
    names = list(e4["datasets"]) if args.datasets is None else args.datasets.split(",")
    unknown = [n for n in names if n not in e4["datasets"]]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; the config has {', '.join(e4['datasets'])}")
    names = [n for n in e4["datasets"] if n in names]
    Ts = seeds(e4["T"])
    if args.T is not None:
        keep = {int(x) for x in args.T.split(",")}
        if keep - set(Ts):
            sys.exit(f"--T: {sorted(keep - set(Ts))} not in the config's range {Ts[0]}-{Ts[-1]}")
        Ts = [T for T in Ts if T in keep]
    pairs = seeds(e4["pair_seeds"])
    if args.quick:
        pairs = pairs[:2]
    out = os.path.abspath(args.out or os.path.join(HERE, "outputs", time.strftime("exp4_%Y%m%d_%H%M%S")))
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} already holds files; pass --out with a new folder")
    os.makedirs(out, exist_ok=True)
    log = Log(os.path.join(out, "run.log"))
    log(f"Experiment 4 (Fig. 4), {time.strftime('%Y-%m-%d %H:%M')}: {', '.join(names)}; T {Ts[0]}-{Ts[-1]} "
        f"({len(Ts)} values)")
    log(f"pairs {pairs[0]}-{pairs[-1]} ({len(pairs)})" + (" [--quick]" if args.quick else "")
        + f"; {args.workers} worker(s); Python {platform.python_version()}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, {platform.platform()}")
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
            res = run_dataset(name, cfg, ex, Ts, pairs, log)
            results.append(res)
            with open(os.path.join(out, f"fig4_{name}.json"), "w") as f:
                json.dump(res, f, indent=1)
            write_panel(res, cfg, out, log)
            ref_path = os.path.join(args.reference, f"fig4_{name}.json")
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
    write_csv(results, out)
    with open(os.path.join(out, "check.md"), "w") as f:
        f.write("# Experiment 4 against reference/\n\nTolerance: log delta "
                f"{TOL['log_delta']:g}, for every pair's deltas (transcript, each coalition of 1 and 2 agents, RDP, "
                "Basic) and, when every pair ran (not with --quick), the worst over the pairs per curve.\n")
        for name, rows in checks.items():
            f.write(f"\n## {e4['datasets'][name]['title']}\n\n| T | quantity | difference | tolerance | ok |\n"
                    "|---|---|---|---|---|\n")
            for T, label, diff, tol, ok in rows:
                f.write(f"| {T} | {label} | {diff:.2e} | {tol:g} | {'yes' if ok else 'NO'} |\n")
    n_bad = sum(not r[4] for rows in checks.values() for r in rows)
    log(f"\n{'every check passed' if not n_bad else f'{n_bad} check(s) FAILED'} (check.md); saved {out} "
        f"({time.time() - t0:.0f} s)")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
