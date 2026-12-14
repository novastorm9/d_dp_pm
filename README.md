# Code for "Decentralized Differentially Private Power Method and its Application to Distance Embedding"

This repository reproduces the paper's experiments, with one script per experiment, numbered in the paper's order.
`config.toml` holds every setting the paper's runs used. Each script reruns those settings, draws the figure, and
compares every number it computes with `reference/`, the numbers behind the paper's figures.

| Script | Reproduces |
|---|---|
| `exp1.py` | Fig. 2 (a), (b), (d): error against privacy budget for LDP, D-DP-PM and LDP-PM |
| `exp3.py` | Fig. 3 (Wine, Breast Cancer, Diabetes): D-DP-PM's error and δ against the number of iterations at ε = 5 |
| `exp4.py` | Fig. 4: δ against T at ε = 10 under the transcript certificate, RDP composition and basic composition |
| `exp5.py` | Figs. 5–6 and Table III: the distance embedding from D-DP-PM, LDP and LDP-PM |
| `exp6.py` | Fig. 7: the error of each of five eigenvectors computed one after the other |

## Setup

Python 3.11 or newer.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Experiment 1: Fig. 2

```bash
python3 exp1.py --quick          # smoke test: 2 draws and 2 pairs per point, under a minute
python3 exp1.py                  # every point for Wine, Breast Cancer and Diabetes
python3 exp1.py --datasets wine --workers 8
```

For each dataset and each ε in {1, 2, 5, 10, 20, 40, 100}, every method meets δ ≤ 10⁻⁵, and each curve is the mean
error over 20 noise draws (seeds 1000–1019). The error is the sine of the angle between the estimate and the true top
eigenvector.

- **LDP**: Gaussian noise on every entry of the data at the analytic Gaussian mechanism's σ (sensitivity 1), then an
  SVD.
- **D-DP-PM**: the decentralized power method (4 agents on a ring, 30 consensus rounds), with noise on each update.
  Its δ is audited on 20 adjacent pairs × the 20 draws (400 audits per point). For a pair whose changed row belongs to
  agent b, the other agents, who know their own draws, see a Gaussian transcript under X and under X′. The audit
  computes the exact δ of those two laws.
- **LDP-PM**: the same algorithm with Gaussian noise on each message instead. Its noise multiplier ψ is set from its
  per-pair bound, which is also evaluated on the 20 pairs × 20 draws.
- **LDP-PM (certified)**: the same method at the ψ of its Rényi-DP certificate.

**Run time.** Most of it goes to D-DP-PM's audits. On one core of an Apple M2: Wine about 5 minutes, Diabetes about
8, Breast Cancer about 15. The work is spread over `--workers` processes (default: every core but one), each needing
under 1 GB.

**Output** (a new folder, `outputs/exp1_<date>_<time>` unless `--out` is given):

| File | Contents |
|---|---|
| `<name>_grid.png` | the paper's panel, under the paper's file name |
| `fig2_<dataset>.json` | every number: per-draw errors, all 400 audit δ per point (natural logs) |
| `fig2_<dataset>.csv` | one row per ε |
| `check.md` | every number against `reference/` |
| `run.log` | the log |

**Checking against the paper.** `check.md` compares each per-draw error, σ and ψ with `reference/`, and also the
worst audit δ and LDP-PM's δ unless `--quick` is given. It also checks every δ against the cap. The tolerances are
10⁻⁶ on errors and 10⁻³ on log δ. The actual agreement is far closer: with the versions in `requirements.txt`, our
reruns matched `reference/` to about 10⁻¹³ on the per-draw errors and 10⁻¹⁰ on log δ, also where the reference
numbers were computed on another machine. `exp1.py` exits with status 1 if any check fails.

## Experiment 3: Fig. 3

```bash
python3 exp3.py --quick          # smoke test: 2 draws and 2 pairs per T, under a minute
python3 exp3.py                  # every T for Wine, Breast Cancer and Diabetes
python3 exp3.py --datasets wine --T 2,8,14
```

D-DP-PM alone at ε = 5, each dataset at its Fig. 2 setting for ε = 5, for T = 2, …, 14 (plotted as 1, …, 13
iterations). At each T the error is the mean over the 20 reported draws, and δ is the worst of 400 audits (20 pairs ×
20 draws), computed as in Experiment 1. At T = 2, where δ is astronomically small, the exact quadrature does not
always converge; those audits report the Chernoff bound instead, an upper bound, and the log counts them.

**Run time.** The audits at large T take most of it: about 9 minutes for Wine, 16 for Diabetes and 57 for Breast
Cancer on 16 cores, about 1.5 hours in all. Each process needs under 1 GB.

**Output** (a new folder, `outputs/exp3_<date>_<time>` unless `--out` is given): `convergnce_n.png` and
`delta_v_T.png`, the paper's two panels under its file names; `fig3_<dataset>.json`, every per-draw error and audit
δ; `fig3.csv`, one row per dataset and T; `check.md` and `run.log`. `check.md` compares the per-draw errors and the
worst audit δ at every T with `reference/`, with the tolerances of Experiment 1.

## Experiment 4: Fig. 4

```bash
python3 exp4.py --quick          # smoke test: the first 2 pairs, about a minute
python3 exp4.py                  # every T for Breast Cancer and Wine
```

δ against T = 2, …, 12 at ε = 10 for the same D-DP-PM runs under three accountings: the transcript certificate
(D-DP-PM), per-iteration Rényi-DP composition and per-iteration basic composition. Each composition adds
γ = 10⁻⁶, the probability that one of its norm bounds fails. As a check, the figure also shows the transcript
certificate of a single curious agent and of two colluding agents, each with its members' own draws in its view;
both coincide with D-DP-PM's. Each dataset is at its Fig. 2 setting for ε = 10, and each point is the worst over the
20 pairs. None of these δ depends on the run's noise draw, only on the pair and T, so each is computed once per
pair.

**Run time.** The full run is 440 cases (2 datasets × 11 values of T × 20 pairs) of a few seconds each, a few
minutes on a laptop. Each process needs under 1 GB.

**Output** (a new folder, `outputs/exp4_<date>_<time>` unless `--out` is given):
`breast_cancer_eps10_accounting_linlin.png` and `wine_eps10_accounting_linlin.png`, the paper's two panels under
its file names; `fig4_<dataset>.json`, every pair's δ at every T; `fig4.csv`, the worst per dataset and T;
`check.md` and `run.log`. `check.md` compares every pair's log δ (transcript, each coalition, RDP, Basic) and the
worst per T with `reference/`, within 10⁻³.

## Experiment 5: Figs. 5–6 and Table III

```bash
python3 exp5.py --quick          # smoke test: 2 trials and 2 pairs, under a minute
python3 exp5.py                  # every trial for Wine and Breast Cancer
```

A two-dimensional distance embedding from the top two eigenvectors under a total budget of (30, 10⁻⁵), split over
the two passes by basic composition (Wine 10 + 20, Breast Cancer 15 + 15), with δ ≤ 5 × 10⁻⁶ in each pass.
D-DP-PM runs pass 1; every agent then deflates its own rows with eq. (22), using only released quantities, and
pass 2 runs on the deflated rows. LDP-PM runs the same two passes with noise on its messages, and LDP adds noise to
the data at the total budget. The embedding is what the agents hold, each agent's own rows projected onto its two
aggregate directions, and the error is its Procrustes disparity to the true embedding. On each of the 20 trials
D-DP-PM's two passes are audited on the 20 pairs, and the worst pair of each pass, summed, must be within 10⁻⁵.
LDP-PM's δ is its bound in each pass.

Table III is each method's mean error over the 20 trials. Figs. 5–6 show each method's median-error trial. With
20 trials the median lies between the two middle trials, equally near both, so `shown_trials` in `config.toml`
records which of the two the paper shows, and the script checks that it is one of them.

**Run time.** Each dataset is 20 trials and 800 audits at small T: a few minutes on a laptop. Each process needs
under 1 GB.

**Output** (a new folder, `outputs/exp5_<date>_<time>` unless `--out` is given):
`<dataset>_epstot30_ownsig_mds_{true,ddppm,ldp_lim,ldppm}.png`, Fig. 5's panels, and
`<dataset>_epstot30_ownsig_mds_shepard_nomatched.png`, Fig. 6's, under the paper's file names; `table3.csv`, Table
III with the trial each panel shows; `embedding_<dataset>.json`, every trial's errors and audit δ; `check.md` and
`run.log`. `check.md` compares every trial's error with `reference/`, and also D-DP-PM's worst audit δ in each pass
on every trial and LDP-PM's bounds unless `--quick` is given; it also checks both methods' total δ against 10⁻⁵.

## Experiment 6: Fig. 7

```bash
python3 exp6.py --quick          # smoke test: 2 trials and 2 pairs, under a minute
python3 exp6.py                  # every trial for Breast Cancer and Wine
```

D-DP-PM computes five eigenvectors one after the other, each pass at (20, 10⁻⁵), so (100, 5 × 10⁻⁵) in total.
After each pass every agent deflates its own rows with eq. (22) and appends fresh ridge rows (w = 0.2). Pass l
uses its own α⁽ˡ⁾ = 1/(λ_l + 10⁻³) and a noise schedule built from (λ_{l+1} − 0.2)/λ_l. The figure plots the error
s_l of each direction, averaged over 20 trials. Its dashed line marks the last pass for which the sufficient
condition (98) holds, computed from the errors the earlier passes actually made (the median over the trials). Every
pass is audited on the 20 pairs of every trial, each pair carried through the earlier deflations, and each
trial's running δ total over passes 1 to l must stay within l × 10⁻⁵. The script also reports the deflation error
Δ_l, which the paper compares with the spectral gap.

**Run time.** Each dataset is 20 trials and 2,000 audits at small T: a few minutes on a laptop. Each process needs
under 1 GB.

**Output** (a new folder, `outputs/exp6_<date>_<time>` unless `--out` is given): `rank_eps20_per_pass.png`, the
paper's figure under its file name; `rank_<dataset>.json`, every trial's errors, Δ_l, condition terms, mark and
audit δ; `rank.csv`, one row per dataset and pass; `check.md` and `run.log`. `check.md` compares every trial's s_l
and Δ_l with `reference/`, and also each pass's worst δ on every trial and every trial's mark unless `--quick` is
given.

## Data

Wine, Breast Cancer and Diabetes are scikit-learn's copies, which ship with the package. Each dataset is
standardized, trimmed to a multiple of 4 rows, and scaled so that every row has norm at most 1. The rows are assigned
to the agents by a fixed permutation (seed 1406).

## Layout

```
config.toml        every setting, one section per experiment
exp1.py            Experiment 1 (Fig. 2)
exp3.py            Experiment 3 (Fig. 3)
exp4.py            Experiment 4 (Fig. 4)
exp5.py            Experiment 5 (Figs. 5–6, Table III)
exp6.py            Experiment 6 (Fig. 7)
ddppm/
  data.py          datasets, the row split, adjacent pairs, ridge rows
  network.py       the agents, consensus, the power-method loop, the transcript's linear model
  methods.py       D-DP-PM and its audit, LDP-PM, LDP, noise schedules
  privacy.py       exact δ of two Gaussians, the Gaussian mechanism's δ, the RDP certificate, LDP's σ
  accounting.py    Fig. 4's transcript and coalition certificates, RDP and basic composition
  embedding.py     the embedding: eq. (22) deflation, the two passes, what the agents hold
  rank.py          Fig. 7: the five passes, their audits, condition (98) and its mark
  plotting.py      the panels of Figs. 2–7
  pool.py          the worker processes
reference/         the numbers behind the paper's figures
```

## Reproducibility notes

- Every run seeds NumPy's global generator (`np.random.seed`) with its own seed: noise draws 1000–1019, pairs 0–19.
  The results therefore do not depend on the number of workers or the order of the tasks.
- q⁽⁰⁾ is drawn as an n × n Gaussian matrix of which only the first row is used. That is how the paper's runs drew it,
  and keeping the shape keeps every seed's draws identical to theirs.
- Each process uses one BLAS thread (`exp1.py` sets `OPENBLAS_NUM_THREADS` and the like to 1).
