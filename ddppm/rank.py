"""Fig. 7's rank experiment: D-DP-PM run for several eigenvectors one after the other, the error of each direction,
the audit of every pass, and the mark of the paper's sufficient condition (98).

  Passes     After each pass every agent deflates its real rows with eq. (22) (its own final iterate and aggregate,
             with that pass's alpha) and appends a fresh copy of the public ridge rows. Pass l uses its own
             alpha^(l) = 1 / (lambda_l + 0.001) and schedules built from (lambda_{l+1} - 0.2) / lambda_l, with lambda_l the
             eigenvalues of X X^T with the public rows; sigma_q is pass 1's; its noise comes from the trial's seed +
             (l - 1) * offset.
  Audit      Pass l on a pair: the pair carried through passes 1..l-1 (at every deflation X and X' differ only in the
             victim row), audited as in Experiment 1 (the full coalition, its draws realized).
  Error      s_l: the sine of the angle between pass l's output on the real rows and u_l, the data's l-th left singular
             vector (plotted). s_l (full): the whole final iterate, public rows included, against v_l, the l-th
             eigenvector of X X^T with the public rows (the condition uses it).
  Condition  With E_c = ||Xi^(l) - X^(l) X^(l)^T|| the consensus error (Xi = D(X) m (W^c kron I_d) D(X)^T, X^(l) every row
             pass l runs on), a_j = 2 lambda_j s_j + 2 sigma_1(X^(j)) tau_j + tau_j^2 (tau_j as in Lemma 5) and
             B_l = sum_{j<l} a_j prod_{j<k<l} (1 + 2 s_k), pass l meets (98) if s_j < 1/2 for every j < l and
             E_c + B_l < g_l / (5 sqrt(n)), with g_l = lambda_l - lambda_{l+1} and n the rows with the public rows. A
             trial's mark is the largest L with the condition at every l <= L; the figure draws the median mark.
  Delta_l    The deflation error ||X^(l) X^(l)^T - Xbar Xbar^T||, Xbar the real rows exactly deflated by the data's right
             singular vectors r_1..r_{l-1} plus the public rows (the paper's text compares it with g_l).
"""
from dataclasses import dataclass, field

import numpy as np

from . import data, embedding, methods
from .network import mixing_matrix, ring_adjacency


@dataclass
class RankData:
    """One dataset with what the passes need."""
    ds: data.Dataset
    rd: data.RunData              # the ridged rows of pass 1
    U: np.ndarray                 # the real data's left singular vectors u_1..u_r
    R: np.ndarray                 # its right singular vectors r_1..r_r (columns)
    V: np.ndarray                 # the left singular vectors of X with the public rows, v_1..v_r
    lam: np.ndarray               # lambda_1..lambda_{r+1} of X X^T with the public rows
    alpha: list                   # alpha of each pass
    lam_mag: np.ndarray           # the eigenvalues by magnitude (eig, as alpha and the schedules read them)
    W: np.ndarray                 # the mixing matrix
    _chain: dict = field(default_factory=dict, repr=False)

    @property
    def n_rows(self):
        return self.rd.X_run.shape[0]


def rank_data(name, m, split_seed, ridge, passes):
    ds = data.load_dataset(name, m, split_seed)
    rd = data.run_data(ds, ridge)
    if passes + 1 > ds.X.shape[1]:
        raise RuntimeError(f"{passes} passes need lambda_{passes + 1}, but the data has {ds.X.shape[1]} columns")
    U, s, Vt = np.linalg.svd(ds.X, full_matrices=False)
    Ua, sa, _ = np.linalg.svd(rd.X_run, full_matrices=False)
    ev, _ = np.linalg.eig(rd.X_run @ rd.X_run.T)                # read as alpha and the schedules read them
    lam_mag = np.real(ev[np.argsort(np.abs(ev))[::-1]])[:passes + 1]
    alpha = [rd.alpha] + [1 / (lam_mag[l] + 1e-3) for l in range(1, passes)]
    if 1 / (lam_mag[0] + 1e-3) != rd.alpha:
        raise RuntimeError("1/(lambda_1 + b) does not rebuild pass 1's alpha")
    return RankData(ds=ds, rd=rd, U=U[:, :passes], R=Vt[:passes].T, V=Ua[:, :passes], lam=sa[:passes + 1] ** 2,
                    alpha=alpha, lam_mag=lam_mag, W=mixing_matrix(ring_adjacency(m)))


def pass_schedule(rk, l, shape, T, final_drop, front_offset):
    """Pass l's noise schedule: pass 1's from the pass-1 rows' lambda_1, lambda_2, pass l's from lambda_l, lambda_{l+1}."""
    if l == 1:
        return methods.schedule(rk.rd, T, shape, final_drop, front_offset)
    return methods.schedule_from(rk.lam_mag[l - 1], rk.lam_mag[l], T, shape, final_drop, front_offset)


def run_pass(rk, Xr, sched, T, seed, l, consensus_steps):
    """Pass l on the real rows Xr plus fresh public rows: (the real rows, the normalized output on every row, the
    unnormalized final iterate on every row, every agent's last aggregate)."""
    if T < 2:
        raise ValueError("each pass needs T >= 2")
    m = rk.ds.m
    Xrun = data.add_ridge_rows(Xr, m, rk.rd.ridge)
    net, Q = methods.run_network(m, Xrun, Xrun, rk.rd.sigma_q2, rk.alpha[l - 1], T, sched, seed, consensus_steps,
                                 model=False)
    q, Z = embedding.eq22_inputs(net, Q, consensus_steps)
    return {"Xr": Xr, "Q": np.asarray(Q).reshape(-1), "q": q, "Z": Z}


def chain(rk, scheds, ns, offset, consensus_steps):
    """Passes 1..len(scheds) on trial ns, scheds = ((schedule, T), ...), each on the deflation of the one before (with
    that pass's alpha): (their run_pass dicts, the real rows after the last deflation). Cached."""
    key = (tuple((tuple(s), int(T)) for s, T in scheds), int(ns))
    if key not in rk._chain:
        if not scheds:
            rk._chain[key] = ([], rk.ds.X)
        else:
            done, Xr = chain(rk, scheds[:-1], ns, offset, consensus_steps)
            (sched, T), l = scheds[-1], len(scheds)
            st = run_pass(rk, Xr, sched, T, ns + (l - 1) * offset, l, consensus_steps)
            rk._chain[key] = (done + [st], embedding.eq22_deflate(Xr, st["q"][rk.rd.real], st["Z"], rk.alpha[l - 1],
                                                                  rk.ds.m))
    return rk._chain[key]


def pass_audit(rk, scheds, l, pair_seed, ns, eps, offset, consensus_steps):
    """Pass l's log delta for one pair on trial ns (the pair carried through passes 1..l-1), and the fallbacks."""
    ds, rd = rk.ds, rk.rd
    m = ds.m
    sched, T = scheds[l - 1]
    if l == 1:
        Xp_run, victim = rd.pair(pair_seed)
        return methods.joint_audit(m, rd.X_run, Xp_run, victim, rd.sigma_q2, rk.alpha[0], T, sched, ns, eps,
                                   consensus_steps)
    Xp, victim, _ = ds.pair(pair_seed)
    diff = np.linalg.norm(Xp - ds.X, axis=1)
    k = int(np.argmax(diff))
    if np.count_nonzero(diff) != 1 or k // ds.n_per != int(victim):
        raise RuntimeError(f"pair seed {pair_seed}: expected exactly one changed row, in the victim agent's block")
    done, Xr = chain(rk, scheds[:l - 1], ns, offset, consensus_steps)
    Xd, Xdp = ds.X, Xp
    for j, st in enumerate(done):                               # pass j+1's deflation, with pass j+1's alpha
        Xd, Xdp = embedding.deflate_pair(rk.alpha[j], m, st["Xr"], Xdp, st["q"][rd.real], st["Z"], k, int(victim))
    if not np.array_equal(Xd, Xr):
        raise RuntimeError("the pair's X side does not follow the trial's own deflations")
    return methods.joint_audit(m, data.add_ridge_rows(Xr, m, rd.ridge), data.add_ridge_rows(Xdp, m, rd.ridge), victim,
                               rd.sigma_q2, rk.alpha[l - 1], T, sched, ns + (l - 1) * offset, eps, consensus_steps)


def _norm_sym(M):
    """Spectral norm of a symmetric matrix."""
    return float(np.max(np.abs(np.linalg.eigvalsh(M))))


def measure(rk, scheds, ns, offset, consensus_steps):
    """Every per-pass quantity the figure and condition (98) use, on trial ns (see the docstring)."""
    done, _ = chain(rk, scheds, ns, offset, consensus_steps)
    ds, rd = rk.ds, rk.rd
    m, d = ds.m, ds.X.shape[1]
    n_run = rd.X_run.shape[0] // m
    Wc = m * np.linalg.matrix_power(rk.W, consensus_steps)
    out = []
    for l, st in enumerate(done, start=1):
        a = rk.alpha[l - 1]
        Xl = data.add_ridge_rows(st["Xr"], m, rd.ridge)          # X^(l): every row pass l ran on
        G = Xl @ Xl.T
        B = [Xl[i * n_run:(i + 1) * n_run] for i in range(m)]
        Xi = np.block([[Wc[i, j] * (B[i] @ B[j].T) for j in range(m)] for i in range(m)])
        P = np.eye(d) - rk.R[:, :l - 1] @ rk.R[:, :l - 1].T
        Xbar = data.add_ridge_rows(ds.X @ P, m, rd.ridge)        # real rows exactly deflated, fresh public rows
        Q, q, Zs = st["Q"], st["q"], st["Z"].reshape(m, d)
        lam_hat = float(q @ q) / (a ** 2 * np.sum(Zs ** 2, axis=1))     # eq. (23), per agent
        proj = Xl.T @ (q / np.linalg.norm(q))
        tau = max(float(np.linalg.norm(proj - np.sqrt(lam_hat[i]) * Zs[i] / np.linalg.norm(Zs[i]))) for i in range(m))
        out.append({"pass": l, "s": methods.subspace_error(Q[rd.real], rk.U[:, l - 1]),
                    "s_full": methods.subspace_error(Q, rk.V[:, l - 1]), "E_c": _norm_sym(Xi - G),
                    "Delta": _norm_sym(G - Xbar @ Xbar.T), "sigma1": float(np.linalg.norm(Xl, 2)), "tau": tau})
    return out


def condition(per, lam, n):
    """a_l, B_l, g_l, condition (98) per pass, and the trial's mark (see the docstring)."""
    r = len(per)
    s = [p["s_full"] for p in per]
    a = [2 * lam[j] * s[j] + 2 * per[j]["sigma1"] * per[j]["tau"] + per[j]["tau"] ** 2 for j in range(r)]
    B = [float(sum(a[j] * np.prod([1 + 2 * s[k] for k in range(j + 1, l)]) for j in range(l))) for l in range(r)]
    g = [float(lam[l] - lam[l + 1]) for l in range(r)]
    early = [all(s[j] < 0.5 for j in range(l)) for l in range(r)]
    cond = [bool(early[l] and per[l]["E_c"] + B[l] < g[l] / (5 * np.sqrt(n))) for l in range(r)]
    mark = next((i for i, ok in enumerate(cond) if not ok), len(cond))
    return {"a": a, "B": B, "g": g, "condition": cond, "mark": mark}
