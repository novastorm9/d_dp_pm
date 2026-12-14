"""The distance-embedding experiment (Figs. 5-6, Table III): two passes, one eigenvector each, then the embedding the
agents hold, for D-DP-PM, LDP-PM and LDP.

  D-DP-PM    Pass 1 on the ridged rows. Between the passes every agent deflates its real rows with eq. (22), from its own
             final iterate and its own final aggregate (released quantities, with lambda_hat from eq. (23)), and appends
             a fresh copy of the public ridge rows. Pass 2 runs on those rows with pass 1's alpha and sigma_q and with
             schedules built from pass 1's rows, its noise drawn from the trial's seed + an offset. Pass 2 is audited on
             the same pair as pass 1, carried through the deflation: given pass 1's transcript, X and X' deflate
             identically except the victim row.
  LDP-PM     The same two passes with LDP-PM's mechanism on the real rows (no ridge): psi per pass, the deflation from
             each agent's own final iterate and aggregate.
  LDP        Gaussian noise on every entry at the total budget, then the noisy data's top two left singular vectors
             times the true singular values.
  Embedding  What the agents hold: each agent's own rows projected onto its pass-1 aggregate direction, and its own
             deflated rows onto its pass-2 one. The error is the Procrustes disparity (scipy.spatial.procrustes) between
             that and the true embedding (the data's top two left singular vectors times its singular values).
"""
from dataclasses import dataclass, field

import numpy as np
import scipy as sp
from scipy.spatial import procrustes

from . import data, methods, privacy


@dataclass
class EmbedData:
    """One dataset with what the embedding needs: the true embedding and the D-DP-PM configuration's rows."""
    ds: data.Dataset
    rd: data.RunData
    Y_true: np.ndarray
    s_true: np.ndarray            # the top two singular values
    labels: np.ndarray            # class labels in split order (they only color the figures)
    _pass1: dict = field(default_factory=dict, repr=False)


def embed_data(name, m, split_seed, ridge):
    ds = data.load_dataset(name, m, split_seed)
    U, s, _ = sp.linalg.svd(ds.X, full_matrices=False)
    y = data.SKLEARN[name]().target[:ds.X0.shape[0]][ds.perm]
    return EmbedData(ds=ds, rd=data.run_data(ds, ridge), Y_true=U[:, :2] * s[:2], s_true=s[:2], labels=np.asarray(y))


# ---------------------------------------------------------------------------------------------------------------------
# eq. (22) and the embedding the agents hold
# ---------------------------------------------------------------------------------------------------------------------
def final_iterate_and_aggregates(net, consensus_steps):
    """A pass's unnormalized final iterate q~ (stacked over agents) and every agent's final consensus aggregate
    (stacked, m d), rebuilt from the input iterate of its last update and the noise added in that update, with the same
    operations as its loop."""
    q_in = net.realized_inputs[-1]
    n_i, d = net.agents[0].X.shape
    z = np.vstack([(net.agents[i].X.T @ q_in[i * n_i:(i + 1) * n_i]).reshape(-1, 1) for i in range(net.m)])
    Z = net.m * net.consensus(z, consensus_steps)
    p = np.vstack([np.asarray(net.P[0][i][-1]).reshape(-1, 1) for i in range(net.m)])
    q_tilde = net.scale_q(net.XZ(Z), 0) + p
    return q_tilde, Z


def eq22_inputs(net, Q, consensus_steps):
    """final_iterate_and_aggregates, checked against the pass's own (normalized) output Q."""
    q, Z = final_iterate_and_aggregates(net, consensus_steps)
    q, Z = q.reshape(-1), Z.reshape(-1)
    if not np.allclose(q / np.linalg.norm(q), Q, atol=1e-10):
        raise RuntimeError("rebuilt final iterate does not match the pass's output; eq. (22) inputs are wrong")
    return q, Z


def eq22_deflate(X, q_tilde, Z, alpha, m):
    """Eq. (22) for every agent, with lambda_hat_i from eq. (23). Uses only released quantities, so the same correction
    applies to X and to any neighbor X'."""
    n_i, d = X.shape[0] // m, X.shape[1]
    q_norm = np.linalg.norm(q_tilde)
    X_new = np.array(X, dtype=float, copy=True)
    for i in range(m):
        q_i = q_tilde[i * n_i:(i + 1) * n_i].reshape(-1) / q_norm      # block of the normalized iterate
        z_i = Z[i * d:(i + 1) * d].reshape(-1)
        lam_hat = q_norm ** 2 / (alpha ** 2 * (z_i @ z_i))             # eq. (23)
        X_new[i * n_i:(i + 1) * n_i] -= np.sqrt(lam_hat) * np.outer(q_i, z_i / np.linalg.norm(z_i))
    return X_new


def deflate_pair(alpha, m, X, Xp, q, Z, k, victim):
    """Eq. (22) applied to X and to its neighbor X' (row k differs) given pass 1's transcript: the victim agent's
    final-iterate entry for row k is alpha x.z_v + p_k under X and alpha x'.z_v + p_k under X'."""
    d = X.shape[1]
    zv = Z[victim * d:(victim + 1) * d]
    qp = q.copy()
    qp[k] += alpha * float((Xp[k] - X[k]) @ zv)
    Xd, Xdp = eq22_deflate(X, q, Z, alpha, m), eq22_deflate(Xp, qp, Z, alpha, m)
    others = np.delete(np.arange(X.shape[0]), k)
    if not np.allclose(Xd[others], Xdp[others], atol=1e-12):
        raise RuntimeError("deflated neighbors differ outside the victim row")
    return Xd, Xdp


def embedding_own_rows(X, Xd, Z1, Z2, m):
    """What the agents hold: own rows onto pass 1's aggregate direction, own deflated rows onto pass 2's."""
    n_i, d = X.shape[0] // m, X.shape[1]
    Y = np.zeros((X.shape[0], 2))
    for i in range(m):
        rows = slice(i * n_i, (i + 1) * n_i)
        v1, v2 = Z1[i * d:(i + 1) * d], Z2[i * d:(i + 1) * d]
        Y[rows, 0] = X[rows] @ (v1 / np.linalg.norm(v1))
        Y[rows, 1] = Xd[rows] @ (v2 / np.linalg.norm(v2))
    return Y


# ---------------------------------------------------------------------------------------------------------------------
# D-DP-PM
# ---------------------------------------------------------------------------------------------------------------------
def ddppm_pass1(ed, sched1, T1, ns, consensus_steps):
    """Pass 1 on trial ns (cached): (its output on the real rows, its unnormalized final iterate on the real rows, every
    agent's final aggregate)."""
    key = (tuple(sched1), int(T1), int(ns))
    if key not in ed._pass1:
        rd = ed.rd
        net, Q = methods.run_network(ed.ds.m, rd.X_run, rd.X_run, rd.sigma_q2, rd.alpha, T1, sched1, ns, consensus_steps,
                                     model=False)
        q, Z = eq22_inputs(net, Q, consensus_steps)
        ed._pass1[key] = (Q[rd.real], q[rd.real], Z)
    return ed._pass1[key]


def ddppm_trial(ed, sched1, T1, sched2, T2, ns, offset, consensus_steps):
    """Pass 1 on ns, eq. (22), fresh ridge rows, pass 2 on ns + offset: (the Procrustes error, the embedding)."""
    if T1 < 2 or T2 < 2:
        raise ValueError("each pass needs T >= 2")
    ds, rd = ed.ds, ed.rd
    _, q1, Z1 = ddppm_pass1(ed, sched1, T1, ns, consensus_steps)
    Xd = eq22_deflate(ds.X, q1, Z1, rd.alpha, ds.m)
    Xd_run = data.add_ridge_rows(Xd, ds.m, rd.ridge)
    net2, Q2 = methods.run_network(ds.m, Xd_run, Xd_run, rd.sigma_q2, rd.alpha, T2, sched2, ns + offset, consensus_steps,
                                   model=False)
    _, Z2 = eq22_inputs(net2, Q2, consensus_steps)
    Y = embedding_own_rows(ds.X, Xd, Z1, Z2, ds.m)
    return float(procrustes(ed.Y_true, Y)[2]), Y


def ddppm_audit_pass1(ed, pair_seed, sched1, T1, ns, eps1, consensus_steps):
    """Pass 1's log delta on one pair and trial (the full coalition, draws realized), and the quadrature fallbacks."""
    rd = ed.rd
    Xp_run, victim = rd.pair(pair_seed)
    return methods.joint_audit(ed.ds.m, rd.X_run, Xp_run, victim, rd.sigma_q2, rd.alpha, T1, sched1, ns, eps1,
                               consensus_steps)


def ddppm_audit_pass2(ed, pair_seed, sched1, T1, sched2, T2, ns, eps2, offset, consensus_steps):
    """Pass 2's log delta on the same pair carried through eq. (22) given pass 1's transcript on ns, audited on
    ns + offset."""
    ds, rd = ed.ds, ed.rd
    _, q1, Z1 = ddppm_pass1(ed, sched1, T1, ns, consensus_steps)
    Xp, victim, _ = ds.pair(pair_seed)
    diff = np.linalg.norm(Xp - ds.X, axis=1)
    k = int(np.argmax(diff))
    if np.count_nonzero(diff) != 1 or k // ds.n_per != int(victim):
        raise RuntimeError(f"pair seed {pair_seed}: expected exactly one changed row, in the victim agent's block")
    Xd, Xdp = deflate_pair(rd.alpha, ds.m, ds.X, Xp, q1, Z1, k, int(victim))
    return methods.joint_audit(ds.m, data.add_ridge_rows(Xd, ds.m, rd.ridge), data.add_ridge_rows(Xdp, ds.m, rd.ridge),
                               victim, rd.sigma_q2, rd.alpha, T2, sched2, ns + offset, eps2, consensus_steps)


# ---------------------------------------------------------------------------------------------------------------------
# LDP-PM and LDP
# ---------------------------------------------------------------------------------------------------------------------
def ldppm_trial(ed, T1, psi1, T2, psi2, ns, offset, consensus_steps):
    """LDP-PM's two passes on the real rows: (the Procrustes error, the embedding)."""
    ds = ed.ds
    q1, Z1 = methods.ldppm_core(ds.m, ds.X, ds.sigma_q2, ds.alpha, T1, ns, psi1, consensus_steps)
    Xd = eq22_deflate(ds.X, q1, Z1, ds.alpha, ds.m)
    _, Z2 = methods.ldppm_core(ds.m, Xd, ds.sigma_q2, ds.alpha, T2, ns + offset, psi2, consensus_steps)
    Y = embedding_own_rows(ds.X, Xd, Z1, Z2, ds.m)
    return float(procrustes(ed.Y_true, Y)[2]), Y


def ldp_trial(ed, eps, cap, ns):
    """LDP at (eps, cap): (the Procrustes error, the embedding)."""
    sigma = privacy.analytic_gaussian_sigma(eps, min(max(float(cap), 1e-300), 1.0), 1)
    np.random.seed(ns)
    Xn = ed.ds.X.copy() + np.random.normal(0, sigma, ed.ds.X.shape)
    Un, _, _ = np.linalg.svd(Xn, full_matrices=False)
    Y = Un[:, :2] * ed.s_true
    return float(procrustes(ed.Y_true, Y)[2]), Y


def middle_trials(errors, seeds):
    """The indexes of the trials nearest the median error: the middle trial, or, with an even number of trials, the two
    middle trials (the median is the mean of their errors, so they are equally near it)."""
    order = sorted(range(len(seeds)), key=lambda j: (float(errors[j]), seeds[j]))
    n = len(order)
    return [order[n // 2]] if n % 2 else [order[n // 2 - 1], order[n // 2]]


def median_trial(errors, seeds):
    """The index of a trial nearest the median error: of the middle trials, the one with the lower seed (decided
    exactly, not by how floating point rounds the two equal distances, which differs between machines)."""
    return min(middle_trials(errors, seeds), key=lambda j: seeds[j])
