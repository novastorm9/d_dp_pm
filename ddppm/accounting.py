"""Fig. 4's accounting of D-DP-PM's runs: the transcript certificate, the coalition check, and the per-iteration RDP
and basic composition baselines. Every delta is a natural log (-inf when below double precision).

  Transcript   For a pair whose changed row belongs to agent b: the transcript (every agent's messages, rounds 0..T-2)
               with every agent's draws random. It is Gaussian with mean 0 under X and under X', and only the
               covariance differs; delta is the exact delta of the two laws. Every coalition of agents other than b has
               this delta (given the past, the privacy loss is the same function of the transcript for every
               coalition).
  Coalition    A coalition C of agents other than b: the joint law of C's view (the transcript and its members' final
               blocks) and C's own draws, the draws random. In the whitened coordinates of C's view the members'
               draws shift the mean by F_x z_x with z_x ~ N(0, I), the same under X and X', so the pair is
               P = N(0, [[diag(a) + F F^T, F], [F^T, I]]) against Q = N(0, diag(2 - a) (+) I), an exact Gaussian pair.
               A check: it must equal the transcript's delta.
  RDP, Basic   The victim's T - 1 messages accounted one at a time, each given the past. With G = X_b^T X_b and
               G' = X_b'^T X_b' (the victim's block, ridge rows included), H = -beta G + (beta + 1) G' and c(beta) the
               covariance term, message 0 has Renyi term s_0 = c(beta) and message t >= 1
                   s_t = (beta + 1) alpha^2 B_{t-1}^2 / (2 sigma_p^2(t-1)) lambda_max(DG H^-1 DG) + c(beta),
               where B_k bounds the norm of the victim's aggregate zeta_k with probability 1 - gamma / (T - 2) each
               (Laurent-Massart, under the law of the iterates on X), so all T - 2 bounds hold with probability
               1 - gamma. RDP: one conversion of sum_t s_t at eps, plus gamma. Basic: each message converted at
               eps / (T - 1), summed, plus gamma. At T = 2 there is one message and no bound, so no gamma.
None of these deltas depends on the run's noise draw, only on the pair and T: the transcript and coalition laws
integrate over the draws, and the composition bounds use the pair alone.
"""
import math

import numpy as np
import scipy.linalg as sla

from . import privacy
from .methods import construct_A
from .network import mixing_matrix, ring_adjacency


def log_or_minus_inf(v):
    return float(np.log(v)) if v > 0 else -math.inf


# ---------------------------------------------------------------------------------------------------------------------
# the transcript and coalition certificates
# ---------------------------------------------------------------------------------------------------------------------
def whiten_map(cov, covp):
    """The common support and whitening of network.AgentNetwork.reduce_gaussian_dimensions followed by
    privacy.whitened, written out so that directions in the view can be mapped into the same coordinates: returns a
    (X's law is N(e, diag a), X''s N(0, diag(2 - a))) and the map from view rows to those coordinates."""
    S = 0.5 * (cov + covp)
    S = 0.5 * (S + S.T)
    w, U = np.linalg.eigh(S)
    PV = U[:, w > S.shape[0] * np.finfo(float).eps * w[-1]]
    c1, c2 = PV.T @ cov @ PV, PV.T @ covp @ PV
    c1, c2 = 0.5 * (c1 + c1.T), 0.5 * (c2 + c2.T)
    S2 = 0.5 * (c1 + c2)
    S2 = 0.5 * (S2 + S2.T)
    ws, Us = np.linalg.eigh(S2)
    ws = np.clip(ws, np.finfo(float).tiny, None)
    Sinv_half = (Us / np.sqrt(ws)) @ Us.T
    Aw = Sinv_half @ c1 @ Sinv_half
    Aw = 0.5 * (Aw + Aw.T)
    a, Q = np.linalg.eigh(Aw)
    return np.clip(a, 1e-15, 2.0 - 1e-15), Q.T @ Sinv_half @ PV.T


def coalition_parts(net, coalition, T, sigma_q2, sched, rank_tol=1e-10):
    """Coalition C's view (every message plus its members' final blocks; C = () is the transcript alone), with every
    other agent's draws random: the whitened eigenvalues a and, for each member x, the factor F_x of the mean shift its
    random draws cause (F_x F_x^T = the shift's covariance)."""
    m, d, n = net.m, net.d, net.agents[0].n
    C = tuple(sorted(int(a) for a in coalition))
    rest = [a for a in range(m) if a not in C]
    base = (T - 1) * m * d

    def rows(Z):
        return np.vstack([Z[:base]] + [Z[base + a * n:base + (a + 1) * n] for a in C])

    def cols_L(Z, agents):
        return np.hstack([Z[:, t * m * n + a * n:t * m * n + (a + 1) * n] for t in range(T - 1) for a in agents])

    def cols_M(Z, agents):
        return np.hstack([Z[:, a * n:(a + 1) * n] for a in agents])

    (Lx, Mx), (Lp, Mp) = net.get_L_M(0), net.get_L_M_prime(0)
    Lr, Mr, Lpr, Mpr = rows(Lx), rows(Mx), rows(Lp), rows(Mp)
    cov = construct_A(cols_L(Lr, rest), cols_M(Mr, rest), T, sigma_q2, sched)
    covp = construct_A(cols_L(Lpr, rest), cols_M(Mpr, rest), T, sigma_q2, sched)
    a, Wmap = whiten_map(cov, covp)
    sd = np.concatenate([np.full(n, np.sqrt(sigma_q2))] + [np.full(n, np.sqrt(sched[t])) for t in range(T - 1)])
    factor = {}
    for x in C:
        DJ = np.hstack([cols_M(Mr, (x,)) - cols_M(Mpr, (x,)), cols_L(Lr, (x,)) - cols_L(Lpr, (x,))])
        Ur, s, _ = np.linalg.svd(Wmap @ (DJ * sd), full_matrices=False)
        keep = s > rank_tol * s[0] if s.size and s[0] > 0 else np.zeros(s.size, bool)
        factor[x] = Ur[:, keep] * s[keep]
    return a, factor


def exact_log(a, e0, Fs, eps, stats):
    """Exact log delta of (view, z) with X's view shifted by e0 + F z, z ~ N(0, I) the same under X and X' (no F: the
    plain pair N(e0, diag a) against N(0, diag(2 - a)))."""
    k = a.size
    Fm = np.hstack(Fs) if Fs else np.zeros((k, 0))
    r = Fm.shape[1]
    if r == 0:
        return float(privacy.exact_logs(a, e0, [eps], stats)[0])
    covP = np.empty((k + r, k + r))
    covP[:k, :k] = np.diag(a) + Fm @ Fm.T
    covP[:k, k:], covP[k:, :k], covP[k:, k:] = Fm, Fm.T, np.eye(r)
    covQ = np.diag(np.concatenate([2.0 - a, np.ones(r)]))
    aj, ej = privacy.whitened(np.concatenate([e0, np.zeros(r)]), covP, np.zeros(k + r), covQ)
    return float(privacy.exact_logs(aj, ej, [eps], stats)[0])


# ---------------------------------------------------------------------------------------------------------------------
# the composition baselines
# ---------------------------------------------------------------------------------------------------------------------
def chernoff_delta(D_of_beta, eps, beta_min=1e-3, beta_max=200.0, coarse_step=0.5, fine_step=0.01):
    """delta = inf_beta exp(-eps beta + beta D_{beta+1}), by a coarse scan over beta and a fine one around the best
    beta, stopping where D turns infinite (the edge of the valid orders). Returns (delta clamped to 1, log of the
    unclamped value)."""
    def scan(beta_values):
        best_log, best_beta = np.inf, None
        for beta in beta_values:
            D = D_of_beta(beta)
            if not np.isfinite(D):
                if best_beta is not None:
                    break
                continue
            log_obj = -eps * beta + beta * D
            if log_obj < best_log:
                best_log, best_beta = log_obj, beta
        return best_log, best_beta

    best_log, best_beta = scan(np.arange(beta_min, beta_max + coarse_step, coarse_step))
    if best_beta is not None:
        lo = max(beta_min, best_beta - coarse_step)
        hi = best_beta + coarse_step
        fl, fb = scan(np.arange(lo, hi + fine_step, fine_step))
        if fl < best_log:
            best_log, best_beta = fl, fb
    return (min(float(np.exp(best_log)), 1.0) if np.isfinite(best_log) else 1.0), float(best_log)


def composition_ops(rd, T, sched, consensus_steps):
    """What the norm bounds need, for one configuration and T (the same for every pair): A_op = m (W^c x I_d) D(X)^T
    (zeta_k is the victim's d rows of A_op q^(k)) and the covariances Omega_k of the iterates q^(k), k = 0..T-3, under X
    (B = alpha Xi is the run's update)."""
    m, d = rd.ds.m, rd.X_run.shape[1]
    nb = rd.X_run.shape[0] // m
    DX = sla.block_diag(*[rd.X_run[a * nb:(a + 1) * nb] for a in range(m)])
    W = mixing_matrix(ring_adjacency(m))
    Wc = np.kron(np.linalg.matrix_power(W, consensus_steps), np.eye(d)) * m
    A_op = Wc @ DX.T
    B = rd.alpha * (DX @ Wc @ DX.T)
    B2 = B @ B
    powers = [np.eye(B.shape[0])]
    for _ in range(max(T - 3, 0)):
        powers.append(powers[-1] @ B2)
    omegas = []
    for k in range(max(T - 2, 0)):
        Om = rd.sigma_q2 * powers[k]
        for j in range(1, k + 1):
            Om = Om + sched[j - 1] * powers[k - j]
        omegas.append(Om)
    return {"A_op": A_op, "omegas": omegas, "d": d}


def ball_radii_sq(A_b, omegas, gamma, n_events):
    """Laurent-Massart: P(||zeta_k||^2 > tr C + 2 sqrt(tr C^2 u) + 2 lambda_max(C) u) <= e^-u = gamma / n_events, with
    zeta_k ~ N(0, C), C = A_b Omega_k A_b^T."""
    u = np.log(n_events / gamma)
    out = []
    for Om in omegas:
        C = A_b @ Om @ A_b.T
        C = 0.5 * (C + C.T)
        trC, trC2 = float(np.trace(C)), float(np.trace(C @ C))
        lam = float(np.linalg.eigvalsh(C)[-1])
        out.append(trC + 2.0 * np.sqrt(max(trC2, 0.0) * u) + 2.0 * lam * u)
    return out


def composition_deltas(rd, ops, Xp, victim, T, sched, eps, gamma):
    """RDP and basic composition of the victim's T - 1 messages (see the docstring). Returns (rdp, basic) deltas."""
    b, d = int(victim), ops["d"]
    nb = rd.X_run.shape[0] // rd.ds.m
    Xb, Xbp = rd.X_run[b * nb:(b + 1) * nb], Xp[b * nb:(b + 1) * nb]
    G, Gp = Xb.T @ Xb, Xbp.T @ Xbp
    DG = G - Gp
    g = sla.eigh(G, Gp, eigvals_only=True)
    log_g = np.log(g)
    K, n_events = T - 1, T - 2
    radii = ball_radii_sq(ops["A_op"][b * d:(b + 1) * d], ops["omegas"][:n_events], gamma, n_events) if n_events else []
    alpha = rd.alpha
    coef = [alpha * alpha * radii[t - 1] / (2.0 * sched[t - 1]) for t in range(1, K)]
    cache = {}

    def parts(beta):
        """(c(beta), lambda_max(DG H^-1 DG)), or None outside the orders where H is positive definite."""
        if beta not in cache:
            fac = (beta + 1.0) - beta * g
            H = -beta * G + (beta + 1.0) * Gp
            H = 0.5 * (H + H.T)
            if np.any(fac <= 0) or np.linalg.eigvalsh(H)[0] <= 0:
                cache[beta] = None
            else:
                c = -float(np.sum(np.log(fac) + beta * log_g)) / (2.0 * beta)
                Mx = DG @ np.linalg.inv(H) @ DG
                Mx = 0.5 * (Mx + Mx.T)
                cache[beta] = (c, max(float(np.linalg.eigvalsh(Mx)[-1]), 0.0))
        return cache[beta]

    def s(t, beta):
        p = parts(beta)
        if p is None:
            return np.inf
        return p[0] if t == 0 else (beta + 1.0) * coef[t - 1] * p[1] + p[0]

    extra = gamma if n_events else 0.0
    rdp_core = chernoff_delta(lambda beta: sum(s(t, beta) for t in range(K)), eps)[0]
    basic_core = sum(chernoff_delta(lambda beta, t=t: s(t, beta), eps / K)[0] for t in range(K))
    return min(rdp_core + extra, 1.0), min(basic_core + extra, 1.0)


# ---------------------------------------------------------------------------------------------------------------------
# one pair
# ---------------------------------------------------------------------------------------------------------------------
def fig4_case(rd, pair_seed, T, sched, noise_seed, eps, gamma, consensus_steps, ops, sizes=(1, 2)):
    """Every Fig. 4 delta for one pair at T (log deltas): the transcript, each coalition of `sizes` agents other than
    the victim (keyed by its agents, e.g. "0,2"), RDP and Basic. The transcript model is built from the run with
    noise_seed; none of these deltas depends on it. Also returns the victim and the number of quadrature fallbacks."""
    import itertools
    from .methods import ddppm_network
    Xp, victim = rd.pair(pair_seed)
    net, _ = ddppm_network(rd, Xp, T, sched, noise_seed, consensus_steps, model=True)
    others = tuple(a for a in range(net.m) if a != victim)
    stats = {}
    a0, _ = coalition_parts(net, (), T, rd.sigma_q2, sched)
    out = {"transcript": exact_log(a0, np.zeros(a0.size), [], eps, stats), "coalitions": {}}
    for size in sizes:
        for C in itertools.combinations(others, size):
            a, fa = coalition_parts(net, C, T, rd.sigma_q2, sched)
            out["coalitions"][",".join(map(str, C))] = exact_log(a, np.zeros(a.size), [fa[x] for x in C], eps, stats)
    rdp, basic = composition_deltas(rd, ops, Xp, victim, T, sched, eps, gamma)
    out.update(rdp=log_or_minus_inf(rdp), basic=log_or_minus_inf(basic), victim=int(victim),
               fallbacks=int(stats.get("fallbacks", 0)))
    return out
