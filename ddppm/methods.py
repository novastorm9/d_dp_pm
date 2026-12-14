"""The three methods of Fig. 2 and the D-DP-PM audit.

  D-DP-PM   Algorithm 1 for the first eigenvector on the rows of a configuration (data.RunData): noise on every update,
            none on the messages. Error: the sine of the angle between the final
            iterate's real rows and u1.
  Audit     For a pair whose changed row belongs to agent b, the coalition of every other agent knows its own draws
            (q^(0) and noise). Given them, the transcript (every agent's messages, rounds 0..T-2, plus each member's
            own final block) is Gaussian, with mean from the coalition's draws and covariance from b's draws, under X
            and under X'. delta is the exact delta of those two laws on their common support (privacy.exact_logs).
  LDP-PM    Algorithm 1 on the real rows with Gaussian noise on each message instead of the update: message t of agent
            i gets noise psi * s_i(t) N(0, I_d), with s_i(t) the most one row can move it: Delta_X ||q_i^(0)|| for the
            first message and alpha C_G ||zeta_i^(t-1)|| after it (C_G = 2 Delta_X + Delta_X^2 bounds
            ||X_i^T X_i - X_i'^T X_i'||). The final iterate stays local.
  LDP       Gaussian noise on every entry of X at the analytic sigma (sensitivity Delta_X = 1); the estimate is the
            noisy data's top left singular vector.
"""
import re

import numpy as np

from . import privacy
from .network import AgentNetwork, ring_adjacency

DELTA_X, C_G = 1.0, 3.0


def subspace_error(q_est, u_true):
    """sin of the angle between the estimate and the true eigenvector (sign-invariant), in [0, 1]."""
    q = np.asarray(q_est).reshape(-1)
    nq = np.linalg.norm(q)
    if nq == 0:
        return 1.0
    cos = abs(float(q @ u_true) / nq)
    return float(np.sqrt(max(0.0, 1.0 - min(1.0, cos) ** 2)))


# ---------------------------------------------------------------------------------------------------------------------
# D-DP-PM's noise schedules
# ---------------------------------------------------------------------------------------------------------------------
_NUM = r"[0-9]*\.?[0-9]+"
SHAPES = {"front": re.compile(rf"front\(k=(?P<k>{_NUM})\)"),
          "cor": re.compile(rf"cor\(off=(?P<off>[-+]?{_NUM})\)"),
          "boost": re.compile(rf"boost\(k=(?P<k>{_NUM}),c=(?P<c>{_NUM})\)")}


def parse_shape(label):
    """(kind, numbers) of a schedule label: cor(off=x), front(k=x) or boost(k=x,c=y)."""
    for kind, pat in SHAPES.items():
        hit = pat.fullmatch(label)
        if hit is not None:
            return kind, {key: float(v) for key, v in hit.groupdict().items()}
    raise ValueError(f"unknown schedule {label!r}; expected front(k=x), cor(off=y) or boost(k=x,c=y)")


def schedule(rd, T, shape, final_drop, front_offset):
    """Noise variances sigma_p^2(t) for t = 1..T+1 (entry t-1 is the noise of the update in round t-1):
      cor(off=x)       r^(2t), r = (lambda_2 + x) / lambda_1 (Corollary 1's decay; cor(off=-0.2) = front(k=2));
      front(k=x)       r^(x t), r = (lambda_2 - front_offset) / lambda_1;
      boost(k=x,c=y)   front(k=x) with the variance of the last update that reaches a message (entry T-3) times y.
    Entry T-2 (the last update, which reaches only the agent's own final iterate, never a message) is multiplied by
    final_drop^2. lambda_1, lambda_2 are those of X_run X_run^T."""
    return schedule_from(rd.lam1, rd.lam2, T, shape, final_drop, front_offset)


def schedule_from(lambda_1, lambda_2, T, shape, final_drop, front_offset):
    """schedule() with the ratio built from the given eigenvalues (pass l of Fig. 7 uses lambda_l and lambda_{l+1})."""
    assert T >= 2, "T = 1 runs no update"
    kind, p = parse_shape(shape)
    if kind == "cor":
        r = (lambda_2 + p["off"]) / lambda_1
        s = [r ** (2 * t) for t in range(1, T + 2)]
    else:
        r = (lambda_2 + -front_offset) / lambda_1
        s = [r ** (p["k"] * t) for t in range(1, T + 2)]
    if kind == "boost" and T >= 3:                              # T = 2 sends no noisy message
        s[T - 3] = s[T - 3] * p["c"]
    s[T - 2] = s[T - 2] * final_drop ** 2
    return s


# ---------------------------------------------------------------------------------------------------------------------
# D-DP-PM
# ---------------------------------------------------------------------------------------------------------------------
def run_network(m, X_run, X_prime, sigma_q2, alpha, T, sched, noise_seed, consensus_steps, model):
    """One D-DP-PM run on X_run (m agents on a ring); with model=True the transcript model under X and X' is built first
    (building it draws nothing). The global NumPy generator is seeded with noise_seed right before the draws, so the
    run depends only on noise_seed. Returns (the network, the normalized final iterate)."""
    np.random.seed(noise_seed)
    net = AgentNetwork(m, ring_adjacency(m), X_run, sigma_q2, X_prime, alpha)
    if model:
        net.gen_M_L(consensus_steps, 0, int(T))
        net.gen_M_L_prime(consensus_steps, 0, int(T))
    q = net.run_ddppm(sched, consensus_steps, int(T))
    return net, q


def ddppm_network(rd, X_prime, T, sched, noise_seed, consensus_steps, model):
    """run_network on a configuration's rows (data.RunData)."""
    return run_network(rd.ds.m, rd.X_run, X_prime, rd.sigma_q2, rd.alpha, T, sched, noise_seed, consensus_steps, model)


def ddppm_error(rd, T, sched, noise_seed, consensus_steps):
    """D-DP-PM's error on one noise draw."""
    _, q = ddppm_network(rd, rd.X_run, T, sched, noise_seed, consensus_steps, model=False)
    return subspace_error(q[rd.real], rd.ds.u1)


def construct_A(L, M, T, sigma_1, sigma_2):
    """The transcript's covariance from the draws in the columns of M (q^(0), variance sigma_1) and L (the update noise
    of rounds 0..T-2, variances sigma_2[0..T-2]): M (sigma_1 I) M^T + L Sigma_L L^T, scaling columns instead of
    building the diagonal matrices."""
    n = int(L.shape[1] / (T - 1))
    d = np.repeat(np.asarray(sigma_2[:len(sigma_2) - 2], dtype=float), n)
    return np.ascontiguousarray(M * sigma_1) @ M.T + np.ascontiguousarray(L * d) @ L.T


def coalition_laws(net, coalition, T, sigma_q2, sched):
    """The coalition's view under X and X' given its members' draws, on the common support: (mu, cov, mu', cov').
    The view is every agent's messages plus each member's own final block."""
    m, d, n = net.m, net.d, net.agents[0].n
    C = tuple(sorted(int(a) for a in coalition))
    rest = [a for a in range(m) if a not in C]
    base = (T - 1) * m * d

    def rows(Z):                                                # every message, then each member's final block
        return np.vstack([Z[:base]] + [Z[base + a * n:base + (a + 1) * n] for a in C])

    def cols_L(Z, agents):                                      # noise columns: round t, then agent
        return np.hstack([Z[:, t * m * n + a * n:t * m * n + (a + 1) * n] for t in range(T - 1) for a in agents])

    def cols_M(Z, agents):                                      # q^(0) columns: agent
        return np.hstack([Z[:, a * n:(a + 1) * n] for a in agents])

    q0 = np.concatenate([np.asarray(net.Q_0[a][0]).reshape(-1) for a in C]).reshape(-1, 1)
    P = np.concatenate([np.asarray(net.P[0][a][t]).reshape(-1) for t in range(T - 1) for a in C]).reshape(-1, 1)
    laws = []
    for L, M in (net.get_L_M(0), net.get_L_M_prime(0)):
        Lr, Mr = rows(L), rows(M)
        mean = cols_M(Mr, C) @ q0 + cols_L(Lr, C) @ P
        cov = construct_A(cols_L(Lr, rest), cols_M(Mr, rest), T, sigma_q2, sched)
        laws.append((mean, cov))
    return net.reduce_gaussian_dimensions(laws[0][0], laws[0][1], laws[1][0], laws[1][1])


def joint_audit(m, X_run, X_prime, victim, sigma_q2, alpha, T, sched, noise_seed, eps, consensus_steps):
    """The audit's log delta for one run on X_run with the adjacent rows X_prime (the coalition of every agent but the
    victim), and the number of quadrature fallbacks (0 or 1)."""
    net, _ = run_network(m, X_run, X_prime, sigma_q2, alpha, T, sched, noise_seed, consensus_steps, model=True)
    members = tuple(a for a in range(net.m) if a != victim)
    stats = {}
    ld = privacy.exact_logs(*privacy.whitened(*coalition_laws(net, members, T, sigma_q2, sched)), [eps], stats)[0]
    return ld, stats.get("fallbacks", 0)


def ddppm_audit(rd, pair_seed, T, sched, noise_seed, eps, consensus_steps):
    """joint_audit for one pair of a configuration (data.RunData) and one noise draw."""
    Xp, victim = rd.pair(pair_seed)
    return joint_audit(rd.ds.m, rd.X_run, Xp, victim, rd.sigma_q2, rd.alpha, T, sched, noise_seed, eps, consensus_steps)


# ---------------------------------------------------------------------------------------------------------------------
# LDP-PM
# ---------------------------------------------------------------------------------------------------------------------
def ldppm_run(ds, T, noise_seed, psi, consensus_steps):
    """One LDP-PM run on the real rows (no ridge) with D-DP-PM's q^(0) draw, alpha and consensus. Returns the final
    iterate (every agent's block, stacked)."""
    return ldppm_core(ds.m, ds.X, ds.sigma_q2, ds.alpha, T, noise_seed, psi, consensus_steps)[0]


def ldppm_core(m, X, sigma_q2, alpha, T, noise_seed, psi, consensus_steps):
    """LDP-PM on the rows X: (the final iterate, every agent's last aggregate zeta, stacked m d)."""
    if T < 2:
        raise ValueError("LDP-PM at T = 1 shares no message")
    d = X.shape[1]
    np.random.seed(noise_seed)
    net = AgentNetwork(m, ring_adjacency(m), X, sigma_q2, X, alpha)
    q, zeta = None, None
    for t in range(int(T) - 1):
        Z = net.xTq(0)                                          # every agent's message X_i^T q_i, stacked
        for i in range(m):
            if t == 0:
                s = DELTA_X * np.linalg.norm(net.agents[i].Q[0])
            else:
                s = alpha * C_G * np.linalg.norm(zeta[i * d:(i + 1) * d])
            nu = np.random.normal(0.0, 1.0, (d, 1))
            Z[i * d:(i + 1) * d] += psi * s * nu
        zeta = m * net.consensus(Z, consensus_steps)
        q = net.scale_q(net.XZ(zeta), 0)                        # the update, with no noise
        net.update_Q(q, 0)
    return np.asarray(q, dtype=float).reshape(-1).copy(), np.array(zeta, dtype=float).reshape(-1)


def ldppm_error(ds, T, noise_seed, psi, consensus_steps):
    return subspace_error(ldppm_run(ds, T, noise_seed, psi, consensus_steps), ds.u1)


def draw_q0(ds, noise_seed):
    """Each agent's q^(0) for this noise seed (the first draws of every run on the real rows)."""
    np.random.seed(noise_seed)
    n = ds.n_per
    return [np.random.normal(0, np.sqrt(ds.sigma_q2), (n, n))[0].copy() for _ in range(ds.m)]


def ldppm_final_check(ds, T, psi, eps, pair_seeds, noise_seeds):
    """LDP-PM's delta, the worst over the pairs and noise draws: on every path, message 0 moves by
    r0 = ||(X_b - X'_b)^T q_b^(0)|| / (Delta_X ||q_b^(0)||) of its noise unit and every later message by at most
    r = ||G_b - G'_b|| / C_G (G = X^T X), so Gaussian DP composed adaptively gives (G) at D = sqrt(r0^2 + (T-2) r^2) /
    psi. Returns the worst log delta."""
    n = ds.n_per
    pbs = []
    for s in pair_seeds:
        Xp, b, _ = ds.pair(s)
        pbs.append((b, ds.X[b * n:(b + 1) * n], Xp[b * n:(b + 1) * n]))
    r = np.array([np.linalg.norm(Xb.T @ Xb - Xpb.T @ Xpb, 2) / C_G for _, Xb, Xpb in pbs])
    worst = -np.inf
    for ns in noise_seeds:
        q0 = draw_q0(ds, ns)
        r0 = np.array([np.linalg.norm((Xb - Xpb).T @ q0[b]) / (DELTA_X * np.linalg.norm(q0[b])) for b, Xb, Xpb in pbs])
        worst = max(worst, privacy.gauss_log_delta(eps, float(np.sqrt(r0 ** 2 + (T - 2) * r ** 2).max()) / psi))
    return worst


# ---------------------------------------------------------------------------------------------------------------------
# LDP
# ---------------------------------------------------------------------------------------------------------------------
def ldp_errors(ds, eps, cap, noise_seeds):
    """LDP's released error on each noise draw, and its sigma."""
    sigma = privacy.analytic_gaussian_sigma(eps, min(max(float(cap), 1e-300), 1.0), 1)
    errors = []
    for ns in noise_seeds:
        np.random.seed(ns)
        Xn = ds.X.copy() + np.random.normal(0, sigma, ds.X.shape)
        Un, _, _ = np.linalg.svd(Xn, full_matrices=False)
        errors.append(subspace_error(Un[:, 0], ds.u1))
    return errors, sigma
