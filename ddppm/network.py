"""The decentralized network: m agents on a ring, each holding a block of rows, running the power method with
consensus averaging (Algorithm 1 for one eigenvector), plus the linear model of its transcript that the privacy
audit uses.

Notation (Algorithm 1). Agent i holds X_i (n x d) and an iterate q_i (n entries). One round:
    message      z_i = X_i^T q_i                          (sent to the network)
    consensus    zeta = m (W^c kron I_d) [z_1; ...; z_m]  (c rounds of averaging on the ring)
    update       q_i <- alpha X_i zeta_i + p_i            (p_i ~ N(0, sigma_p^2(t) I), stays local)
D-DP-PM runs T - 1 rounds; the messages of rounds 0..T-2 are what other agents see. 
"""
import numpy as np


def ring_adjacency(m):
    """Adjacency matrix of a ring of m agents."""
    adj = np.zeros((m, m))
    for i in range(m):
        adj[i, (i + 1) % m] = 1
        adj[i, (i - 1) % m] = 1
    return adj


def mixing_matrix(adjacency):
    """W[i, i] = (m - deg(i)) / m and W[i, j] = 1 / m for each neighbor j (doubly stochastic on a ring)."""
    m = adjacency.shape[0]
    W = np.zeros((m, m))
    for i in range(m):
        neighbors = np.where(adjacency[i] == 1)[0]
        W[i, i] = (m - len(neighbors)) / m
        W[i, neighbors] = 1 / m
    return W


class Agent:
    """One agent: its rows X (and X' of the adjacent dataset, used only by the transcript model) and its iterate."""

    def __init__(self, X, X_prime, sigma_q2):
        self.X = np.array(X, dtype=float)
        self.X_prime = np.array(X_prime, dtype=float)
        self.n, self.d = self.X.shape
        # q^(0) ~ N(0, sigma_q^2 I_n). The draw is an n x n Gaussian matrix of which only the first row is used: the
        # paper's runs drew it this way, and keeping the shape keeps every seed's draws identical to theirs.
        self.Q = np.random.normal(0, np.sqrt(sigma_q2), (self.n, self.n))
        self.final_Q = np.zeros((1, 0))


class AgentNetwork:
    """m agents splitting X into m consecutive row blocks, on the given topology."""

    def __init__(self, m, adjacency, X, sigma_q2, X_prime, alpha):
        self.m = m
        n_per = X.shape[0] // m
        self.agents = {}
        self.Q_0 = {}
        for i in range(m):
            agent = Agent(X[i * n_per:(i + 1) * n_per], X_prime[i * n_per:(i + 1) * n_per], sigma_q2)
            agent.final_Q = np.zeros((1, m * agent.n))
            self.Q_0[i] = agent.Q.copy()
            self.agents[i] = agent
        self.mxing_matrix = mixing_matrix(adjacency)
        self.n, self.d = self.agents[0].X.shape
        self.alpha = [alpha]
        self.P = {0: {i: [] for i in range(m)}}            # every agent's update noise p_i(t), for the audit
        self.Ls, self.Ms, self.Ls_prime, self.Ms_prime = {}, {}, {}, {}

    # ----------------------------------------------------------------------------------------------------------------
    # one round of the algorithm
    # ----------------------------------------------------------------------------------------------------------------
    def xTq(self, q_idx):
        """Every agent's message X_i^T q_i, stacked (m d x 1)."""
        results = np.zeros((self.m * self.d, 1))
        for i in range(self.m):
            results[i * self.d:(i + 1) * self.d] = (self.agents[i].X.T @ self.agents[i].Q[q_idx]).reshape(-1, 1)
        return results

    def consensus(self, data, r):
        """r rounds of averaging: (W^r kron I_d) data."""
        d = int(data.shape[0] / self.m)
        W_r = np.linalg.matrix_power(self.mxing_matrix, r)
        return np.kron(W_r, np.eye(d)) @ data

    def XZ(self, Z):
        """Every agent's X_i zeta_i, stacked (m n x 1)."""
        result = np.zeros((self.m * self.n, 1))
        for i in range(self.m):
            result[i * self.n:(i + 1) * self.n] = self.agents[i].X @ Z[i * self.d:(i + 1) * self.d]
        return result

    def scale_q(self, q, q_idx):
        return self.alpha[q_idx] * q

    def update_Q(self, q, q_idx):
        for i in range(self.m):
            n_i = self.agents[i].Q.shape[0]
            self.agents[i].Q[q_idx] = q[i * n_i:(i + 1) * n_i].reshape(-1)

    def update_Q_final(self, q, q_idx):
        for i in range(self.m):
            self.agents[i].final_Q[q_idx] = q.reshape(-1).copy()

    def run_ddppm(self, sigma_schedule, consensus_steps, total_iter):
        """D-DP-PM for the first eigenvector: T - 1 = total_iter - 1 rounds, the noise of round t with variance
        sigma_schedule[t], drawn from the global NumPy generator (seed it first). Returns the final iterate, every
        agent's block stacked and normalized to unit norm."""
        q_idx = 0
        q = None
        self.realized_inputs = []                           # each update's input iterate (the deflation rebuilds from it)
        for t in range(total_iter - 1):
            self.realized_inputs.append(
                np.concatenate([self.agents[a].Q[q_idx].reshape(-1) for a in range(self.m)]).reshape(-1, 1))
            Z = self.m * self.consensus(self.xTq(q_idx), consensus_steps)
            q = self.scale_q(self.XZ(Z), q_idx)
            noise_vec = np.random.normal(0, np.sqrt(sigma_schedule[t]), q.shape)
            for i in range(self.m):
                self.P[q_idx][i].append(noise_vec[i * self.agents[i].n:(i + 1) * self.agents[i].n])
            q += noise_vec
            self.update_Q(q, q_idx)
        self.update_Q_final(q, q_idx)
        q_normalized = q / np.sqrt(q.T @ q)
        self.update_Q(q_normalized, q_idx)
        self.update_Q_final(q_normalized, q_idx)
        return np.asarray(self.agents[0].final_Q).reshape(-1)

    # ----------------------------------------------------------------------------------------------------------------
    # the transcript as a linear function of the draws (q^(0), p(0), ..., p(T-2)), under X and under X'
    # ----------------------------------------------------------------------------------------------------------------
    def gen_D_X(self):
        """D(X): block diagonal with X_1, ..., X_m."""
        n, p = self.agents[0].X.shape
        D_X = np.zeros((n * self.m, p * self.m))
        for i in range(self.m):
            D_X[i * n:(i + 1) * n, i * p:(i + 1) * p] = self.agents[i].X
        return D_X

    def gen_D_X_prime(self):
        """D(X') for the adjacent dataset."""
        n, p = self.agents[0].X_prime.shape
        D_X = np.zeros((n * self.m, p * self.m))
        for i in range(self.m):
            D_X[i * n:(i + 1) * n, i * p:(i + 1) * p] = self.agents[i].X_prime
        return D_X

    def xi(self, r, DX, DTX):
        """Xi = D(X) m (W^r kron I_d) D(X)^T, so one round maps q to alpha Xi q + p."""
        W_r = np.linalg.matrix_power(self.mxing_matrix, r)
        W_r_d = np.kron(W_r, np.eye(self.d))
        W_r_d = W_r_d * self.m
        return DX @ W_r_d @ DTX

    @staticmethod
    def construct_M(A, B, T):
        """The q^(0) part of the transcript: message t is A B^t q^(0) (t = 0..T-2), the final iterate B^(T-1) q^(0)."""
        md, n = A.shape
        M = np.zeros(((T - 1) * md, n))
        for i in range(T - 1):
            M[i * md:(i + 1) * md] = A @ np.linalg.matrix_power(B, i)
        return np.vstack((M, np.linalg.matrix_power(B, T - 1)))

    @staticmethod
    def construct_block_matrices_total(A, B, T):
        """The noise part of the transcript, as the run produces it. The loop does T-1 updates q^(t+1) = B q^(t) + p_t
        (B = alpha Xi) and sends Z_t = A q^(t) (A = D(X)^T) before each, t = 0..T-2, then outputs q^(T-1). So message t
        contains p_j for j < t through A B^(t-1-j), and the final iterate contains every p_j through B^(T-2-j) (the
        last one with the identity)."""
        md, n = A.shape
        pw = [np.eye(n)]
        for _ in range(T):
            pw.append(B @ pw[-1])
        L = np.zeros(((T - 1) * md + n, (T - 1) * n))
        for t in range(1, T - 1):
            for j in range(t):
                L[t * md:(t + 1) * md, j * n:(j + 1) * n] = A @ pw[t - 1 - j]
        for j in range(T - 1):
            L[(T - 1) * md:, j * n:(j + 1) * n] = pw[T - 2 - j]
        return L

    def gen_M_L(self, consensus_steps, q_idx, total_iter):
        """The transcript model under X."""
        DX = self.gen_D_X()
        DTX = DX.T
        alpha_Xi = self.alpha[q_idx] * self.xi(consensus_steps, DX, DTX)
        self.Ms[q_idx] = self.construct_M(DTX, alpha_Xi, total_iter)
        self.Ls[q_idx] = self.construct_block_matrices_total(DTX, alpha_Xi, total_iter)

    def gen_M_L_prime(self, consensus_steps, q_idx, total_iter):
        """The transcript model under X' (every agent's block from the adjacent dataset)."""
        DX = self.gen_D_X_prime()
        DTX = DX.T
        alpha_Xi = self.alpha[q_idx] * self.xi(consensus_steps, DX, DTX)
        self.Ms_prime[q_idx] = self.construct_M(DTX, alpha_Xi, total_iter)
        self.Ls_prime[q_idx] = self.construct_block_matrices_total(DTX, alpha_Xi, total_iter)

    def get_L_M(self, idx):
        return self.Ls[idx], self.Ms[idx]

    def get_L_M_prime(self, idx):
        return self.Ls_prime[idx], self.Ms_prime[idx]

    @staticmethod
    def reduce_gaussian_dimensions(mu1, cov1, mu2, cov2, tol=None):
        """Restrict both Gaussians to their common support: the eigenvectors of (cov1 + cov2) / 2 whose eigenvalue is
        above machine precision relative to the largest, so only directions of (numerically) zero variance are
        dropped. On that subspace both covariances are full rank."""
        mu1 = np.asarray(mu1, dtype=float).reshape(-1)
        mu2 = np.asarray(mu2, dtype=float).reshape(-1)
        cov1 = np.asarray(cov1, dtype=float)
        cov2 = np.asarray(cov2, dtype=float)
        S = 0.5 * (cov1 + cov2)
        S = 0.5 * (S + S.T)
        w, U = np.linalg.eigh(S)
        lam_max = w[-1]
        if tol is None:
            tol = S.shape[0] * np.finfo(float).eps
        PV = U[:, w > tol * lam_max]
        cov1_reduced = PV.T @ cov1 @ PV
        cov2_reduced = PV.T @ cov2 @ PV
        return (PV.T @ mu1, 0.5 * (cov1_reduced + cov1_reduced.T), PV.T @ mu2,
                0.5 * (cov2_reduced + cov2_reduced.T))
