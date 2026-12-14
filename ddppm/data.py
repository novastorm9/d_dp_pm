"""Datasets and the setup every run shares.

A dataset is prepared as in the paper's runs:
  1. every feature standardized (zero mean, unit variance);
  2. trailing rows dropped until the row count is a multiple of the number of agents m;
  3. every row divided by the largest row norm, so ||x_j|| <= 1 (the sensitivity Delta_X = 1).
The rows are then assigned to the m agents by a fixed permutation (np.random.RandomState(split_seed)): agent i holds
the i-th block of n/m consecutive rows of the permuted data. The target is u1, the top left singular vector of X.

Adjacent pairs (X, X') replace one row: pair seed s picks the row uniformly and a random direction, scaled so that
||X - X'||_F <= 1, as in the paper's audit. The pair is drawn on the original row order, so the same row and
replacement are tested whatever the split.
"""
import copy
from dataclasses import dataclass, field

import numpy as np
import scipy as sp
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

SKLEARN = {"wine": datasets.load_wine, "breast_cancer": datasets.load_breast_cancer,
           "diabetes": datasets.load_diabetes}


def load_raw(name):
    """The raw data matrix (samples as rows)."""
    if name not in SKLEARN:
        raise ValueError(f"unknown dataset {name!r}; expected one of {', '.join(SKLEARN)}")
    return SKLEARN[name]().data


def prepare_rows(raw, m):
    """Steps 1-3 of the docstring."""
    X = StandardScaler().fit_transform(raw.copy())
    if X.shape[0] % m:
        X = X[:X.shape[0] - X.shape[0] % m]
    return X / np.max(np.linalg.norm(X, axis=1))


def top_two_eigenvalues(X):
    """lambda_1 >= lambda_2 of X X^T, computed as in the paper's runs (np.linalg.eig of the n x n matrix, sorted by
    magnitude, real parts)."""
    eigenvalues, _ = np.linalg.eig(X @ X.T)
    sorted_arr = eigenvalues[np.argsort(np.abs(eigenvalues))[::-1]]
    return np.real(sorted_arr[0]), np.real(sorted_arr[1])


def step_size(X, b=1e-3):
    """The power method's alpha = 1 / (lambda_1(X X^T) + b)."""
    return 1 / (top_two_eigenvalues(X)[0] + b)


def draw_pair(X0, seed):
    """Adjacent dataset X' for pair seed `seed`: (X', index of the changed row), on the original row order."""
    np.random.seed(seed)
    r_idx = np.random.randint(X0.shape[0])
    new_x = np.random.normal(0, 1, X0.shape[1])
    new_x /= sp.linalg.norm(new_x)
    X_prime = copy.deepcopy(X0)
    X_prime[r_idx] = new_x
    X_prime[r_idx] /= sp.linalg.norm(X0 - X_prime)
    while sp.linalg.norm(X0 - X_prime) > 1:
        X_prime[r_idx] *= .99
    return X_prime, int(np.argmax(np.linalg.norm(X0 - X_prime, axis=1)))


@dataclass
class Dataset:
    """One prepared dataset, shared by every method."""
    name: str
    m: int
    X0: np.ndarray            # prepared rows, original order
    perm: np.ndarray          # split: X = X0[perm]
    X: np.ndarray             # rows in split order (agent 0's block first)
    u1: np.ndarray            # top left singular vector of X (split order)
    alpha: float              # alpha of the real data (LDP-PM uses it)
    sigma_q2: float           # sigma_q^2 = 1/n of the real data (LDP-PM uses it)

    @property
    def n_per(self):
        return self.X.shape[0] // self.m

    def pair(self, seed):
        """(X' in split order, victim agent, original index of the changed row)."""
        Xp0, k = draw_pair(self.X0, seed)
        pos = np.argsort(self.perm)
        return Xp0[self.perm], int(pos[k] // self.n_per), k


def load_dataset(name, m, split_seed):
    X0 = prepare_rows(load_raw(name), m)
    perm = np.random.RandomState(split_seed).permutation(X0.shape[0])
    U, _, _ = sp.linalg.svd(X0, full_matrices=False)
    return Dataset(name=name, m=m, X0=X0, perm=perm, X=X0[perm], u1=U[:, 0][perm], alpha=step_size(X0),
                   sigma_q2=1 / X0.shape[0])


def add_ridge_rows(X, m, w):
    """Each agent's block of X (m consecutive blocks) followed by sqrt(w) I_d, the public ridge rows."""
    if not w:
        return X
    n, d = X.shape[0] // m, X.shape[1]
    R = np.sqrt(w) * np.eye(d)
    return np.vstack([np.vstack([X[a * n:(a + 1) * n], R]) for a in range(m)])


@dataclass
class RunData:
    """What a D-DP-PM configuration runs on: each agent's block followed by sqrt(w) I_d public ridge rows (the same
    under X and X'), with alpha, sigma_q^2 and the schedule's eigenvalues computed from these rows. X^T X + m w I has
    the eigenvectors of X^T X, so the target does not move; the error is read off the real rows."""
    ds: Dataset
    ridge: float
    X_run: np.ndarray = field(repr=False)
    real: np.ndarray = field(repr=False)     # indexes of the real rows in X_run
    alpha: float
    sigma_q2: float
    lam1: float                              # lambda_1, lambda_2 of X_run X_run^T (the schedules use them)
    lam2: float
    _pairs: dict = field(default_factory=dict, repr=False)

    def pair(self, seed):
        """(X' as the run sees it, victim agent)."""
        if seed not in self._pairs:
            Xp, victim, _ = self.ds.pair(seed)
            self._pairs[seed] = (add_ridge_rows(Xp, self.ds.m, self.ridge), victim)
        return self._pairs[seed]


def run_data(ds, ridge, alpha_mult=1.0, sigma_q_mult=1.0):
    """The rows a configuration (ridge w, alpha x alpha_mult, sigma_q x sigma_q_mult) runs on."""
    ridge, alpha_mult, sigma_q_mult = float(ridge), float(alpha_mult), float(sigma_q_mult)
    if ridge:
        X_run = add_ridge_rows(ds.X, ds.m, ridge)
        lam1, lam2 = top_two_eigenvalues(X_run)
        alpha, sigma_q2 = float(1 / (lam1 + 1e-3)), float(1 / X_run.shape[0])
    else:                                    # no ridge rows: the real data's values (computed on the original order)
        X_run = ds.X
        lam1, lam2 = top_two_eigenvalues(ds.X0)
        alpha, sigma_q2 = float(ds.alpha), float(ds.sigma_q2)
    if alpha_mult != 1.0:
        alpha = alpha * alpha_mult
    if sigma_q_mult != 1.0:
        sigma_q2 = sigma_q2 * sigma_q_mult ** 2               # sigma_q2 is a variance
    n_run = X_run.shape[0] // ds.m
    real = np.concatenate([np.arange(a * n_run, a * n_run + ds.n_per) for a in range(ds.m)])
    return RunData(ds=ds, ridge=ridge, X_run=X_run, real=real, alpha=alpha, sigma_q2=sigma_q2, lam1=lam1, lam2=lam2)
