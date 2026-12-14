"""Privacy accounting. Every delta here is a natural log (-inf when below double precision).

  Exact delta of two Gaussians (the D-DP-PM audit). For laws P and Q of the adversary's view under X and X',
      delta_{P||Q}(eps) = E_P[(1 - e^{eps - L})_+],   L = log dP/dQ.
  After whitening, P = N(e, diag(a)) and Q = N(0, diag(2 - a)) in independent coordinates. With
  K(s) = log E_P e^{sL} = s D_{s+1}(P || Q) (the Renyi divergence in closed form, continued to complex s),
      delta = (1 / 2 pi i) int_{theta - i inf}^{theta + i inf} exp(K(s) - s eps) / (s (s + 1)) ds
  for any theta in (0, theta_max): (1 - e^{-u})_+ is the inverse Laplace transform of 1 / (s (s + 1)). The line goes
  through the Chernoff optimum, where the integrand is smooth; the integral is a quadrature, not a simulation. If the
  quadrature does not converge, the Chernoff bound min_theta K(theta) - theta eps (an upper bound) is used instead.

  (G), the exact delta of a Gaussian mean shift of D noise standard deviations (Balle and Wang 2018, Thm 8):
      delta(eps; D) = Phi(D/2 - eps/D) - e^eps Phi(-D/2 - eps/D).

  RDP certificate of LDP-PM: T - 1 Gaussian releases at noise multiplier psi compose to order-(beta+1) Renyi divergence
  (beta + 1) S / 2 with S = (T - 1) / psi^2; the conversion delta = exp(-(eps - S/2)^2 / (2 S)) gives psi_cert.
"""
import warnings

import numpy as np
from scipy import integrate, optimize
from scipy.special import log_ndtr


# ---------------------------------------------------------------------------------------------------------------------
# exact delta of two Gaussian laws
# ---------------------------------------------------------------------------------------------------------------------
def whitened(mu1, cov1, mu2, cov2):
    """(a, e): a the eigenvalues of cov1 against S = (cov1 + cov2) / 2 (cov2 has 2 - a in the same basis) and e the mean
    difference in that basis, so the two laws are P = N(e, diag(a)) and Q = N(0, diag(2 - a))."""
    mu1 = np.asarray(mu1, dtype=float).reshape(-1)
    mu2 = np.asarray(mu2, dtype=float).reshape(-1)
    cov1 = np.asarray(cov1, dtype=float)
    cov2 = np.asarray(cov2, dtype=float)
    if cov1.shape[0] == 0:
        return np.zeros(0), np.zeros(0)
    S = 0.5 * (cov1 + cov2)
    S = 0.5 * (S + S.T)
    ws, Us = np.linalg.eigh(S)
    ws = np.clip(ws, np.finfo(float).tiny, None)
    Sinv_half = (Us / np.sqrt(ws)) @ Us.T
    Aw = Sinv_half @ cov1 @ Sinv_half
    Aw = 0.5 * (Aw + Aw.T)
    a, Q = np.linalg.eigh(Aw)
    a = np.clip(a, 1e-15, 2.0 - 1e-15)
    return a, Q.T @ (Sinv_half @ (mu1 - mu2))


def renyi_K(s, a, e2):
    """K(s) = log E_P exp(s L) = s D_{s+1}(P || Q) for P = N(e, diag(a)), Q = N(0, diag(2 - a)), e2 = e^2; s may be
    complex with Re s in the domain."""
    lam = s + 1.0
    sig = (1.0 - lam) * a + lam * (2.0 - a)
    return 0.5 * s * lam * np.sum(e2 / sig) - 0.5 * np.sum(np.log(sig) - (1.0 - lam) * np.log(a) - lam * np.log(2.0 - a))


def exact_log_delta(a, e, eps, return_err=False):
    """log of the exact delta_{P||Q}(eps) for P = N(e, diag(a)), Q = N(0, diag(2 - a)); -inf when it is below double
    precision. return_err=True also returns the quadrature's own estimate of its relative error."""
    a = np.asarray(a, dtype=float)
    e2 = np.asarray(e, dtype=float) ** 2
    if a.size == 0 or (not np.any(e2) and np.allclose(a, 1.0, rtol=0, atol=0)):
        return (-np.inf, 0.0) if return_err else -np.inf
    big = a > 1.0
    th_max = float(np.min(a[big] / (2.0 * (a[big] - 1.0)) - 1.0)) if np.any(big) else np.inf
    hi = min(th_max * (1.0 - 1e-9), 1e4) if np.isfinite(th_max) else 1e4

    def h(th):                                                  # log of the Chernoff bound at theta
        return float(np.real(renyi_K(th, a, e2))) - th * eps

    # Any theta in (0, theta_max) gives the same integral. The Chernoff optimum keeps the integrand smooth, but when
    # eps is below E_P[L] it falls toward the pole at s = 0, so theta stays at least min(0.1, hi / 2) away from it.
    lo = min(0.1, 0.5 * hi)
    th = float(optimize.minimize_scalar(h, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}).x)
    log_bound = h(th)
    step = 1e-3 * th
    K2 = (h(th + step) - 2.0 * h(th) + h(th - step)) / step ** 2 if th + step < hi else 1.0
    w = 1.0 / np.sqrt(max(K2, 1e-12))                           # the integrand's width in t
    K0 = renyi_K(th, a, e2)

    def g(u):
        t = w * u
        s = th + 1j * t
        return float(np.real(np.exp(renyi_K(s, a, e2) - K0 - 1j * t * eps) / (s * (s + 1.0))))

    with warnings.catch_warnings():                             # the error estimate below reports any shortfall
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        val, abserr = integrate.quad(g, 0.0, np.inf, limit=2000, epsabs=1e-15 / (th * (th + 1.0)), epsrel=1e-11)
    rel_err = float(abs(abserr / val)) if val else np.inf
    val = w * val / np.pi
    ld = float(min(log_bound + np.log(val), 0.0)) if val > 0 else -np.inf   # never above the Chernoff bound
    return (ld, rel_err) if return_err else ld


def chernoff_log(a, e, eps):
    """The Chernoff bound log delta <= min over theta of K(theta) - theta eps on the same two laws (any theta > 0 in the
    domain gives a valid bound): the fallback when the quadrature fails, so a failure can only overstate delta."""
    a = np.asarray(a, dtype=float)
    e2 = np.asarray(e, dtype=float) ** 2
    big = a > 1.0
    th_max = float(np.min(a[big] / (2.0 * (a[big] - 1.0)) - 1.0)) if np.any(big) else np.inf
    hi = min(th_max * (1.0 - 1e-9), 1e4) if np.isfinite(th_max) else 1e4

    def h(th):
        return float(np.real(renyi_K(th, a, e2))) - th * eps

    th = float(optimize.minimize_scalar(h, bounds=(min(1e-6, 0.5 * hi), hi), method="bounded",
                                        options={"xatol": 1e-12}).x)
    return float(min(h(th), 0.0))


def exact_logs(a, e, eps_list, stats=None):
    """exact_log_delta at each epsilon, made fail-safe: a non-finite law raises; a quadrature whose value is not
    positive or finite, or whose own relative error estimate exceeds 1e-3, is replaced by the Chernoff bound (an upper
    bound) and counted in stats["fallbacks"]. Exactly -inf only when the two laws are equal."""
    a = np.asarray(a, dtype=float)
    e = np.asarray(e, dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(e))):
        raise FloatingPointError("the whitened law is not finite")
    if a.size == 0 or (not np.any(e) and np.allclose(a, 1.0, rtol=0, atol=0)):
        return [-np.inf for _ in eps_list]
    out = []
    for eps in eps_list:
        ld, err = exact_log_delta(a, e, float(eps), return_err=True)
        if not np.isfinite(ld) or not np.isfinite(err) or err > 1e-3:
            ld = chernoff_log(a, e, float(eps))
            if stats is not None:
                stats["fallbacks"] = stats.get("fallbacks", 0) + 1
        out.append(float(ld))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# (G), LDP-PM's certificate and LDP's noise
# ---------------------------------------------------------------------------------------------------------------------
def gauss_log_delta(eps, D):
    """log of (G). -inf at D = 0, and where the two terms agree to double precision (delta far below any cap)."""
    if D <= 0:
        return -np.inf
    if not np.isfinite(D):
        return 0.0
    la = log_ndtr(D / 2.0 - eps / D)
    lb = eps + log_ndtr(-D / 2.0 - eps / D)
    if not lb < la:
        return -np.inf
    return float(la + np.log(-np.expm1(lb - la)))


def rdp_total(eps, delta):
    """The S = R / psi^2 at which R Gaussian releases meet (eps, delta) under the conversion of the docstring."""
    L = np.log(1.0 / delta)
    return 2.0 * ((eps + 2.0 * L) - 2.0 * np.sqrt(L * (eps + L)))


def psi_cert(T, eps, cap):
    """LDP-PM's certified noise multiplier, sqrt((T - 1) / S): T - 1 messages per agent (the final iterate stays
    local)."""
    return float(np.sqrt((T - 1) / rdp_total(eps, cap))) if T > 1 else 0.0


_AGM_SIGMA_CACHE = {}


def analytic_gaussian_sigma(eps, delta, sens=1.0):
    """The smallest sigma meeting (G) <= delta at D = sens / sigma (Balle and Wang 2018, Thm 8): LDP's noise. Solved by
    bisection in log space."""
    eps, delta, sens = float(eps), float(delta), float(sens)
    key = (eps, delta, sens)
    if key in _AGM_SIGMA_CACHE:
        return _AGM_SIGMA_CACHE[key]
    if delta >= 1.0:
        return 0.0

    def log_delta(sigma):
        a = sens / (2.0 * sigma) - eps * sigma / sens
        b = -sens / (2.0 * sigma) - eps * sigma / sens
        log_pa, log_pb = log_ndtr(a), eps + log_ndtr(b)
        return -np.inf if log_pb >= log_pa else log_pa + np.log1p(-np.exp(log_pb - log_pa))

    target = np.log(delta)
    lo, hi = 0.0, sens
    while log_delta(hi) > target:                               # delta(sigma) decreases in sigma: grow until feasible
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if log_delta(mid) > target:
            lo = mid
        else:
            hi = mid
    _AGM_SIGMA_CACHE[key] = hi
    return hi
