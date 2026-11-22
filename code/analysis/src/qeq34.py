"""Round 34: periodic charge equilibration (QEq) with Gaussian charges, numpy/scipy only.

E(q) = sum_i (chi_i q_i + J_i q_i^2 / 2) + 1/2 sum_{i,j,L}' q_i q_j k erf(b_ij r)/r,  sum_i q_i = Q.
chi, J: UFF/GMP table (Rappe et al. 1992; data/external/uff_gmp_qeq.csv, J = 2 x UFF "Hard").
Gaussian exponent a_i fixed by J_i (self-Coulomb of the Gaussian = J_i): J_i = k sqrt(2 a_i / pi), so no free parameter;
b_ij = sqrt(a_i a_j / (a_i + a_j)). The hardness matrix is then the Coulomb matrix of Gaussian densities (positive definite).
Periodic sum: point-charge Ewald minus the short-range erfc(b r)/r correction (real space, 16 A).
"""
import csv
import math

import numpy as np
from scipy.special import erfc

from .common import ROOT

K = 14.399645                                   # eV A / e^2
_P = {r['element']: (float(r['chi_eV']), float(r['J_eV'])) for r in csv.DictReader(open(ROOT/'data/external/uff_gmp_qeq.csv'))}
RCUT_SR = 16.0


def params(sym):
    chi = np.array([_P[s][0] for s in sym]); J = np.array([_P[s][1] for s in sym])
    return chi, J, math.pi*J**2/(2*K**2)


def _images(lat, rcut):
    """Integer lattice translations whose length could matter within rcut (plus cell diameter)."""
    inv = np.linalg.inv(lat).T; n = [int(math.ceil(rcut*np.linalg.norm(inv[i]))) + 1 for i in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing='ij'), -1).reshape(-1, 3)
    return g @ lat


def ewald_matrix(lat, cart, eta=None, acc=1e-8):
    """Point-charge Ewald interaction matrix phi (1/A); constant background term omitted (irrelevant when sum q = 0)."""
    n = len(cart); V = abs(np.linalg.det(lat))
    eta = eta or math.sqrt(math.pi)*(n/V**2)**(1/6)
    rc = math.sqrt(-math.log(acc))/eta; gc = 2*eta*math.sqrt(-math.log(acc))
    d = cart[:, None, :] - cart[None, :, :]; phi = np.zeros((n, n))
    for T in _images(lat, rc):
        r = np.linalg.norm(d + T, axis=-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where((r > 1e-10) & (r <= rc), erfc(eta*r)/r, 0.0)
        phi += t
    rec = 2*math.pi*np.linalg.inv(lat).T
    G = _images(rec, gc); g2 = (G**2).sum(1); G, g2 = G[(g2 > 1e-12) & (g2 <= gc**2)], g2[(g2 > 1e-12) & (g2 <= gc**2)]
    w = 4*math.pi/V*np.exp(-g2/(4*eta**2))/g2; ph = cart @ G.T
    C, S = np.cos(ph), np.sin(ph); phi += (C*w) @ C.T + (S*w) @ S.T
    phi -= np.eye(n)*2*eta/math.sqrt(math.pi)
    return phi


def shortrange(lat, cart, beta, rcut=RCUT_SR):
    """sum over images (excluding i=j, L=0) of erfc(b_ij r)/r."""
    n = len(cart); d = cart[:, None, :] - cart[None, :, :]; S = np.zeros((n, n))
    for T in _images(lat, rcut):
        r = np.linalg.norm(d + T, axis=-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            S += np.where((r > 1e-10) & (r <= rcut), erfc(beta*r)/r, 0.0)
    return S


def qeq(lat, cart, sym, total=0.0):
    sym = list(sym); chi, J, a = params(sym)
    beta = np.sqrt(a[:, None]*a[None, :]/(a[:, None] + a[None, :]))
    H = K*(ewald_matrix(lat, cart) - shortrange(lat, cart, beta)) + np.diag(J)
    n = len(sym); A = np.zeros((n + 1, n + 1)); A[:n, :n] = H; A[:n, n] = A[n, :n] = 1.0
    b = np.concatenate([-chi, [total]]); x = np.linalg.solve(A, b)
    return x[:n]


def _test():
    a0 = 5.64; lat = np.eye(3)*a0
    fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    cart = np.vstack([fcc, fcc + [.5, 0, 0]])@lat; q = np.array([1.0]*4 + [-1.0]*4)
    E = 0.5*q @ ewald_matrix(lat, cart) @ q                       # e^2/A, 4 ion pairs
    print('NaCl Madelung', -E/4*(a0/2), '(expected 1.747565)')
    sym = ['Na']*4 + ['Cl']*4; print('NaCl QEq charges', np.round(qeq(lat, cart, sym), 3))
    lat2 = np.eye(3)*4.62; f = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    li = np.array([[.25, .25, .25], [.75, .75, .75], [.25, .75, .75], [.75, .25, .25], [.75, .75, .25], [.25, .25, .75], [.75, .25, .75], [.25, .75, .25]])
    c2 = np.vstack([f, li])@lat2; print('Li2O QEq charges', np.round(qeq(lat2, c2, ['O']*4 + ['Li']*8), 3))


if __name__ == '__main__':
    _test()


def hardness(lat, cart, sym):
    chi, J, a = params(list(sym)); beta = np.sqrt(a[:, None]*a[None, :]/(a[:, None] + a[None, :]))
    return K*(ewald_matrix(lat, cart) - shortrange(lat, cart, beta)) + np.diag(J), chi


def _project(v, lo, hi, total):
    """Projection onto {lo <= q <= hi, sum q = total} by bisection on a uniform shift."""
    a, b = (v - hi).min() - 1, (v - lo).max() + 1
    for _ in range(200):
        t = 0.5*(a + b)
        if np.clip(v - t, lo, hi).sum() > total: a = t
        else: b = t
    return np.clip(v - 0.5*(a + b), lo, hi)


def kkt_residual(H, chi, q, lo, hi, total, tol=1e-9):
    g = H @ q + chi; free = (q > lo + tol) & (q < hi - tol)
    mu = -np.median(g[free]) if free.any() else -np.median(g)
    r = g + mu; viol = np.where(free, np.abs(r), 0.0)
    viol = np.maximum(viol, np.where((q <= lo + tol) & ~free, np.maximum(-r, 0), 0))
    viol = np.maximum(viol, np.where((q >= hi - tol) & ~free, np.maximum(r, 0), 0))
    return float(max(viol.max(), abs(q.sum() - total)))


def active_set(H, chi, x0, lo, hi, total, tol=1e-10, max_iter=20000):
    """Primal active-set method for min 1/2 q'Hq + chi'q, lo <= q <= hi, sum q = total (H positive definite).
    Starts from a feasible x0; adds one blocking bound or releases one bound per iteration."""
    x = x0.copy(); n = len(x)
    W = (x <= lo + tol) | (x >= hi - tol)                      # working set: variables held at a bound
    for _ in range(max_iter):
        F = ~W; m = int(F.sum())
        if m:
            A = np.zeros((m + 1, m + 1)); A[:m, :m] = H[np.ix_(F, F)]; A[:m, m] = A[m, :m] = 1.0
            rhs = np.concatenate([-chi[F] - H[np.ix_(F, W)] @ x[W], [total - x[W].sum()]])
            sol = np.linalg.solve(A, rhs); target = x.copy(); target[F] = sol[:m]; mu = sol[m]
        else:
            target = x.copy(); mu = -np.median(H @ x + chi)
        p = target - x
        if np.abs(p).max() < 1e-12:
            g = H @ x + chi + mu
            atlo = W & (x <= lo + tol); athi = W & (x >= hi - tol)
            bad = np.where(atlo, np.minimum(g, 0), 0) + np.where(athi, -np.maximum(g, 0), 0)   # negative = wants to leave the bound
            j = int(np.argmin(bad))
            if bad[j] >= -1e-9: return x
            W[j] = False; continue
        with np.errstate(divide='ignore', invalid='ignore'):
            a_up = np.where(F & (p > 0), (hi - x)/p, np.inf); a_dn = np.where(F & (p < 0), (lo - x)/p, np.inf)
        a = np.minimum(a_up, a_dn); j = int(np.argmin(a)); alpha = min(1.0, float(a[j]))
        x = x + alpha*p
        if alpha < 1.0:
            x[j] = hi[j] if p[j] > 0 else lo[j]; W[j] = True
    raise RuntimeError('active set: no convergence')


def _fallback(H, chi, formal, lo, hi, total, tol=1e-6):
    from scipy.optimize import minimize, Bounds, LinearConstraint
    f = lambda q: 0.5*q @ H @ q + chi @ q; g = lambda q: H @ q + chi
    x0 = _project(formal.copy(), lo, hi, total)
    try:
        q = active_set(H, chi, x0, lo, hi, total)
        if kkt_residual(H, chi, q, lo, hi, total) < tol: return q, 'active-set'
    except Exception:
        pass
    try:
        r = minimize(f, x0, jac=g, hess=lambda q: H, method='trust-constr', bounds=Bounds(lo, hi),
                     constraints=[LinearConstraint(np.ones((1, len(lo))), total, total)], options={'gtol': 1e-10, 'xtol': 1e-12, 'maxiter': 5000})
        q = _project(r.x, lo, hi, total)
        if kkt_residual(H, chi, q, lo, hi, total) < tol: return q, 'trust-constr'
    except Exception:
        pass
    L = float(np.linalg.eigvalsh(H)[-1]); q = x0.copy(); y = q.copy(); tk = 1.0
    for it in range(1, 300001):
        qn = _project(y - g(y)/L, lo, hi, total); tn = 0.5*(1 + (1 + 4*tk*tk)**0.5)
        y = qn + (tk - 1)/tn*(qn - q); q, tk = qn, tn
        if it % 200 == 0 and kkt_residual(H, chi, q, lo, hi, total) < tol: return q, 'projected-gradient'
    raise RuntimeError(f'QEq fallback failed, KKT residual {kkt_residual(H, chi, q, lo, hi, total):.2e}')


FALLBACK_ONLY = False          # set True only when re-running paths on which SLSQP is known to fail (deterministic)


def qeq_bounded(lat, cart, sym, formal, total=0.0):
    """QEq with each charge bounded between 0 and its formal oxidation state (convex QP, SLSQP from the formal charges)."""
    from scipy.optimize import minimize
    H, chi = hardness(lat, cart, sym); formal = np.asarray(formal, float)
    lo, hi = np.minimum(0, formal), np.maximum(0, formal)
    if FALLBACK_ONLY: return _fallback(H, chi, formal, lo, hi, total)[0]
    f = lambda q: 0.5*q @ H @ q + chi @ q; g = lambda q: H @ q + chi
    r = minimize(f, formal.copy(), jac=g, method='SLSQP', bounds=list(zip(lo, hi)),
                 constraints=[{'type': 'eq', 'fun': lambda q: q.sum() - total, 'jac': lambda q: np.ones_like(q)}],
                 options={'ftol': 1e-12, 'maxiter': 2000})
    if r.success: return np.clip(r.x, lo, hi)
    return _fallback(H, chi, formal, lo, hi, total)[0]               # only used when SLSQP fails
