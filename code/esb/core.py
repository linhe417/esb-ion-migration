"""Fast C2 surrogate barrier (round 15 definition, frozen rho=1.5 Å, r_ref=deq, lambda=0.1) and periodic
percolation. numpy/scipy only, so it runs in both feature_venv and dd_venv.

C2 = max over 7 slices of (min over 81 perpendicular offsets of E) - (E(x0)+E(x1))/2,
E(x) = q_m * sum_cations q_j erfc(r/rho)/r + lam * sum_j max(0, deq_j - r)^2, local atoms only.
"""
import numpy as np
from scipy.special import erfc

RHO, LAM = 1.5, 0.1
NSLICE = 7
RADII = np.arange(0.15, 1.501, 0.15)
ANGLES = np.deg2rad(np.arange(0, 360, 45))
LOCAL = 6.5


def _offsets(u):
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    return np.vstack([np.zeros(3)] + [r*(np.cos(t)*e1 + np.sin(t)*e2) for r in RADII for t in ANGLES])


def c2_path(cart, elem, q, cation, x0, x1, q_m, cutoff, lam=LAM, rho=RHO, return_ec=False):
    """cart: (n,3) Cartesian positions of all atoms that may matter (mover and destination already removed).
    elem: element symbols (n,), q: charges (n,), cation: bool mask (n,), cutoff: {element: S5 1st_neigh_cutoff}."""
    H = x1 - x0; L = float(np.linalg.norm(H)); u = H/L
    mid = 0.5*(x0 + x1)
    keep = np.linalg.norm(cart - mid, axis=1) <= 0.5*L + RADII[-1] + LOCAL
    c, el, qq, cat = cart[keep], elem[keep], q[keep], cation[keep]
    # references (mean neighbour distance per element within the S5 cutoff at both end sites)
    d0 = np.linalg.norm(c - x0, axis=1); d1 = np.linalg.norm(c - x1, axis=1)
    rref = np.full(len(c), np.nan)
    for e in set(el):
        co = cutoff.get(e)
        if co is None or not np.isfinite(co): continue
        m = el == e; v = np.concatenate([d0[m][d0[m] <= co], d1[m][d1[m] <= co]])
        if len(v): rref[m] = v.mean()
    ok = np.isfinite(rref)
    off = _offsets(u); sl = np.arange(1, NSLICE + 1)/(NSLICE + 1)
    pts = np.vstack([x0[None], x1[None]] + [x0 + s*H + off for s in sl])
    D = np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=-1)
    D = np.maximum(D, 1e-3)
    Ec = q_m*(qq[cat][None, :]*erfc(D[:, cat]/rho)/D[:, cat]).sum(1)
    Es = (np.clip(rref[ok][None, :] - D[:, ok], 0, None)**2).sum(1)
    out = []
    for E in ([Ec + lam*Es, Ec] if return_ec else [Ec + lam*Es]):
        grid = E[2:].reshape(NSLICE, len(off))
        out.append(float(grid.min(1).max() - (E[0] + E[1])/2))
    return (out[0], out[1], L) if return_ec else (out[0], L)


class PeriodicUF:
    """Union-find over sites with integer cell offsets; rank of a component's cycle space = its dimensionality."""

    def __init__(self, n):
        self.p = list(range(n)); self.off = [np.zeros(3, int) for _ in range(n)]; self.cyc = {i: [] for i in range(n)}

    def find(self, x):
        if self.p[x] == x: return x, np.zeros(3, int)
        r, o = self.find(self.p[x]); self.p[x] = r; self.off[x] = self.off[x] + o
        return r, self.off[x]

    def union(self, a, b, shift):
        """edge a -> b + shift (b in cell 'shift' relative to a)."""
        ra, oa = self.find(a); rb, ob = self.find(b)
        if ra == rb:
            v = oa + np.asarray(shift, int) - ob
            if np.any(v): self.cyc[ra].append(v)
            return
        self.p[rb] = ra; self.off[rb] = oa + np.asarray(shift, int) - ob
        self.cyc[ra] += self.cyc.pop(rb, [])

    def max_dim(self):
        best = 0
        for r, vs in self.cyc.items():
            if self.find(r)[0] != r or not vs: continue
            best = max(best, int(np.linalg.matrix_rank(np.array(vs))))
        return best


def percolation_threshold(n_sites, edges, values, dim=3):
    """edges: list of (i, j, shift); values: per edge. Smallest value v such that edges with value <= v give a
    `dim`-dimensional periodic network; np.nan if never."""
    order = np.argsort(values); vals = np.asarray(values)[order]; E = [edges[k] for k in order]
    def reach(k):
        uf = PeriodicUF(n_sites)
        for i, j, s in E[:k]: uf.union(i, j, s)
        return uf.max_dim() >= dim
    if not len(E) or not reach(len(E)): return np.nan
    lo, hi = 0, len(E)
    while hi - lo > 1:
        mid = (lo + hi)//2
        if reach(mid): hi = mid
        else: lo = mid
    return float(vals[hi - 1])
