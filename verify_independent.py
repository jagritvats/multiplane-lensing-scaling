"""
Independent numerical cross-check of the nine multiplane point-mass image-count records.

WHAT THIS IS (AND IS NOT)
-------------------------
This script is a *numerical cross-check*, NOT a certificate.  It re-derives the image
counts and parities of the nine records certified by ``certify_all_standalone.py`` using
a separately written implementation of the lens map (complex / Wirtinger form rather than
the real 2x2 form used by the certifier) and a different, structure-agnostic seeding
strategy (no block-composition / implicit-function-theorem seeding is used).  It does not
import the certifier and shares no solver code with it; only the configuration data
(exact rational masses, positions, distance ratios, sources) is restated here.

Because it is a finite floating-point root search it cannot prove that the images it finds
exist (no interval enclosure), nor that no further images exist (no completeness
argument).  Agreement with the certified counts is evidence that the certifier's root sets
are not missing images that an independent search can find, and that the parities agree.
Finding *more* distinct, well-converged, non-degenerate roots than certified would indicate
that a record's true count is higher than the certified lower bound.

LENS MAP CONVENTION (paper.tex, eqs. deflection / lens-eq / beta-def)
--------------------------------------------------------------------
    beta_{ab} = (u_b - u_a) / (u_b (1 - u_a)),                1 <= a < b <= K,
    alpha_i(x) = sum_k m_{ik} / conj(x - z_{ik}),
    x_1 = z,   x_j = x_1 - sum_{i<j} beta_{ij} alpha_i(x_i),  j = 2..K,
    F(z) = x_{K+1} = x_1 - sum_{i<=K} alpha_i(x_i)            (beta_{i,K+1} = 1),
    images: F(z) = y,  det DF = |dF/dz|^2 - |dF/dzbar|^2 != 0,  parity = sign(det DF).
None of the nine records uses an explicit external shear term (record #9 realises the
shear through a distant heavy plane-1 mass), so no shear term is included.

METHOD
------
1. Seeds: a uniform grid plus a uniform random cloud covering a box around all poles and
   the source (margin ~ 3 * sqrt(total mass)).
2. Pole preimages: for every plane j and pole z_{jk}, all solutions of x_j(z) = z_{jk} are
   located by Newton (plane by plane, seeding plane j from the cloud plus rings around the
   pole preimages of planes < j).  Logarithmically spaced rings of seeds (radii down to
   1e-7 * sqrt(m_{jk})) are placed around every pole preimage, which resolves the
   tiny-scale image clusters of the composite records #3, #5, #6.
3. Damped float64 Newton (vectorised numpy, complex Wirtinger Jacobian; each step is scaled
   so that the linearised ray displacement on every plane covers at most half the distance
   to that plane's nearest pole).
4. Every float candidate is re-polished by Newton in mpmath at ``dps`` digits from exact
   rational data; accepted only if the residual is tiny, the last step is tiny, |det DF| is
   bounded away from 0 and the root stays away from every pole.  Duplicates are merged
   with a scale-aware tolerance well below the observed minimal root separation.
5. Full mode additionally re-seeds rings around every accepted image (hunting for close
   neighbours) and uses denser clouds and higher precision.

Usage:
    python verify_independent.py --quick     # CI-friendly: reduced seeding for record #3 only
    python verify_independent.py             # full mode
Exit status is nonzero if any record's count or parity split differs from the certified one.
"""
import argparse
import sys
import time
from fractions import Fraction as Fr

import numpy as np
import mpmath as mp


# ------------------------------------------------------------------------------
# Configuration data (exact rationals, restated from the paper / certifier records)
# ------------------------------------------------------------------------------

def _cfg(u, z, m, y):
    return {"u": list(u), "z": [list(p) for p in z], "m": [list(p) for p in m], "y": y}


REC1 = _cfg([Fr(1, 5), Fr(25, 36)],
            [[(Fr(3, 5), Fr(0)), (Fr(-3, 5), Fr(0))],
             [(Fr(1, 5), Fr(0)), (Fr(-1, 5), Fr(0))]],
            [[Fr(1, 2), Fr(1, 2)], [Fr(3, 50), Fr(3, 50)]],
            (Fr(0), Fr(0)))

REC2 = _cfg([Fr(1117, 4334), Fr(3167, 3980)],
            [[(Fr(2275, 3949), Fr(6634, 4877)), (Fr(-820, 3039), Fr(-232, 3257))],
             [(Fr(461, 2010), Fr(523, 705)), (Fr(-75, 4447), Fr(553, 1691))]],
            [[Fr(763, 1129), Fr(2381, 1958)], [Fr(343, 4640), Fr(175, 2841)]],
            (Fr(77, 663), Fr(1264, 2333)))

REC4 = _cfg([Fr(1551, 3871), Fr(3033, 4748), Fr(1549, 2098)],
            [[(Fr(0), Fr(0))],
             [(Fr(-267, 2689), Fr(1288, 4563))],
             [(Fr(-355, 3018), Fr(2271, 3304))]],
            [[Fr(1)], [Fr(4778, 4881)], [Fr(1256, 2331)]],
            (Fr(-231, 320), Fr(161, 64)))

BLOCK11 = _cfg([Fr(1, 5), Fr(1, 3)],
               [[(Fr(0), Fr(0))], [(Fr(1, 10), Fr(0))]],
               [[Fr(1)], [Fr(1)]],
               (Fr(3, 10), Fr(0)))

REC7 = _cfg([Fr(748, 3197), Fr(1161, 2005)],
            [[(Fr(0), Fr(0))],
             [(Fr(-806, 731), Fr(953, 3302)), (Fr(3525, 3209), Fr(-893, 3037))]],
            [[Fr(1)], [Fr(7472, 4103), Fr(67, 72)]],
            (Fr(-1, 20), Fr(-1, 60)))

REC8 = _cfg([Fr(876, 3817), Fr(1037, 2066)],
            [[(Fr(3128, 4313), Fr(502, 971)), (Fr(-231, 548), Fr(-1674, 2861))],
             [(Fr(-115, 1001), Fr(-982, 3487))]],
            [[Fr(1773, 2864), Fr(1847, 4635)], [Fr(27, 352)]],
            (Fr(49, 360), Fr(-7, 120)))

REC9 = _cfg([Fr(1, 3), Fr(1, 2)],
            [[(Fr(40), Fr(0))],
             [(Fr(15), Fr(6, 5)), (Fr(15), Fr(-6, 5)), (Fr(15), Fr(0))]],
            [[Fr(1200)], [Fr(23, 55), Fr(23, 55), Fr(69, 275)]],
            (Fr(30), Fr(0)))


def compose(b1, b2, eta, sigma):
    """Flat-FLRW block composition (paper, Theorem 'block'): block 2 is placed at
    u = 1 - eta * v_r with v_r = prod_{j<r}(1 - beta~_{j,j+1}), its poles at y_1 + sigma z,
    its masses scaled by sigma^2, and the source at y_1 + sigma y_2."""
    u2 = b2["u"]
    v = [Fr(1)]
    for r in range(1, len(u2)):
        bt = (u2[r] - u2[r - 1]) / (u2[r] * (1 - u2[r - 1]))
        v.append(v[-1] * (1 - bt))
    y1 = b1["y"]
    return _cfg(
        b1["u"] + [1 - eta * vr for vr in v],
        b1["z"] + [[(y1[0] + sigma * a, y1[1] + sigma * b) for a, b in pl] for pl in b2["z"]],
        b1["m"] + [[sigma * sigma * mm for mm in pl] for pl in b2["m"]],
        (y1[0] + sigma * b2["y"][0], y1[1] + sigma * b2["y"][1]),
    )


# (name, config, certified count, certified N+, certified N-)
RECORDS = [
    ("#1 (2,2) D2-symmetric", REC1, 29, 15, 14),
    ("#2 (2,2) high-margin", REC2, 29, 15, 14),
    ("#3 (2,2,2,2) composite", compose(REC1, REC1, Fr(1, 10**11), Fr(1, 5000)), 841, 421, 420),
    ("#4 (1,1,1)", REC4, 14, 7, 7),
    ("#5 (1,1,1,1) composite", compose(BLOCK11, BLOCK11, Fr(1, 10**10), Fr(1, 5000)), 36, 18, 18),
    ("#6 (1,1,1,1,1) composite", compose(BLOCK11, REC4, Fr(1, 10**10), Fr(1, 5000)), 84, 42, 42),
    ("#7 (1,2)", REC7, 12, 6, 6),
    ("#8 (2,1)", REC8, 12, 6, 6),
    ("#9 (1,3) tidal shear", REC9, 18, 9, 9),
]


def betas_exact(u):
    """Exact beta_{ab} for 0-based a < b <= K (b = K is the source plane, beta = 1)."""
    K = len(u)
    B = [[Fr(0)] * (K + 1) for _ in range(K)]
    for a in range(K):
        if not (0 < u[a] < 1) or (a + 1 < K and not u[a] < u[a + 1]):
            raise ValueError("non-physical plane distances")
        for b in range(a + 1, K):
            B[a][b] = (u[b] - u[a]) / (u[b] * (1 - u[a]))
            if not (0 < B[a][b] < 1):
                raise ValueError("non-physical beta")
        B[a][K] = Fr(1)
    return B


# ------------------------------------------------------------------------------
# Lens model (float64 vectorised and mpmath scalar), complex Wirtinger form
# ------------------------------------------------------------------------------

class Lens:
    def __init__(self, cfg):
        self.K = len(cfg["u"])
        self.g = [len(pl) for pl in cfg["z"]]
        self.Bx = betas_exact(cfg["u"])
        self.zx = cfg["z"]
        self.mx = cfg["m"]
        self.yx = cfg["y"]
        # float64 copies
        self.Bf = [[float(b) for b in row] for row in self.Bx]
        self.pf = [np.array([complex(float(a), float(b)) for a, b in pl]) for pl in self.zx]
        self.mf = [np.array([float(mm) for mm in pl]) for pl in self.mx]
        self.yf = complex(float(self.yx[0]), float(self.yx[1]))
        self.mp_ready = None

    def set_mp(self, dps):
        mp.mp.dps = dps
        q = lambda f: mp.mpf(f.numerator) / f.denominator  # noqa: E731
        self.Bm = [[q(b) for b in row] for row in self.Bx]
        self.pm = [[mp.mpc(q(a), q(b)) for a, b in pl] for pl in self.zx]
        self.mm = [[q(mm) for mm in pl] for pl in self.mx]
        self.ym = mp.mpc(q(self.yx[0]), q(self.yx[1]))
        self.mp_ready = dps

    # ---- float64, vectorised over z (1-D complex array) ----
    def eval_f(self, z, upto=None):
        """Return lists xs, a, b (dx_j/dz, dx_j/dzbar) for planes 0..upto (upto=K: source)."""
        K = self.K
        upto = K if upto is None else upto
        xs, A, Bw = [z], [np.ones_like(z)], [np.zeros_like(z)]
        al, daz, dazb = [], [], []
        for j in range(1, upto + 1):
            i = j - 1
            d = xs[i][:, None] - self.pf[i][None, :]
            cd = np.conj(d)
            alpha = (self.mf[i][None, :] / cd).sum(axis=1)
            dA = -(self.mf[i][None, :] / (cd * cd)).sum(axis=1)  # d alpha / d conj(x_i)
            al.append(alpha)
            daz.append(dA * np.conj(Bw[i]))
            dazb.append(dA * np.conj(A[i]))
            x = z.copy()
            a = np.ones_like(z)
            b = np.zeros_like(z)
            for k in range(j):
                bt = self.Bf[k][j]
                x = x - bt * al[k]
                a = a - bt * daz[k]
                b = b - bt * dazb[k]
            xs.append(x)
            A.append(a)
            Bw.append(b)
        return xs, A, Bw

    def newton_f(self, z0, target_plane, target, iters, clamp=0.5, chunk=50000):
        """Damped Newton for x_{target_plane}(z) = target (target_plane=K: lens equation),
        processed in chunks.  target is a complex scalar.  Returns final z and residual."""
        z0 = np.asarray(z0, dtype=complex)
        if z0.size > chunk:
            parts = [self.newton_f(z0[k:k + chunk], target_plane, target, iters, clamp, chunk)
                     for k in range(0, z0.size, chunk)]
            return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
        z = z0.copy()
        j = target_plane
        for it in range(iters):
            xs, A, Bw = self.eval_f(z, j)
            r = xs[j] - target
            P, Q = A[j], Bw[j]
            det = (P * np.conj(P)).real - (Q * np.conj(Q)).real
            dz = -(np.conj(P) * r - Q * np.conj(r)) / det
            # damping: the linearised displacement of the ray on every plane i < j,
            # A_i dz + B_i conj(dz), may cover at most `clamp` of the distance to that
            # plane's nearest pole (direction-aware, so anisotropic regions are not frozen)
            sc = np.ones(z.shape)
            for i in range(j):
                dist = np.abs(xs[i][:, None] - self.pf[i][None, :]).min(axis=1)
                mv = np.abs(A[i] * dz + Bw[i] * np.conj(dz))
                sc = np.minimum(sc, np.where(mv > clamp * dist, clamp * dist / mv, 1.0))
            if it >= iters - 6:
                sc = np.ones_like(sc)  # final undamped steps
            dz = np.where(np.isfinite(dz), dz * sc, 0.0)
            z = z + dz
            bad = ~np.isfinite(z)
            if bad.any():
                z[bad] = 1e30
        xs, A, Bw = self.eval_f(z, j)
        res = np.abs(xs[j] - target)
        return z, res

    # ---- mpmath scalar ----
    def eval_m(self, z):
        K = self.K
        xs, A, Bw = [z], [mp.mpc(1)], [mp.mpc(0)]
        al, daz, dazb = [], [], []
        mind = mp.inf
        for j in range(1, K + 1):
            i = j - 1
            alpha = mp.mpc(0)
            dA = mp.mpc(0)
            for p, mm in zip(self.pm[i], self.mm[i]):
                cd = mp.conj(xs[i] - p)
                mind = min(mind, abs(cd))
                alpha += mm / cd
                dA -= mm / (cd * cd)
            al.append(alpha)
            daz.append(dA * mp.conj(Bw[i]))
            dazb.append(dA * mp.conj(A[i]))
            x, a, b = z, mp.mpc(1), mp.mpc(0)
            for k in range(j):
                bt = self.Bm[k][j]
                x -= bt * al[k]
                a -= bt * daz[k]
                b -= bt * dazb[k]
            xs.append(x)
            A.append(a)
            Bw.append(b)
        return xs[K] - self.ym, A[K], Bw[K], mind

    def polish_m(self, z0, maxit=60):
        """mpmath Newton polish.  Returns (z, residual, last_step, det, min pole distance)."""
        z = mp.mpc(z0)
        step = mp.inf
        for _ in range(maxit):
            r, P, Q, _md = self.eval_m(z)
            det = abs(P) ** 2 - abs(Q) ** 2
            if det == 0:
                return None
            dz = -(mp.conj(P) * r - Q * mp.conj(r)) / det
            z += dz
            step = abs(dz)
            if step < mp.mpf(10) ** (-(mp.mp.dps - 5)) * max(1, abs(z)):
                break
        r, P, Q, md = self.eval_m(z)
        det = abs(P) ** 2 - abs(Q) ** 2
        return z, abs(r), step, det, md


# ------------------------------------------------------------------------------
# Seeding
# ------------------------------------------------------------------------------

def rings(center, scale, radii_exp, n_ang, rng):
    rs = scale * 10.0 ** np.linspace(radii_exp[0], radii_exp[1], radii_exp[2])
    th = 2 * np.pi * (np.arange(n_ang) / n_ang)
    pts = []
    for k, r in enumerate(rs):
        phase = rng.uniform(0, 2 * np.pi)
        pts.append(center + r * np.exp(1j * (th + phase)))
    return np.concatenate(pts)


def unique_float(z, tol_rel=1e-11):
    """Coarse float dedupe by quantisation (duplicates that survive are merged later)."""
    keys = {}
    for v in z:
        e = int(np.ceil(np.log10(tol_rel * max(1.0, abs(v)))))
        s = 10.0 ** e
        k = (round(v.real / s), round(v.imag / s), e)
        if k not in keys:
            keys[k] = v
    return np.array(list(keys.values()), dtype=complex)


def background(lens, ngrid, nrand, rng):
    pts = np.concatenate([p for p in lens.pf] + [np.array([lens.yf])])
    mtot = sum(float(m.sum()) for m in lens.mf)
    margin = 3.0 * np.sqrt(mtot) + 0.5
    lo_x, hi_x = pts.real.min() - margin, pts.real.max() + margin
    lo_y, hi_y = pts.imag.min() - margin, pts.imag.max() + margin
    gx, gy = np.meshgrid(np.linspace(lo_x, hi_x, ngrid), np.linspace(lo_y, hi_y, ngrid))
    grid = (gx + 1j * gy).ravel()
    rnd = rng.uniform(lo_x, hi_x, nrand) + 1j * rng.uniform(lo_y, hi_y, nrand)
    return np.concatenate([grid, rnd])


def seeds_around(entry, spec, rng):
    """Rings of seeds around a pole preimage q: (i) circles in the z-plane and (ii) circles
    in the plane-j coordinate x_j - z_{jk}, pulled back to z through the local linearisation
    x_j(q + dz) - z_{jk} ~ a dz + b conj(dz) (resolves strongly anisotropic preimage clusters)."""
    q, s, a, b = entry
    w = np.concatenate([rings(0.0, s, band, n_ang, rng) for band, n_ang in spec])
    out = [q + w]
    den = abs(a) ** 2 - abs(b) ** 2
    if np.isfinite(den) and abs(den) > 1e-300 and (a != 1 or b != 0):
        dz = (np.conj(a) * w - b * np.conj(w)) / den
        dz = dz[np.isfinite(dz) & (np.abs(dz) < 1e3)]
        out.append(q + dz)
    return np.concatenate(out)


def pole_preimages(lens, cloud, ring_spec, rng, iters):
    """All located solutions q of x_j(q) = z_{jk}, as (q, sqrt(m_jk), dx_j/dz, dx_j/dzbar)."""
    found = [(p, float(np.sqrt(m)), 1.0 + 0j, 0j) for p, m in zip(lens.pf[0], lens.mf[0])]
    for j in range(1, lens.K):
        extra = [seeds_around(e, ring_spec, rng) for e in found]
        seeds = np.concatenate([cloud] + extra)
        for p, m in zip(lens.pf[j], lens.mf[j]):
            zf, res = lens.newton_f(seeds, j, p, iters)
            ok = np.isfinite(zf) & (res < 1e-10 * max(1.0, abs(p)))
            qs = unique_float(zf[ok], 1e-9)
            if qs.size:
                _, A, Bw = lens.eval_f(qs, j)
                for q, a, b in zip(qs, A[j], Bw[j]):
                    found.append((q, float(np.sqrt(m)), a, b))
    return found


# ------------------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------------------

def solve_record(name, cfg, mode):
    rng = np.random.default_rng(20261129)
    lens = Lens(cfg)
    if mode == "quick":
        ngrid, nrand, iters, dps = 120, 4000, 70, 40
        pre_ring = [((-6.0, -1.5, 10), 12), ((-1.5, 1.3, 16), 24)]
        img_ring = [((-7.0, -1.5, 16), 12), ((-1.5, 1.3, 28), 40)]
    else:
        ngrid, nrand, iters, dps = 250, 40000, 100, 80
        pre_ring = [((-7.0, -1.5, 24), 16), ((-1.5, 1.5, 40), 48)]
        img_ring = [((-8.0, -1.5, 40), 24), ((-1.5, 1.5, 72), 96)]

    with np.errstate(all="ignore"):
        cloud = background(lens, ngrid, nrand, rng)
        pre = pole_preimages(lens, cloud, pre_ring, rng, iters)
        seeds = [cloud] + [seeds_around(e, img_ring, rng) for e in pre]
        seeds = np.concatenate(seeds)
        zf, res = lens.newton_f(seeds, lens.K, lens.yf, iters)
        ok = np.isfinite(zf) & (res < 1e-8 * max(1.0, abs(lens.yf)))
        cand = unique_float(zf[ok])

    lens.set_mp(dps)
    roots = polish_all(lens, cand, dps)
    n_seeds = seeds.size

    # Neighbour-hunting passes (both modes): rings of seeds around every accepted image,
    # scaled by its nearest-neighbour distance, repeated until no new image appears.
    # Composite records contain image pairs ~1e-5 apart that single-pass seeding can miss.
    for _ in range(4):
        if not roots:
            break
        zr = np.array([complex(z) for z, _ in roots])
        if zr.size > 1:
            dd = np.abs(zr[:, None] - zr[None, :])
            np.fill_diagonal(dd, np.inf)
            nn = dd.min(axis=1)
        else:
            nn = np.array([1.0])
        with np.errstate(all="ignore"):
            extra = np.concatenate([rings(c, s, (-6.0, 0.3, 16), 16, rng) for c, s in zip(zr, nn)])
            zf2, res2 = lens.newton_f(extra, lens.K, lens.yf, iters)
            ok2 = np.isfinite(zf2) & (res2 < 1e-8 * max(1.0, abs(lens.yf)))
            cand2 = unique_float(np.concatenate([zf2[ok2], zr]))
        n_seeds += extra.size
        new_roots = polish_all(lens, cand2, dps)
        grew = len(new_roots) > len(roots)
        roots = new_roots
        if not grew:
            break

    return lens, roots, n_seeds, len(pre), dps


def polish_all(lens, cand, dps):
    """mpmath polish + acceptance + scale-aware dedupe.  Returns list of (z, det)."""
    res_tol = mp.mpf(10) ** (-(dps - 12))
    det_tol = mp.mpf(10) ** (-12)
    pole_tol = mp.mpf(10) ** (-(dps // 3))
    merge_rel = mp.mpf(10) ** (-(dps // 2))
    acc = []
    for z0 in cand:
        out = lens.polish_m(complex(z0))
        if out is None:
            continue
        z, r, st, det, md = out
        if not (r < res_tol and st < mp.mpf(10) ** (-(dps // 2)) and abs(det) > det_tol
                and md > pole_tol):
            continue
        acc.append((z, det))
    acc.sort(key=lambda t: (float(t[0].real), float(t[0].imag)))
    uniq = []
    for z, det in acc:
        dup = False
        for k in range(len(uniq) - 1, -1, -1):
            zu = uniq[k][0]
            if float(z.real - zu.real) > 1e-6 * max(1.0, abs(float(z.real))):
                break
            if abs(z - zu) < merge_rel * max(1, abs(z)):
                dup = True
                break
        if not dup:
            uniq.append((z, det))
    return uniq


def min_sep(roots):
    zr = np.array([complex(z) for z, _ in roots])
    if zr.size < 2:
        return float("inf")
    dd = np.abs(zr[:, None] - zr[None, :])
    np.fill_diagonal(dd, np.inf)
    return float(dd.min())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="reduced seeding for the 841-image record (#3) only")
    ap.add_argument("--only", type=str, default="", help="comma-separated record numbers")
    args = ap.parse_args()
    mode = "quick" if args.quick else "full"
    only = {int(s) for s in args.only.split(",") if s.strip()}

    print("Independent numerical cross-check (not a certificate), mode =", mode)
    print("-" * 100)
    t_all = time.time()
    failures = []
    for idx, (name, cfg, n_c, p_c, m_c) in enumerate(RECORDS, start=1):
        if only and idx not in only:
            continue
        t0 = time.time()
        # --quick reduces seeding only for the large composite record (#3, 841 images).
        # Reduced seeding is seed/platform-sensitive on the small composite records, which
        # contain image pairs ~1e-5 apart, so those always use full seeding.
        rec_mode = mode if n_c >= 200 else "full"
        lens, roots, n_seeds, n_pre, dps = solve_record(name, cfg, rec_mode)
        npos = sum(1 for _, d in roots if d > 0)
        nneg = len(roots) - npos
        chi_top = 1
        for gi in lens.g:
            chi_top *= (1 - gi)
        min_det = min((abs(d) for _, d in roots), default=mp.mpf(0))
        ok = (len(roots) == n_c and npos == p_c and nneg == m_c)
        status = "MATCH" if ok else "MISMATCH"
        if not ok:
            failures.append((name, len(roots), npos, nneg, n_c, p_c, m_c))
        print(f"[{status}] {name}: found {len(roots)} ({npos}+ / {nneg}-, chi={npos - nneg:+d}; "
              f"prod(1-g)={chi_top:+d}) | certified {n_c} ({p_c}+ / {m_c}-)")
        print(f"         seeds={n_seeds}, pole preimages={n_pre}, dps={dps}, "
              f"min|det|={mp.nstr(min_det, 4)}, min sep={min_sep(roots):.3e}, "
              f"time={time.time() - t0:.1f}s")
        sys.stdout.flush()
    print("-" * 100)
    print(f"total time {time.time() - t_all:.1f}s")
    if failures:
        print("DISCREPANCIES:")
        for f in failures:
            print("  {}: found {} ({}+/{}-) vs certified {} ({}+/{}-)".format(*f))
        sys.exit(1)
    print("All checked records agree with the certified counts and parities.")


if __name__ == "__main__":
    main()
