"""
STANDALONE KRAWCZYK INTERVAL CERTIFIER (9 CONFIGURATIONS, 1,075 CERTIFIED IMAGES)
=================================================================================
No external data files and no local imports.
Uses pure real-2D (R^2) outward-rounded interval arithmetic (mpmath.iv), without Wirtinger
shortcuts, to certify for each listed image: existence and uniqueness of a zero in its box,
isolation (det J != 0) and its sign, strict pole avoidance on every lens plane, physicality
(m_{i,j} > 0, 0 < u_1 < ... < u_K < 1 => 0 < beta_{ab} < 1), and pairwise box disjointness,
for 9 exact rational configurations:

  #1  Two-Plane (2, 2) Exact D2-Symmetric                 :  29 images ( 15+ /  14-, chi=+1)
  #2  Two-Plane (2, 2) High-Margin                        :  29 images ( 15+ /  14-, chi=+1)
  #3  Four-Plane (2, 2, 2, 2) Block-Composition           : 841 images (421+ / 420-, chi=+1)
  #4  Three-Plane (1, 1, 1)                               :  14 images (  7+ /   7-, chi= 0)
  #5  Four-Plane (1, 1, 1, 1) Block-Composition           :  36 images ( 18+ /  18-, chi= 0)
  #6  Five-Plane (1, 1, 1, 1, 1) Block-Composition        :  84 images ( 42+ /  42-, chi= 0)
  #7  Two-Plane (1, 2)                                    :  12 images (  6+ /   6-, chi= 0)
  #8  Two-Plane (2, 1)                                    :  12 images (  6+ /   6-, chi= 0)
  #9  Two-Plane (1, 3) Theorem-3 Tidal-Shear Realization  :  18 images (  9+ /   9-, chi= 0)
  ------------------------------------------------------------------------------------------
  TOTAL CERTIFIED ISOLATED IMAGES                         : 1,075 images over 9 configurations

Each count is a certified LOWER BOUND for that configuration: every listed image is a
certified isolated zero, but completeness (that no further images exist) is NOT proved.
The Morse-Euler-Poincare relation N+ - N- = prod(1 - g_i) is checked as a consistency
check on the certified set; it is not a completeness proof.

Records #3, #5 and #6 use near-degenerate second-block planes (u = 1 - eta*v with
eta = 1e-11 for #3 and 1e-10 for #5/#6; masses scaled by sigma^2 = 4e-8): mathematically
valid, astrophysically contrived.

Usage:
    python certify_all_standalone.py
"""
import math
import time
from fractions import Fraction
import numpy as np
import mpmath as mp
from mpmath import iv


# ==============================================================================
# 1. EXACT RATIONAL FLAT-FLRW COSMOLOGICAL COUPLINGS & PHYSICALITY CHECKS
# ==============================================================================

def f2m(fr):
    return mp.mpf(fr.numerator) / mp.mpf(fr.denominator)


def f2i(fr):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


def verify_physicality_and_beta(u_fr, pz_fr, pm_fr):
    """Strictly verify exact rational physicality and return exact rational beta_{ab}."""
    K = len(u_fr)
    assert K >= 1, "Need at least 1 lens plane"
    assert len(pz_fr) == K and len(pm_fr) == K
    for i in range(K):
        assert Fraction(0) < u_fr[i] < Fraction(1), f"u[{i}]={u_fr[i]} not in (0,1)"
        if i + 1 < K:
            assert u_fr[i] < u_fr[i + 1], f"u not strictly increasing at {i}"
        assert len(pz_fr[i]) == len(pm_fr[i]) and len(pz_fr[i]) >= 1
        for m in pm_fr[i]:
            assert m > Fraction(0), f"Non-positive mass {m} on plane {i}"
        for a in range(len(pz_fr[i])):
            for b in range(a + 1, len(pz_fr[i])):
                assert pz_fr[i][a] != pz_fr[i][b], f"Coincident poles on plane {i}"

    B_fr = [[Fraction(0)] * K for _ in range(K)]
    for a in range(K):
        for b in range(a + 1, K):
            beta_ab = (u_fr[b] - u_fr[a]) / (u_fr[b] * (Fraction(1) - u_fr[a]))
            assert Fraction(0) < beta_ab < Fraction(1), f"Non-physical beta_{a}{b}={beta_ab}"
            B_fr[a][b] = beta_ab
    return B_fr


def euler_characteristic(g_list):
    chi = 1
    for g in g_list:
        chi *= (1 - g)
    return chi


# ==============================================================================
# 2. PURE REAL-2D (R^2) MULTIPLANE EVALUATORS (NUMPY FLOAT64, MPMATH, MPMATH.IV)
# ==============================================================================

def eval_np_real2d(x1x, x1y, pz_f, pm_f, B_f):
    """Vectorized float64 pure real-2D evaluation of y(x1) and 2x2 real Jacobian J(x1)."""
    K = len(pz_f)
    xs_x = [x1x]
    xs_y = [x1y]
    # Real 2x2 Jacobian matrices d(x_i)/d(x_1) stored as (j11, j12, j21, j22)
    ones = np.ones_like(x1x)
    zeros = np.zeros_like(x1x)
    dx_j = [(ones, zeros, zeros, ones)]
    alphas_x, alphas_y = [], []
    da_j = []

    for i in range(K):
        xx, xy = xs_x[i], xs_y[i]
        jx11, jx12, jx21, jx22 = dx_j[i]
        ax = np.zeros_like(x1x)
        ay = np.zeros_like(x1x)
        # Local real 2x2 derivative of alpha_i wrt x_i:
        #   d(dx/r^2)/dx = (dy^2 - dx^2)/r^4 = -d(dy/r^2)/dy
        #   d(dx/r^2)/dy = -2*dx*dy/r^4      =  d(dy/r^2)/dx
        h11 = np.zeros_like(x1x)
        h12 = np.zeros_like(x1x)
        for (px, py), m in zip(pz_f[i], pm_f[i]):
            dx = xx - px
            dy = xy - py
            r2 = dx * dx + dy * dy
            r2_safe = np.where(r2 > 1e-30, r2, 1e-30)
            ax += m * dx / r2_safe
            ay += m * dy / r2_safe
            r4_safe = r2_safe * r2_safe
            h11 += m * (dy * dy - dx * dx) / r4_safe
            h12 += -2.0 * m * dx * dy / r4_safe
        h21 = h12
        h22 = -h11
        alphas_x.append(ax)
        alphas_y.append(ay)
        # Chain rule: d(alpha_i)/d(x_1) = H_i * d(x_i)/d(x_1)
        da11 = h11 * jx11 + h12 * jx21
        da12 = h11 * jx12 + h12 * jx22
        da21 = h21 * jx11 + h22 * jx21
        da22 = h21 * jx12 + h22 * jx22
        da_j.append((da11, da12, da21, da22))

        if i + 1 < K:
            nx = x1x.copy()
            ny = x1y.copy()
            nj11 = ones.copy()
            nj12 = zeros.copy()
            nj21 = zeros.copy()
            nj22 = ones.copy()
            for a in range(i + 1):
                b = B_f[a][i + 1]
                nx -= b * alphas_x[a]
                ny -= b * alphas_y[a]
                nj11 -= b * da_j[a][0]
                nj12 -= b * da_j[a][1]
                nj21 -= b * da_j[a][2]
                nj22 -= b * da_j[a][3]
            xs_x.append(nx)
            xs_y.append(ny)
            dx_j.append((nj11, nj12, nj21, nj22))

    yx = x1x.copy()
    yy = x1y.copy()
    J11, J12, J21, J22 = ones.copy(), zeros.copy(), zeros.copy(), ones.copy()
    for a in range(K):
        yx -= alphas_x[a]
        yy -= alphas_y[a]
        J11 -= da_j[a][0]
        J12 -= da_j[a][1]
        J21 -= da_j[a][2]
        J22 -= da_j[a][3]
    return yx, yy, J11, J12, J21, J22


def eval_mp_real2d(rx, ry, pz_mp, pm_mp, B_mp, yx_mp, yy_mp):
    """High-precision pure real-2D point evaluation of F(rx, ry) and 2x2 real Jacobian J."""
    K = len(pz_mp)
    zero = mp.mpf(0)
    one = mp.mpf(1)
    xs = [(rx, ry)]
    dx_j = [(one, zero, zero, one)]
    alphas = []
    da_j = []

    for i in range(K):
        xx, xy = xs[i]
        jx11, jx12, jx21, jx22 = dx_j[i]
        ax, ay = zero, zero
        h11, h12 = zero, zero
        for (px, py), m in zip(pz_mp[i], pm_mp[i]):
            dx = xx - px
            dy = xy - py
            r2 = dx * dx + dy * dy
            ax += m * dx / r2
            ay += m * dy / r2
            r4 = r2 * r2
            h11 += m * (dy * dy - dx * dx) / r4
            h12 += -2 * m * dx * dy / r4
        h21, h22 = h12, -h11
        alphas.append((ax, ay))
        da_j.append((
            h11 * jx11 + h12 * jx21,
            h11 * jx12 + h12 * jx22,
            h21 * jx11 + h22 * jx21,
            h21 * jx12 + h22 * jx22,
        ))
        if i + 1 < K:
            nx, ny = rx, ry
            nj11, nj12, nj21, nj22 = one, zero, zero, one
            for a in range(i + 1):
                b = B_mp[a][i + 1]
                nx -= b * alphas[a][0]
                ny -= b * alphas[a][1]
                nj11 -= b * da_j[a][0]
                nj12 -= b * da_j[a][1]
                nj21 -= b * da_j[a][2]
                nj22 -= b * da_j[a][3]
            xs.append((nx, ny))
            dx_j.append((nj11, nj12, nj21, nj22))

    fx, fy = rx - yx_mp, ry - yy_mp
    J11, J12, J21, J22 = one, zero, zero, one
    for a in range(K):
        fx -= alphas[a][0]
        fy -= alphas[a][1]
        J11 -= da_j[a][0]
        J12 -= da_j[a][1]
        J21 -= da_j[a][2]
        J22 -= da_j[a][3]
    return (fx, fy), ((J11, J12), (J21, J22))


def eval_iv_real2d(X, Y, pz_iv, pm_iv, B_iv, yx_iv, yy_iv):
    """
    Outward-rounded pure real-2D interval evaluation of F(X, Y) and J(X, Y).
    Enforces strict pole avoidance (r2.a > 0) across the entire box X x Y on every plane.
    """
    K = len(pz_iv)
    zero = iv.mpf(0)
    one = iv.mpf(1)
    xs = [(X, Y)]
    dx_j = [(one, zero, zero, one)]
    alphas = []
    da_j = []

    for i in range(K):
        xx, xy = xs[i]
        jx11, jx12, jx21, jx22 = dx_j[i]
        ax, ay = zero, zero
        h11, h12 = zero, zero
        for (px, py), m in zip(pz_iv[i], pm_iv[i]):
            dx = xx - px
            dy = xy - py
            r2 = dx * dx + dy * dy
            if not (r2.a > 0):
                raise ValueError(f"Interval box intersects pole on plane {i}!")
            ax = ax + m * dx / r2
            ay = ay + m * dy / r2
            r4 = r2 * r2
            h11 = h11 + m * (dy * dy - dx * dx) / r4
            h12 = h12 - iv.mpf(2) * m * dx * dy / r4
        h21, h22 = h12, -h11
        alphas.append((ax, ay))
        da_j.append((
            h11 * jx11 + h12 * jx21,
            h11 * jx12 + h12 * jx22,
            h21 * jx11 + h22 * jx21,
            h21 * jx12 + h22 * jx22,
        ))
        if i + 1 < K:
            nx, ny = X, Y
            nj11, nj12, nj21, nj22 = one, zero, zero, one
            for a in range(i + 1):
                b = B_iv[a][i + 1]
                nx = nx - b * alphas[a][0]
                ny = ny - b * alphas[a][1]
                nj11 = nj11 - b * da_j[a][0]
                nj12 = nj12 - b * da_j[a][1]
                nj21 = nj21 - b * da_j[a][2]
                nj22 = nj22 - b * da_j[a][3]
            xs.append((nx, ny))
            dx_j.append((nj11, nj12, nj21, nj22))

    fx, fy = X - yx_iv, Y - yy_iv
    J11, J12, J21, J22 = one, zero, zero, one
    for a in range(K):
        fx = fx - alphas[a][0]
        fy = fy - alphas[a][1]
        J11 = J11 - da_j[a][0]
        J12 = J12 - da_j[a][1]
        J21 = J21 - da_j[a][2]
        J22 = J22 - da_j[a][3]
    return (fx, fy), ((J11, J12), (J21, J22))


# ==============================================================================
# 3. SELF-CONTAINED ROOT SEEDERS (FLOAT64 NEWTON + EXACT IFT BLOCK COMPOSER)
# ==============================================================================

def to_float_lens(u_fr, pz_fr, pm_fr, y_fr):
    B_fr = verify_physicality_and_beta(u_fr, pz_fr, pm_fr)
    B_f = [[float(v) for v in row] for row in B_fr]
    pz_f = [[(float(zx), float(zy)) for zx, zy in pl] for pl in pz_fr]
    pm_f = [[float(m) for m in pl] for pl in pm_fr]
    y_f = (float(y_fr[0]), float(y_fr[1]))
    return pz_f, pm_f, B_f, y_f


def newton_float64_seeds(pz_f, pm_f, B_f, y_f, sx, sy, max_step=0.35, iters=50,
                         tol=1e-10, min_det=1e-14, dedup_tol=1e-5):
    x = np.array(sx, dtype=np.float64).copy()
    y = np.array(sy, dtype=np.float64).copy()
    yx_t, yy_t = y_f
    for _ in range(iters):
        fx, fy, a, b, c, d = eval_np_real2d(x, y, pz_f, pm_f, B_f)
        fx -= yx_t
        fy -= yy_t
        det = a * d - b * c
        ok = np.isfinite(det) & (np.abs(det) > 1e-26)
        dx = np.zeros_like(x)
        dy = np.zeros_like(y)
        dx[ok] = -(d[ok] * fx[ok] - b[ok] * fy[ok]) / det[ok]
        dy[ok] = -(-c[ok] * fx[ok] + a[ok] * fy[ok]) / det[ok]
        step = np.hypot(dx, dy)
        sc = np.minimum(1.0, max_step / np.maximum(step, 1e-18))
        x += sc * dx
        y += sc * dy
    fx, fy, a, b, c, d = eval_np_real2d(x, y, pz_f, pm_f, B_f)
    res = np.hypot(fx - yx_t, fy - yy_t)
    det = a * d - b * c
    ok = np.isfinite(x) & np.isfinite(y) & (res < tol) & (np.abs(det) > min_det)
    uniq = []
    for rx, ry in zip(x[ok], y[ok]):
        if all(math.hypot(rx - ux, ry - uy) > dedup_tol for ux, uy in uniq):
            uniq.append((float(rx), float(ry)))
    return uniq


def grid_seeds_2d(box_x, box_y, nx, ny, cx=0.0, cy=0.0):
    gx = np.linspace(cx - box_x, cx + box_x, nx)
    gy = np.linspace(cy - box_y, cy + box_y, ny)
    X, Y = np.meshgrid(gx, gy)
    return X.ravel(), Y.ravel()


def compose_blocks_exact_and_seed(u1_fr, z1_fr, m1_fr, y1_fr, roots1,
                                  u2_fr, z2_fr, m2_fr, y2_fr, roots2,
                                  eta_fr, sigma_fr):
    """Exact flat-FLRW cocycle Block-Composition + exact Block-1 Newton predictor seeds."""
    K2 = len(u2_fr)
    v_fr = [Fraction(1)]
    for r in range(1, K2):
        b_adj = (u2_fr[r] - u2_fr[r - 1]) / (u2_fr[r] * (Fraction(1) - u2_fr[r - 1]))
        v_fr.append(v_fr[-1] * (Fraction(1) - b_adj))
    u_all = list(u1_fr) + [Fraction(1) - eta_fr * vr for vr in v_fr]
    z_all = [list(pl) for pl in z1_fr] + [
        [(y1_fr[0] + sigma_fr * zx, y1_fr[1] + sigma_fr * zy) for zx, zy in pl]
        for pl in z2_fr
    ]
    m_all = [list(pl) for pl in m1_fr] + [
        [sigma_fr * sigma_fr * m for m in pl] for pl in m2_fr
    ]
    y_all = (y1_fr[0] + sigma_fr * y2_fr[0], y1_fr[1] + sigma_fr * y2_fr[1])

    pz1_f, pm1_f, B1_f, y1_f = to_float_lens(u1_fr, z1_fr, m1_fr, y1_fr)
    pz_all_f, pm_all_f, B_all_f, y_all_f = to_float_lens(u_all, z_all, m_all, y_all)
    sig_f = float(sigma_fr)

    # Exact Block-1 inverse F_1(x_1) = y_1 + sigma * r_2 for each (r1, r2) pair
    sx_list, sy_list = [], []
    for r1x, r1y in roots1:
        for r2x, r2y in roots2:
            tx = y1_f[0] + sig_f * r2x
            ty = y1_f[1] + sig_f * r2y
            x_arr = np.array([r1x], dtype=np.float64)
            y_arr = np.array([r1y], dtype=np.float64)
            for _ in range(15):
                fx, fy, a, b, c, d = eval_np_real2d(x_arr, y_arr, pz1_f, pm1_f, B1_f)
                fx -= tx
                fy -= ty
                if math.hypot(fx[0], fy[0]) < 1e-14:
                    break
                det = a[0] * d[0] - b[0] * c[0]
                x_arr[0] -= (d[0] * fx[0] - b[0] * fy[0]) / det
                y_arr[0] -= (-c[0] * fx[0] + a[0] * fy[0]) / det
            sx_list.append(float(x_arr[0]))
            sy_list.append(float(y_arr[0]))

    seeds = newton_float64_seeds(
        pz_all_f, pm_all_f, B_all_f, y_all_f,
        sx_list, sy_list, max_step=5e-5, iters=35, tol=1e-10, min_det=1e-16, dedup_tol=1e-9
    )
    return u_all, z_all, m_all, y_all, seeds


# ==============================================================================
# 4. PURE REAL-2D OUTWARD-ROUNDED KRAWCZYK INTERVAL CERTIFIER
# ==============================================================================

def certify_krawczyk(name, u_fr, pz_fr, pm_fr, y_fr, approx_roots,
                     expected_count, dps=120, box_rad_str="1e-40",
                     clamped_newton_step=None):
    """
    Rigorous pure real-2D Krawczyk computer-assisted proof at `dps`-digit outward-rounded
    interval precision (`mpmath.iv`).
    """
    mp.mp.dps = dps
    iv.dps = dps

    B_fr = verify_physicality_and_beta(u_fr, pz_fr, pm_fr)
    K = len(u_fr)
    g_list = [len(pl) for pl in pz_fr]
    expected_chi = euler_characteristic(g_list)

    B_mp = [[f2m(v) for v in row] for row in B_fr]
    B_iv = [[f2i(v) for v in row] for row in B_fr]
    pz_mp = [[(f2m(zx), f2m(zy)) for zx, zy in pl] for pl in pz_fr]
    pm_mp = [[f2m(m) for m in pl] for pl in pm_fr]
    pz_iv = [[(f2i(zx), f2i(zy)) for zx, zy in pl] for pl in pz_fr]
    pm_iv = [[f2i(m) for m in pl] for pl in pm_fr]
    yx_mp, yy_mp = f2m(y_fr[0]), f2m(y_fr[1])
    yx_iv, yy_iv = f2i(y_fr[0]), f2i(y_fr[1])

    rho = mp.mpf(box_rad_str)
    dx_box = iv.mpf([-rho, rho])
    dy_box = iv.mpf([-rho, rho])

    boxes = []
    pos_cnt = 0
    neg_cnt = 0
    max_res = mp.mpf(0)
    max_norm_M = mp.mpf(0)
    min_abs_det = mp.mpf("1e50")
    max_abs_det = mp.mpf(0)

    def iv_abs_ub(z):
        return max(abs(mp.mpf(z.a)), abs(mp.mpf(z.b)))

    assert len(approx_roots) == expected_count, (
        f"[{name}] Seeder found {len(approx_roots)} roots, expected {expected_count}"
    )

    for idx, (rx0, ry0) in enumerate(approx_roots):
        rx, ry = mp.mpf(rx0), mp.mpf(ry0)
        # Step A: High-precision point Newton polish (optionally step-clamped)
        for _ in range(45):
            (f1, f2), ((a, b), (c, d)) = eval_mp_real2d(rx, ry, pz_mp, pm_mp, B_mp, yx_mp, yy_mp)
            if max(abs(f1), abs(f2)) < rho * rho * mp.mpf("1e-12"):
                break
            det = a * d - b * c
            dx = -(d * f1 - b * f2) / det
            dy = -(-c * f1 + a * f2) / det
            if clamped_newton_step is not None:
                step_lim = mp.mpf(clamped_newton_step[idx]) if isinstance(clamped_newton_step, list) else mp.mpf(clamped_newton_step)
                st = mp.hypot(dx, dy)
                if st > step_lim:
                    sc = step_lim / st
                    dx *= sc
                    dy *= sc
            rx += dx
            ry += dy

        (f1, f2), ((a, b), (c, d)) = eval_mp_real2d(rx, ry, pz_mp, pm_mp, B_mp, yx_mp, yy_mp)
        res = max(abs(f1), abs(f2))
        assert res < rho, f"[{name}] Root {idx} failed high-prec polish: res={res}"
        max_res = max(max_res, res)

        # Approximate inverse Jacobian Y = J(r)^{-1}
        det_m = a * d - b * c
        y11, y12 = iv.mpf(d / det_m), iv.mpf(-b / det_m)
        y21, y22 = iv.mpf(-c / det_m), iv.mpf(a / det_m)

        # Step B: Outward-rounded Krawczyk enclosure on box X = [rx-rho, rx+rho] x [ry-rho, ry+rho]
        r_iv_x, r_iv_y = iv.mpf(rx), iv.mpf(ry)
        X_box, Y_box = r_iv_x + dx_box, r_iv_y + dy_box
        (F0_1, F0_2), _ = eval_iv_real2d(r_iv_x, r_iv_y, pz_iv, pm_iv, B_iv, yx_iv, yy_iv)
        _, ((J11, J12), (J21, J22)) = eval_iv_real2d(X_box, Y_box, pz_iv, pm_iv, B_iv, yx_iv, yy_iv)

        # Strict non-degeneracy and certified Jacobian parity over ENTIRE box
        det_iv = J11 * J22 - J12 * J21
        assert det_iv.a > 0 or det_iv.b < 0, f"[{name}] Root {idx}: det J box contains 0!"
        if det_iv.a > 0:
            pos_cnt += 1
            min_abs_det = min(min_abs_det, mp.mpf(det_iv.a))
            max_abs_det = max(max_abs_det, mp.mpf(det_iv.b))
        else:
            neg_cnt += 1
            min_abs_det = min(min_abs_det, mp.mpf(-det_iv.b))
            max_abs_det = max(max_abs_det, mp.mpf(-det_iv.a))

        # Krawczyk contraction matrix M = I - Y * J(X)
        M11 = iv.mpf(1) - (y11 * J11 + y12 * J21)
        M12 = -(y11 * J12 + y12 * J22)
        M21 = -(y21 * J11 + y22 * J21)
        M22 = iv.mpf(1) - (y21 * J12 + y22 * J22)
        norm_M = max(iv_abs_ub(M11) + iv_abs_ub(M12), iv_abs_ub(M21) + iv_abs_ub(M22))
        assert norm_M < 1, f"[{name}] Root {idx}: Krawczyk contraction ||M||_inf = {norm_M} >= 1"
        max_norm_M = max(max_norm_M, norm_M)

        # Strict interior inclusion K(X) subset int(X)
        Kdx = -(y11 * F0_1 + y12 * F0_2) + M11 * dx_box + M12 * dy_box
        Kdy = -(y21 * F0_1 + y22 * F0_2) + M21 * dx_box + M22 * dy_box
        assert mp.mpf(Kdx.a) > -rho and mp.mpf(Kdx.b) < rho, f"[{name}] Root {idx}: Kdx not strictly inside box!"
        assert mp.mpf(Kdy.a) > -rho and mp.mpf(Kdy.b) < rho, f"[{name}] Root {idx}: Kdy not strictly inside box!"

        boxes.append((X_box, Y_box))

    # Step C: Rigorous pairwise disjointness of all M certified boxes
    M = len(boxes)
    min_sep = mp.mpf("1e50")
    for i in range(M):
        Xi, Yi = boxes[i]
        for j in range(i + 1, M):
            Xj, Yj = boxes[j]
            gx = max(mp.mpf(Xi.a) - mp.mpf(Xj.b), mp.mpf(Xj.a) - mp.mpf(Xi.b))
            gy = max(mp.mpf(Yi.a) - mp.mpf(Yj.b), mp.mpf(Yj.a) - mp.mpf(Yi.b))
            gap = max(gx, gy)
            assert gap > 0, f"[{name}] Boxes {i} and {j} overlap!"
            if gap < min_sep:
                min_sep = gap

    # Step D: Consistency check against the Multiplane Morse-Euler-Poincare parity relation
    # (a consistency check on the certified set, not a completeness proof)
    assert pos_cnt - neg_cnt == expected_chi, (
        f"[{name}] Euler parity violation: N+-N-={pos_cnt - neg_cnt}, expected prod(1-g_i)={expected_chi}"
    )

    print(
        f"[PASS] {name}\n"
        f"       Images: {M:3d} ({pos_cnt:3d}+ / {neg_cnt:3d}-, chi={expected_chi:+d}) | dps={dps}, rho={box_rad_str}\n"
        f"       max_res={mp.nstr(max_res, 4)} | max||I-YJ(X)||_inf={mp.nstr(max_norm_M, 4)} (<1) "
        f"| min|det J|={mp.nstr(min_abs_det, 6)} | min_sep={mp.nstr(min_sep, 5)}"
    )
    return {
        "name": name, "g": g_list, "count": M, "pos": pos_cnt, "neg": neg_cnt,
        "chi": expected_chi, "dps": dps, "rho": box_rad_str,
        "max_res": mp.nstr(max_res, 4), "max_norm_M": mp.nstr(max_norm_M, 4),
        "min_abs_det": mp.nstr(min_abs_det, 6), "max_abs_det": mp.nstr(max_abs_det, 5),
        "min_sep": mp.nstr(min_sep, 5),
    }


# ==============================================================================
# 5. NINE EMBEDDED EXACT RATIONAL CONFIGURATIONS & END-TO-END CERTIFICATION SUITE
# ==============================================================================

def main():
    t0 = time.time()
    print("=" * 94)
    print("PURE REAL-2D (R^2) OUTWARD-ROUNDED KRAWCZYK CERTIFICATION SUITE - 9 CONFIGURATIONS")
    print("=" * 94)
    results = []

    # --------------------------------------------------------------------------
    # Record #1: Two-Plane (2, 2) Exact D2-Symmetric -> 29 images
    # --------------------------------------------------------------------------
    u1 = [Fraction(1, 5), Fraction(25, 36)]
    z1 = [[(Fraction(3, 5), Fraction(0)), (Fraction(-3, 5), Fraction(0))],
          [(Fraction(1, 5), Fraction(0)), (Fraction(-1, 5), Fraction(0))]]
    m1 = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(3, 50), Fraction(3, 50)]]
    y1 = (Fraction(0), Fraction(0))
    pz1_f, pm1_f, B1_f, y1_f = to_float_lens(u1, z1, m1, y1)
    pre1 = [(0.0, 0.0), (math.sqrt(1.25), 0.0), (-math.sqrt(1.25), 0.0),
            (0.0, math.sqrt(0.53)), (0.0, -math.sqrt(0.53))]
    sx_all, sy_all = [], []
    for cx, cy in pre1:
        for rad in (0.21, 0.6, 1.35):
            sx, sy = grid_seeds_2d(rad, rad, 18, 18, cx, cy)
            sx_all.append(sx)
            sy_all.append(sy)
    r1 = newton_float64_seeds(pz1_f, pm1_f, B1_f, y1_f, np.concatenate(sx_all), np.concatenate(sy_all))
    results.append(certify_krawczyk(
        "#1 Two-Plane (2,2) Exact D2-Symmetric", u1, z1, m1, y1, r1,
        expected_count=29, dps=120, box_rad_str="1e-40"
    ))

    # --------------------------------------------------------------------------
    # Record #2: Two-Plane (2, 2) High-Margin -> 29 images
    # --------------------------------------------------------------------------
    u2 = [Fraction(1117, 4334), Fraction(3167, 3980)]
    z2 = [[(Fraction(2275, 3949), Fraction(6634, 4877)), (Fraction(-820, 3039), Fraction(-232, 3257))],
          [(Fraction(461, 2010), Fraction(523, 705)), (Fraction(-75, 4447), Fraction(553, 1691))]]
    m2 = [[Fraction(763, 1129), Fraction(2381, 1958)], [Fraction(343, 4640), Fraction(175, 2841)]]
    y2 = (Fraction(77, 663), Fraction(1264, 2333))
    pz2_f, pm2_f, B2_f, y2_f = to_float_lens(u2, z2, m2, y2)
    sx2, sy2 = grid_seeds_2d(3.2, 3.2, 130, 130, 0.2, 0.6)
    r2 = newton_float64_seeds(pz2_f, pm2_f, B2_f, y2_f, sx2, sy2, iters=60)
    results.append(certify_krawczyk(
        "#2 Two-Plane (2,2) High-Margin", u2, z2, m2, y2, r2,
        expected_count=29, dps=120, box_rad_str="1e-40"
    ))

    # --------------------------------------------------------------------------
    # Record #3: Four-Plane (2, 2, 2, 2) Block-Composition -> 29 x 29 = 841 images
    # --------------------------------------------------------------------------
    u3, z3, m3, y3, r3 = compose_blocks_exact_and_seed(
        u1, z1, m1, y1, r1,
        u1, z1, m1, y1, r1,
        eta_fr=Fraction(1, 10**11), sigma_fr=Fraction(1, 5000)
    )
    results.append(certify_krawczyk(
        "#3 Four-Plane (2,2,2,2) Block-Composition",
        u3, z3, m3, y3, r3, expected_count=841, dps=70, box_rad_str="1e-22"
    ))

    # --------------------------------------------------------------------------
    # Record #4: Three-Plane (1, 1, 1) -> 14 images
    # --------------------------------------------------------------------------
    u4 = [Fraction(1551, 3871), Fraction(3033, 4748), Fraction(1549, 2098)]
    z4 = [[(Fraction(0), Fraction(0))],
          [(Fraction(-267, 2689), Fraction(1288, 4563))],
          [(Fraction(-355, 3018), Fraction(2271, 3304))]]
    m4 = [[Fraction(1)], [Fraction(4778, 4881)], [Fraction(1256, 2331)]]
    y4 = (Fraction(-231, 320), Fraction(161, 64))
    pz4_f, pm4_f, B4_f, y4_f = to_float_lens(u4, z4, m4, y4)
    sx4, sy4 = grid_seeds_2d(4.0, 4.5, 110, 110, -0.5, 1.5)
    r4 = newton_float64_seeds(pz4_f, pm4_f, B4_f, y4_f, sx4, sy4, iters=60)
    results.append(certify_krawczyk(
        "#4 Three-Plane (1,1,1)", u4, z4, m4, y4, r4,
        expected_count=14, dps=120, box_rad_str="1e-40"
    ))

    # --------------------------------------------------------------------------
    # Base (1, 1) 6-image block (used to compose Records #5 and #6)
    # --------------------------------------------------------------------------
    u11 = [Fraction(1, 5), Fraction(1, 3)]
    z11 = [[(Fraction(0), Fraction(0))], [(Fraction(1, 10), Fraction(0))]]
    m11 = [[Fraction(1)], [Fraction(1)]]
    y11 = (Fraction(3, 10), Fraction(0))
    pz11_f, pm11_f, B11_f, y11_f = to_float_lens(u11, z11, m11, y11)
    sx11, sy11 = grid_seeds_2d(3.0, 3.0, 70, 70, 0.0, 0.0)
    r11 = newton_float64_seeds(pz11_f, pm11_f, B11_f, y11_f, sx11, sy11)
    assert len(r11) == 6

    # --------------------------------------------------------------------------
    # Record #5: Four-Plane (1, 1, 1, 1) Block-Composition -> 6 x 6 = 36 images
    # --------------------------------------------------------------------------
    u5, z5, m5, y5, r5 = compose_blocks_exact_and_seed(
        u11, z11, m11, y11, r11,
        u11, z11, m11, y11, r11,
        eta_fr=Fraction(1, 10**10), sigma_fr=Fraction(1, 5000)
    )
    results.append(certify_krawczyk(
        "#5 Four-Plane (1,1,1,1) Block-Composition",
        u5, z5, m5, y5, r5, expected_count=36, dps=120, box_rad_str="1e-35"
    ))

    # --------------------------------------------------------------------------
    # Record #6: Five-Plane (1, 1, 1, 1, 1) Block-Composition -> 6 x 14 = 84 images
    # --------------------------------------------------------------------------
    u6, z6, m6, y6, r6 = compose_blocks_exact_and_seed(
        u11, z11, m11, y11, r11,
        u4, z4, m4, y4, r4,
        eta_fr=Fraction(1, 10**10), sigma_fr=Fraction(1, 5000)
    )
    results.append(certify_krawczyk(
        "#6 Five-Plane (1,1,1,1,1) Block-Composition",
        u6, z6, m6, y6, r6, expected_count=84, dps=120, box_rad_str="1e-35"
    ))

    # --------------------------------------------------------------------------
    # Record #7: Two-Plane (1, 2) -> 12 images
    # --------------------------------------------------------------------------
    u7 = [Fraction(748, 3197), Fraction(1161, 2005)]
    z7 = [[(Fraction(0), Fraction(0))],
          [(Fraction(-806, 731), Fraction(953, 3302)), (Fraction(3525, 3209), Fraction(-893, 3037))]]
    m7 = [[Fraction(1)], [Fraction(7472, 4103), Fraction(67, 72)]]
    y7 = (Fraction(-1, 20), Fraction(-1, 60))
    pz7_f, pm7_f, B7_f, y7_f = to_float_lens(u7, z7, m7, y7)
    sx7, sy7 = grid_seeds_2d(4.0, 4.0, 100, 100, 0.0, 0.0)
    r7 = newton_float64_seeds(pz7_f, pm7_f, B7_f, y7_f, sx7, sy7, iters=60)
    results.append(certify_krawczyk(
        "#7 Two-Plane (1,2)", u7, z7, m7, y7, r7,
        expected_count=12, dps=120, box_rad_str="1e-40"
    ))

    # --------------------------------------------------------------------------
    # Record #8: Two-Plane (2, 1) -> 12 images
    # --------------------------------------------------------------------------
    u8 = [Fraction(876, 3817), Fraction(1037, 2066)]
    z8 = [[(Fraction(3128, 4313), Fraction(502, 971)), (Fraction(-231, 548), Fraction(-1674, 2861))],
          [(Fraction(-115, 1001), Fraction(-982, 3487))]]
    m8 = [[Fraction(1773, 2864), Fraction(1847, 4635)], [Fraction(27, 352)]]
    y8 = (Fraction(49, 360), Fraction(-7, 120))
    pz8_f, pm8_f, B8_f, y8_f = to_float_lens(u8, z8, m8, y8)
    sx8, sy8 = grid_seeds_2d(3.5, 3.5, 100, 100, 0.0, 0.0)
    r8 = newton_float64_seeds(pz8_f, pm8_f, B8_f, y8_f, sx8, sy8, iters=60)
    results.append(certify_krawczyk(
        "#8 Two-Plane (2,1)", u8, z8, m8, y8, r8,
        expected_count=12, dps=120, box_rad_str="1e-40"
    ))

    # --------------------------------------------------------------------------
    # Record #9: Two-Plane (1, 3) Exact Rational Theorem-3 Tidal-Shear -> 18 images
    #   u = (1/3, 1/2) => beta = 1/2 exact; gamma0 = 3/4 in (0, sqrt(2)) \ {1}, R = 40;
    #   c1 = 46/55, gamma_eff = -12/23; z1 = 40, m1 = 1200;
    #   z2 = {(15, 6/5), (15, -6/5), (15, 0)}, m2 = {23/55, 23/55, 69/275}; y = (30, 0).
    # --------------------------------------------------------------------------
    u9 = [Fraction(1, 3), Fraction(1, 2)]
    z9 = [[(Fraction(40), Fraction(0))],
          [(Fraction(15), Fraction(6, 5)), (Fraction(15), Fraction(-6, 5)), (Fraction(15), Fraction(0))]]
    m9 = [[Fraction(1200)], [Fraction(23, 55), Fraction(23, 55), Fraction(69, 275)]]
    y9 = (Fraction(30), Fraction(0))
    pz9_f, pm9_f, B9_f, y9_f = to_float_lens(u9, z9, m9, y9)
    # Regimes 1 & 2 (14 sheared + 1 far near x1 = 70)
    sx9_a, sy9_a = grid_seeds_2d(4.0, 4.0, 100, 100, 0.0, 0.0)
    sx9_b, sy9_b = grid_seeds_2d(1.5, 1.5, 16, 16, 70.0, 0.0)
    r9_12 = newton_float64_seeds(
        pz9_f, pm9_f, B9_f, y9_f,
        np.concatenate([sx9_a, sx9_b]), np.concatenate([sy9_a, sy9_b]),
        iters=55, tol=1e-7, dedup_tol=1e-4
    )
    assert len(r9_12) == 15, f"Expected 15 (14 sheared + 1 far) seeds for (1,3), got {len(r9_12)}"
    # Regime 3 (3 pole-capture seeds near x1 = R*(1 + beta*gamma0) = 55)
    beta9_f, gamma0_f, R9_f = 0.5, 0.75, 40.0
    A0_f = (1.0 - beta9_f) * (1.0 + beta9_f * gamma0_f) / beta9_f
    r9_pole = []
    for (p2x, p2y), mk in zip(pz9_f[1], pm9_f[1]):
        # Solve exact Plane-1 preimage x2(p) = (p2x, p2y) near (55, 0)
        px, py = R9_f * (1.0 + beta9_f * gamma0_f), 0.0
        for _ in range(25):
            dx1, dy1 = px - R9_f, py
            r2 = dx1 * dx1 + dy1 * dy1
            fx = px - beta9_f * 1200.0 * dx1 / r2 - p2x
            fy = py - beta9_f * 1200.0 * dy1 / r2 - p2y
            r4 = r2 * r2
            h11 = 1200.0 * (dy1 * dy1 - dx1 * dx1) / r4
            h12 = -2.0 * 1200.0 * dx1 * dy1 / r4
            j11, j12, j21, j22 = 1.0 - beta9_f * h11, -beta9_f * h12, -beta9_f * h12, 1.0 + beta9_f * h11
            det = j11 * j22 - j12 * j21
            px -= (j22 * fx - j12 * fy) / det
            py -= (-j21 * fx + j11 * fy) / det
        delta_k = -mk / (A0_f * (1.0 + 1.0 / (beta9_f * gamma0_f)))
        r9_pole.append((px + delta_k / R9_f, py))
    r9 = r9_12 + r9_pole
    step_limits_9 = ["0.25"] * len(r9_12) + ["1e-4"] * len(r9_pole)
    results.append(certify_krawczyk(
        "#9 Two-Plane (1,3) Theorem-3 Tidal-Shear Realization", u9, z9, m9, y9, r9,
        expected_count=18, dps=120, box_rad_str="1e-40", clamped_newton_step=step_limits_9
    ))

    total_imgs = sum(r["count"] for r in results)
    elapsed = time.time() - t0
    print("=" * 94)
    print(
        f"{len(results)}/9 configurations Krawczyk-certified in {elapsed:.2f}s (machine-dependent). "
        f"Total certified isolated images (lower bounds) = {total_imgs:,}"
    )
    print("=" * 94)


if __name__ == "__main__":
    main()
