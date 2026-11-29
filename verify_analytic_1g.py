"""
High-precision verification of Theorem 3 (analytic distant-mass tidal-shear construction)
for two-plane (1, g2) -> 6*g2 physical images, g2 in {1, 2, 3}.

This is a high-precision floating-point (non-interval) check, not a certificate; the
interval-certified (1, 3) -> 18 configuration is #9 in certify_all_standalone.py.

Uses float64 coarse seeding (including exact analytic pole-offset seeds from Theorem 3's
Regime 3 formula) followed by 60-digit mpmath clamped Newton refinement, eliminating the
IEEE float64 roundoff floor near high-Jacobian (det J ~ R^4) pole-capture roots.

Tests:
  - (1, 1) ->  6 images (3+ / 3-)
  - (1, 2) -> 12 images (6+ / 6-)
  - (1, 3) -> 18 images (9+ / 9-)  [both g_want=0.5/R=50 and clean exact rational R=40]
"""
from fractions import Fraction
import numpy as np
import mpmath as mp

mp.mp.dps = 60


def eval_twoplane_mp(rx, ry, z1, m1, z2_list, m2_list, beta, yx, yy):
    """Exact high-precision pure real-2D evaluation of F(x1) - y and its 2x2 real Jacobian."""
    # Plane 1: single mass m1 at z1 = (z1x, z1y)
    dx1 = rx - z1[0]
    dy1 = ry - z1[1]
    r2_1 = dx1 * dx1 + dy1 * dy1
    a1x = m1 * dx1 / r2_1
    a1y = m1 * dy1 / r2_1
    r4_1 = r2_1 * r2_1
    # d(dx/r^2)/dx = (dy^2 - dx^2)/r^4, d(dx/r^2)/dy = -2*dx*dy/r^4
    da1x_dx = m1 * (dy1 * dy1 - dx1 * dx1) / r4_1
    da1x_dy = -2 * m1 * dx1 * dy1 / r4_1
    da1y_dx = da1x_dy
    da1y_dy = -da1x_dx

    # Plane 2 ray position x2 = x1 - beta * alpha1(x1)
    x2x = rx - beta * a1x
    x2y = ry - beta * a1y
    dx2x_dx = mp.mpf(1) - beta * da1x_dx
    dx2x_dy = -beta * da1x_dy
    dx2y_dx = -beta * da1y_dx
    dx2y_dy = mp.mpf(1) - beta * da1y_dy

    # Plane 2 deflection and chain-rule Jacobian
    a2x = mp.mpf(0)
    a2y = mp.mpf(0)
    da2x_dx2 = mp.mpf(0)
    da2x_dy2 = mp.mpf(0)
    for (p2x, p2y), m2 in zip(z2_list, m2_list):
        dx2 = x2x - p2x
        dy2 = x2y - p2y
        r2_2 = dx2 * dx2 + dy2 * dy2
        a2x += m2 * dx2 / r2_2
        a2y += m2 * dy2 / r2_2
        r4_2 = r2_2 * r2_2
        da2x_dx2 += m2 * (dy2 * dy2 - dx2 * dx2) / r4_2
        da2x_dy2 += -2 * m2 * dx2 * dy2 / r4_2
    da2y_dx2 = da2x_dy2
    da2y_dy2 = -da2x_dx2

    da2x_dx = da2x_dx2 * dx2x_dx + da2x_dy2 * dx2y_dx
    da2x_dy = da2x_dx2 * dx2x_dy + da2x_dy2 * dx2y_dy
    da2y_dx = da2y_dx2 * dx2x_dx + da2y_dy2 * dx2y_dx
    da2y_dy = da2y_dx2 * dx2x_dy + da2y_dy2 * dx2y_dy

    fx = rx - a1x - a2x - yx
    fy = ry - a1y - a2y - yy
    j11 = mp.mpf(1) - da1x_dx - da2x_dx
    j12 = -da1x_dy - da2x_dy
    j21 = -da1y_dx - da2y_dx
    j22 = mp.mpf(1) - da1y_dy - da2y_dy
    return (fx, fy), ((j11, j12), (j21, j22))


def polish_mp_clamped(seed_x, seed_y, z1, m1, z2_list, m2_list, beta, yx, yy,
                      max_step=mp.mpf("0.25"), iters=60, tol=mp.mpf("1e-45")):
    """60-digit clamped Newton polish in pure real 2D coordinates."""
    rx, ry = mp.mpf(seed_x), mp.mpf(seed_y)
    for _ in range(iters):
        try:
            (fx, fy), ((a, b), (c, d)) = eval_twoplane_mp(rx, ry, z1, m1, z2_list, m2_list, beta, yx, yy)
        except ZeroDivisionError:
            return None
        res = max(abs(fx), abs(fy))
        if res < tol:
            det = a * d - b * c
            return (rx, ry, det, res)
        det = a * d - b * c
        if abs(det) < mp.mpf("1e-50"):
            return None
        dx = -(d * fx - b * fy) / det
        dy = -(-c * fx + a * fy) / det
        step = mp.hypot(dx, dy)
        if step > max_step:
            sc = max_step / step
            dx *= sc
            dy *= sc
        rx += dx
        ry += dy
    try:
        (fx, fy), ((a, b), (c, d)) = eval_twoplane_mp(rx, ry, z1, m1, z2_list, m2_list, beta, yx, yy)
    except ZeroDivisionError:
        return None
    res = max(abs(fx), abs(fy))
    det = a * d - b * c
    if res < tol and abs(det) > mp.mpf("1e-30"):
        return (rx, ry, det, res)
    return None


def float64_coarse_seeds(z1_c, m1_f, z2_c, m2_f, beta_f, y_c, R_f, gamma0_f):
    """Fast vectorized float64 Newton for Regimes 1 & 2, plus analytic Regime 3 pole-capture seeds."""
    def eval_np(x1):
        d1 = np.conj(x1 - z1_c)
        a1 = m1_f / d1
        G1 = m1_f / (d1 * d1)
        x2 = x1 - beta_f * a1
        dx2_dz = np.ones_like(x1)
        dx2_dzb = beta_f * G1
        a2 = np.zeros_like(x1)
        G2 = np.zeros_like(x1)
        for p, m in zip(z2_c, m2_f):
            inv_d = 1.0 / np.conj(x2 - p)
            a2 += m * inv_d
            G2 += m * inv_d * inv_d
        da2_dz = -G2 * np.conj(dx2_dzb)
        da2_dzb = -G2 * np.conj(dx2_dz)
        y = x1 - a1 - a2
        fz = 1.0 - da2_dz
        fzb = G1 - da2_dzb
        return y, fz, fzb

    def run_np_newton(seeds, max_step=0.4, iters=45):
        z = np.array(seeds, dtype=np.complex128).copy()
        for _ in range(iters):
            y, fz, fzb = eval_np(z)
            f = y - y_c
            fx, fy = fz + fzb, 1j * (fz - fzb)
            a, b, c, d = fx.real, fy.real, fx.imag, fy.imag
            det = a * d - b * c
            ok = np.isfinite(det) & (np.abs(det) > 1e-24)
            dx = np.zeros_like(det)
            dy = np.zeros_like(det)
            dx[ok] = -(d[ok] * f.real[ok] - b[ok] * f.imag[ok]) / det[ok]
            dy[ok] = -(-c[ok] * f.real[ok] + a[ok] * f.imag[ok]) / det[ok]
            sc = np.minimum(1.0, max_step / np.maximum(np.hypot(dx, dy), 1e-18))
            z += sc * (dx + 1j * dy)
        y, fz, fzb = eval_np(z)
        ok = np.isfinite(z.real) & np.isfinite(z.imag) & (np.abs(y - y_c) < 1e-6)
        uniq = []
        for r in z[ok]:
            if all(abs(r - u) > 1e-4 for u in uniq):
                uniq.append(r)
        return uniq

    # Regime 1 (sheared g2-point near 0) and Regime 2 (far root near R*(1 + gamma0))
    xs = np.linspace(-4.0, 4.0, 100)
    X, Y = np.meshgrid(xs, xs)
    s1 = (X + 1j * Y).ravel()
    xs2 = np.linspace(-1.5, 1.5, 15)
    X2, Y2 = np.meshgrid(xs2, xs2)
    s2 = (R_f * (1.0 + gamma0_f) + X2 + 1j * Y2).ravel()
    candidates = run_np_newton(np.concatenate([s1, s2]))

    # Regime 3 (exact analytic pole-capture preimage + asymptotic offset delta_k / R)
    A0 = (1.0 - beta_f) * (1.0 + beta_f * gamma0_f) / beta_f
    for pk, mk in zip(z2_c, m2_f):
        # Solve x2(p) = pk near R*(1 + beta*gamma0)
        x = complex(R_f * (1.0 + beta_f * gamma0_f), 0.0)
        for _ in range(25):
            f = x - beta_f * m1_f / np.conj(x - z1_c) - pk
            fz = 1.0
            fzb = beta_f * m1_f / (np.conj(x - z1_c) ** 2)
            fx, fy = fz + fzb, 1j * (fz - fzb)
            det = fx.real * fy.imag - fy.real * fx.imag
            dx = -(fy.imag * f.real - fy.real * f.imag) / det
            dy = -(-fx.imag * f.real + fx.real * f.imag) / det
            x += complex(dx, dy)
        # Asymptotic offset: delta_k = -mk / (A0 * (1 + 1/(beta*gamma0))), x1 = p_k + delta_k / R
        delta_k = -mk / (A0 * (1.0 + 1.0 / (beta_f * gamma0_f)))
        candidates.append(x + delta_k / R_f)

    return candidates


def solve_gamma0(g_want, beta=0.5):
    """Exact unique root gamma0 in (0, 1/sqrt(beta)) solving |gamma_eff(gamma0)| = g_want."""
    a, b, c = beta * g_want, 1.0 - beta, -g_want
    g0 = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    assert 0.0 < g0 < 1.0 / np.sqrt(beta), "gamma0 outside physical positivity domain (0, 1/sqrt(beta))"
    return g0


def verify_1_g2(label, u_pos, mu_masses, gamma0, beta, R, w_target=(0, 0)):
    """Verify all 6*g2 roots at 60-digit precision using clamped mpmath Newton."""
    gamma0_mp = mp.mpf(gamma0.numerator) / mp.mpf(gamma0.denominator) if isinstance(gamma0, Fraction) else mp.mpf(gamma0)
    beta_mp = mp.mpf(beta.numerator) / mp.mpf(beta.denominator) if isinstance(beta, Fraction) else mp.mpf(beta)
    R_mp = mp.mpf(R.numerator) / mp.mpf(R.denominator) if isinstance(R, Fraction) else mp.mpf(R)

    # Enforce Theorem 3 positivity & non-degeneracy domain: gamma0 in (0, 1/sqrt(beta)) \ {1}
    assert 0 < gamma0_mp < 1 / mp.sqrt(beta_mp), "Positivity condition 0 < gamma0 < 1/sqrt(beta) violated!"
    assert abs(gamma0_mp - 1) > mp.mpf("1e-12"), "Degenerate critical shear gamma0 = 1!"

    c1_mp = (1 - beta_mp * gamma0_mp ** 2) / (1 - beta_mp ** 2 * gamma0_mp ** 2)
    assert c1_mp > 0, "c1 must be strictly positive!"
    M1_mp = gamma0_mp * R_mp * R_mp
    z1_mp = (R_mp, mp.mpf(0))
    z2_mp = []
    m2_mp = []
    for (ux, uy), mu in zip(u_pos, mu_masses):
        ux_m = mp.mpf(ux.numerator) / mp.mpf(ux.denominator) if isinstance(ux, Fraction) else mp.mpf(ux)
        uy_m = mp.mpf(uy.numerator) / mp.mpf(uy.denominator) if isinstance(uy, Fraction) else mp.mpf(uy)
        mu_m = mp.mpf(mu.numerator) / mp.mpf(mu.denominator) if isinstance(mu, Fraction) else mp.mpf(mu)
        z2_mp.append((beta_mp * gamma0_mp * R_mp + ux_m, uy_m))
        m2_mp.append(c1_mp * mu_m)
    wx_m = mp.mpf(w_target[0].numerator) / mp.mpf(w_target[0].denominator) if isinstance(w_target[0], Fraction) else mp.mpf(w_target[0])
    wy_m = mp.mpf(w_target[1].numerator) / mp.mpf(w_target[1].denominator) if isinstance(w_target[1], Fraction) else mp.mpf(w_target[1])
    yx_mp = gamma0_mp * R_mp + c1_mp * wx_m
    yy_mp = c1_mp * wy_m

    # Float64 coarse seeds
    cands = float64_coarse_seeds(
        complex(float(z1_mp[0]), 0.0), float(M1_mp),
        [complex(float(p[0]), float(p[1])) for p in z2_mp],
        [float(m) for m in m2_mp],
        float(beta_mp), complex(float(yx_mp), float(yy_mp)),
        float(R_mp), float(gamma0_mp),
    )

    roots = []
    for c in cands:
        # Use tight step clamp near the pole-capture region to prevent jumping across the pole
        is_pole_reg = abs(c - float(R_mp * (1 + beta_mp * gamma0_mp))) < 10.0
        ms = mp.mpf("1e-4") if is_pole_reg else mp.mpf("0.3")
        res = polish_mp_clamped(c.real, c.imag, z1_mp, M1_mp, z2_mp, m2_mp, beta_mp, yx_mp, yy_mp, max_step=ms)
        if res is None:
            continue
        rx, ry, det, err = res
        if all(mp.hypot(rx - u[0], ry - u[1]) > mp.mpf("1e-12") for u in roots):
            roots.append((rx, ry, det, err))

    g2 = len(u_pos)
    near0 = sum(1 for rx, ry, _, _ in roots if mp.hypot(rx, ry) < 10)
    near_far = sum(1 for rx, ry, _, _ in roots if mp.hypot(rx - R_mp * (1 + gamma0_mp), ry) < 10)
    near_pole = sum(1 for rx, ry, _, _ in roots if mp.hypot(rx - R_mp * (1 + beta_mp * gamma0_mp), ry) < 10)
    pos = sum(1 for _, _, d, _ in roots if d > 0)
    neg = sum(1 for _, _, d, _ in roots if d < 0)
    max_res = max(e for _, _, _, e in roots)
    min_det = min(abs(d) for _, _, d, _ in roots)
    max_det = max(abs(d) for _, _, d, _ in roots)
    print(
        f"{label}: TOTAL = {len(roots)} = {near0}(sheared) + {near_far}(far) + {near_pole}(pole) "
        f"| pos={pos}, neg={neg} (Euler N+-N-={pos-neg:+d}) "
        f"| max_res={mp.nstr(max_res, 3)} | det in [{mp.nstr(min_det, 4)}, {mp.nstr(max_det, 4)}]"
    )
    assert len(roots) == 6 * g2, f"Expected {6*g2} roots, got {len(roots)}"
    assert pos == 3 * g2 and neg == 3 * g2, f"Euler parity mismatch: pos={pos}, neg={neg}"
    return roots


if __name__ == "__main__":
    print("=== High-Precision (60-digit) Verification of Theorem 3: N_max(1, g2) >= 6*g2 ===")
    verify_1_g2(
        "(1, 1) [R=40, beta=1/2, g_eff=-0.3]",
        [(0, 0)], [1], solve_gamma0(0.3, 0.5), Fraction(1, 2), Fraction(40),
    )
    verify_1_g2(
        "(1, 2) [R=40, beta=1/2, g_eff=-0.3]",
        [(0, Fraction(3, 5)), (0, Fraction(-3, 5))],
        [Fraction(1, 2), Fraction(1, 2)],
        solve_gamma0(0.3, 0.5), Fraction(1, 2), Fraction(40),
    )
    verify_1_g2(
        "(1, 3) [R=50, beta=1/2, g_eff=-0.5]",
        [(0, Fraction(6, 5)), (0, Fraction(-6, 5)), (0, 0)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(3, 10)],
        solve_gamma0(0.5, 0.5), Fraction(1, 2), Fraction(50),
    )
    verify_1_g2(
        "(1, 3) EXACT RATIONAL [R=40, beta=1/2, gamma0=3/4]",
        [(0, Fraction(6, 5)), (0, Fraction(-6, 5)), (0, 0)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(3, 10)],
        Fraction(3, 4), Fraction(1, 2), Fraction(40),
    )
    print("All 4 Theorem-3 configurations passed the 60-digit check.")
