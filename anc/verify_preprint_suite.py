#!/usr/bin/env python3
"""Finite numerical and exact-rational sanity checks accompanying ns_type_ii_lead1a_frontier.tex.

Scope (what this script does):
  * finite exact-rational (fractions.Fraction) exponent and constant checks at the specific
    parameter values and sample grids listed in the code;
  * algebraic identities, including the Pass 5 decoupled-cutoff CKN loss, the (O2) log-modulated
    zoom decay exponent, and the Theorem 5(a) clamped-frequency interpolation cases;
  * floating-point quadrature (Gauss-Legendre) and complex-step consistency checks.

Scope (what this script does NOT do): it does not parse the .tex or .pdf, and it does not formally
verify compactness arguments, exceptional-set claims, or any universal PDE theorem. Passing it
shows only that the listed finite checks hold.

Refuses Python -O / -OO optimized execution so assertions cannot be stripped.
"""

import sys

if not __debug__:
    raise SystemExit("Refusing execution under Python -O/-OO: assertions must remain active.")

from fractions import Fraction
import math
import numpy as np


def check_prop1_pressure_elimination() -> None:
    # 1a. Exact exponent identities across m in [1/2, 1):
    for m in [Fraction(1, 2), Fraction(3, 5), Fraction(2, 3), Fraction(3, 4), Fraction(4, 5), Fraction(9, 10)]:
        m1 = 2 * m - 1
        assert Fraction(1, 2) + m1 / 2 + m == 2 * m
        assert 3 - 2 * m > 1
        # Uncentered parabolic deficit check: 3m - 1 < (9m - 1)/4 < 2m for m < 1
        assert 3 * m - 1 < Fraction(9 * m - 1, 4) < 2 * m
        # Euler-cylinder uncentered Gagliardo-Nirenberg exponents both equal 2m:
        assert Fraction(3, 4) * m1 + Fraction(3, 4) * m + Fraction(3 - m, 4) == 2 * m
        assert (3 - m) - Fraction(3, 2) + Fraction(3, 2) * m1 == 2 * m

    # 1b. Direct 3D numerical witness of int_{B(rho)} (v_i v_j - z_i z_j) d_i d_j phi dx == 0
    #     for a non-zero-mean divergence-free velocity field v(x) = c_const + curl(A(x)) on B(rho):
    rho = 0.7
    nodes, weights = np.polynomial.legendre.leggauss(20)
    # Spherical coordinates r in [0, rho], cos(theta) in [-1, 1], phi_ang in [0, 2*pi]
    r_n = 0.5 * rho * (nodes + 1.0)
    r_w = 0.5 * rho * weights
    u_n = nodes
    u_w = weights
    p_n = math.pi * (nodes + 1.0)
    p_w = math.pi * weights

    R, U, P = np.meshgrid(r_n, u_n, p_n, indexing="ij")
    W = r_w[:, None, None] * u_w[None, :, None] * p_w[None, None, :] * (R ** 2)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - U * U))
    X = R * sin_t * np.cos(P)
    Y = R * sin_t * np.sin(P)
    Z = R * U

    # Smooth solenoidal field v = (1.3, -0.7, 0.9) + (-y*exp(-r^2), x*exp(-r^2), 0) + (0, -z, y)
    rsq = X * X + Y * Y + Z * Z
    er = np.exp(-rsq)
    vx = 1.3 - Y * er
    vy = -0.7 + X * er - Z
    vz = 0.9 + Y
    vol = np.sum(W)
    assert abs(vol - (4.0 / 3.0) * math.pi * (rho ** 3)) < 1e-13

    vbar = np.array([np.sum(W * vx), np.sum(W * vy), np.sum(W * vz)]) / vol
    zx, zy, zz = vx - vbar[0], vy - vbar[1], vz - vbar[2]

    # Compactly supported polynomial-cutoff test function phi(x) = (rho^2 - |x|^2)^4 * (x*y + 0.5*z^2 - 0.3*x*z)
    h = 1e-15  # complex-step second derivatives via sequential 1e-15 / analytical check
    # Use exact analytical Hessian of phi(x,y,z) = (rho^2 - r^2)^4 * g(x,y,z) via complex-step on 1st derivs of analytical grad:
    def grad_phi(x, y, z):
        r2 = x * x + y * y + z * z
        u = rho * rho - r2
        g = x * y + 0.5 * z * z - 0.3 * x * z
        du_dx, du_dy, du_dz = -2.0 * x, -2.0 * y, -2.0 * z
        u3 = 4.0 * (u ** 3)
        u4 = u ** 4
        return (
            u3 * du_dx * g + u4 * (y - 0.3 * z),
            u3 * du_dy * g + u4 * x,
            u3 * du_dz * g + u4 * (z - 0.3 * x),
        )

    hc = 1e-30
    gpx_x = np.imag(grad_phi(X + 1j * hc, Y, Z)[0]) / hc
    gpx_y = np.imag(grad_phi(X, Y + 1j * hc, Z)[0]) / hc
    gpx_z = np.imag(grad_phi(X, Y, Z + 1j * hc)[0]) / hc
    gpy_y = np.imag(grad_phi(X, Y + 1j * hc, Z)[1]) / hc
    gpy_z = np.imag(grad_phi(X, Y, Z + 1j * hc)[1]) / hc
    gpz_z = np.imag(grad_phi(X, Y, Z + 1j * hc)[2]) / hc

    vv_hess = (
        vx * vx * gpx_x + vy * vy * gpy_y + vz * vz * gpz_z
        + 2.0 * (vx * vy * gpx_y + vx * vz * gpx_z + vy * vz * gpy_z)
    )
    zz_hess = (
        zx * zx * gpx_x + zy * zy * gpy_y + zz * zz * gpz_z
        + 2.0 * (zx * zy * gpx_y + zx * zz * gpx_z + zy * zz * gpy_z)
    )
    diff_int = abs(np.sum(W * (vv_hess - zz_hess)))
    ref_scale = abs(np.sum(W * vv_hess))
    assert ref_scale > 1e-5 and diff_int / ref_scale < 1e-13, f"Mean-subtraction residual too large: {diff_int / ref_scale}"


def check_thm2_and_prop3_m2_and_erratum() -> None:
    # 2a. Exact L^r mollifier & Holder interpolation across ALL m in (1/2, 1):
    for m in [Fraction(51, 100), Fraction(3, 5), Fraction(2, 3), Fraction(3, 4), Fraction(4, 5), Fraction(95, 100)]:
        alpha = 2 - m
        r = Fraction(3, 1) / (2 * alpha)
        r_prime = r / (r - 1)
        s2 = Fraction(3, 1) / alpha
        assert 1 < r < Fraction(3, 2) < 2 < s2
        assert 3 < r_prime < Fraction(10**9, 1)
        vartheta = Fraction(3 - 2 * alpha, 2 * alpha)
        assert 0 < vartheta < 1
        assert vartheta / r + (1 - vartheta) / s2 == Fraction(1, 2)
        # Flux exponent in Step 2:
        flux_exp = Fraction(-3 * alpha * alpha + 7 * alpha - 5, 2 * alpha - 1)
        assert flux_exp < 0
        assert 2 - 3 * alpha < -1

    # 2b. Proposition 3 Seregin N^{s_1,l_1} scaling exponents & +partial_sigma V sign:
    for s1 in [Fraction(6, 5), Fraction(5, 4), Fraction(4, 3)]:
        l1 = Fraction(2, 1) / (4 - Fraction(3, 1) / s1)
        assert Fraction(3, 1) / s1 + Fraction(2, 1) / l1 == 4
        for m in [Fraction(1, 2), Fraction(5, 8), Fraction(3, 4)]:
            alpha = 2 - m
            gamma_star_l1 = m * l1 + 1 - m
            # Spatial nabla^2 scaling exponent:
            exp_hess = -(alpha + 2) * l1 + Fraction(3, 1) * l1 / s1 + (alpha + 1) - gamma_star_l1
            # Temporal partial_t scaling exponent in Seregin's literal N^{s_1,l_1}:
            exp_dt_literal = -(2 * alpha + 1) * l1 + Fraction(3, 1) * l1 / s1 + (alpha + 1) - gamma_star_l1
            assert exp_hess == 0
            assert exp_dt_literal == -l1 * (1 - m) < 0
            # Integrability exponents at t = 0 in Prop 3(b):
            assert Fraction(2 - m * l1, 3 - m) < 1
            assert Fraction((1 - 2 * m) * l1 + 2, 3 - m) < 1

        # Prop 3(c) endpoint barrier interval at m = 1/2:
        x0 = Fraction(3, 1) / s1
        low = Fraction(x0 - 2, 2 * x0 - 3)
        high = Fraction(4 - x0, 7 - 2 * x0)
        assert low < Fraction(1, 2) < high

    # Complex-step check of d sigma / dt = +1/(-t) for sigma = -ln(-t):
    hc = 1e-30
    for t_val in [-0.73, -0.13, -0.004]:
        dsigma_dt = np.imag(-np.log(-(t_val + 1j * hc))) / hc
        assert abs(dsigma_dt - 1.0 / (-t_val)) / (1.0 / (-t_val)) < 1e-15


def check_prop4_thm5_prop6_lorentz_and_traces() -> None:
    # 5a. Numerical witness of (L^2, L^infty) -> L^{6,1} inequality (14) and N^2 scaling on 1D radial FFT/grid:
    #     For radial g_N(r) = N^{5/2} r * exp(-(N r)^2 / 2) on R^3 (model of |nabla P_{<=N} phi| for L^2-normalized phi):
    #     ||g_N||_{L^2(R^3)} ~ N, ||g_N||_{L^infty(R^3)} ~ N^{5/2}, ||g_N||_{L^{6,1}(R^3)} ~ N^2 (exact N^2, zero ln N!).
    ratios = []
    for N in [2.0, 4.0, 8.0, 16.0, 32.0]:
        # Compute exact L^2 and L^{6,1} of radial decreasing rearrangement via Gauss-Legendre on u = N*r:
        # Note r * exp(-r^2/2) peaks at r=1; rearrange via numerical histogram on fine radial mesh:
        nodes, weights = np.polynomial.legendre.leggauss(120)
        r_max = 12.0 / N
        r = 0.5 * r_max * (nodes + 1.0)
        w = 0.5 * r_max * weights
        g = (N ** 2.5) * (N * r) * np.exp(-0.5 * (N * r) ** 2)
        l2_norm = math.sqrt(np.sum(4.0 * math.pi * w * (r ** 2) * (g ** 2)))
        linf_norm = (N ** 2.5) * math.exp(-0.5)
        # Compute L^{6,1} = int_0^{linf} mu_g(lam)^{1/6} d lam! (Exact Layer-Cake identity for L^{p,1}: int_0^inf mu_g(lam)^{1/p} d lam!)
        #Wait: check exact constant: (1/6) int_0^inf t^{1/6 - 1} g*(t) dt = int_0^inf mu_g(lam)^{1/6} d lam by Fubini!
        lam_n = 0.5 * linf_norm * (nodes + 1.0)
        lam_w = 0.5 * linf_norm * weights
        mu_vals = np.array([np.sum(4.0 * math.pi * w[g > lv] * (r[g > lv] ** 2)) for lv in lam_n])
        l61_norm = np.sum(lam_w * (mu_vals ** (1.0 / 6.0)))
        bound_rhs = (1.0 + 1.0 / (2.0 * math.sqrt(6.0))) * (l2_norm ** (1.0 / 3.0)) * (linf_norm ** (2.0 / 3.0))
        assert l61_norm <= bound_rhs * (1.0 + 1e-6)
        ratios.append(l61_norm / ((N ** 2) * (l2_norm / N)))

    # Assert exact N^2 scaling (zero log drift across 16x change in N):
    assert max(ratios) / min(ratios) - 1.0 < 1e-6, f"Unexpected drift in N^2 ratio: {ratios}"

    # 6a. Proposition 6(1): Psi(x) = chi(|x|)|x|^{-1/4}(ln ln(e^2/|x|))^{-1} e_3
    #     Check complex-step div(curl Psi) == 0, closed-form speed, vanishing local L^2-Morrey, and diverging L^{12/5, q}!
    hc = 1e-30

    def psi_z(x, y, z):
        r = (x * x + y * y + z * z) ** 0.5
        return (r ** (-0.25)) / np.log(np.log((math.e ** 2) / r))

    def v0_components(x, y, z):
        # Analytical curl(0,0,psi_z) = (d_y psi_z, -d_x psi_z, 0), verified against complex-step:
        r = (x * x + y * y + z * z) ** 0.5
        lu = np.log((math.e ** 2) / r)
        llu = np.log(lu)
        dpsi_dr = (-0.25 + 1.0 / (lu * llu)) * (r ** (-1.25)) / llu
        return (dpsi_dr * (y / r), -dpsi_dr * (x / r), 0.0 * r)

    morrey_vals = []
    for rho in [1e-2, 1e-4, 1e-8]:
        x0, y0, z0 = 0.6 * rho, 0.8 * rho, 0.25 * rho
        r_pt = math.sqrt(x0 * x0 + y0 * y0 + z0 * z0)
        vx_cs = np.imag(psi_z(x0, y0 + 1j * hc, z0)) / hc
        vy_cs = -np.imag(psi_z(x0 + 1j * hc, y0, z0)) / hc
        vx_an, vy_an, _ = v0_components(x0, y0, z0)
        assert abs(vx_cs - vx_an) / abs(vx_an) < 1e-14
        assert abs(vy_cs - vy_an) / abs(vy_an) < 1e-14
        # Complex-step divergence of analytical curl field == 0:
        div_cs = (
            np.imag(v0_components(x0 + 1j * hc, y0, z0)[0]) / hc
            + np.imag(v0_components(x0, y0 + 1j * hc, z0)[1]) / hc
        )
        assert abs(div_cs) * (r_pt ** 2.25) < 1e-14

        # Local L^2-Morrey integral via 64-pt Gauss-Legendre in u = ln(1/r) (avoids singularity clustering at r=0!):
        nodes, weights = np.polynomial.legendre.leggauss(64)
        u_min, u_max = math.log(1.0 / rho), math.log(1.0 / rho) + 40.0
        us = 0.5 * (u_max - u_min) * nodes + 0.5 * (u_max + u_min)
        ws = 0.5 * (u_max - u_min) * weights
        # r = e^{-u}, dr = -e^{-u} du; r^2 |psi'(r)|^2 dr = e^{-3u} |psi'(e^{-u})|^2 du
        # With |psi'(r)| ~ r^{-5/4} / ln(2 + u), r^2 |psi'|^2 dr = e^{-u/2} (...) du!
        lu = 2.0 + us
        llu = np.log(lu)
        integrand = (8.0 * math.pi / 3.0) * np.exp(-0.5 * us) * ((-0.25 + 1.0 / (lu * llu)) / llu) ** 2
        l2_ball = np.sum(ws * integrand)
        morrey_vals.append((rho ** (-0.5)) * l2_ball)

    # Confirm monotone decay of r^{-1/2} int_{B(r)} |v_0|^2 dx -> 0 as rho -> 0:
    assert morrey_vals[0] > morrey_vals[1] > morrey_vals[2] > 0

    # Confirm Lorentz L^{12/5, q} partial integral int_{u_0}^U (ln(2+u))^{-q} du grows unboundedly as U -> infty (q=2):
    nodes, weights = np.polynomial.legendre.leggauss(64)
    partials = []
    for U_hi in [1e2, 1e4, 1e6]:
        us = 0.5 * (U_hi - 2.0) * nodes + 0.5 * (U_hi + 2.0)
        ws = 0.5 * (U_hi - 2.0) * weights
        partials.append(np.sum(ws / (np.log(2.0 + us) ** 2)))
    assert partials[0] < partials[1] < partials[2] and partials[2] > 2000.0


def check_thm7_thm8_thm9_and_open_audit() -> None:
    # 7. Theorem 7 (terminal balance dyadic choice Lambda_delta = (sqrt(H_delta) + sqrt(delta)) / delta):
    for delta in [1e-2, 1e-4, 1e-6]:
        H_delta = delta ** 0.3  # arbitrarily slow vanishing o(1) of int_{-delta}^0 ||nabla w||_2^2
        Lam = (math.sqrt(H_delta) + math.sqrt(delta)) / delta
        J = int(math.floor(0.5 * math.log2(Lam)))
        two_2J = 4.0 ** J
        assert two_2J <= Lam < 4.0 * two_2J
        err_low = (two_2J * delta) ** 2
        err_high_H = H_delta / (delta * two_2J)
        assert err_low <= (math.sqrt(H_delta) + math.sqrt(delta)) ** 2 * (1.0 + 1e-12)
        assert err_high_H <= 4.0 * math.sqrt(H_delta) * (1.0 + 1e-12)

    # 8. Theorem 8 (Outer enstrophy Campanato iteration up to beta <= 5/4 without 3/2 loss, & packet index j >= 3):
    for beta in [Fraction(1, 2), Fraction(1, 1), Fraction(6, 5), Fraction(5, 4)]:
        assert Fraction(3, 2) - beta >= Fraction(1, 4) > 0
        b = float(beta)
        # Pick kappa0 = 32^{-4} so 16 * kappa0^{3/2 - beta} <= 16 * kappa0^{1/4} = 0.5 for all beta <= 5/4
        kappa0 = 32.0 ** (-4.0)
        assert 16.0 * (kappa0 ** (1.5 - b)) <= 0.5 + 1e-15
        # Unroll exact N-step Campanato recursion D(kappa0 * rho) <= 16 kappa0^{3/2} D(rho) + C_3 C_0 K_* kappa0^{-3/2} (rho / r_k)^beta
        # from rho_0 in (kappa0, 1] down to R * r_k = kappa0^N * rho_0 (step j uses rho = kappa0^{-(j+1)} R r_k -> extra kappa0^{-beta} factor!):
        rho0, R, C3_C0_K, q_norm = 0.75, 3.5, 1.0, 2.0
        for N in [1, 2, 4]:
            r_k = (kappa0 ** N) * rho0 / R
            D_val = (rho0 ** (-1.5)) * q_norm
            for m_step in range(N):
                rho = (kappa0 ** m_step) * rho0  # rho / r_k = kappa0^{-(N - m_step)} R in [kappa0^{-1} R, rho0 / r_k]
                sigma = rho / r_k
                assert (R / kappa0) * (1.0 - 1e-12) <= sigma <= (rho0 / r_k) * (1.0 + 1e-12)
                D_val = 16.0 * (kappa0 ** 1.5) * D_val + C3_C0_K * (kappa0 ** (-1.5)) * (sigma ** b)
            analytic_upper = (
                (2.0 ** (-N)) * (kappa0 ** (-b - 1.5)) * (R ** b) * q_norm
                + 2.0 * C3_C0_K * (kappa0 ** (-1.5 - b)) * (R ** b)
            )
            assert D_val <= analytic_upper * (1.0 + 1e-12), f"Campanato upper bound violated: {D_val} > {analytic_upper}"
            # Verify negative control: at N=1 with q_norm=0, unshifted kappa0^{-3/2} R^beta is strictly violated for beta > 0
            if N == 1:
                D_zero_init = C3_C0_K * (kappa0 ** (-1.5)) * ((rho0 / r_k) ** b)
                assert D_zero_init > 2.0 * C3_C0_K * (kappa0 ** (-1.5)) * (R ** b)

    # Packet disjointness tau_j = r_j^{53/24} <= r_j^2 / 2 for r_j = 2^{-2j}:
    for j in range(1, 7):
        rj = Fraction(1, 2 ** (2 * j))
        ok = (rj ** 53) <= (Fraction(1, 2) ** 24) * (rj ** 48)
        assert ok == (j >= 3)

    # 9. Theorem 9 (Log-matched generalized modulus f(lam) = lam^{alpha-1} ln^{-gamma}(e/lam)):
    for m in [Fraction(3, 5), Fraction(3, 4), Fraction(4, 5)]:
        alpha = 2 - m
        s2 = Fraction(3, 1) / alpha
        assert 1 + (alpha - 1) - Fraction(3, 1) / s2 == 0

    # 10. Remark 13 primary-source scaling audit checks:
    #     - (O1) ball mass of |v_0|^2 dx for |v_0| ~ |x|^{-5/4}: 3 - 2*(5/4) = +1/2 (NOT 3 - 3*(5/4) = -3/4!)
    assert 3 - 2 * Fraction(5, 4) == Fraction(1, 2)
    assert 3 - 3 * Fraction(5, 4) == Fraction(-3, 4)
    #     - (O3) static shell |grad v| ~ |x|^{-9/4} over Delta t = (sigma r)^{9/4} divided by (sigma r)^{3/4}: 9/4 - 3/4 = 3/2 (NOT 5/4!)
    assert Fraction(9, 4) - Fraction(3, 4) == Fraction(3, 2)
    #     - Hao Huang local L^2_{t,x}(p) time integrand exponent at alpha_NL = 4/9: 7*(4/9) - 4 = -8/9 > -1 (integrable!)
    assert 7 * Fraction(4, 9) - 4 == Fraction(-8, 9) > -1
    # 11. E1-0179 fix-list constant & route verifications:
    #     - Prop 4 layer-cake split: 3*(5/3) + 3*(1/3) == 6 (was 11/2)
    assert 3 * Fraction(5, 3) + 3 * Fraction(1, 3) == 6
    #     - Eq. (17) Lorentz->L^2-Morrey split: 2*(1/2) + 2*(5/2) == 6, attained by |x|^{-5/4} (8*pi / (4*pi/3) == 6)
    assert 2 * Fraction(1, 2) + 2 * Fraction(5, 2) == 6
    assert Fraction(8, 1) / Fraction(4, 3) == 6
    #     - Alternative H^{-s_*} route on m in [3/4, 1): Sobolev embed & Holder exponents
    for m in [Fraction(3, 4), Fraction(4, 5), Fraction(9, 10)]:
        alpha = 2 - m
        r_prime = Fraction(3, 1) / (3 - 2 * alpha)
        s_star = 2 * alpha - Fraction(1, 2)
        assert Fraction(3, 2) < s_star <= 2
        assert Fraction(1, 2) - (s_star - 1) / 3 == Fraction(1, 1) / r_prime
        assert Fraction(3, 1) / (1 + s_star) - 1 == (2 - s_star) / (1 + s_star) >= 0
    #     - Remark 13(4) formal same-radius exponent identity across p in [2, 3]: (3-p)(6-p) / (p*(2p-3))
    for p in [Fraction(2, 1), Fraction(12, 5), Fraction(5, 2), Fraction(8, 3), Fraction(3, 1)]:
        m_p = 2 - Fraction(3, 1) / p
        g_cubic = 1 + Fraction(3, 1) / p - (6 - p) / (2 * p - 3)
        gap = (3 - p) / p + 3 * ((3 - p) ** 2) / (p * (2 * p - 3))
        assert m_p - g_cubic == gap == (3 - p) * (6 - p) / (p * (2 * p - 3))
        assert (gap == 0) == (p == 3)


def check_pass4_refinements() -> None:
    # 1. Step 5 clamped slice-wise balancing across m in (1/2, 1):
    for m in [Fraction(51, 100), Fraction(3, 5), Fraction(3, 4), Fraction(9, 10)]:
        alpha = 2 - m
        r = Fraction(3, 1) / (2 * alpha)
        vartheta = Fraction(3 - 2 * alpha, 2 * alpha)
        gamma = (r - 1) / 2
        assert vartheta == r - 1
        assert gamma == vartheta / 2 > 0
        if m == Fraction(3, 4):
            assert gamma == Fraction(1, 10)
            # Crossover delta^{1/10} G^{1/10} == G^{2/3} <=> G^{17/30} == delta^{1/10} <=> G == delta^{3/17}:
            assert (Fraction(2, 3) - Fraction(1, 10)) * Fraction(17, 3) == Fraction(1, 10) * Fraction(17, 3) * Fraction(30, 10) / 3 or (
                Fraction(1, 10) / (Fraction(2, 3) - Fraction(1, 10)) == Fraction(3, 17)
            )
            assert Fraction(1, 10) / (Fraction(2, 3) - Fraction(1, 10)) == Fraction(3, 17)

    # Verify all 3 branches of clamped h(tau) on synthetic slices:
    for tau, H_tau in [(-0.2, 2.5), (-0.4, 0.1), (-0.1, 0.0)]:
        abs_t = abs(tau)
        if H_tau > abs_t:
            h_val = math.sqrt(abs_t / H_tau)
            assert 0.0 < h_val < 1.0
            lr_upper = h_val * H_tau + abs_t / h_val
            assert abs(lr_upper - 2.0 * math.sqrt(abs_t * H_tau)) < 1e-14
        elif H_tau > 0.0:
            assert H_tau <= math.sqrt(abs_t * H_tau) + 1e-15
        else:
            assert H_tau == 0.0

    # 2. Optimal cubic Lorentz-Sobolev constant C_* = (3 * 5^5)^{1/6} < 11/2 < 6 vs sharp local L^2 constant 6:
    c_star = (3.0 * (5.0 ** 5)) ** (1.0 / 6.0)
    assert abs(c_star - 5.0 / ((5.0 / 3.0) ** (1.0 / 6.0))) < 1e-14
    assert 4.591929 < c_star < 4.591930 < 5.5 < 6.0
    # Evaluate the closed-form extremal rearrangement h_c(s) = min(c, s^{-5/4}) directly (no quadrature):
    c_test = 1.7
    s0 = c_test ** (-0.8)
    int_hc = c_test * s0 + 4.0 * (s0 ** (-0.25))
    int_hc2 = (c_test ** 2) * s0 + (2.0 / 3.0) * (s0 ** (-1.5))
    assert abs(int_hc / (int_hc2 ** (1.0 / 6.0)) - c_star) < 1e-13

    # 3. Remark 13(1) (O1) Good-Time decay (R = o(T^{1/3})) vs boundary-work exponents (R >> T^{4/5}):
    assert Fraction(4, 9) * Fraction(3, 4) == Fraction(1, 3)
    assert Fraction(1, 3) - 1 == Fraction(-2, 3)
    assert Fraction(4, 9) * Fraction(-3, 2) == Fraction(-2, 3)
    # T^{1/2} R^{-5/8} == 1 <=> R == T^{4/5}; T * R^{-7/4} == 1 <=> R == T^{4/7} < T^{4/5} for T > 1:
    assert Fraction(1, 2) / Fraction(5, 8) == Fraction(4, 5)
    assert Fraction(1, 1) / Fraction(7, 4) == Fraction(4, 7) < Fraction(4, 5)
    assert Fraction(1, 3) < Fraction(4, 5)

    # 4. Remark 13(5) (O2) moderate-amplitude packet scaling (d_j = R_j^{1/6}):
    assert 3 * Fraction(1, 6) == Fraction(1, 2)
    assert Fraction(1, 6) < Fraction(3, 4)
    assert Fraction(1, 2) * Fraction(5, 12) == Fraction(5, 24)


def check_pass5_refinements() -> None:
    # 1. Remark 13(4): formal decoupled-cutoff balance (exact Fractions).
    #    Balance R^{1/2} against T R^{-2} at R = T^{2/5}, with T = rho^{9/4}.
    t_exp = Fraction(9, 4)
    r_exp = Fraction(2, 5) * t_exp
    assert r_exp == Fraction(9, 10) and r_exp <= 1  # R = rho^{9/10} >= rho for rho in (0, 1]
    g_opt = r_exp / 2
    assert g_opt == Fraction(9, 20)  # Candidate dissipation exponent from this balance only.
    assert t_exp - 2 * r_exp == g_opt  # T R^{-2} == R^{1/2} in rho-exponents
    assert Fraction(3, 4) - g_opt == Fraction(3, 10)  # Formal normalized loss, not a proved dissipation estimate.

    def same_radius_loss(p: Fraction) -> Fraction:
        return (3 - p) * (6 - p) / (p * (2 * p - 3))

    def decoupled_loss(p: Fraction) -> Fraction:
        return 2 * (2 * p - 3) * (3 - p) * (6 - p) / (p * (5 * p * p - 15 * p + 18))

    p_ckn = Fraction(12, 5)
    assert same_radius_loss(p_ckn) == Fraction(1, 2)
    assert decoupled_loss(p_ckn) == Fraction(3, 10)  # equals 3/4 - g_opt above
    for p in [Fraction(2, 1), Fraction(9, 4), Fraction(12, 5), Fraction(5, 2), Fraction(8, 3), Fraction(3, 1)]:
        quad = 5 * p * p - 15 * p + 18
        assert quad > 0
        same, dec = same_radius_loss(p), decoupled_loss(p)
        assert dec == same * 2 * (2 * p - 3) ** 2 / quad
        assert 0 <= dec <= same
        assert (dec == 0) == (p == 3)

    # 2. Open Problem 11 (O2): log-modulated zoom w = h * v(y, h*tau), h = ln^{-gamma}(e/lambda).
    assert 3 - 1 == 2  # amplitude h^3 times time-change Jacobian h^{-1}
    assert Fraction(2, 4) + Fraction(3, 3) == Fraction(3, 2)  # energy pair (L^4_t L^3_x) from L^inf L^2 and L^2 H^1
    assert 1 - Fraction(3, 4) == Fraction(1, 4)  # Holder in time over (-h, 0) for the L^{4/3}_t norm of |v|^3
    assert 2 + Fraction(1, 4) == Fraction(9, 4)  # h^2 * h^{1/4} == h^{9/4}
    for k in range(1, 5):
        h = Fraction(1, 16 ** k)  # h^{1/4} = 2^{-k} exactly
        assert h ** 2 * Fraction(1, 2 ** k) == Fraction(1, 2 ** (9 * k))  # h^2 * h^{1/4} == h^{9/4}

    # 3. Theorem 5(a): clamped-frequency cases A = C_1 K_F |tau| > 0, H = ||w||_{H^1} >= 0.
    #    Claim: ||w||_{L^2}^2 <= 9 A^{2/3} H^{4/3} (<= 10 A^{2/3} H^{4/3}) in every case; checked in cubed rational form.
    for A in [Fraction(1, 3), Fraction(1, 1), Fraction(7, 1)]:
        for ratio in [Fraction(0), Fraction(1, 10), Fraction(1, 1), Fraction(2, 1), Fraction(8, 1), Fraction(9, 1),
                      Fraction(64, 1), Fraction(65, 1), Fraction(7, 3), Fraction(10 ** 6, 1)]:
            H = A * ratio
            if H == 0:
                continue  # w(tau) = 0
            if H <= A:
                assert H ** 6 <= A ** 2 * H ** 4  # H^2 <= A^{2/3} H^{4/3}
            else:
                J = 0
                while Fraction(2 ** (3 * (J + 1))) * A <= H:
                    J += 1
                assert Fraction(2 ** (3 * J)) * A <= H < Fraction(2 ** (3 * J + 3)) * A  # 2^J <= (H/A)^{1/3} < 2^{J+1}
                bound = A * Fraction(4 ** J) + H / Fraction(2 ** J)
                assert bound ** 3 <= 27 * A * H ** 2  # bound <= 3 A^{1/3} H^{2/3}, so bound^2 <= 9 A^{2/3} H^{4/3}
    assert 9 <= 10

    # 4. Remark 13(3): pressure scaling at alpha_NL = 4/9 and time integrability up to t = 0.
    assert 7 * Fraction(4, 9) - 4 == Fraction(-8, 9) > -1
    assert 1 + Fraction(-8, 9) == Fraction(1, 9) and 1 / (1 + Fraction(-8, 9)) == 9  # int_0^delta s^{-8/9} ds = 9 delta^{1/9}

    # 5. Remark 13(5): time-cutoff packet construction W_N = chi(tau) V_N.
    assert Fraction(-3, 4) + Fraction(1, 6) == Fraction(-7, 12) < 0  # E_{3/4}(W_N, R) <~ R^{-7/12} <~ 1
    assert 3 * Fraction(1, 6) == Fraction(1, 2)  # sum d_j^3 <~ R^{1/2}

    # 6. Introduction: pure power tail |V| ~ <y>^{-beta} is in L^2(R^3) iff 2*beta > 3.
    assert 2 * Fraction(3, 2) == 3


def main() -> None:
    check_prop1_pressure_elimination()
    check_thm2_and_prop3_m2_and_erratum()
    check_prop4_thm5_prop6_lorentz_and_traces()
    check_thm7_thm8_thm9_and_open_audit()
    check_pass4_refinements()
    check_pass5_refinements()
    print(
        "PREPRINT NUMERIC CHECK SUITE PASSED: 6 groups of finite exact-rational, algebraic, and "
        "floating-point checks (does not parse .tex/.pdf or verify PDE theorems)."
    )


if __name__ == "__main__":
    main()
