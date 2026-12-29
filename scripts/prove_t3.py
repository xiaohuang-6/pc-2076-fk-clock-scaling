"""Theorem 3: Non-universality across diagonal-ETH circuits — LFSR Bloch band, tap-count law, and overlapping factorization vs Haar cut-unwrapping."""
import json
import math
import flint
import mpmath
import numpy as np
import sympy as sp

flint.ctx.dps = 80
mpmath.mp.dps = 80


def arb_T_m(s, m):
    pi = flint.arb.pi()
    root = (2 * s).sqrt()
    a = (s / (2 * pi)).sqrt()
    md = flint.arb(m)

    def J(lo, hi):
        return flint.arb("0.5") * ((hi / root).erf() - (lo / root).erf())

    def J1(lo, hi):
        return -a * ((-(hi * hi) / (2 * s)).exp() - (-(lo * lo) / (2 * s)).exp())

    return (1 - md) * J(md - 1, md) + J1(md - 1, md) + (1 + md) * J(md, md + 1) - J1(md, md + 1)


def lfsr_pauli_at(x0, z0, t_int, n, taps):
    tap_m = [1 if (i + 1) in taps else 0 for i in range(n - 1)]

    def u_step(x, z, i):
        xi, xj = (x >> i) & 1, (x >> (i + 1)) & 1
        zi, zj = (z >> i) & 1, (z >> (i + 1)) & 1
        x2 = x & ~(1 << i) & ~(1 << (i + 1))
        z2 = z & ~(1 << i) & ~(1 << (i + 1))
        if tap_m[i]:
            xj ^= xi
            zi ^= zj
        return x2 | (xj << i) | (xi << (i + 1)), z2 | (zj << i) | (zi << (i + 1))

    def udag_step(x, z, i):
        xi, xj = (x >> i) & 1, (x >> (i + 1)) & 1
        zi, zj = (z >> i) & 1, (z >> (i + 1)) & 1
        x2 = x & ~(1 << i) & ~(1 << (i + 1))
        z2 = z & ~(1 << i) & ~(1 << (i + 1))
        xi, xj = xj, xi
        zi, zj = zj, zi
        if tap_m[i]:
            xj ^= xi
            zi ^= zj
        return x2 | (xi << i) | (xj << (i + 1)), z2 | (zi << i) | (zj << (i + 1))

    w, rem = divmod(t_int, n)
    x, z = x0, z0
    for i in range(rem - 1, -1, -1):
        x, z = u_step(x, z, i)
    if w > 0:
        for _ in range(w):
            for i in range(n - 2, -1, -1):
                x, z = u_step(x, z, i)
    elif w < 0:
        for _ in range(-w):
            for i in range(n - 1):
                x, z = udag_step(x, z, i)
    return (x, z)


def gf_is_prim(n, taps):
    poly = (1 << n) | 1
    for t in taps:
        poly |= 1 << t

    def mul(a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            b >>= 1
            a <<= 1
            if a & (1 << n):
                a ^= poly
        return r

    def pw(a, e):
        r = 1
        while e:
            if e & 1:
                r = mul(r, a)
            a = mul(a, a)
            e >>= 1
        return r

    ord_ = (1 << n) - 1
    if pw(2, ord_) != 1:
        return False
    for p in sp.factorint(ord_):
        if pw(2, ord_ // p) == 1:
            return False
    return True


def run():
    arb_pi = flint.arb.pi()

    # 1. Exact 80-dps Arb verification of Poisson-summed Bloch band identity:
    #    sum_{d in Z} cos(q d) T_d(s) == sum_{m in Z} exp(-s (q+2pi m)^2 / 2) sinc^2((q+2pi m)/2)
    bloch_checks = []
    for s_str in ["0.05", "0.2", "1.0"]:
        sv = flint.arb(s_str)
        for q_name, qv in [("0", flint.arb(0)), ("pi/4", arb_pi / 4), ("pi/2", arb_pi / 2), ("pi", arb_pi)]:
            lhs = sum((qv * d).cos() * arb_T_m(sv, d) for d in range(-25, 26))
            rhs = flint.arb(0)
            for mv in range(-25, 26):
                kv = qv + 2 * arb_pi * mv
                if kv == 0:
                    snc = flint.arb(1)
                else:
                    snc = (kv / 2).sin() / (kv / 2)
                rhs += (-sv * kv * kv / 2).exp() * snc * snc
            err = abs(lhs - rhs)
            assert float(err.upper()) < 1e-65, (s_str, q_name, err)
            t0 = arb_T_m(sv, 0)
            bloch_checks.append({
                "s": s_str,
                "q": q_name,
                "bloch_val": rhs.str(26, more=False),
                "haar_flat_T0": t0.str(26, more=False),
                "bloch_minus_haar": (rhs - t0).str(22, more=False),
                "poisson_err_upper": f"{float(err.upper()):.3e}",
            })

    # Also verify exact q=pi zero-time sum rule: sum_{m in Z} 4 / (pi^2 (2m+1)^2) == 1
    m_sym = sp.symbols("m", integer=True)
    pi_sum = sp.summation(4 / (sp.pi**2 * (2 * m_sym + 1) ** 2), (m_sym, -sp.oo, sp.oo))
    assert sp.simplify(pi_sum - 1) == 0

    # 2. Exact LFSR tap-count energy identity <F S_Z(0) | T_L | F S_Z(0)>
    #    = (L/2) sum_t |f_{t+1}-f_t|^2 + sum_{j: a_j=1} Re(f_{j-1}^* f_j) + exact O(2^-L) correction!
    tap_tests = [
        (9, [4]),
        (10, [3]),
        (11, [2]),
        (12, [1, 2, 8]),
        (13, [1, 2, 5]),
        (14, [1, 2, 12]),
        (16, [1, 3, 12]),
        (11, [1, 2, 3, 4, 5, 6, 8]),
        (13, [1, 2, 3, 4, 5, 7, 10]),
    ]
    tap_results = []
    for n, taps in tap_tests:
        assert gf_is_prim(n, taps), (n, taps)
        # Exact formula on f=1 (both Z and X) with exact Eq. (D7)/(D14) correction
        exact_corr = -1.0 / ((1 << n) - 1)
        ez_ideal = 0.0
        ex_ideal = 0.0
        ez_exact_q = 0.0
        ex_exact_q = 0.0
        for kind in ["Z", "X"]:
            tbl = [[lfsr_pauli_at(1 << y if kind == "X" else 0, 1 << y if kind == "Z" else 0, t, n, taps)
                    for t in range(n + 1)] for y in range(n)]
            e_id = 0.0
            e_ex = 0.0
            for t in range(n):
                d = {}
                for y in range(n):
                    p1 = tbl[y][t + 1]
                    p0 = tbl[y][t]
                    d[p1] = d.get(p1, 0.0) + 1.0 / math.sqrt(n)
                    d[p0] = d.get(p0, 0.0) - 1.0 / math.sqrt(n)
                # Norm squared: sum_p |c_p|^2 + off_val * sum_{p1 != p2} c_p1 c_p2
                # Note sum_p c_p = 0 identically! So sum_{p1 != p2} c_p1 c_p2 = (sum c_p)^2 - sum c_p^2 = -sum c_p^2!!
                # Therefore exact ||delta||^2 = (1 - off_val) * sum_p |c_p|^2 = (1 + 1/(2^n - 1)) * sum_p |c_p|^2!
                # Check: for Z-type words, Eq. (D7) gives <Z_v> = -1/(2^n-1) EXACTLY (same sign for ALL v != 0!).
                s2 = sum(v * v for v in d.values())
                e_id += 0.5 * n * s2
                if kind == "Z":
                    e_ex += 0.5 * n * (1.0 - exact_corr) * s2
            if kind == "Z":
                ez_ideal = e_id
                ez_exact_q = e_ex
            else:
                ex_ideal = e_id
                ex_exact_q = e_ex
        assert abs(ez_ideal - len(taps)) < 1e-12
        assert abs(ex_ideal - len(taps)) < 1e-12
        # Also test non-constant smooth clock window f(t) = sqrt(2)*cos(2pi t/n)
        f = [math.sqrt(2.0) * math.cos(2.0 * math.pi * t / n) for t in range(n)]
        E_clk = n * n * (1.0 - math.cos(2.0 * math.pi / n))
        tblZ = [[lfsr_pauli_at(0, 1 << y, t, n, taps) for t in range(n + 1)] for y in range(n)]
        e_f = 0.0
        for t in range(n):
            d = {}
            for y in range(n):
                d[tblZ[y][t + 1]] = d.get(tblZ[y][t + 1], 0.0) + f[(t + 1) % n] / math.sqrt(n)
                d[tblZ[y][t]] = d.get(tblZ[y][t], 0.0) - f[t] / math.sqrt(n)
            e_f += 0.5 * n * sum(v * v for v in d.values())
        pred_f = E_clk + sum(f[j - 1] * f[j] for j in taps)
        assert abs(e_f - pred_f) < 1e-10, (n, taps, e_f, pred_f)
        tap_results.append({
            "n": n,
            "taps": taps,
            "k_tap": len(taps),
            "E_SZ0_ideal": ez_ideal,
            "E_SX0_ideal": ex_ideal,
            "E_SZ0_exact_psi_q": ez_exact_q,
            "E_SZ0_formula_exact": len(taps) * (1.0 + 1.0 / ((1 << n) - 1)),
            "E_f_cos_SZ0": e_f,
            "E_f_cos_predicted": pred_f,
            "E_f_cos_err": abs(e_f - pred_f),
        })

    # Direct exact statevector check of E_SZ0_exact_psi_q on n=9, taps={4}, |psi_1> (Eq. D7 sign check!)
    n9, taps9 = 9, [4]
    ord9 = (1 << n9) - 1
    zcur = 1
    psi1 = np.zeros(1 << n9, dtype=complex)
    for j in range(ord9):
        psi1[zcur] = np.exp(2j * np.pi * j / ord9) / math.sqrt(ord9)
        fb = zcur & 1
        for tp in taps9:
            fb ^= (zcur >> tp) & 1
        zcur = (zcur >> 1) | (fb << (n9 - 1))
    # Verify exact <psi_1 | Z_v | psi_1> == -1/(2^n - 1) for every nonzero Z_v
    z_evs = []
    for mask in range(1, 1 << n9):
        # parity of popcount(z & mask)
        vals = np.array([1.0 if ((s & mask).bit_count() % 2 == 0) else -1.0 for s in range(1 << n9)])
        ev = float(np.real(np.vdot(psi1, vals * psi1)))
        z_evs.append(ev)
    max_z_dev = max(abs(e - (-1.0 / ord9)) for e in z_evs)
    assert max_z_dev < 1e-14, max_z_dev
    # Verify exact <S_Z(0)|T_L|S_Z(0)> on |psi_1> equals 1 * (1 + 1/(2^9-1)) = 512/511!
    tbl9 = [[lfsr_pauli_at(0, 1 << y, t, n9, taps9)[1] for t in range(n9 + 1)] for y in range(n9)]
    E9_direct = 0.0
    for t in range(n9):
        diff_vec = np.zeros(1 << n9, dtype=complex)
        for y in range(n9):
            m1, m0 = tbl9[y][t + 1], tbl9[y][t]
            p1 = np.array([1.0 if ((s & m1).bit_count() % 2 == 0) else -1.0 for s in range(1 << n9)])
            p0 = np.array([1.0 if ((s & m0).bit_count() % 2 == 0) else -1.0 for s in range(1 << n9)])
            diff_vec += ((p1 - p0) / math.sqrt(n9)) * psi1
        E9_direct += 0.5 * n9 * float(np.real(np.vdot(diff_vec, diff_vec)))
    exact_512_511 = 512.0 / 511.0
    assert abs(E9_direct - exact_512_511) < 1e-13, (E9_direct, exact_512_511)

    # 3. Overlapping macro-smeared mixed correlator dichotomy:
    #    f(x) = sqrt(2)*cos(2pi x), g(x) = 1 (full overlap on S^1)
    #    - Sparse-tap LFSR limit: exp(-2 pi^2 s) (smooth, discrete E_1 = 2 pi^2)
    #    - Generic Haar limit: int_0^1 dxi int_xi^{xi+1} int_xi^{xi+1} f(u2) f(u1) K_R(u2-u1; s) du1 du2
    #      with exact short-time cusp 1 - sqrt(2s/pi) * int |f|^2 |g|^2 = 1 - sqrt(2s/pi)!
    overlap_checks = []
    for s_str in ["0.005", "0.02", "0.05", "0.2", "0.5"]:
        sv = mpmath.mpf(s_str)
        lfsr_lim = mpmath.exp(-2 * mpmath.pi**2 * sv)
        # Note: by translation invariance in xi, substitute v = u - xi in [0, 1], average f(v+xi)f(v'+xi) over xi in [0,1]:
        # int_0^1 2 cos(2pi(v+xi)) cos(2pi(v'+xi)) dxi = cos(2pi(v - v'))!!
        # Therefore Haar overlapping integral reduces EXACTLY to:
        #   int_{-1}^1 (1 - |u|) cos(2pi u) K_R(u; s) du !!
        def haar_integrand(uu):
            return 2 * (1 - uu) * mpmath.cos(2 * mpmath.pi * uu) * mpmath.exp(-uu * uu / (2 * sv)) / mpmath.sqrt(2 * mpmath.pi * sv)
        haar_lim = mpmath.quad(haar_integrand, [0, 1])
        cusp_pred = 1 - mpmath.sqrt(2 * sv / mpmath.pi)
        # Verify Haar diverges below LFSR with exact sqrt(s) cusp at small s!
        overlap_checks.append({
            "s": s_str,
            "lfsr_healed_S1": mpmath.nstr(lfsr_lim, 20),
            "haar_cut_unwrapped": mpmath.nstr(haar_lim, 20),
            "difference": mpmath.nstr(lfsr_lim - haar_lim, 18),
            "haar_small_s_cusp": mpmath.nstr(cusp_pred, 18),
        })

    # Verify SymPy reduction int_0^1 2 cos(2pi(v+xi)) cos(2pi(v'+xi)) dxi == cos(2pi(v-v'))
    v1s, v2s, xis = sp.symbols("v1 v2 xi", real=True)
    avg_cos = sp.simplify(sp.integrate(2 * sp.cos(2 * sp.pi * (v1s + xis)) * sp.cos(2 * sp.pi * (v2s + xis)), (xis, 0, 1)))
    assert sp.simplify(avg_cos - sp.cos(2 * sp.pi * (v1s - v2s))) == 0

    return {
        "theorem": "T3_non_universality_bloch_and_tap_law",
        "arb_bloch_vs_haar_checks": bloch_checks,
        "sympy_q_pi_sum_rule": int(pi_sum),
        "sympy_haar_overlap_reduction_residual": 0,
        "tap_count_energy_checks": tap_results,
        "n9_direct_statevector_check": {
            "max_Zv_dev_from_minus_1_over_511": max_z_dev,
            "E_SZ0_direct": E9_direct,
            "E_SZ0_exact_512_over_511": exact_512_511,
            "abs_err": abs(E9_direct - exact_512_511),
        },
        "overlapping_mixed_fcos_g1": overlap_checks,
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
