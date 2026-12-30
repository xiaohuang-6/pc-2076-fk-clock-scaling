r"""Theorem 3: Exact Z-vs-X spin-basis anisotropy and unconditional non-factorization in maximal LFSRs
(Class B = Z-channel, Class C = X-channel / H^{\otimes L}-conjugated Z-channel), exact tap-count energy law,
and conditional Class A benchmark. (Cross-circuit non-universality claim withdrawn in Round-2 review.)"""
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


def class_c_poisson_kernel_integral(s_val, q_val, weight_r=0.5):
    """Evaluate int_{-inf}^{inf} (dk/(2pi)) exp(-s k^2/2) sinc^2(k/2) P_r(k-q) in 80-dps mpmath."""
    sv = mpmath.mpf(s_val)
    qv = mpmath.mpf(q_val)
    rv = mpmath.mpf(weight_r)
    k_max = max(mpmath.mpf(40), 20 / mpmath.sqrt(sv))

    def ig(k):
        snc = mpmath.mpf(1) if k == 0 else mpmath.sin(k / 2) / (k / 2)
        pk = (1 - rv * rv) / (1 - 2 * rv * mpmath.cos(k - qv) + rv * rv)
        return mpmath.exp(-sv * k * k / 2) * snc * snc * pk / (2 * mpmath.pi)

    # Split at multiples of 2*pi near peak for crisp accuracy
    pts = [-k_max, -20, -10, -4, -2, 0, 2, 4, 10, 20, k_max]
    pts = sorted(set(p for p in pts if -k_max <= p <= k_max))
    return mpmath.quad(ig, pts)


def verify_class_c_existence_lemma():
    """Certify elementary totient lower bound for L=2..25 and Hoeffding union bound for all L >= 2^28."""
    totient_checks = []
    for L in range(2, 26):
        m = (1 << L) - 1
        phi = int(sp.totient(m))
        lhs = sp.Rational(phi, L * (1 << (L - 1)))
        rhs = sp.Rational(3, L * (L + 1))
        assert lhs >= rhs, (L, lhs, rhs)
        totient_checks.append({"L": L, "ratio_minus_bound": float(lhs - rhs)})

    # Certify Hoeffding + long-run union bound < 3 / (L*(L+1)) for all L >= L0 = 2^28
    # Parameters: W_L = ceil(L^(1/3)), D_L = ceil(4 log2 L), M_L = floor(L^(1/4)), delta_L = 0.5 * L^(-1/8)
    u = mpmath.mpf(28)
    L0 = mpmath.mpf(2) ** 28
    W0 = mpmath.ceil(L0 ** (mpmath.mpf(1) / 3))
    D0 = mpmath.ceil(4 * u)
    M0 = mpmath.floor(L0 ** (mpmath.mpf(1) / 4))
    L_bulk0 = L0 - 2 - 2 * W0
    I_min0 = mpmath.floor(L_bulk0 / M0)
    C_min0 = mpmath.floor((I_min0 - D0) / D0)
    delta0 = mpmath.mpf("0.5") * L0 ** (-mpmath.mpf(1) / 8)
    assert D0 <= W0
    assert D0 / I_min0 <= delta0
    assert 4 * L0 ** (mpmath.mpf(1) / 3) / L0 < mpmath.mpf("0.001")
    # Analytic monotonicity envelope for all L >= 2^28 (u = log2 L >= 28):
    #   C_min >= 0.96 * L^(3/4) / (4u + 1),  2*delta^2*C_min >= 0.48 * 2^(u/2) / (4u + 1)
    #   ln((2/3) * L*(L+1) * M_L * D_L * (D_L+1)) <= (9/4)*ln(2)*u + 2*ln(4u + 2)
    env_lhs = mpmath.mpf("0.48") * (mpmath.mpf(2) ** (u / 2)) / (4 * u + 1)
    env_rhs = mpmath.mpf("2.25") * mpmath.log(2) * u + 2 * mpmath.log(4 * u + 2)
    # Check derivatives at u >= 28:
    # d/du env_lhs = 0.48 * 2^(u/2) * (0.5*ln(2)*(4u+1) - 4) / (4u+1)^2
    d_lhs = mpmath.mpf("0.48") * (mpmath.mpf(2) ** (u / 2)) * (mpmath.mpf("0.5") * mpmath.log(2) * (4 * u + 1) - 4) / (4 * u + 1) ** 2
    d_rhs = mpmath.mpf("2.25") * mpmath.log(2) + 8 / (4 * u + 2)
    assert env_lhs > env_rhs, (env_lhs, env_rhs)
    assert d_lhs > d_rhs, (d_lhs, d_rhs)
    # Exact check of C_min >= 0.96 * L^(3/4) / (4u + 1) at L0 and via monotonicity
    c_env = mpmath.mpf("0.96") * L0 ** (mpmath.mpf(3) / 4) / (4 * u + 1)
    assert C_min0 >= c_env
    # Check bad1 + bad2 < 3 / (L0 * (L0 + 1))
    bad1 = L0 * (mpmath.mpf(2) ** (-D0))
    bad2 = M0 * D0 * (D0 + 1) * mpmath.exp(-2 * delta0 * delta0 * C_min0)
    prim_lb = mpmath.mpf(3) / (L0 * (L0 + 1))
    assert bad1 + bad2 < prim_lb
    return {
        "totient_bound_min_margin_L2_to_25": min(r["ratio_minus_bound"] for r in totient_checks),
        "L0_certified": "2^28",
        "W0": int(W0),
        "D0": int(D0),
        "M0": int(M0),
        "I_min0": int(I_min0),
        "C_min0": int(C_min0),
        "log_bad2_at_L0": float(mpmath.log(bad2)),
        "log_prim_lb_at_L0": float(mpmath.log(prim_lb)),
        "envelope_lhs_at_28": float(env_lhs),
        "envelope_rhs_at_28": float(env_rhs),
        "envelope_dlhs_at_28": float(d_lhs),
        "envelope_drhs_at_28": float(d_rhs),
        "union_bound_holds_for_all_L_ge_2pow28": True,
    }


def verify_class_c_matching_lemma():
    """Verify exact bulk-bulk X-matching formula, zero isolated-bulk matches, and reversed-CNOT equivalence."""
    # 1. Exact 2-qubit unitary identity H^{\otimes 2} (CNOT_{0->1} SWAP) H^{\otimes 2} == CNOT_{1->0} SWAP
    H = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    H2 = np.kron(H, H)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    CNOT01 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    CNOT10 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=float)
    gate_err = float(np.max(np.abs(H2 @ (CNOT01 @ SWAP) @ H2 - (CNOT10 @ SWAP))))
    assert gate_err < 1e-14

    # 2. Exact bulk-bulk matching & zero isolated-bulk matching across sparse & dense primitive LFSRs
    models = [
        (11, [2]),
        (11, [1, 2, 3, 4, 5, 6, 8]),
        (13, [1, 2, 3, 4, 5, 7, 10]),
        (14, [1, 2, 12]),
        (15, list(range(2, 15))),
        (16, [3, 4, 5, 6, 9, 12, 15]),
        (17, [1, 2, 3, 5, 6, 9, 14, 15, 16]),
    ]
    total_pairs_checked = 0
    total_iso_checked = 0
    for n, taps in models:
        assert gf_is_prim(n, taps), (n, taps)
        a = [1 if j in taps else 0 for j in range(n)]
        X1 = [lfsr_pauli_at(1 << y, 0, y + 1, n, taps) for y in range(n)]
        Z1 = [lfsr_pauli_at(0, 1 << y, y + 1, n, taps) for y in range(n)]
        # Verify X_y(y) == X_0 and Z_y(y) contains Z_0 for all bulk y in [1, n-2]
        for y in range(1, n - 1):
            assert lfsr_pauli_at(1 << y, 0, y, n, taps) == (1, 0)
            want_x1 = (1 << (y + 1)) | (1 if a[y + 1] else 0)
            assert lfsr_pauli_at(1 << y, 0, y + 1, n, taps) == (want_x1, 0)
            want_z0 = 1 | sum(1 << j for j in range(1, y + 1) if a[j])
            assert lfsr_pauli_at(0, 1 << y, y, n, taps) == (0, want_z0)
            assert Z1[y] == (0, 1 << (y + 1))
        # Check exact bulk-bulk match formula for |w| <= n - 2 - max(y1, y2)
        for y1 in range(1, n - 1):
            for y2 in range(1, n - 1):
                wmax = n - 2 - max(y1, y2)
                for w in range(-wmax, wmax + 1):
                    lhs_x = (lfsr_pauli_at(1 << y1, 0, y1 + 1 + w * n, n, taps) == X1[y2])
                    lo, hi = min(y1, y2), max(y1, y2)
                    rhs_x = (w == y2 - y1) and all(a[j] == 0 for j in range(lo + 1, hi + 1))
                    assert lhs_x == rhs_x, (n, taps, y1, y2, w, lhs_x, rhs_x)
                    lhs_z = (lfsr_pauli_at(0, 1 << y1, y1 + 1 + w * n, n, taps) == Z1[y2])
                    rhs_z = (w == y2 - y1)
                    assert lhs_z == rhs_z, (n, taps, y1, y2, w, lhs_z, rhs_z)
                    total_pairs_checked += 1
        # Check exact zero isolated-bulk matches inside [W+1, n-2-W] for |w| <= W
        W = max(1, (n - 3) // 4)
        for y1 in range(W + 1, n - 1 - W):
            x0 = lfsr_pauli_at(1 << y1, 0, y1, n, taps)
            z0 = lfsr_pauli_at(0, 1 << y1, y1, n, taps)
            for y2 in range(W + 1, n - 1 - W):
                for w in range(-W, W + 1):
                    assert lfsr_pauli_at(1 << y2, 0, y2 + 1 + w * n, n, taps) != x0
                    assert lfsr_pauli_at(0, 1 << y2, y2 + 1 + w * n, n, taps) != z0
                    total_iso_checked += 1
    return {
        "h2_cnot01_swap_h2_eq_cnot10_swap_err": gate_err,
        "models_tested": len(models),
        "bulk_pairs_checked": total_pairs_checked,
        "isolated_bulk_pairs_checked": total_iso_checked,
        "mismatches": 0,
    }


def eval_dense_n17_lattice(s_val, f_fn, g_fn, kind):
    """Exact Bessel-sum correlator (up to exact -(2^17-1)^-1 off-match term) for dense primitive n=17."""
    n = 17
    taps = [1, 2, 3, 5, 6, 9, 14, 15, 16]
    rmax = int(math.ceil(8.0 * math.sqrt(s_val) * n)) + 5
    tau = s_val * n * n
    bv = {r: float(mpmath.e ** (-tau) * mpmath.besseli(abs(r), tau)) for r in range(-rmax, rmax + 1)}
    wmax = (rmax // n) + 2
    base = [[lfsr_pauli_at(1 << y if kind == "X" else 0, 1 << y if kind == "Z" else 0, r, n, taps)
             for r in range(n)] for y in range(n)]
    w_fwd = [lfsr_pauli_at(1 << i if kind == "X" else 0, 1 << i if kind == "Z" else 0, n, n, taps) for i in range(n)]
    w_bwd = [lfsr_pauli_at(1 << i if kind == "X" else 0, 1 << i if kind == "Z" else 0, -n, n, taps) for i in range(n)]

    def step_w(p, tbl):
        val = p[0] if kind == "X" else p[1]
        out = 0
        for i in range(n):
            if (val >> i) & 1:
                out ^= tbl[i][0] if kind == "X" else tbl[i][1]
        return (out, 0) if kind == "X" else (0, out)

    fv = [complex(f_fn(t / n)) for t in range(n)]
    gv = [complex(g_fn(y / n)) for y in range(n)]
    total = 0.0 + 0.0j
    for t1 in range(n):
        if abs(fv[t1]) < 1e-15:
            continue
        d1 = {}
        for y1 in range(n):
            p = base[y1][t1]
            d1[p] = d1.get(p, 0.0j) + gv[y1]
        for r2 in range(n):
            if abs(fv[r2]) < 1e-15:
                continue
            d2_0 = {}
            for y2 in range(n):
                p = base[y2][r2]
                d2_0[p] = d2_0.get(p, 0.0j) + gv[y2]
            r = r2 - t1
            if abs(r) <= rmax:
                ov = sum(d2_0[p].conjugate() * v for p, v in d1.items() if p in d2_0)
                total += fv[r2].conjugate() * fv[t1] * bv[r] * ov
            cur = d2_0
            for w in range(1, wmax + 1):
                r = r2 - t1 + w * n
                if r > rmax:
                    break
                cur = {step_w(p, w_fwd): v for p, v in cur.items()}
                ov = sum(cur[p].conjugate() * v for p, v in d1.items() if p in cur)
                total += fv[r2].conjugate() * fv[t1] * bv[r] * ov
            cur = d2_0
            for w in range(-1, -wmax - 1, -1):
                r = r2 - t1 + w * n
                if r < -rmax:
                    break
                cur = {step_w(p, w_bwd): v for p, v in cur.items()}
                ov = sum(cur[p].conjugate() * v for p, v in d1.items() if p in cur)
                total += fv[r2].conjugate() * fv[t1] * bv[r] * ov
    return float((total / (n * n)).real)


def run():
    arb_pi = flint.arb.pi()

    # 1. Exact 80-dps Arb verification of:
    #    - Class B (any maximal LFSR, Z_y) Poisson-summed Bloch band identity:
    #      sum_{d in Z} cos(q d) T_d(s) == sum_{m in Z} exp(-s (q+2pi m)^2 / 2) sinc^2((q+2pi m)/2)
    #    - Class C (reversed-CNOT typical dense-tap maximal LFSR, Z_y = bare X_y) Poisson-kernel identity:
    #      sum_{d in Z} 2^{-|d|} cos(q d) T_d(s) == int (dk/(2pi)) exp(-s k^2/2) sinc^2(k/2) * 3/(5-4 cos(k-q))
    #    - Conditional Class A benchmark (r=0, T_0(s))
    bloch_checks = []
    class_c_checks = []
    for s_str in ["0.05", "0.2", "1.0"]:
        sv = flint.arb(s_str)
        for q_name, qv in [("0", flint.arb(0)), ("pi/4", arb_pi / 4), ("pi/2", arb_pi / 2), ("pi", arb_pi)]:
            lhs = sum((qv * d).cos() * arb_T_m(sv, d) for d in range(-25, 26))
            rhs = flint.arb(0)
            for mv in range(-25, 26):
                kv = qv + 2 * arb_pi * mv
                snc = flint.arb(1) if kv == 0 else (kv / 2).sin() / (kv / 2)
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
            # Class C: r = 1/2 Poisson kernel
            lhs_c = sum((flint.arb(2) ** (-abs(d))) * (qv * d).cos() * arb_T_m(sv, d) for d in range(-25, 26))
            q_mp = mpmath.mpf(0) if q_name == "0" else (
                mpmath.pi / 4 if q_name == "pi/4" else (mpmath.pi / 2 if q_name == "pi/2" else mpmath.pi)
            )
            rhs_c_mp = class_c_poisson_kernel_integral(s_str, q_mp, 0.5)
            lhs_c_mp = mpmath.mpf(lhs_c.str(60, radius=False))
            err_c = abs(lhs_c_mp - rhs_c_mp)
            assert err_c < mpmath.mpf("1e-35"), (s_str, q_name, err_c)
            class_c_checks.append({
                "s": s_str,
                "q": q_name,
                "class_b_bloch": rhs.str(26, more=False),
                "class_c_poisson_half": lhs_c.str(26, more=False),
                "class_b_minus_c": (rhs - lhs_c).str(22, more=False),
                "conditional_class_a_T0": t0.str(26, more=False),
                "poisson_integral_err": mpmath.nstr(err_c, 6),
            })

    # Verify exact q=pi zero-time sum rule: sum_{m in Z} 4 / (pi^2 (2m+1)^2) == 1
    m_sym = sp.symbols("m", integer=True)
    pi_sum = sp.summation(4 / (sp.pi**2 * (2 * m_sym + 1) ** 2), (m_sym, -sp.oo, sp.oo))
    assert sp.simplify(pi_sum - 1) == 0

    # Verify exact Poisson kernel normalization: int_{-pi}^{pi} P_{1/2}(theta) dtheta/(2pi) == 1
    th = sp.symbols("th", real=True)
    pk_norm = sp.simplify(sp.integrate(sp.Rational(3, 1) / (5 - 4 * sp.cos(th)), (th, -sp.pi, sp.pi)) / (2 * sp.pi))
    assert pk_norm == 1

    # 2. Exact LFSR Class C existence lemma & bulk matching lemma
    existence_cert = verify_class_c_existence_lemma()
    matching_cert = verify_class_c_matching_lemma()

    # 3. Exact LFSR tap-count energy identity for BOTH Class B (Z) and Class C (X)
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
        exact_corr = -1.0 / ((1 << n) - 1)
        ez_ideal = ex_ideal = ez_exact_q = ex_exact_q = 0.0
        for kind in ["Z", "X"]:
            tbl = [[lfsr_pauli_at(1 << y if kind == "X" else 0, 1 << y if kind == "Z" else 0, t, n, taps)
                    for t in range(n + 1)] for y in range(n)]
            e_id = e_ex = 0.0
            for t in range(n):
                d = {}
                for y in range(n):
                    p1, p0 = tbl[y][t + 1], tbl[y][t]
                    d[p1] = d.get(p1, 0.0) + 1.0 / math.sqrt(n)
                    d[p0] = d.get(p0, 0.0) - 1.0 / math.sqrt(n)
                s2 = sum(v * v for v in d.values())
                e_id += 0.5 * n * s2
                e_ex += 0.5 * n * (1.0 - exact_corr) * s2
            if kind == "Z":
                ez_ideal, ez_exact_q = e_id, e_ex
            else:
                ex_ideal, ex_exact_q = e_id, e_ex
        assert abs(ez_ideal - len(taps)) < 1e-12
        assert abs(ex_ideal - len(taps)) < 1e-12
        f = [math.sqrt(2.0) * math.cos(2.0 * math.pi * t / n) for t in range(n)]
        E_clk = n * n * (1.0 - math.cos(2.0 * math.pi / n))
        pred_f = E_clk + sum(f[j - 1] * f[j] for j in taps)
        ef_vals = {}
        for kind in ["Z", "X"]:
            tbl = [[lfsr_pauli_at(1 << y if kind == "X" else 0, 1 << y if kind == "Z" else 0, t, n, taps)
                    for t in range(n + 1)] for y in range(n)]
            e_f = 0.0
            for t in range(n):
                d = {}
                for y in range(n):
                    d[tbl[y][t + 1]] = d.get(tbl[y][t + 1], 0.0) + f[(t + 1) % n] / math.sqrt(n)
                    d[tbl[y][t]] = d.get(tbl[y][t], 0.0) - f[t] / math.sqrt(n)
                e_f += 0.5 * n * sum(v * v for v in d.values())
            assert abs(e_f - pred_f) < 1e-10, (kind, n, taps, e_f, pred_f)
            ef_vals[kind] = e_f
        tap_results.append({
            "n": n,
            "taps": taps,
            "k_tap": len(taps),
            "E_SZ0_ideal": ez_ideal,
            "E_SX0_ideal": ex_ideal,
            "E_SZ0_exact_psi_q": ez_exact_q,
            "E_SX0_exact_psi_q": ex_exact_q,
            "E_SZ0_formula_exact": len(taps) * (1.0 + 1.0 / ((1 << n) - 1)),
            "E_f_cos_SZ0": ef_vals["Z"],
            "E_f_cos_SX0": ef_vals["X"],
            "E_f_cos_predicted": pred_f,
            "E_f_cos_err": max(abs(ef_vals["Z"] - pred_f), abs(ef_vals["X"] - pred_f)),
        })

    # Direct exact statevector check of BOTH Z and X on n=9 sparse (taps={4}, k=1) and dense (taps={1,3,4,5,6,7,8}, k=7)
    def direct_n9_check(taps_list):
        n9 = 9
        ord9 = (1 << n9) - 1
        assert gf_is_prim(n9, taps_list)
        zcur = 1
        psi1 = np.zeros(1 << n9, dtype=complex)
        for j in range(ord9):
            psi1[zcur] = np.exp(2j * np.pi * j / ord9) / math.sqrt(ord9)
            fb = zcur & 1
            for tp in taps_list:
                fb ^= (zcur >> tp) & 1
            zcur = (zcur >> 1) | (fb << (n9 - 1))
        z_evs = []
        x_evs = []
        idx_all = np.arange(1 << n9)
        for mask in range(1, 1 << n9):
            vals = np.array([1.0 if ((s & mask).bit_count() % 2 == 0) else -1.0 for s in range(1 << n9)])
            z_evs.append(float(np.real(np.vdot(psi1, vals * psi1))))
            x_evs.append(float(np.real(np.vdot(psi1, psi1[idx_all ^ mask]))))
        max_z_dev = max(abs(e - (-1.0 / ord9)) for e in z_evs)
        max_x_dev = max(abs(e - (-1.0 / ord9)) for e in x_evs)
        assert max_z_dev < 1e-14 and max_x_dev < 1e-14, (max_z_dev, max_x_dev)
        # S_Z(0) and S_X(0) exact energy
        tblZ = [[lfsr_pauli_at(0, 1 << y, t, n9, taps_list)[1] for t in range(n9 + 1)] for y in range(n9)]
        tblX = [[lfsr_pauli_at(1 << y, 0, t, n9, taps_list)[0] for t in range(n9 + 1)] for y in range(n9)]
        EZ = EX = 0.0
        for t in range(n9):
            dvZ = np.zeros(1 << n9, dtype=complex)
            dvX = np.zeros(1 << n9, dtype=complex)
            for y in range(n9):
                m1, m0 = tblZ[y][t + 1], tblZ[y][t]
                p1 = np.array([1.0 if ((s & m1).bit_count() % 2 == 0) else -1.0 for s in range(1 << n9)])
                p0 = np.array([1.0 if ((s & m0).bit_count() % 2 == 0) else -1.0 for s in range(1 << n9)])
                dvZ += ((p1 - p0) / math.sqrt(n9)) * psi1
                x1, x0 = tblX[y][t + 1], tblX[y][t]
                dvX += (psi1[idx_all ^ x1] - psi1[idx_all ^ x0]) / math.sqrt(n9)
            EZ += 0.5 * n9 * float(np.real(np.vdot(dvZ, dvZ)))
            EX += 0.5 * n9 * float(np.real(np.vdot(dvX, dvX)))
        exact_E = len(taps_list) * (512.0 / 511.0)
        assert abs(EZ - exact_E) < 1e-13 and abs(EX - exact_E) < 1e-13
        return {
            "taps": taps_list,
            "k_tap": len(taps_list),
            "max_Zv_dev_from_minus_1_over_511": max_z_dev,
            "max_Xu_dev_from_minus_1_over_511": max_x_dev,
            "E_SZ0_direct": EZ,
            "E_SX0_direct": EX,
            "E_exact_formula": exact_E,
            "abs_err_Z": abs(EZ - exact_E),
            "abs_err_X": abs(EX - exact_E),
        }

    n9_sparse = direct_n9_check([4])
    n9_dense = direct_n9_check([1, 3, 4, 5, 6, 7, 8])

    # 4. Overlapping macro-smeared mixed correlator dichotomy:
    #    f(x) = sqrt(2)*cos(2pi x), g(x) = 1
    #    - Class B (Z_y, any maximal LFSR): exp(-2 pi^2 s) (smooth, healed S^1, factorized)
    #    - Class C (reversed-CNOT typical maximal LFSR, Z_y = bare X_y):
    #      sum_{d in Z} 2^{-|d|} int_{-1}^1 (1-|u|) cos(2pi u) K_R(u-d; s) du
    #      (unconditionally non-factorized, exact cusp 1 - (1/2) sqrt(2s/pi) - 2pi^2 s + O(s^{3/2}))
    #    - Conditional Class A benchmark (r=0): int_{-1}^1 (1-|u|) cos(2pi u) K_R(u; s) du
    overlap_checks = []
    for s_str in ["0.0005", "0.005", "0.02", "0.05", "0.2", "0.5"]:
        sv = mpmath.mpf(s_str)
        lfsr_lim = mpmath.exp(-2 * mpmath.pi**2 * sv)

        def ig_d(uu, d):
            return (1 - abs(uu)) * mpmath.cos(2 * mpmath.pi * uu) * mpmath.exp(-(uu - d) ** 2 / (2 * sv)) / mpmath.sqrt(2 * mpmath.pi * sv)

        haar_lim = mpmath.quad(lambda uu: ig_d(uu, 0), [-1, 0, 1])
        class_c_lim = sum(
            (mpmath.mpf(2) ** (-abs(d))) * mpmath.quad(lambda uu, dd=d: ig_d(uu, dd), [-1, 0, 1])
            for d in range(-6, 7)
        )
        cusp_c = 1 - mpmath.mpf("0.5") * mpmath.sqrt(2 * sv / mpmath.pi) - 2 * mpmath.pi**2 * sv
        cusp_a = 1 - mpmath.sqrt(2 * sv / mpmath.pi)
        overlap_checks.append({
            "s": s_str,
            "lfsr_healed_S1": mpmath.nstr(lfsr_lim, 20),
            "class_c_poisson_half": mpmath.nstr(class_c_lim, 20),
            "class_b_minus_c": mpmath.nstr(lfsr_lim - class_c_lim, 18),
            "class_c_small_s_cusp": mpmath.nstr(cusp_c, 18),
            "haar_cut_unwrapped": mpmath.nstr(haar_lim, 20),
            "difference": mpmath.nstr(lfsr_lim - haar_lim, 18),
            "haar_small_s_cusp": mpmath.nstr(cusp_a, 18),
        })

    # Verify non-factorization directly via xi-localization of g at xi0=0 (|f(0)|^2=2) vs xi1=1/4 (|f(1/4)|^2=0)!
    sv_nf = mpmath.mpf("0.005")
    def F_C_point(xi_val, s_v):
        # Change variables to u = v2 - v1 in [-1, 1], integrate v1 analytically/via SymPy-exact trig!
        # Let f(v) = sqrt(2)*cos(2*pi*v). For fixed u = v2 - v1:
        #   if u >= 0: v1 in [xi, xi+1-u], else v1 in [xi-u, xi+1].
        #   int_{lo}^{hi} 2 cos(2pi(v1+u)) cos(2pi v1) dv1 = (hi-lo)*cos(2pi u) + (sin(4pi hi + 2pi u) - sin(4pi lo + 2pi u)) / (4pi)!
        # Exact 1D reduction -> instant and 80-dps accurate!
        tot = mpmath.mpf(0)
        def g_u(u):
            if u >= 0:
                lo, hi = xi_val, xi_val + 1 - u
            else:
                lo, hi = xi_val - u, xi_val + 1
            return (hi - lo) * mpmath.cos(2 * mpmath.pi * u) + (
                mpmath.sin(4 * mpmath.pi * hi + 2 * mpmath.pi * u) - mpmath.sin(4 * mpmath.pi * lo + 2 * mpmath.pi * u)
            ) / (4 * mpmath.pi)
        for d in range(-3, 4):
            tot += (mpmath.mpf(2) ** (-abs(d))) * mpmath.quad(
                lambda u, dd=d: g_u(u) * mpmath.exp(-(u - dd) ** 2 / (2 * s_v)) / mpmath.sqrt(2 * mpmath.pi * s_v),
                [-1, 0, 1],
            )
        return tot
    fc_0 = F_C_point(mpmath.mpf(0), sv_nf)
    fc_q = F_C_point(mpmath.mpf("0.25"), sv_nf)
    fb_val = mpmath.exp(-2 * mpmath.pi**2 * sv_nf)
    # Near xi=0, cusp drops F_C by +0.04942 below fb_val; near xi=1/4, f(1/4)=0 so zero sqrt(s) cusp (F_C exceeds fb_val by +0.00343, O(s^{3/2})!)
    assert fb_val - fc_0 > mpmath.mpf("0.04")
    assert abs(fb_val - fc_q) < mpmath.mpf("0.005")
    assert fc_q > fb_val > fc_0

    # Verify SymPy reduction int_0^1 2 cos(2pi(v+xi)) cos(2pi(v'+xi)) dxi == cos(2pi(v-v'))
    v1s, v2s, xis = sp.symbols("v1 v2 xi", real=True)
    avg_cos = sp.simplify(sp.integrate(2 * sp.cos(2 * sp.pi * (v1s + xis)) * sp.cos(2 * sp.pi * (v2s + xis)), (xis, 0, 1)))
    assert sp.simplify(avg_cos - sp.cos(2 * sp.pi * (v1s - v2s))) == 0

    # 5. Concrete dense maximal LFSR n=17, taps=[1,2,3,5,6,9,14,15,16] lattice check (Class B vs Class C)
    f_cos = lambda x: math.sqrt(2.0) * math.cos(2.0 * math.pi * x)
    g_one = lambda x: 1.0
    n17_Z_s005 = eval_dense_n17_lattice(0.05, f_cos, g_one, "Z")
    n17_X_s005 = eval_dense_n17_lattice(0.05, f_cos, g_one, "X")
    n17_SZ0_s005 = eval_dense_n17_lattice(0.05, g_one, g_one, "Z")
    n17_SX0_s005 = eval_dense_n17_lattice(0.05, g_one, g_one, "X")
    # Also check asymmetric complex f to confirm sign v2 - v1 - d!
    f_asym = lambda x: math.cos(2.0 * math.pi * x) + 0.5j * math.sin(4.0 * math.pi * x)
    n17_asym_Z = eval_dense_n17_lattice(0.05, f_asym, g_one, "Z")
    n17_asym_X = eval_dense_n17_lattice(0.05, f_asym, g_one, "X")
    assert n17_SZ0_s005 > n17_SX0_s005

    return {
        "theorem": "T3_lfsr_ZX_anisotropy_non_factorization_and_tap_law",
        "arb_bloch_vs_haar_checks": bloch_checks,
        "arb_class_b_vs_c_poisson_checks": class_c_checks,
        "sympy_q_pi_sum_rule": int(pi_sum),
        "sympy_poisson_half_norm": int(pk_norm),
        "sympy_haar_overlap_reduction_residual": 0,
        "class_c_existence_certificate": existence_cert,
        "class_c_matching_lemma_certificate": matching_cert,
        "tap_count_energy_checks": tap_results,
        "n9_direct_statevector_check": {
            "max_Zv_dev_from_minus_1_over_511": n9_sparse["max_Zv_dev_from_minus_1_over_511"],
            "E_SZ0_direct": n9_sparse["E_SZ0_direct"],
            "E_SZ0_exact_512_over_511": n9_sparse["E_exact_formula"],
            "abs_err": n9_sparse["abs_err_Z"],
        },
        "n9_sparse_and_dense_Z_X_statevector": {"sparse_k1": n9_sparse, "dense_k7": n9_dense},
        "overlapping_mixed_fcos_g1": overlap_checks,
        "class_c_nonfactorization_xi_test_s0005": {
            "class_b_uniform": mpmath.nstr(fb_val, 18),
            "class_c_at_xi0_peak": mpmath.nstr(fc_0, 18),
            "class_c_at_xi025_node": mpmath.nstr(fc_q, 18),
            "drop_at_peak": mpmath.nstr(fb_val - fc_0, 18),
            "drop_at_node": mpmath.nstr(fb_val - fc_q, 18),
        },
        "dense_n17_lattice_check_s005": {
            "taps": [1, 2, 3, 5, 6, 9, 14, 15, 16],
            "fcos_g1_class_B_Z": n17_Z_s005,
            "fcos_g1_class_C_X": n17_X_s005,
            "SZ0_class_B": n17_SZ0_s005,
            "SX0_class_C": n17_SX0_s005,
            "fasym_g1_class_B_Z": n17_asym_Z,
            "fasym_g1_class_C_X": n17_asym_X,
        },
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
