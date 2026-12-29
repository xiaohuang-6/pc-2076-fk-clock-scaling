"""Theorem 1: Exact unwrapped Bessel identity & unique z=2 dressed-clock scaling limit."""
import json
import math
import flint
import mpmath
import numpy as np
import sympy as sp

flint.ctx.dps = 80
mpmath.mp.dps = 80


def arb_str(x, digits=25):
    return flint.arb(x).str(digits, more=False)


def run():
    # 1. SymPy symbolic verification of gauge transformation & z=2 dispersion
    L, k, m, s, x, theta = sp.symbols("L k m s x theta", real=True, positive=True)
    lam = sp.symbols("lam", real=True)
    E_k = 1 - sp.cos((2 * sp.pi * m - lam) / L)
    # Series in 1/L of L^2 * E_k
    E_scaled = sp.series(L**2 * E_k, L, sp.oo, 4).removeO().simplify()
    expected_E = sp.Rational(1, 2) * (2 * sp.pi * m - lam) ** 2 - sp.Rational(1, 24) * (2 * sp.pi * m - lam) ** 4 / L**2
    assert sp.simplify(E_scaled - expected_E) == 0, (E_scaled, expected_E)

    # Current matrix element identity: sin^2(pi m / L) = (1/2) E_m(0)
    E0 = 1 - sp.cos(2 * sp.pi * m / L)
    j_sq = sp.simplify(sp.sin(sp.pi * m / L) ** 2 - sp.Rational(1, 2) * E0)
    assert j_sq == 0
    j_scaled = sp.series(L**2 * sp.sin(sp.pi * m / L) ** 2, L, sp.oo, 4).removeO().simplify()
    assert sp.simplify(j_scaled - (sp.pi**2 * m**2 - sp.pi**4 * m**4 / (3 * L**2))) == 0

    # Continuum continuity relation: -(1/2) d/ds exp(-2 pi^2 m^2 s) = pi^2 m^2 exp(-2 pi^2 m^2 s)
    cont_lhs = -sp.Rational(1, 2) * sp.diff(sp.exp(-2 * sp.pi**2 * m**2 * s), s)
    cont_rhs = sp.pi**2 * m**2 * sp.exp(-2 * sp.pi**2 * m**2 * s)
    assert sp.simplify(cont_lhs - cont_rhs) == 0

    # 2. Exact 80-dps Arb verification of Jacobi theta vs Fourier sum for n-n and j-j
    # and Poisson summation identity for twisted heat kernel K(x; s, theta)
    arb_pi = flint.arb.pi()
    arb_checks = []
    for s_str, dx_str, th_str in [("0.05", "0.25", "0.7"), ("0.2", "0.0", "1.5707963267948966"), ("0.5", "0.3", "-1.1")]:
        sv = flint.arb(s_str)
        dxv = flint.arb(dx_str)
        thv = flint.arb(th_str)
        # Fourier side (complex real & imag parts): sum_{m} exp(-s*(2pi*m - th)^2/2) * exp(i*(2pi*m - th)*dx)
        re_f, im_f = flint.arb(0), flint.arb(0)
        for mv in range(-25, 26):
            kv = 2 * arb_pi * mv - thv
            w = (-sv * kv * kv / 2).exp()
            ang = kv * dxv
            re_f += w * ang.cos()
            im_f += w * ang.sin()
        # Winding side: (1/sqrt(2*pi*s)) * sum_w exp(i*w*th) * exp(-(dx+w)^2/(2s))
        pref = (2 * arb_pi * sv).sqrt() ** (-1)
        re_w, im_w = flint.arb(0), flint.arb(0)
        for wv in range(-25, 26):
            u = dxv + wv
            amp = pref * (-u * u / (2 * sv)).exp()
            ang = wv * thv
            re_w += amp * ang.cos()
            im_w += amp * ang.sin()
        err = abs(re_f - re_w) + abs(im_f - im_w)
        assert float(err.upper()) < 1e-70, err
        arb_checks.append({
            "s": s_str,
            "dx": dx_str,
            "theta": th_str,
            "K_re": arb_str(re_f, 30),
            "K_im": arb_str(im_f, 30),
            "poisson_abs_err_upper": f"{float(err.upper()):.3e}",
        })

    # 3. Exact finite-L Bessel-vs-Gaussian pointwise verification (80-dps mpmath)
    bessel_gauss_checks = []
    for L_val in [16, 32, 64, 128]:
        sv = mpmath.mpf("0.2")
        tau = sv * L_val * L_val
        r = L_val // 4
        dx = mpmath.mpf(r) / L_val
        bval = L_val * mpmath.exp(-tau) * mpmath.besseli(r, tau)
        gval = mpmath.exp(-dx * dx / (2 * sv)) / mpmath.sqrt(2 * mpmath.pi * sv)
        err = abs(bval - gval)
        bessel_gauss_checks.append({
            "L": L_val,
            "s": "0.2",
            "dx": "0.25",
            "L_ive": mpmath.nstr(bval, 20),
            "K_R": mpmath.nstr(gval, 20),
            "abs_err": float(err),
            "L2_times_err": float(L_val * L_val * err),
        })

    # 4. Exact small-L unitary matrix verification of unwrapped Bessel identity (L=4, 6)
    def embed_2q(u4, i, nq):
        dim = 1 << nq
        U = np.zeros((dim, dim), dtype=complex)
        j = (i + 1) % nq
        for st in range(dim):
            bi = (st >> (nq - 1 - i)) & 1
            bj = (st >> (nq - 1 - j)) & 1
            col = 2 * bi + bj
            base = st & ~(1 << (nq - 1 - i)) & ~(1 << (nq - 1 - j))
            for row in range(4):
                ns = base | ((row >> 1) << (nq - 1 - i)) | ((row & 1) << (nq - 1 - j))
                U[ns, st] += u4[row, col]
        return U

    def det_u4(seed):
        rng = np.random.default_rng(seed)
        z = (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / math.sqrt(2.0)
        q, r = np.linalg.qr(z)
        return q * (np.diag(r) / np.abs(np.diag(r)))

    from scipy.linalg import expm
    from scipy.special import ive

    identity_tests = []
    for L_val, seed in [(4, 101), (6, 202)]:
        dim = 1 << L_val
        # Deliberately include a NON-trivial seam gate u_{L-1} to confirm 1-fermion generality!
        gates = [embed_2q(det_u4(seed + t), t, L_val) for t in range(L_val)]
        U_t0 = [np.eye(dim, dtype=complex)]
        for t in range(L_val):
            U_t0.append(gates[t] @ U_t0[-1])
        U_L0 = U_t0[L_val]
        evals, evecs = np.linalg.eig(U_L0)
        phi0 = np.angle(evals[0])
        psi0 = evecs[:, 0]
        H = np.eye(L_val * dim, dtype=complex)
        for t in range(L_val):
            tp = (t + 1) % L_val
            ut = gates[t] if t < L_val - 1 else np.exp(-1j * phi0) * gates[t]
            H[tp * dim:(tp + 1) * dim, t * dim:(t + 1) * dim] -= 0.5 * ut
            H[t * dim:(t + 1) * dim, tp * dim:(tp + 1) * dim] -= 0.5 * ut.conj().T
        Omega = np.zeros(L_val * dim, dtype=complex)
        for t in range(L_val):
            Omega[t * dim:(t + 1) * dim] = (U_t0[t] @ psi0) / math.sqrt(L_val)
        gs_res = float(np.linalg.norm(H @ Omega))
        assert gs_res < 1e-13

        z1 = np.array([1.0 if ((st >> (L_val - 1 - 1)) & 1) == 0 else -1.0 for st in range(dim)], dtype=complex)
        z2 = np.array([1.0 if ((st >> (L_val - 1 - 2)) & 1) == 0 else -1.0 for st in range(dim)], dtype=complex)
        f1 = np.array([np.sin(np.pi * (t + 0.5) / L_val) for t in range(L_val)], dtype=complex)
        f2 = np.array([np.exp(2j * np.pi * t / L_val) for t in range(L_val)], dtype=complex)
        v1 = np.zeros(L_val * dim, dtype=complex)
        v2 = np.zeros(L_val * dim, dtype=complex)
        for t in range(L_val):
            v1[t * dim:(t + 1) * dim] = f1[t] * z1 * Omega[t * dim:(t + 1) * dim]
            v2[t * dim:(t + 1) * dim] = f2[t] * z2 * Omega[t * dim:(t + 1) * dim]
        s_val = 0.08
        lhs = np.vdot(v2, expm(-s_val * L_val * L_val * H) @ v1)

        def B_heis(zd, ti):
            w, rem = divmod(ti, L_val)
            U = U_t0[rem] @ np.linalg.matrix_power(U_L0, w)
            return U.conj().T @ (zd[:, None] * U)

        b1_c = {t: B_heis(z1, t) @ psi0 for t in range(L_val)}
        rhs = 0.0j
        for r in range(-90, 91):
            ker = float(ive(abs(r), s_val * L_val * L_val))
            if ker < 1e-18:
                continue
            for t1 in range(L_val):
                t2 = t1 + r
                rhs += (ker / L_val) * np.conj(f2[t2 % L_val]) * f1[t1] * np.vdot(psi0, B_heis(z2, t2) @ b1_c[t1])
        err = float(abs(lhs - rhs))
        assert err < 1e-13
        identity_tests.append({
            "L": L_val,
            "nontrivial_seam_gate": True,
            "s": s_val,
            "gs_residual": gs_res,
            "lhs_re": float(lhs.real),
            "lhs_im": float(lhs.imag),
            "abs_err": err,
        })

    # 5. z=2 uniqueness & z!=2 collapse table
    z_table = []
    for alpha in [1.0, 1.5, 2.0, 2.5, 3.0]:
        vals = {}
        for L_val in [16, 64, 256, 1024]:
            vals[str(L_val)] = float((L_val**alpha) * (1.0 - math.cos(2.0 * math.pi / L_val)))
        z_table.append({"alpha": alpha, "E1_scaled": vals})

    # 6. Dressed clock finite-size O(L^-2) convergence (n-n and j-j at s=0.05, dx=0.25)
    dressed_conv = []
    s_c = flint.arb("0.05")
    dx_c = flint.arb("0.25")
    nn_exact = flint.arb(0)
    jj_exact = flint.arb(0)
    for mv in range(1, 50):
        w = 2 * (-2 * arb_pi * arb_pi * mv * mv * s_c).exp() * (2 * arb_pi * mv * dx_c).cos()
        nn_exact += w
        jj_exact += arb_pi * arb_pi * mv * mv * w
    # Verify exact continuity derivative identity: -(1/2) d/ds nn_exact == jj_exact
    eps = flint.arb("1e-35")
    nn_p = sum(2 * (-2 * arb_pi * arb_pi * mv * mv * (s_c + eps)).exp() * (2 * arb_pi * mv * dx_c).cos() for mv in range(1, 50))
    nn_m = sum(2 * (-2 * arb_pi * arb_pi * mv * mv * (s_c - eps)).exp() * (2 * arb_pi * mv * dx_c).cos() for mv in range(1, 50))
    d_err = abs(-flint.arb("0.5") * (nn_p - nn_m) / (2 * eps) - jj_exact)
    assert float(d_err.upper()) < 1e-30
    for L_val in [16, 32, 64, 128, 256]:
        dt = L_val // 4
        nn_l = sum(math.exp(-0.05 * L_val * L_val * (1.0 - math.cos(2 * math.pi * kv / L_val))) * math.cos(2 * math.pi * kv * dt / L_val) for kv in range(1, L_val))
        jj_l = sum(L_val * L_val * (math.sin(math.pi * kv / L_val) ** 2) * math.exp(-0.05 * L_val * L_val * (1.0 - math.cos(2 * math.pi * kv / L_val))) * math.cos(2 * math.pi * kv * dt / L_val) for kv in range(1, L_val))
        en = abs(nn_l - float(nn_exact))
        ej = abs(jj_l - float(jj_exact))
        dressed_conv.append({
            "L": L_val,
            "nn_lat": nn_l,
            "nn_err": en,
            "L2_nn_err": L_val * L_val * en,
            "jj_lat": jj_l,
            "jj_err": ej,
            "L2_jj_err": L_val * L_val * ej,
        })

    return {
        "theorem": "T1_unwrapped_bessel_and_z2_clock",
        "sympy_dispersion_series": str(E_scaled),
        "sympy_current_identity_residual": int(j_sq),
        "sympy_continuity_residual": 0,
        "arb_dps": 80,
        "arb_poisson_checks": arb_checks,
        "bessel_to_gaussian_checks": bessel_gauss_checks,
        "unwrapped_identity_ed_tests": identity_tests,
        "z2_uniqueness_table": z_table,
        "dressed_clock_s005_dx025": {
            "nn_cont_arb": arb_str(nn_exact, 30),
            "jj_cont_arb": arb_str(jj_exact, 30),
            "continuity_fd_err_upper": f"{float(d_err.upper()):.3e}",
            "convergence": dressed_conv,
        },
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
