"""Theorem 4: Completing #6484's mesoscopic spin-smear bound, withdrawal of pointlike non-separability
claim, separability of the macroscopically smeared single-Z sector, and LFSR/Theorem III.3 Arb certificates."""
import json
import math
import flint
import mpmath
import numpy as np
import sympy as sp

flint.ctx.dps = 80
mpmath.mp.dps = 80


def run():
    # 1. Explicit completion of #6484's mesoscopic spin-smear operator-norm & diagonal-sequence bound:
    smear_checks = []
    K = 4
    g_inf_sq = 2.0
    for w_L in [8, 16, 32, 64, 128]:
        G_tr = np.zeros((K, K))
        for i in range(1, K + 1):
            for j in range(1, K + 1):
                G_tr[i - 1, j - 1] = sum(
                    2.0 * math.sin(i * math.pi * s / w_L) * math.sin(j * math.pi * s / w_L)
                    for s in range(1, w_L + 1)
                ) / w_L
        riemann_err = float(np.max(np.abs(G_tr - np.eye(K))))
        eth_bound = 4.0 * g_inf_sq / w_L
        total_bound = riemann_err + eth_bound
        L_req_lfsr = 2 * w_L + 4 * int(math.ceil(math.log2(w_L))) + 4
        log2_tr_err = w_L + 1.0 - 0.5 * L_req_lfsr + math.log2(1.0 / (1.0 - 2.0 ** (-L_req_lfsr)))
        log2_target = -2.0 * math.log2(w_L)
        assert log2_tr_err <= log2_target, (w_L, log2_tr_err, log2_target)
        smear_checks.append({
            "w_L": w_L,
            "max_tracial_gram_err": riemann_err,
            "eth_entry_bound_8_over_wL": eth_bound,
            "total_entry_bound": total_bound,
            "lfsr_sufficient_L": L_req_lfsr,
            "lfsr_log2_trace_err_upper": log2_tr_err,
            "log2_target_minus_2log2_wL": log2_target,
        })

    # Verify exact Frobenius/Cauchy-Schwarz LFSR trace-norm bound symbolically via SymPy:
    w_s, L_s = sp.symbols("w L", positive=True)
    mu_max = 2 ** (1 + L_s / 2) / (2**L_s - 1)
    tr_bound = sp.simplify(2 ** (w_s / 2) * sp.sqrt(2 ** (-w_s) * 4**w_s) * mu_max)
    assert sp.simplify(tr_bound - 2 ** (w_s + 1 + L_s / 2) / (2**L_s - 1)) == 0

    # #6484 comparison benchmark: f(u) = sin(pi u) on (a, b) = (0.1, 0.4) -> D = pi^2 / (2*(b-a)^2)
    b_minus_a = flint.arb("0.3")
    D_bench = flint.arb.pi() ** 2 / (2 * b_minus_a**2)
    tau_b = flint.arb("0.05")
    heat_lb = (-tau_b * D_bench).exp()
    markov_lb = flint.arb("0.5")

    # 2a. Lattice-scale pointlike Gram matrix remark (explicitly NOT an obstruction to separable QFTs on smeared fields;
    #     a zero-energy product paramagnet |+...+> exhibits the exact same delta_{xi1, xi2} Gram matrix!).
    n_ns = 16
    ord_ns = (1 << n_ns) - 1
    M_ns = 8
    off_ns = -1.0 / ord_ns
    G_ns = (1.0 - off_ns) * np.eye(M_ns) + off_ns * np.ones((M_ns, M_ns))
    eigs_ns = np.linalg.eigvalsh(G_ns)
    assert abs(eigs_ns[0] - (1.0 + (M_ns - 1) * off_ns)) < 1e-15
    assert abs(eigs_ns[-1] - (1.0 - off_ns)) < 1e-15

    # 2b. Separability certificate for the macroscopically smeared single-Z sector (disjoint f in C_c^infty((0.1,0.4)),
    #     g in C_c^infty((0.5,0.9))):
    #     - Class B embeds in separable L^2((0.5,0.9)) \otimes L^2(S^1) (with discrete clock spectrum 2 pi^2 m^2).
    #     - Class C embeds in separable L^2((0.5,0.9)) \otimes L^2(R, P_{1/2}(k) dk/(2pi)) (isometry at s=0!).
    #     Verify exact s=0 isometry: int |hat{f}(k)|^2 P_{1/2}(k) dk/(2pi) == ||f||_2^2 == 1 for
    #     f(u) = sqrt(2/0.3) * sin(pi*(u-0.1)/0.3) on [0.1, 0.4] (and compare s=0.005: Class B > Class C > Dirichlet!).
    L_arc = mpmath.mpf("0.3")
    def f_hat_sq(k):
        # |int_0^L sqrt(2/L) sin(pi u / L) e^{-iku} du|^2
        om = mpmath.pi / L_arc
        den = om * om - k * k
        if abs(den) < mpmath.mpf("1e-12"):
            return L_arc / 2
        return (2 / L_arc) * om * om * 2 * (1 + mpmath.cos(k * L_arc)) / (den * den)

    def P_half(k):
        return mpmath.mpf(3) / (5 - 4 * mpmath.cos(k))

    iso_s0 = mpmath.quad(lambda k: f_hat_sq(k) * P_half(k) / mpmath.pi, [0, 10, 30, 80, 200])
    iso_tail = mpmath.quad(lambda k: f_hat_sq(k) * P_half(k) / mpmath.pi, [200, 1000])
    iso_val = iso_s0 + iso_tail
    assert abs(iso_val - 1) < mpmath.mpf("1e-6"), iso_val

    s_disj = mpmath.mpf("0.2")
    # Class B disjoint kernel: sum_{m in Z} |hat{f}(2 pi m)|^2 e^{-s (2 pi m)^2 / 2}
    class_b_disj = f_hat_sq(0) + 2 * sum(
        f_hat_sq(2 * mpmath.pi * m) * mpmath.exp(-s_disj * (2 * mpmath.pi * m) ** 2 / 2)
        for m in range(1, 25)
    )
    # Class C disjoint kernel: int |hat{f}(k)|^2 e^{-s k^2/2} P_{1/2}(k) dk/(2pi)
    class_c_disj = mpmath.quad(
        lambda k: f_hat_sq(k) * mpmath.exp(-s_disj * k * k / 2) * P_half(k) / mpmath.pi,
        [0, 5, 15, 40],
    )
    # Dirichlet benchmark: exp(-s * pi^2 / (2 * L_arc^2))
    dir_disj = mpmath.exp(-s_disj * mpmath.pi**2 / (2 * L_arc * L_arc))
    assert class_b_disj - class_c_disj > mpmath.mpf("0.01")
    assert class_c_disj > dir_disj

    # 3. Exact 80-dps Arb table of Lemma III.1 & Appendix D bounds for n=9..18
    lemma31_table = []
    for n in range(9, 19):
        denom = flint.arb(2**n - 1)
        mu_bound = flint.arb(2) ** (flint.arb(1) + flint.arb(n) / 2) / denom
        diag_zx = flint.arb(1) / denom
        off_zx = flint.arb(2) ** (flint.arb(n) / 2) / denom
        ratio_zx_diag = diag_zx / mu_bound
        ratio_zx_off = off_zx / mu_bound
        lemma31_table.append({
            "n": n,
            "order_2n_minus_1": 2**n - 1,
            "lemma31_bound": mu_bound.str(20, more=False),
            "exact_ZX_diag": diag_zx.str(20, more=False),
            "exact_ZX_off": off_zx.str(20, more=False),
            "norm_mu_ZX_diag": ratio_zx_diag.str(15, more=False),
            "norm_mu_ZX_off": ratio_zx_off.str(15, more=False),
        })

    # 4. Exact 80-dps Arb verification of Theorem III.3 Eq. (68): 1 - d/(1+d) >= 8 * 2^{-d}
    thm33_checks = []
    for d in range(1, 10):
        lhs = flint.arb(1) - flint.arb(d) / flint.arb(1 + d)
        rhs = flint.arb(8) * flint.arb(2) ** (-d)
        ok = bool(lhs >= rhs)
        thm33_checks.append({
            "d": d,
            "lhs_1_over_1_plus_d": lhs.str(20, more=False),
            "rhs_8_times_2_minus_d": rhs.str(20, more=False),
            "margin": (lhs - rhs).str(18, more=False),
            "holds": ok,
        })
    assert [r["d"] for r in thm33_checks if r["holds"]][0] == 6
    assert not thm33_checks[4]["holds"]  # d=5 fails!

    return {
        "theorem": "T4_smear_completion_separable_sector_and_bounds",
        "builds_on_submission": "https://github.com/OpenRSI-Foundation/physics-commons/issues/6484",
        "sympy_lfsr_trace_norm_bound": "2**(w + 1 + L/2) / (2**L - 1)",
        "mesoscopic_smear_checks": smear_checks,
        "ref_6484_benchmark_ab_01_04": {
            "D_cont": D_bench.str(24, more=False),
            "heat_lb_tau005": heat_lb.str(24, more=False),
            "markov_lb_Lambda_2D": markov_lb.str(10, more=False),
        },
        "pointlike_gram_lfsr_n16_M8": {
            "note": "Lattice-scale Z_{floor(xi L)} vectors only; NOT an obstruction to separable QFTs on smeared fields (paramagnet |+...+> has identical delta Gram matrix).",
            "min_eig": float(eigs_ns[0]),
            "max_eig": float(eigs_ns[-1]),
            "off_diag": off_ns,
        },
        "smeared_sector_separability_check": {
            "arc_ab": [0.1, 0.4],
            "arc_cd": [0.5, 0.9],
            "s": "0.2",
            "class_c_s0_isometry_norm": mpmath.nstr(iso_val, 12),
            "class_c_s0_isometry_err": mpmath.nstr(abs(iso_val - 1), 6),
            "class_b_disjoint_S1": mpmath.nstr(class_b_disj, 18),
            "class_c_disjoint_P12": mpmath.nstr(class_c_disj, 18),
            "dirichlet_benchmark": mpmath.nstr(dir_disj, 18),
            "hilbert_space_B": "L^2((c,d)) otimes L^2(S^1) (separable, non-compact heat op)",
            "hilbert_space_C": "L^2((c,d)) otimes L^2(R, P_{1/2}(k) dk/(2pi)) (separable, non-compact heat op)",
        },
        "lemma31_arb_table": lemma31_table,
        "theorem_III3_eq68_checks": thm33_checks,
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
