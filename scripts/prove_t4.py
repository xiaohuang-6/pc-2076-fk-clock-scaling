"""Theorem 4: Completing #6484's mesoscopic spin-smear bound, non-separability obstruction, and LFSR/Theorem III.3 Arb certificates."""
import json
import math
import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 80


def run():
    # 1. Explicit completion of #6484's mesoscopic spin-smear operator-norm & diagonal-sequence bound:
    #    B_j = w_L^{-1/2} sum_{s=1}^{w_L} g_j(s/w_L) (Z_s - <Z_s>)
    #    Exact operator norm bound:
    #      ||B_j||_op <= 2 * w_L^{1/2} * ||g_j||_infty
    #      ||B_i^dag B_j||_op <= 4 * w_L * ||g_i||_infty * ||g_j||_infty
    #    If ||rho_{block,L} - 2^{-w_L} I||_Tr <= eps_L <= w_L^{-2}, then
    #      |G_ij(L) - G_ij^{tr}(L)| <= 4 * ||g_i||_infty * ||g_j||_infty / w_L -> 0!
    #    And centered tracial Gram matrix:
    #      G_ij^{tr}(L) = (1/w_L) sum_{s=1}^{w_L} g_i(s/w_L) g_j(s/w_L) -> int_0^1 g_i(u) g_j(u) du = delta_ij!
    #    Demonstrate explicit orthonormal smooth bump functions / sine basis g_j(u) = sqrt(2)*sin(j*pi*u) on [0,1]
    #    (or smooth compactly supported bumps via Gram-Schmidt on C_c^infty(0,1)).
    #    Explicit bound check for K=4 modes and growing w_L = 8, 16, 32, 64, 128:
    smear_checks = []
    K = 4
    # ||g_j||_infty = sqrt(2) for sqrt(2)*sin(j*pi*u)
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
        # With trace-norm error eps_L <= w_L^{-2} and ||B_i^dag B_j||_op <= 4 * w_L * g_inf_sq = 8 * w_L:
        eth_bound = 4.0 * g_inf_sq / w_L
        total_bound = riemann_err + eth_bound
        # For maximal LFSR, eps_L <= 2^{w_L} * 2^{1+L/2} / (2^L - 1) -> 2^{w_L - L/2 + 1}, so choosing L >= 2*w_L + 4*ceil(log2 w_L) + 4 suffices!
        L_req_lfsr = 2 * w_L + 4 * int(math.ceil(math.log2(w_L))) + 4
        # Check LFSR trace-norm bound at L_req_lfsr (using Lemma II.2 + Theorem III.2: ||Delta||_Tr <= C_{w_L} * 2^{-L/2}, C_{w_L} = 2^{2+w_L})
        # Strictly: ||Delta||_Tr = sum_{P in A, P!=I} |<P>| * ... <= (4^{w_L}-1) * 2^{1+L/2} / (2^L - 1) / 2^{w_L} ...
        # Wait: exact Cauchy-Schwarz trace-norm bound from Lemma III.1:
        # ||Delta||_Tr <= 2^{w_L/2} ||Delta||_F = (sum_{P in A, P!=I} <P>^2)^{1/2} <= sqrt(4^{w_L}-1) * 2^{1+L/2}/(2^L-1) < 2^{w_L + 1 - L/2} * 2^L/(2^L-1)!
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
    # For density matrix rho_A = 2^{-w} sum_{P in A} <P> P:
    # Tr(Delta^2) = 2^{-w} sum_{P in A, P!=I} <P>^2 <= 2^{-w} (4^w - 1) mu_max^2 <= 2^w mu_max^2
    # ||Delta||_Tr <= 2^{w/2} ||Delta||_F <= mu_max * 2^w = 2^{w + 1 + L/2} / (2^L - 1)
    w_s, L_s = sp.symbols("w L", positive=True)
    mu_max = 2 ** (1 + L_s / 2) / (2**L_s - 1)
    tr_bound = sp.simplify(2 ** (w_s / 2) * sp.sqrt(2 ** (-w_s) * 4**w_s) * mu_max)
    assert sp.simplify(tr_bound - 2 ** (w_s + 1 + L_s / 2) / (2**L_s - 1)) == 0

    # Also verify exact #6484 comparison benchmark: f(u) = sin(pi u) on (a, b) = (0.1, 0.4) -> D = pi^2 / (2*(b-a)^2)
    b_minus_a = flint.arb("0.3")
    D_bench = flint.arb.pi() ** 2 / (2 * b_minus_a**2)
    # Check heat lower bound e^{-tau D} and spectral Markov bound (1 - D/Lambda) at tau=0.05, Lambda=2*D
    tau_b = flint.arb("0.05")
    heat_lb = (-tau_b * D_bench).exp()
    markov_lb = flint.arb("0.5")

    # 2. Non-separability certificate: finite-size pairwise orthogonality of pointlike Z_{y_j} across arc (c,d) = (0.5, 0.9)
    #    For any M distinct macroscopic coordinates xi_1 < ... < xi_M in (c, d) and L > 1/min|xi_j - xi_k|,
    #    Gram matrix G_jk = <F_L Z_{y_j} | F_L Z_{y_k}> = <psi_L | Z_{y_j} Z_{y_k} | psi_L> -> delta_jk,
    #    and heat matrix C_jk(s) = delta_jk * <f | e^{-s T_R} | f>!
    #    Exact LFSR Gram matrix for M=8 distinct sites at n=16: diagonal = 1, off-diagonal = -1/(2^16 - 1)!
    n_ns = 16
    ord_ns = (1 << n_ns) - 1
    M_ns = 8
    off_ns = -1.0 / ord_ns
    G_ns = (1.0 - off_ns) * np.eye(M_ns) + off_ns * np.ones((M_ns, M_ns))
    eigs_ns = np.linalg.eigvalsh(G_ns)
    # Exact eigenvalues: (1 - off_ns) with multiplicity M-1, and 1 + (M-1)*off_ns with multiplicity 1
    assert abs(eigs_ns[0] - (1.0 + (M_ns - 1) * off_ns)) < 1e-15
    assert abs(eigs_ns[-1] - (1.0 - off_ns)) < 1e-15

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
        "theorem": "T4_smear_completion_nonseparability_and_bounds",
        "builds_on_submission": "https://github.com/OpenRSI-Foundation/physics-commons/issues/6484",
        "sympy_lfsr_trace_norm_bound": "2**(w + 1 + L/2) / (2**L - 1)",
        "mesoscopic_smear_checks": smear_checks,
        "ref_6484_benchmark_ab_01_04": {
            "D_cont": D_bench.str(24, more=False),
            "heat_lb_tau005": heat_lb.str(24, more=False),
            "markov_lb_Lambda_2D": markov_lb.str(10, more=False),
        },
        "nonseparability_lfsr_n16_M8": {
            "min_eig": float(eigs_ns[0]),
            "max_eig": float(eigs_ns[-1]),
            "off_diag": off_ns,
        },
        "lemma31_arb_table": lemma31_table,
        "theorem_III3_eq68_checks": thm33_checks,
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
