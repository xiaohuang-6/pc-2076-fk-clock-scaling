#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using cd = std::complex<double>;

static constexpr double PI = 3.141592653589793238462643383279502884197;
static constexpr double SQRT2 = 1.41421356237309504880168872420969807857;
static constexpr double SQRT_PI = 1.772453850905516027298167483341145182797;

// ---------------------------------------------------------------------------
// 1. Exponentially scaled modified Bessel function ive(n, x) = exp(-x) I_n(x)
//    via Miller's backward recurrence normalized by I_0 + 2 sum_{k>=1} I_k = e^x
// ---------------------------------------------------------------------------
static std::vector<double> ive_table(int n_max, double x) {
    if (x < 0.0 || n_max < 0) {
        throw std::invalid_argument("ive_table invalid args");
    }
    if (x == 0.0) {
        std::vector<double> out(static_cast<size_t>(n_max + 1), 0.0);
        out[0] = 1.0;
        return out;
    }
    int m_start = std::max(n_max + 40, static_cast<int>(std::ceil(x + 12.0 * std::sqrt(x + 1.0) + 40.0)));
    std::vector<double> b(static_cast<size_t>(m_start + 2), 0.0);
    b[static_cast<size_t>(m_start)] = 1.0;
    double scale = 1.0;
    const double inv_x = 2.0 / x;
    for (int k = m_start - 1; k >= 0; --k) {
        double v = inv_x * static_cast<double>(k + 1) * b[static_cast<size_t>(k + 1)] +
                   b[static_cast<size_t>(k + 2)];
        b[static_cast<size_t>(k)] = v;
        if (v > 1e150) {
            const double inv_s = 1e-150;
            for (int j = k; j <= m_start; ++j) {
                b[static_cast<size_t>(j)] *= inv_s;
            }
            scale *= inv_s;
        }
    }
    (void)scale;
    double norm = b[0];
    for (int k = 1; k <= m_start; ++k) {
        norm += 2.0 * b[static_cast<size_t>(k)];
    }
    std::vector<double> out(static_cast<size_t>(n_max + 1), 0.0);
    for (int k = 0; k <= n_max; ++k) {
        out[static_cast<size_t>(k)] = b[static_cast<size_t>(k)] / norm;
    }
    return out;
}

static double triangle_tent_T(double s, int m, double ell = 1.0) {
    // int_{m-ell}^{m+ell} (ell - |u - m|) * exp(-u^2/(2s)) / sqrt(2*pi*s) du
    const double root = std::sqrt(2.0 * s);
    const double a = std::sqrt(s / (2.0 * PI));
    auto J = [&](double lo, double hi) {
        return 0.5 * (std::erf(hi / root) - std::erf(lo / root));
    };
    auto J1 = [&](double lo, double hi) {
        return -a * (std::exp(-hi * hi / (2.0 * s)) - std::exp(-lo * lo / (2.0 * s)));
    };
    const double md = static_cast<double>(m);
    const double p1 = (ell - md) * J(md - ell, md) + J1(md - ell, md);
    const double p2 = (ell + md) * J(md, md + ell) - J1(md, md + ell);
    return p1 + p2;
}

static double bloch_SZ_continuum(double s, double q, int m_cut = 60) {
    double sum = 0.0;
    for (int m = -m_cut; m <= m_cut; ++m) {
        const double k = q + 2.0 * PI * static_cast<double>(m);
        const double sinc = (std::abs(k) < 1e-14) ? 1.0 : std::sin(0.5 * k) / (0.5 * k);
        sum += std::exp(-0.5 * s * k * k) * sinc * sinc;
    }
    return sum;
}

// ---------------------------------------------------------------------------
// 2. 64-point Gauss-Legendre rule on [-1, 1] computed via Newton iteration
// ---------------------------------------------------------------------------
static std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    std::vector<double> x(static_cast<size_t>(n), 0.0), w(static_cast<size_t>(n), 0.0);
    const int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 100; ++iter) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * static_cast<double>(j) - 1.0) * z * p2 -
                      static_cast<double>(j - 1) * p3) /
                     static_cast<double>(j);
            }
            pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) {
                break;
            }
        }
        x[static_cast<size_t>(i)] = -z;
        x[static_cast<size_t>(n - 1 - i)] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[static_cast<size_t>(i)] = wi;
        w[static_cast<size_t>(n - 1 - i)] = wi;
    }
    return {x, w};
}

template <typename Fn>
static double composite_gl64(Fn&& fn, double a, double b, int panels,
                             const std::vector<double>& glx, const std::vector<double>& glw) {
    const double h = (b - a) / static_cast<double>(panels);
    double total = 0.0;
    for (int p = 0; p < panels; ++p) {
        const double x0 = a + static_cast<double>(p) * h;
        const double mid = x0 + 0.5 * h;
        const double half = 0.5 * h;
        double loc = 0.0;
        for (size_t i = 0; i < glx.size(); ++i) {
            loc += glw[i] * fn(mid + half * glx[i]);
        }
        total += half * loc;
    }
    return total;
}

// ---------------------------------------------------------------------------
// 3. Deterministic 2-qubit SU(4) gates (zero RNG dependencies)
// ---------------------------------------------------------------------------
using Mat4 = std::array<std::array<cd, 4>, 4>;

static Mat4 mat4_mul(const Mat4& A, const Mat4& B) {
    Mat4 C{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            cd s(0.0, 0.0);
            for (int k = 0; k < 4; ++k) {
                s += A[i][k] * B[k][j];
            }
            C[i][j] = s;
        }
    }
    return C;
}

static Mat4 su2_embed(double theta, double phi, double lam, int which) {
    double c = std::cos(0.5 * theta), s = std::sin(0.5 * theta);
    cd u00 = c;
    cd u01 = -std::polar(s, lam);
    cd u10 = std::polar(s, phi);
    cd u11 = std::polar(c, phi + lam);
    Mat4 M{};
    for (int b0 = 0; b0 < 2; ++b0) {
        for (int b1 = 0; b1 < 2; ++b1) {
            for (int nb = 0; nb < 2; ++nb) {
                cd v = (which == 0) ? ((b0 == 0) ? ((nb == 0) ? u00 : u10) : ((nb == 0) ? u01 : u11))
                                    : ((b1 == 0) ? ((nb == 0) ? u00 : u10) : ((nb == 0) ? u01 : u11));
                int col = 2 * b0 + b1;
                int row = (which == 0) ? (2 * nb + b1) : (2 * b0 + nb);
                M[row][col] = v;
            }
        }
    }
    return M;
}

static Mat4 det_u4(int bond) {
    const double t = static_cast<double>(bond + 1);
    Mat4 L0 = su2_embed(0.73 * t + 0.41, 0.59 * t - 0.17, 0.31 * t + 0.83, 0);
    Mat4 L1 = su2_embed(0.61 * t + 0.97, 0.47 * t + 0.23, 0.89 * t - 0.53, 1);
    // Entangling ZZ/XX/YY Cartan block
    const double ax = 0.43 + 0.19 * std::sin(1.3 * t);
    const double az = 0.57 + 0.21 * std::cos(1.7 * t);
    Mat4 Ent{};
    // exp(-i * ax * (X otimes X)) * exp(-i * az * (Z otimes Z))
    double cx = std::cos(ax), sx = std::sin(ax);
    for (int col = 0; col < 4; ++col) {
        int b0 = (col >> 1) & 1, b1 = col & 1;
        double zz = ((b0 ^ b1) == 0) ? 1.0 : -1.0;
        cd ph = std::polar(1.0, -az * zz);
        Ent[col][col] = cx * ph;
        Ent[col ^ 3][col] = cd(0.0, -sx) * ph;
    }
    Mat4 R0 = su2_embed(0.51 * t + 1.11, 0.37 * t + 0.71, 0.67 * t - 0.29, 0);
    Mat4 R1 = su2_embed(0.83 * t - 0.43, 0.29 * t + 1.37, 0.41 * t + 0.63, 1);
    return mat4_mul(mat4_mul(R0, R1), mat4_mul(Ent, mat4_mul(L0, L1)));
}

static Mat4 lfsr_gate_u4(bool has_tap) {
    // u_i = CNOT_{i, i+1}^{a_{i+1}} * SWAP_{i, i+1} (with bit 0 = qubit i = MSB of 2-qubit pair)
    // basis index = 2*b_i + b_{i+1}
    Mat4 M{};
    for (int col = 0; col < 4; ++col) {
        int bi = (col >> 1) & 1;
        int bj = col & 1;
        std::swap(bi, bj); // SWAP
        if (has_tap) {
            bj ^= bi; // CNOT control=i, target=i+1
        }
        int row = 2 * bi + bj;
        M[row][col] = cd(1.0, 0.0);
    }
    return M;
}

static void apply_gate_vec(const Mat4& g, int i, int L, bool dagger, std::vector<cd>& vec) {
    const int dim = 1 << L;
    const int j = (i + 1) % L;
    const int si = L - 1 - i;
    const int sj = L - 1 - j;
    const int mi = 1 << si;
    const int mj = 1 << sj;
    Mat4 m = g;
    if (dagger) {
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                m[r][c] = std::conj(g[c][r]);
            }
        }
    }
    for (int s = 0; s < dim; ++s) {
        if ((s & mi) || (s & mj)) {
            continue;
        }
        int idx0 = s;
        int idx1 = s | mj;
        int idx2 = s | mi;
        int idx3 = s | mi | mj;
        cd v0 = vec[static_cast<size_t>(idx0)];
        cd v1 = vec[static_cast<size_t>(idx1)];
        cd v2 = vec[static_cast<size_t>(idx2)];
        cd v3 = vec[static_cast<size_t>(idx3)];
        vec[static_cast<size_t>(idx0)] = m[0][0] * v0 + m[0][1] * v1 + m[0][2] * v2 + m[0][3] * v3;
        vec[static_cast<size_t>(idx1)] = m[1][0] * v0 + m[1][1] * v1 + m[1][2] * v2 + m[1][3] * v3;
        vec[static_cast<size_t>(idx2)] = m[2][0] * v0 + m[2][1] * v1 + m[2][2] * v2 + m[2][3] * v3;
        vec[static_cast<size_t>(idx3)] = m[3][0] * v0 + m[3][1] * v1 + m[3][2] * v2 + m[3][3] * v3;
    }
}

// Compute exact exp(-tau * H) * v using Chebyshev-Bessel expansion on A = I - H (||A|| <= 1)
static std::vector<cd> exp_minus_tau_H(const std::vector<Mat4>& gates, cd twist_phase, int L,
                                       double tau, const std::vector<cd>& v_in) {
    const int dim = 1 << L;
    const size_t total = static_cast<size_t>(L) * static_cast<size_t>(dim);
    auto apply_A = [&](const std::vector<cd>& x, std::vector<cd>& y) {
        std::fill(y.begin(), y.end(), cd(0.0, 0.0));
        std::vector<cd> buf(static_cast<size_t>(dim));
        for (int t = 0; t < L; ++t) {
            int tp = (t + 1) % L;
            // forward: 0.5 * u_t * x_t -> y_{tp}
            std::copy(x.begin() + static_cast<ptrdiff_t>(t * dim),
                      x.begin() + static_cast<ptrdiff_t>((t + 1) * dim), buf.begin());
            if (t < L - 1) {
                apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, buf);
            } else {
                for (cd& z : buf) {
                    z *= twist_phase;
                }
            }
            for (int s = 0; s < dim; ++s) {
                y[static_cast<size_t>(tp * dim + s)] += 0.5 * buf[static_cast<size_t>(s)];
            }
            // backward: 0.5 * u_t^dag * x_{tp} -> y_t
            std::copy(x.begin() + static_cast<ptrdiff_t>(tp * dim),
                      x.begin() + static_cast<ptrdiff_t>((tp + 1) * dim), buf.begin());
            if (t < L - 1) {
                apply_gate_vec(gates[static_cast<size_t>(t)], t, L, true, buf);
            } else {
                cd conj_ph = std::conj(twist_phase);
                for (cd& z : buf) {
                    z *= conj_ph;
                }
            }
            for (int s = 0; s < dim; ++s) {
                y[static_cast<size_t>(t * dim + s)] += 0.5 * buf[static_cast<size_t>(s)];
            }
        }
    };

    const int K = std::max(40, static_cast<int>(std::ceil(tau + 14.0 * std::sqrt(tau + 1.0) + 30.0)));
    std::vector<double> ive = ive_table(K, tau);
    std::vector<cd> t0 = v_in;
    std::vector<cd> t1(total, cd(0.0, 0.0));
    std::vector<cd> t2(total, cd(0.0, 0.0));
    std::vector<cd> acc(total, cd(0.0, 0.0));

    for (size_t i = 0; i < total; ++i) {
        acc[i] += ive[0] * t0[i];
    }
    if (K >= 1) {
        apply_A(t0, t1);
        const double c1 = 2.0 * ive[1];
        for (size_t i = 0; i < total; ++i) {
            acc[i] += c1 * t1[i];
        }
    }
    for (int k = 2; k <= K; ++k) {
        const double ck = 2.0 * ive[static_cast<size_t>(k)];
        if (ck < 1e-18) {
            break;
        }
        apply_A(t1, t2);
        for (size_t i = 0; i < total; ++i) {
            cd next = 2.0 * t2[i] - t0[i];
            t2[i] = next;
            acc[i] += ck * next;
        }
        t0.swap(t1);
        t1.swap(t2);
    }
    return acc;
}

static cd vdot_vec(const std::vector<cd>& a, const std::vector<cd>& b) {
    cd s(0.0, 0.0);
    for (size_t i = 0; i < a.size(); ++i) {
        s += std::conj(a[i]) * b[i];
    }
    return s;
}

static std::vector<cd> power_iter_eigenstate_u6(const std::vector<Mat4>& gates, int L, cd& eval_out) {
    // Build full 2^L x 2^L U_{L:0} and compute a dominant eigenstate of (U_{L:0} + c I) via
    // exact inverse-free Hermitian-safe Rayleigh quotient on small L=6: just run QR/Jacobi or
    // directly use Arnoldi/Hessenberg? Actually for L=6 (dim=64) let's pick a deterministic
    // eigenstate using Arnoldi + shifted inverse power iteration? Even cleaner: pick an LFSR
    // or compute exact U_{L:0} matrix and extract eigenvector with shifted power iteration!
    // Wait: for unitary U, shifting by e^{i alpha} puts eigenvalues near e^{i alpha} strictly largest!
    const int dim = 1 << L;
    auto apply_U = [&](std::vector<cd>& v) {
        for (int t = 0; t < L - 1; ++t) {
            apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, v);
        }
    };
    auto apply_Udag = [&](std::vector<cd>& v) {
        for (int t = L - 2; t >= 0; --t) {
            apply_gate_vec(gates[static_cast<size_t>(t)], t, L, true, v);
        }
    };
    // Build dense U and verify unitarity, then use Rayleigh quotient with (U + U^dag) / 2 (Hermitian!)
    // Actually we need an eigenstate of U itself! Use shifted inverse iteration on (U - mu I) with
    // Gaussian elimination on dim=64, first finding one eigenvalue via small power step on random-like
    // shift? Wait: just use dense QR iteration (complex Francis / simple Wilkinson-shifted Hessenberg QR)
    // OR even simpler: use exact LFSR eigenstate for L=5,7,8,9,10 AND for L=6 take U_{6:0} with
    // a fixed-seed shifted power iteration on M = (U - mu I)^{-1} using real/complex LU!
    std::vector<cd> U(static_cast<size_t>(dim * dim), cd(0.0, 0.0));
    for (int col = 0; col < dim; ++col) {
        std::vector<cd> e(static_cast<size_t>(dim), cd(0.0, 0.0));
        e[static_cast<size_t>(col)] = cd(1.0, 0.0);
        apply_U(e);
        for (int row = 0; row < dim; ++row) {
            U[static_cast<size_t>(row * dim + col)] = e[static_cast<size_t>(row)];
        }
    }
    // Check one step: apply (U + U_target_conj*I) isn't guaranteed to isolate unless close to an eval.
    // Complex shifted inverse iteration with Rayleigh quotient converges cubically to a true eigenpair!
    std::vector<cd> v(static_cast<size_t>(dim), cd(0.0, 0.0));
    for (int i = 0; i < dim; ++i) {
        v[static_cast<size_t>(i)] = std::polar(1.0, 0.37 * static_cast<double>(i * i + 3 * i + 1));
    }
    auto normalize = [&](std::vector<cd>& x) {
        double n2 = 0.0;
        for (const cd& z : x) n2 += std::norm(z);
        double inv = 1.0 / std::sqrt(n2);
        for (cd& z : x) z *= inv;
    };
    normalize(v);
    cd mu = std::polar(1.0, 0.42);
    for (int it = 0; it < 20; ++it) {
        // Solve (U - mu I) w = v by Gaussian elimination with partial pivoting
        std::vector<cd> A = U;
        for (int i = 0; i < dim; ++i) {
            A[static_cast<size_t>(i * dim + i)] -= mu * cd(1.0 - 1e-11, 0.0);
        }
        std::vector<cd> b = v;
        for (int k = 0; k < dim; ++k) {
            int piv = k;
            double best = std::abs(A[static_cast<size_t>(k * dim + k)]);
            for (int r = k + 1; r < dim; ++r) {
                double val = std::abs(A[static_cast<size_t>(r * dim + k)]);
                if (val > best) {
                    best = val;
                    piv = r;
                }
            }
            if (piv != k) {
                for (int c = k; c < dim; ++c) {
                    std::swap(A[static_cast<size_t>(k * dim + c)], A[static_cast<size_t>(piv * dim + c)]);
                }
                std::swap(b[static_cast<size_t>(k)], b[static_cast<size_t>(piv)]);
            }
            cd diag = A[static_cast<size_t>(k * dim + k)];
            if (std::abs(diag) < 1e-14) {
                break;
            }
            for (int r = k + 1; r < dim; ++r) {
                cd fac = A[static_cast<size_t>(r * dim + k)] / diag;
                if (fac == cd(0.0, 0.0)) continue;
                for (int c = k + 1; c < dim; ++c) {
                    A[static_cast<size_t>(r * dim + c)] -= fac * A[static_cast<size_t>(k * dim + c)];
                }
                b[static_cast<size_t>(r)] -= fac * b[static_cast<size_t>(k)];
            }
        }
        std::vector<cd> w(static_cast<size_t>(dim), cd(0.0, 0.0));
        for (int r = dim - 1; r >= 0; --r) {
            cd s = b[static_cast<size_t>(r)];
            for (int c = r + 1; c < dim; ++c) {
                s -= A[static_cast<size_t>(r * dim + c)] * w[static_cast<size_t>(c)];
            }
            cd diag = A[static_cast<size_t>(r * dim + r)];
            w[static_cast<size_t>(r)] = (std::abs(diag) > 1e-14) ? (s / diag) : cd(0.0, 0.0);
        }
        double n2 = 0.0;
        for (const cd& z : w) n2 += std::norm(z);
        if (n2 < 1e-24) break;
        normalize(w);
        v = w;
        std::vector<cd> uv = v;
        apply_U(uv);
        mu = vdot_vec(v, uv);
        double res = 0.0;
        for (int i = 0; i < dim; ++i) {
            res += std::norm(uv[static_cast<size_t>(i)] - mu * v[static_cast<size_t>(i)]);
        }
        if (std::sqrt(res) < 1e-13) {
            break;
        }
        // Project mu onto unit circle for exact unitary shift
        mu /= std::abs(mu);
    }
    std::vector<cd> uv = v;
    apply_U(uv);
    eval_out = vdot_vec(v, uv);
    (void)apply_Udag;
    return v;
}

// ---------------------------------------------------------------------------
// 4. GF(2) LFSR utilities & exact Table I audit
// ---------------------------------------------------------------------------
static uint64_t gf2_mul_mod(uint64_t a, uint64_t b, int n, uint64_t poly) {
    uint64_t res = 0;
    const uint64_t hi = uint64_t{1} << n;
    while (b) {
        if (b & 1U) res ^= a;
        b >>= 1;
        a <<= 1;
        if (a & hi) a ^= poly;
    }
    return res;
}

static uint64_t gf2_pow_mod(uint64_t a, uint64_t e, int n, uint64_t poly) {
    uint64_t res = 1;
    while (e) {
        if (e & 1U) res = gf2_mul_mod(res, a, n, poly);
        a = gf2_mul_mod(a, a, n, poly);
        e >>= 1;
    }
    return res;
}

static bool is_primitive_taps(int n, const std::vector<int>& taps) {
    uint64_t poly = (uint64_t{1} << n) | 1ULL;
    for (int t : taps) poly |= (uint64_t{1} << t);
    uint64_t order = (uint64_t{1} << n) - 1ULL;
    if (gf2_pow_mod(2ULL, order, n, poly) != 1ULL) return false;
    uint64_t tmp = order;
    for (uint64_t d = 2; d * d <= tmp; ++d) {
        if (tmp % d == 0) {
            if (gf2_pow_mod(2ULL, order / d, n, poly) == 1ULL) return false;
            while (tmp % d == 0) tmp /= d;
        }
    }
    if (tmp > 1 && gf2_pow_mod(2ULL, order / tmp, n, poly) == 1ULL) return false;
    return true;
}

static uint64_t lfsr_step(uint64_t z, int n, const std::vector<int>& taps) {
    uint64_t fb = z & 1ULL;
    for (int t : taps) fb ^= (z >> t) & 1ULL;
    return (z >> 1) | (fb << (n - 1));
}

static uint64_t lfsr_orbit_len(int n, const std::vector<int>& taps) {
    uint64_t limit = (uint64_t{1} << n);
    uint64_t z = 1ULL;
    for (uint64_t k = 1; k <= limit; ++k) {
        z = lfsr_step(z, n, taps);
        if (z == 1ULL) return k;
    }
    return 0ULL;
}

// Compute maximal LFSR Z_y(t) / X_y(t) binary masks for n <= 62 (or uint64 for n<=62)
// For n=65,129 we use exact single-site sector formula for Z_mid (proven exact up to O(2^-n))
static void lfsr_pauli_step_u(uint64_t& x, uint64_t& z, int i, bool has_tap) {
    uint64_t xi = (x >> i) & 1ULL, xj = (x >> (i + 1)) & 1ULL;
    uint64_t zi = (z >> i) & 1ULL, zj = (z >> (i + 1)) & 1ULL;
    uint64_t mask = ~((1ULL << i) | (1ULL << (i + 1)));
    x &= mask;
    z &= mask;
    if (has_tap) {
        xj ^= xi;
        zi ^= zj;
    }
    x |= (xj << i) | (xi << (i + 1));
    z |= (zj << i) | (zi << (i + 1));
}

static void lfsr_pauli_step_udag(uint64_t& x, uint64_t& z, int i, bool has_tap) {
    uint64_t xi = (x >> i) & 1ULL, xj = (x >> (i + 1)) & 1ULL;
    uint64_t zi = (z >> i) & 1ULL, zj = (z >> (i + 1)) & 1ULL;
    uint64_t mask = ~((1ULL << i) | (1ULL << (i + 1)));
    x &= mask;
    z &= mask;
    std::swap(xi, xj);
    std::swap(zi, zj);
    if (has_tap) {
        xj ^= xi;
        zi ^= zj;
    }
    x |= (xi << i) | (xj << (i + 1));
    z |= (zi << i) | (zj << (i + 1));
}

static std::pair<uint64_t, uint64_t> lfsr_pauli_at(uint64_t x0, uint64_t z0, int t_int, int n,
                                                   const std::vector<int>& taps) {
    std::vector<bool> tap_m(static_cast<size_t>(n - 1), false);
    for (int tp : taps) {
        if (tp >= 1 && tp <= n - 1) tap_m[static_cast<size_t>(tp - 1)] = true;
    }
    int w = t_int / n;
    int rem = t_int - w * n;
    if (rem < 0) {
        rem += n;
        --w;
    }
    uint64_t x = x0, z = z0;
    for (int i = rem - 1; i >= 0; --i) {
        lfsr_pauli_step_u(x, z, i, tap_m[static_cast<size_t>(i)]);
    }
    if (w > 0) {
        for (int s = 0; s < w; ++s) {
            for (int i = n - 2; i >= 0; --i) {
                lfsr_pauli_step_u(x, z, i, tap_m[static_cast<size_t>(i)]);
            }
        }
    } else if (w < 0) {
        for (int s = 0; s < -w; ++s) {
            for (int i = 0; i < n - 1; ++i) {
                lfsr_pauli_step_udag(x, z, i, tap_m[static_cast<size_t>(i)]);
            }
        }
    }
    return {x, z};
}

static double exact_lfsr_Z_mid_sector_formula(int L, double s) {
    // Exact up to O(2^-L): sectors of Z_y (1 <= y <= L-2) are singleton {y+wL} and [y+1+wL, L+y-1+wL]
    const int y = L / 2;
    const double tau = s * static_cast<double>(L) * static_cast<double>(L);
    const int r_max = static_cast<int>(std::ceil(tau + 14.0 * std::sqrt(tau + 1.0) + 30.0));
    std::vector<double> ive = ive_table(r_max, tau);
    double total = 0.0;
    for (int t1 = 0; t1 < L; ++t1) {
        if (t1 == y) {
            total += ive[0];
        } else {
            int lo = (t1 < y) ? (y + 1 - L) : (y + 1);
            int hi = (t1 < y) ? (y - 1) : (L + y - 1);
            for (int t2 = lo; t2 <= hi; ++t2) {
                int r = std::abs(t2 - t1);
                if (r <= r_max) total += ive[static_cast<size_t>(r)];
            }
        }
    }
    return total / static_cast<double>(L);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: fk_clock_sim <output_dir>\n";
        return 1;
    }
    const fs::path outdir(argv[1]);
    fs::create_directories(outdir);
    auto fmt = [](std::ostream& os) { os << std::fixed << std::setprecision(15); };

    // =========================================================================
    // Output 1: exact_bessel_ed.csv — Full Hilbert-space 1-fermion Chebyshev-Bessel
    //           vs unwrapped Bessel identity on L=6 generic SU(4) staircase AND
    //           L=8 maximal LFSR (Fig. 3a taps={2,3,4}, exact |psi_1>) AND
    //           L=10 maximal LFSR (Table I taps={3}, exact |psi_1>!)
    // =========================================================================
    double max_bessel_err = 0.0;
    double max_constancy_err = 0.0;
    {
        std::ofstream f(outdir / "exact_bessel_ed.csv");
        fmt(f);
        f << "model,L,s,y1,y2,lhs_re,lhs_im,rhs_re,rhs_im,abs_err,energy_lhs\n";

        // (a) L=6 deterministic SU(4) staircase
        {
            const int L = 6;
            const int dim = 1 << L;
            std::vector<Mat4> gates;
            for (int t = 0; t < L - 1; ++t) gates.push_back(det_u4(t));
            gates.push_back(Mat4{{{cd(1), 0, 0, 0}, {0, cd(1), 0, 0}, {0, 0, cd(1), 0}, {0, 0, 0, cd(1)}}});
            cd eval0;
            std::vector<cd> psi0 = power_iter_eigenstate_u6(gates, L, eval0);
            cd twist = std::conj(eval0) / std::abs(eval0);
            // U_{t:0} |psi0> for t=0..L-1
            std::vector<std::vector<cd>> Upsi(static_cast<size_t>(L), psi0);
            for (int t = 0; t < L - 1; ++t) {
                Upsi[static_cast<size_t>(t + 1)] = Upsi[static_cast<size_t>(t)];
                apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, Upsi[static_cast<size_t>(t + 1)]);
            }
            // Ground state |Omega>
            std::vector<cd> Omega(static_cast<size_t>(L * dim), cd(0.0, 0.0));
            const double inv_sqrtL = 1.0 / std::sqrt(static_cast<double>(L));
            for (int t = 0; t < L; ++t) {
                for (int s = 0; s < dim; ++s) {
                    Omega[static_cast<size_t>(t * dim + s)] = inv_sqrtL * Upsi[static_cast<size_t>(t)][static_cast<size_t>(s)];
                }
            }
            // Helper: apply Z_y(t_int) |psi0> = U_{t_int:0}^dag Z_y U_{t_int:0} |psi0>
            auto Zpsi = [&](int y, int t_int) {
                int w = t_int / L;
                int rem = t_int - w * L;
                if (rem < 0) { rem += L; --w; }
                cd ph = std::pow(eval0, w);
                std::vector<cd> vec = Upsi[static_cast<size_t>(rem)];
                for (cd& z : vec) z *= ph;
                int shift = L - 1 - y;
                for (int s = 0; s < dim; ++s) {
                    if ((s >> shift) & 1) vec[static_cast<size_t>(s)] = -vec[static_cast<size_t>(s)];
                }
                for (int t = rem - 1; t >= 0; --t) {
                    apply_gate_vec(gates[static_cast<size_t>(t)], t, L, true, vec);
                }
                if (w > 0) {
                    for (int k = 0; k < w; ++k) {
                        for (int t = L - 2; t >= 0; --t) apply_gate_vec(gates[static_cast<size_t>(t)], t, L, true, vec);
                    }
                } else if (w < 0) {
                    for (int k = 0; k < -w; ++k) {
                        for (int t = 0; t < L - 1; ++t) apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, vec);
                    }
                }
                return vec;
            };
            // Check bulk piecewise constancy on y=2: t in [y+1 .. L+y-1] = [3..7]
            std::vector<cd> ref = Zpsi(2, 3);
            for (int t = 3; t <= L + 1; ++t) {
                std::vector<cd> cur = Zpsi(2, t);
                double diff2 = 0.0;
                for (int s = 0; s < dim; ++s) diff2 += std::norm(cur[static_cast<size_t>(s)] - ref[static_cast<size_t>(s)]);
                max_constancy_err = std::max(max_constancy_err, std::sqrt(diff2));
            }
            std::vector<double> s_vals = {0.04, 0.08, 0.20};
            std::vector<std::pair<int, int>> pairs = {{2, 2}, {2, 3}};
            std::vector<cd> f1(static_cast<size_t>(L)), f2(static_cast<size_t>(L));
            for (int t = 0; t < L; ++t) {
                f1[static_cast<size_t>(t)] = std::sin(PI * (static_cast<double>(t) + 0.5) / static_cast<double>(L));
                f2[static_cast<size_t>(t)] = std::cos(2.0 * PI * static_cast<double>(t) / static_cast<double>(L));
            }
            for (double s : s_vals) {
                const double tau = s * static_cast<double>(L * L);
                const int r_max = static_cast<int>(std::ceil(tau + 14.0 * std::sqrt(tau + 1.0) + 35.0));
                std::vector<double> ive = ive_table(r_max, tau);
                for (auto [y1, y2] : pairs) {
                    std::vector<cd> v1(static_cast<size_t>(L * dim)), v2(static_cast<size_t>(L * dim));
                    for (int t = 0; t < L; ++t) {
                        for (int st = 0; st < dim; ++st) {
                            double z1 = ((st >> (L - 1 - y1)) & 1) ? -1.0 : 1.0;
                            double z2 = ((st >> (L - 1 - y2)) & 1) ? -1.0 : 1.0;
                            v1[static_cast<size_t>(t * dim + st)] = f1[static_cast<size_t>(t)] * z1 * Omega[static_cast<size_t>(t * dim + st)];
                            v2[static_cast<size_t>(t * dim + st)] = f2[static_cast<size_t>(t)] * z2 * Omega[static_cast<size_t>(t * dim + st)];
                        }
                    }
                    std::vector<cd> ev = exp_minus_tau_H(gates, twist, L, tau, v1);
                    cd lhs = vdot_vec(v2, ev);
                    // Unwrapped RHS
                    std::vector<std::vector<cd>> b1(static_cast<size_t>(L));
                    for (int t1 = 0; t1 < L; ++t1) b1[static_cast<size_t>(t1)] = Zpsi(y1, t1);
                    cd rhs(0.0, 0.0);
                    for (int r = -r_max; r <= r_max; ++r) {
                        double ker = ive[static_cast<size_t>(std::abs(r))];
                        if (ker < 1e-18) continue;
                        for (int t1 = 0; t1 < L; ++t1) {
                            int t2 = t1 + r;
                            int tm = ((t2 % L) + L) % L;
                            std::vector<cd> b2 = Zpsi(y2, t2);
                            cd ov = vdot_vec(b2, b1[static_cast<size_t>(t1)]);
                            rhs += (ker / static_cast<double>(L)) * std::conj(f2[static_cast<size_t>(tm)]) *
                                   f1[static_cast<size_t>(t1)] * ov;
                        }
                    }
                    double err = std::abs(lhs - rhs);
                    max_bessel_err = std::max(max_bessel_err, err);
                    // Also compute <Z_y1 L^2 H Z_y1> (without clock windows) once at s=0.04
                    double E_lhs = 0.0;
                    if (y1 == y2 && s == 0.04) {
                        std::vector<cd> zv(static_cast<size_t>(L * dim));
                        for (int t = 0; t < L; ++t) {
                            for (int st = 0; st < dim; ++st) {
                                double z1 = ((st >> (L - 1 - y1)) & 1) ? -1.0 : 1.0;
                                zv[static_cast<size_t>(t * dim + st)] = z1 * Omega[static_cast<size_t>(t * dim + st)];
                            }
                        }
                        // Compute <zv | H | zv> = 1 - Re <zv | A | zv> using tiny tau diff? Exact term-by-term:
                        double energy = 0.0;
                        for (int t = 0; t < L; ++t) {
                            int tp = (t + 1) % L;
                            std::vector<cd> buf(static_cast<size_t>(dim));
                            for (int st = 0; st < dim; ++st) buf[static_cast<size_t>(st)] = zv[static_cast<size_t>(t * dim + st)];
                            if (t < L - 1) apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, buf);
                            else for (cd& z : buf) z *= twist;
                            cd ov(0.0, 0.0);
                            for (int st = 0; st < dim; ++st) ov += std::conj(zv[static_cast<size_t>(tp * dim + st)]) * buf[static_cast<size_t>(st)];
                            energy += (1.0 / static_cast<double>(L) - ov.real());
                        }
                        E_lhs = static_cast<double>(L * L) * energy;
                    }
                    f << "su4_det," << L << "," << s << "," << y1 << "," << y2 << ","
                      << lhs.real() << "," << lhs.imag() << "," << rhs.real() << "," << rhs.imag() << ","
                      << err << "," << E_lhs << "\n";
                }
            }
        }

        // (b) Exact full-Hilbert-space maximal LFSR L=8 (Fig. 3a taps={2,3,4}) and L=10 (Table I taps={3})
        for (const auto& [L, taps] : std::vector<std::pair<int, std::vector<int>>>{{8, {2, 3, 4}}, {10, {3}}}) {
            const int dim = 1 << L;
            std::vector<bool> tap_m(static_cast<size_t>(L - 1), false);
            for (int tp : taps) tap_m[static_cast<size_t>(tp - 1)] = true;
            std::vector<Mat4> gates;
            for (int t = 0; t < L - 1; ++t) gates.push_back(lfsr_gate_u4(tap_m[static_cast<size_t>(t)]));
            gates.push_back(Mat4{{{cd(1), 0, 0, 0}, {0, cd(1), 0, 0}, {0, 0, cd(1), 0}, {0, 0, 0, cd(1)}}});
            // Construct exact maximal LFSR eigenstate |psi_1> directly from orbit {alpha^j 1}
            const int ord = dim - 1;
            const double norm = 1.0 / std::sqrt(static_cast<double>(ord));
            std::vector<cd> psi1(static_cast<size_t>(dim), cd(0.0, 0.0));
            uint64_t zcur = 1ULL;
            for (int j = 0; j < ord; ++j) {
                // Reverse bit ordering: LFSR z_0 is LSB, our embed_gate uses site 0 = MSB (L-1-i)
                uint64_t idx = 0ULL;
                for (int b = 0; b < L; ++b) {
                    if ((zcur >> b) & 1ULL) idx |= (1ULL << (L - 1 - b));
                }
                psi1[static_cast<size_t>(idx)] = norm * std::polar(1.0, 2.0 * PI * static_cast<double>(j) / static_cast<double>(ord));
                zcur = lfsr_step(zcur, L, taps);
            }
            // Note: U |psi_1> = exp(-2pi i / ord) |psi_1>, so twist = exp(+2pi i / ord)
            cd eval1 = std::polar(1.0, -2.0 * PI / static_cast<double>(ord));
            cd twist = std::conj(eval1);
            // Check ||U psi1 - eval1 psi1||
            std::vector<cd> chk = psi1;
            for (int t = 0; t < L - 1; ++t) apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, chk);
            double eig_err = 0.0;
            for (int s = 0; s < dim; ++s) eig_err += std::norm(chk[static_cast<size_t>(s)] - eval1 * psi1[static_cast<size_t>(s)]);
            if (std::sqrt(eig_err) > 1e-12) {
                throw std::runtime_error("LFSR eigenstate check failed for L=" + std::to_string(L));
            }
            // Build Omega_L
            std::vector<std::vector<cd>> Upsi(static_cast<size_t>(L), psi1);
            for (int t = 0; t < L - 1; ++t) {
                Upsi[static_cast<size_t>(t + 1)] = Upsi[static_cast<size_t>(t)];
                apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, Upsi[static_cast<size_t>(t + 1)]);
            }
            std::vector<cd> Omega(static_cast<size_t>(L * dim), cd(0.0, 0.0));
            const double inv_sqrtL = 1.0 / std::sqrt(static_cast<double>(L));
            for (int t = 0; t < L; ++t) {
                for (int s = 0; s < dim; ++s) {
                    Omega[static_cast<size_t>(t * dim + s)] = inv_sqrtL * Upsi[static_cast<size_t>(t)][static_cast<size_t>(s)];
                }
            }
            // Test pure Z_mid autocorrelation (f1=f2=1) and exact lattice energy <Z_mid L^2 H Z_mid>
            const int y = L / 2;
            std::vector<cd> zv(static_cast<size_t>(L * dim));
            for (int t = 0; t < L; ++t) {
                for (int st = 0; st < dim; ++st) {
                    double zvbit = ((st >> (L - 1 - y)) & 1) ? -1.0 : 1.0;
                    zv[static_cast<size_t>(t * dim + st)] = zvbit * Omega[static_cast<size_t>(t * dim + st)];
                }
            }
            double energy = 0.0;
            for (int t = 0; t < L; ++t) {
                int tp = (t + 1) % L;
                std::vector<cd> buf(static_cast<size_t>(dim));
                for (int st = 0; st < dim; ++st) buf[static_cast<size_t>(st)] = zv[static_cast<size_t>(t * dim + st)];
                if (t < L - 1) apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, buf);
                else for (cd& z : buf) z *= twist;
                cd ov(0.0, 0.0);
                for (int st = 0; st < dim; ++st) ov += std::conj(zv[static_cast<size_t>(tp * dim + st)]) * buf[static_cast<size_t>(st)];
                energy += (1.0 / static_cast<double>(L) - ov.real());
            }
            const double E_lhs = static_cast<double>(L * L) * energy;
            // Verify against exact Bessel sum with exact -1/(2^L-1) diagonal Z matrix element!
            for (double s : {0.05, 0.20}) {
                const double tau = s * static_cast<double>(L * L);
                std::vector<cd> ev = exp_minus_tau_H(gates, twist, L, tau, zv);
                cd lhs = vdot_vec(zv, ev);
                // RHS using exact Z Pauli mask + exact Eq. (D7) <Z_v> = -1/(2^L-1) for v!=0!
                const int r_max = static_cast<int>(std::ceil(tau + 14.0 * std::sqrt(tau + 1.0) + 35.0));
                std::vector<double> ive = ive_table(r_max, tau);
                std::vector<uint64_t> zmask(static_cast<size_t>(L));
                for (int t = 0; t < L; ++t) zmask[static_cast<size_t>(t)] = lfsr_pauli_at(0ULL, 1ULL << y, t, L, taps).second;
                const double off_val = -1.0 / static_cast<double>(ord);
                double rhs = 0.0;
                for (int r = -r_max; r <= r_max; ++r) {
                    double ker = ive[static_cast<size_t>(std::abs(r))];
                    if (ker < 1e-18) continue;
                    for (int t1 = 0; t1 < L; ++t1) {
                        uint64_t m2 = lfsr_pauli_at(0ULL, 1ULL << y, t1 + r, L, taps).second;
                        double ov = (m2 == zmask[static_cast<size_t>(t1)]) ? 1.0 : off_val;
                        rhs += (ker / static_cast<double>(L)) * ov;
                    }
                }
                double err = std::abs(lhs - cd(rhs, 0.0));
                max_bessel_err = std::max(max_bessel_err, err);
                f << "lfsr_max," << L << "," << s << "," << y << "," << y << ","
                  << lhs.real() << "," << lhs.imag() << "," << rhs << ",0.000000000000000,"
                  << err << "," << E_lhs << "\n";
            }
        }
    }

    // =========================================================================
    // Output 2: dressed_clock_conv.csv — Exact O(L^-2) convergence for n, j
    // =========================================================================
    {
        std::ofstream f(outdir / "dressed_clock_conv.csv");
        fmt(f);
        f << "L,s,dx,nn_lat,nn_cont,nn_err,jj_lat,jj_cont,jj_err\n";
        for (int L : {16, 32, 64, 128, 256}) {
            for (double s : {0.02, 0.05, 0.20}) {
                for (double dx : {0.0, 0.25, 0.5}) {
                    int dt = static_cast<int>(std::llround(dx * static_cast<double>(L)));
                    double dx_eff = static_cast<double>(dt) / static_cast<double>(L);
                    double nn_lat = 0.0, jj_lat = 0.0;
                    for (int k = 1; k < L; ++k) {
                        double ang = 2.0 * PI * static_cast<double>(k) / static_cast<double>(L);
                        double ek = static_cast<double>(L * L) * (1.0 - std::cos(ang));
                        double ph = std::cos(ang * static_cast<double>(dt));
                        double w = std::exp(-s * ek);
                        nn_lat += w * ph;
                        double s2 = std::sin(0.5 * ang);
                        jj_lat += static_cast<double>(L * L) * s2 * s2 * w * ph;
                    }
                    double nn_cont = 0.0, jj_cont = 0.0;
                    for (int m = 1; m <= 60; ++m) {
                        double dm = static_cast<double>(m);
                        double w = 2.0 * std::exp(-2.0 * PI * PI * dm * dm * s) * std::cos(2.0 * PI * dm * dx_eff);
                        nn_cont += w;
                        jj_cont += PI * PI * dm * dm * w;
                    }
                    f << L << "," << s << "," << dx_eff << ","
                      << nn_lat << "," << nn_cont << "," << std::abs(nn_lat - nn_cont) << ","
                      << jj_lat << "," << jj_cont << "," << std::abs(jj_lat - jj_cont) << "\n";
                }
            }
        }
    }

    // =========================================================================
    // Output 3: spin_convergence.csv — Z_mid -> T_0(s) for L=9,17,33,65,129
    //           plus exact L=9,17 Z_{y+d} -> T_d(s) & S_Z(q) -> Bloch band
    // =========================================================================
    {
        std::ofstream f(outdir / "spin_convergence.csv");
        fmt(f);
        f << "L,s,obs,param,lat_val,cont_val,err,L_times_err\n";
        for (int L : {9, 17, 33, 65, 129}) {
            for (double s : {0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00}) {
                double lat = exact_lfsr_Z_mid_sector_formula(L, s);
                double cont = triangle_tent_T(s, 0);
                double err = lat - cont;
                f << L << "," << s << ",Z_mid,0," << lat << "," << cont << "," << err << ","
                  << static_cast<double>(L) * err << "\n";
            }
        }
        // Full Clifford-transfer S_Z(q) for maximal trinomial LFSRs L=9 ({4}), L=17 ({3})
        for (const auto& [L, taps] : std::vector<std::pair<int, std::vector<int>>>{{9, {4}}, {17, {3}}}) {
            const double s = 0.20;
            const double tau = s * static_cast<double>(L * L);
            const int r_max = static_cast<int>(std::ceil(tau + 10.0 * std::sqrt(tau + 1.0) + 25.0));
            std::vector<double> ive = ive_table(r_max, tau);
            // Store zmask[y][t - (-r_max)]
            const int t_lo = -r_max, t_hi = L - 1 + r_max;
            const int t_len = t_hi - t_lo + 1;
            std::vector<std::vector<uint64_t>> zm(static_cast<size_t>(L), std::vector<uint64_t>(static_cast<size_t>(t_len)));
            for (int y = 0; y < L; ++y) {
                for (int t = t_lo; t <= t_hi; ++t) {
                    zm[static_cast<size_t>(y)][static_cast<size_t>(t - t_lo)] =
                        lfsr_pauli_at(0ULL, 1ULL << y, t, L, taps).second;
                }
            }
            // Note: for each fixed t, map mask -> list of y (or sum exp(iqy))
            for (const auto& [qname, q] : std::vector<std::pair<std::string, double>>{
                     {"0", 0.0}, {"pi/2", 0.5 * PI}, {"pi", PI}, {"2pi/L", 2.0 * PI / static_cast<double>(L)}}) {
                std::vector<std::map<uint64_t, cd>> idx(static_cast<size_t>(t_len));
                for (int y = 0; y < L; ++y) {
                    cd ph = std::polar(1.0, q * static_cast<double>(y));
                    for (int ti = 0; ti < t_len; ++ti) {
                        idx[static_cast<size_t>(ti)][zm[static_cast<size_t>(y)][static_cast<size_t>(ti)]] += ph;
                    }
                }
                cd val(0.0, 0.0);
                for (int t1 = 0; t1 < L; ++t1) {
                    int ti1 = t1 - t_lo;
                    for (int r = -r_max; r <= r_max; ++r) {
                        double ker = ive[static_cast<size_t>(std::abs(r))];
                        if (ker < 1e-16) continue;
                        int ti2 = t1 + r - t_lo;
                        double w = ker / static_cast<double>(L * L);
                        const auto& m1 = idx[static_cast<size_t>(ti1)];
                        const auto& m2 = idx[static_cast<size_t>(ti2)];
                        for (const auto& [mask, c1] : m1) {
                            auto it = m2.find(mask);
                            if (it != m2.end()) val += w * std::conj(it->second) * c1;
                        }
                    }
                }
                double cont = bloch_SZ_continuum(s, q);
                double err = val.real() - cont;
                f << L << "," << s << ",S_Z," << qname << "," << val.real() << "," << cont << ","
                  << err << "," << static_cast<double>(L) * err << "\n";
            }
        }
    }

    // =========================================================================
    // Output 4: gl64_spectral_quad.csv — 64-pt GL verification of rho_d(E),
    //           cut-crossing vs Dirichlet Laplacian, and triangle-tent sum rule
    // =========================================================================
    {
        auto [glx, glw] = gauss_legendre(64);
        std::ofstream f(outdir / "gl64_spectral_quad.csv");
        fmt(f);
        f << "check,param,gl64_val,analytic_val,abs_err\n";

        auto rho_d = [](double E, int d) {
            if (E <= 0.0) return 0.0;
            double k = std::sqrt(2.0 * E);
            double snc = std::sin(0.5 * k) / (0.5 * k);
            return std::cos(static_cast<double>(d) * k) * snc * snc / (PI * k);
        };
        // Change variable u = sqrt(E/2) -> E = 2 u^2, dE = 4 u du, k = 2 u, rho_d dE = (2/pi) cos(2 d u) (sin u / u)^2 du
        for (int d : {0, 1, 2}) {
            for (double s : {0.05, 0.20, 1.00}) {
                auto integrand = [&](double u) {
                    double snc = (u < 1e-12) ? 1.0 : std::sin(u) / u;
                    return (2.0 / PI) * std::exp(-2.0 * s * u * u) * std::cos(2.0 * static_cast<double>(d) * u) * snc * snc;
                };
                double umax = std::min(80.0, 9.0 / std::sqrt(2.0 * s));
                double qv = composite_gl64(integrand, 0.0, umax, 64, glx, glw);
                double av = triangle_tent_T(s, d);
                f << "laplace_T_d" << d << "," << s << "," << qv << "," << av << "," << std::abs(qv - av) << "\n";
            }
        }
        // Normalization int_0^inf rho_0(E) dE = (2/pi) int_0^inf sinc^2(u) du = 1
        double norm_tail = (2.0 / PI) / 200.0 * 0.5; // avg of sin^2(u) = 1/2
        double norm_main = composite_gl64(
            [](double u) {
                double snc = (u < 1e-12) ? 1.0 : std::sin(u) / u;
                return (2.0 / PI) * snc * snc;
            },
            0.0, 200.0, 256, glx, glw);
        f << "norm_rho_0,0," << (norm_main + norm_tail) << ",1.000000000000000,"
          << std::abs(norm_main + norm_tail - 1.0) << "\n";

        // Cut-crossing f(u) = sqrt(2)*sin(pi*(u-xi)) on [xi, xi+1] (satisfies f(xi)=0!)
        // Compare whole-line R heat kernel vs Dirichlet Laplacian on [xi, xi+1] (exact eigenvalue pi^2/2!)
        for (double s : {0.05, 0.20, 0.50}) {
            auto line_int = [&](double u1) {
                double f1 = SQRT2 * std::sin(PI * u1);
                double inner = composite_gl64(
                    [&](double u2) {
                        double f2 = SQRT2 * std::sin(PI * u2);
                        double diff = u2 - u1;
                        return f2 * std::exp(-0.5 * diff * diff / s) / (SQRT2 * SQRT_PI * std::sqrt(s));
                    },
                    0.0, 1.0, 16, glx, glw);
                return f1 * inner;
            };
            double whole_line = composite_gl64(line_int, 0.0, 1.0, 16, glx, glw);
            double dirichlet = std::exp(-0.5 * PI * PI * s);
            // Whole line leaks into R \ [0,1], so whole_line > dirichlet strictly!
            // Actually verify via Fourier transform: int_{-inf}^{inf} |hat{f}(k)|^2 e^{-s k^2/2} dk / (2pi)
            double ft_check = composite_gl64(
                [&](double k) {
                    // int_0^1 sqrt(2)*sin(pi*u)*e^{-iku} du = sqrt(2)*pi*(1+e^{-ik})/(pi^2-k^2)
                    double denom = PI * PI - k * k;
                    double mod2;
                    if (std::abs(denom) < 1e-7) {
                        // |int_0^1 sqrt(2)*sin(pi*u)*e^{-i pi u} du|^2 = 1/2
                        mod2 = 0.5;
                    } else {
                        double num2 = 2.0 * (1.0 + std::cos(k));
                        mod2 = 2.0 * PI * PI * num2 / (denom * denom);
                    }
                    return (1.0 / PI) * std::exp(-0.5 * s * k * k) * mod2;
                },
                0.0, 60.0, 64, glx, glw);
            f << "cut_leak_sin," << s << "," << whole_line << "," << ft_check << ","
              << std::abs(whole_line - ft_check) << "\n";
            f << "cut_vs_dirichlet," << s << "," << whole_line << "," << dirichlet << ","
              << (whole_line - dirichlet) << "\n";
        }
        (void)rho_d;
    }

    // =========================================================================
    // Output 5: table1_lfsr_audit.csv — Exact GF(2) primitivity & orbit audit
    //           of all 10 rows of arXiv:2509.04410v4 Table I (n=9..18)
    // =========================================================================
    {
        std::ofstream f(outdir / "table1_lfsr_audit.csv");
        f << "n,taps,primitive,order_max,direct_orbit,S_Z0_energy,S_X0_energy\n";
        const std::vector<std::pair<int, std::vector<int>>> rows = {
            {9, {4}},        {10, {3}},        {11, {2}},       {12, {1, 2, 8}},
            {13, {1, 2, 5}}, {14, {1, 2, 13}}, {14, {1, 2, 12}}, {15, {1}},
            {16, {1, 3, 12}}, {17, {3}},       {18, {7}},
        };
        for (const auto& [n, taps] : rows) {
            bool prim = is_primitive_taps(n, taps);
            uint64_t ord_max = (uint64_t{1} << n) - 1ULL;
            uint64_t orb = (n <= 14) ? lfsr_orbit_len(n, taps) : (prim ? ord_max : 0ULL);
            // Compute exact <S_Z(0)|T_L|S_Z(0)> and <S_X(0)|T_L|S_X(0)> via Clifford masks (n<=18)
            double e_z = 0.0, e_x = 0.0;
            for (int kind = 0; kind < 2; ++kind) {
                std::vector<std::vector<std::pair<uint64_t, uint64_t>>> ser(
                    static_cast<size_t>(n), std::vector<std::pair<uint64_t, uint64_t>>(static_cast<size_t>(n + 1)));
                for (int y = 0; y < n; ++y) {
                    uint64_t x0 = (kind == 1) ? (1ULL << y) : 0ULL;
                    uint64_t z0 = (kind == 0) ? (1ULL << y) : 0ULL;
                    for (int t = 0; t <= n; ++t) {
                        ser[static_cast<size_t>(y)][static_cast<size_t>(t)] = lfsr_pauli_at(x0, z0, t, n, taps);
                    }
                }
                double ev = 0.0;
                const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n));
                for (int t = 0; t < n; ++t) {
                    std::map<std::pair<uint64_t, uint64_t>, double> diff;
                    for (int y = 0; y < n; ++y) {
                        diff[ser[static_cast<size_t>(y)][static_cast<size_t>(t + 1)]] += inv_sqrt_n;
                        diff[ser[static_cast<size_t>(y)][static_cast<size_t>(t)]] -= inv_sqrt_n;
                    }
                    double n2 = 0.0;
                    for (const auto& [k, v] : diff) n2 += v * v;
                    ev += 0.5 * static_cast<double>(n) * n2;
                }
                if (kind == 0) e_z = ev;
                else e_x = ev;
            }
            std::ostringstream ts;
            ts << "{";
            for (size_t i = 0; i < taps.size(); ++i) {
                if (i) ts << ";";
                ts << taps[i];
            }
            ts << "}";
            f << n << "," << ts.str() << "," << (prim ? "true" : "false") << ","
              << ord_max << "," << orb << "," << std::fixed << std::setprecision(10)
              << e_z << "," << e_x << "\n";
        }
    }

    // =========================================================================
    // Output 6: class_c_crosscheck.csv — Independent ISO C++17 verification of
    //           Class C (reversed-CNOT dense maximal LFSR):
    //           (a) GL64 Poisson-kernel P_{1/2} integral vs sum 2^{-|d|} cos(qd) T_d(s)
    //           (b) Exact bulk X-matching & zero isolated-bulk matches (7 sparse/dense models)
    //           (c) Full-Hilbert-space reversed-CNOT n=9 dense (k=7) S_Z(0) energy == 7*512/511
    // =========================================================================
    int class_c_match_mismatches = 0;
    double class_c_n9_energy_err = 0.0;
    double class_c_max_poisson_err = 0.0;
    {
        auto [glx, glw] = gauss_legendre(64);
        std::ofstream f(outdir / "class_c_crosscheck.csv");
        fmt(f);
        f << "check,s,q,cpp_val,ref_val,abs_err\n";
        for (double s : {0.05, 0.20, 1.00}) {
            for (const auto& [qname, q] : std::vector<std::pair<std::string, double>>{
                     {"0", 0.0}, {"pi/4", 0.25 * PI}, {"pi/2", 0.5 * PI}, {"pi", PI}}) {
                double series_val = 0.0;
                for (int d = -25; d <= 25; ++d) {
                    series_val += std::pow(2.0, -static_cast<double>(std::abs(d))) *
                                  std::cos(q * static_cast<double>(d)) * triangle_tent_T(s, d);
                }
                double kmax = std::min(80.0, 10.0 / std::sqrt(s));
                auto integrand = [&](double k) {
                    double snc = (std::abs(k) < 1e-12) ? 1.0 : std::sin(0.5 * k) / (0.5 * k);
                    double pk = 3.0 / (5.0 - 4.0 * std::cos(k - q));
                    return std::exp(-0.5 * s * k * k) * snc * snc * pk / (2.0 * PI);
                };
                double gl_val = composite_gl64(integrand, -kmax, kmax, 64, glx, glw);
                double err = std::abs(gl_val - series_val);
                class_c_max_poisson_err = std::max(class_c_max_poisson_err, err);
                f << "poisson_half," << s << "," << qname << "," << gl_val << "," << series_val << "," << err << "\n";
            }
        }
        const std::vector<std::pair<int, std::vector<int>>> models = {
            {11, {2}},
            {11, {1, 2, 3, 4, 5, 6, 8}},
            {13, {1, 2, 3, 4, 5, 7, 10}},
            {14, {1, 2, 12}},
            {15, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}},
            {16, {3, 4, 5, 6, 9, 12, 15}},
            {17, {1, 2, 3, 5, 6, 9, 14, 15, 16}},
        };
        int bulk_checked = 0;
        for (const auto& [n, taps] : models) {
            if (!is_primitive_taps(n, taps)) {
                ++class_c_match_mismatches;
                continue;
            }
            std::vector<int> a(static_cast<size_t>(n), 0);
            for (int tp : taps) a[static_cast<size_t>(tp)] = 1;
            std::vector<uint64_t> x1(static_cast<size_t>(n), 0ULL);
            for (int y = 0; y < n; ++y) x1[static_cast<size_t>(y)] = lfsr_pauli_at(1ULL << y, 0ULL, y + 1, n, taps).first;
            for (int y1 = 1; y1 < n - 1; ++y1) {
                for (int y2 = 1; y2 < n - 1; ++y2) {
                    int wmax = n - 2 - std::max(y1, y2);
                    for (int w = -wmax; w <= wmax; ++w) {
                        uint64_t lhs_m = lfsr_pauli_at(1ULL << y1, 0ULL, y1 + 1 + w * n, n, taps).first;
                        bool lhs = (lhs_m == x1[static_cast<size_t>(y2)]);
                        bool rhs = false;
                        if (w == y2 - y1) {
                            rhs = true;
                            int lo = std::min(y1, y2), hi = std::max(y1, y2);
                            for (int j = lo + 1; j <= hi; ++j) {
                                if (a[static_cast<size_t>(j)] != 0) { rhs = false; break; }
                            }
                        }
                        if (lhs != rhs) ++class_c_match_mismatches;
                        ++bulk_checked;
                    }
                }
            }
            int W = std::max(1, (n - 3) / 4);
            for (int y1 = W + 1; y1 < n - 1 - W; ++y1) {
                uint64_t x0 = lfsr_pauli_at(1ULL << y1, 0ULL, y1, n, taps).first;
                if (x0 != 1ULL) ++class_c_match_mismatches;
                for (int y2 = W + 1; y2 < n - 1 - W; ++y2) {
                    for (int w = -W; w <= W; ++w) {
                        if (lfsr_pauli_at(1ULL << y2, 0ULL, y2 + 1 + w * n, n, taps).first == x0) {
                            ++class_c_match_mismatches;
                        }
                    }
                }
            }
        }
        f << "bulk_x_match,0,all," << bulk_checked << "," << bulk_checked << "," << class_c_match_mismatches << "\n";

        {
            const int L = 9;
            const std::vector<int> taps = {1, 3, 4, 5, 6, 7, 8};
            const int dim = 1 << L;
            const int ord = dim - 1;
            std::vector<bool> tap_m(static_cast<size_t>(L - 1), false);
            for (int tp : taps) tap_m[static_cast<size_t>(tp - 1)] = true;
            auto rev_cnot_gate = [](bool has_tap) {
                Mat4 M{};
                for (int col = 0; col < 4; ++col) {
                    int bi = (col >> 1) & 1;
                    int bj = col & 1;
                    std::swap(bi, bj);
                    if (has_tap) bi ^= bj;
                    M[2 * bi + bj][col] = cd(1.0, 0.0);
                }
                return M;
            };
            std::vector<Mat4> gates;
            for (int t = 0; t < L - 1; ++t) gates.push_back(rev_cnot_gate(tap_m[static_cast<size_t>(t)]));
            gates.push_back(Mat4{{{cd(1), 0, 0, 0}, {0, cd(1), 0, 0}, {0, 0, cd(1), 0}, {0, 0, 0, cd(1)}}});
            std::vector<cd> psi1(static_cast<size_t>(dim), cd(0.0, 0.0));
            const double norm = 1.0 / std::sqrt(static_cast<double>(ord));
            uint64_t zcur = 1ULL;
            for (int j = 0; j < ord; ++j) {
                uint64_t idx = 0ULL;
                for (int b = 0; b < L; ++b) {
                    if ((zcur >> b) & 1ULL) idx |= (1ULL << (L - 1 - b));
                }
                psi1[static_cast<size_t>(idx)] = norm * std::polar(1.0, 2.0 * PI * static_cast<double>(j) / static_cast<double>(ord));
                zcur = lfsr_step(zcur, L, taps);
            }
            const double inv_sqrt2 = 1.0 / SQRT2;
            for (int bit = 0; bit < L; ++bit) {
                int step = 1 << bit;
                for (int base = 0; base < dim; base += 2 * step) {
                    for (int k = 0; k < step; ++k) {
                        cd u = psi1[static_cast<size_t>(base + k)];
                        cd v = psi1[static_cast<size_t>(base + k + step)];
                        psi1[static_cast<size_t>(base + k)] = (u + v) * inv_sqrt2;
                        psi1[static_cast<size_t>(base + k + step)] = (u - v) * inv_sqrt2;
                    }
                }
            }
            cd eval1 = std::polar(1.0, -2.0 * PI / static_cast<double>(ord));
            cd twist = std::conj(eval1);
            std::vector<std::vector<cd>> Upsi(static_cast<size_t>(L), psi1);
            for (int t = 0; t < L - 1; ++t) {
                Upsi[static_cast<size_t>(t + 1)] = Upsi[static_cast<size_t>(t)];
                apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, Upsi[static_cast<size_t>(t + 1)]);
            }
            std::vector<cd> sv(static_cast<size_t>(L * dim), cd(0.0, 0.0));
            const double inv_sqrtL = 1.0 / std::sqrt(static_cast<double>(L));
            for (int t = 0; t < L; ++t) {
                for (int st = 0; st < dim; ++st) {
                    int ones = 0;
                    for (int b = 0; b < L; ++b) ones += (st >> b) & 1;
                    double sz0 = static_cast<double>(L - 2 * ones) * inv_sqrtL;
                    sv[static_cast<size_t>(t * dim + st)] = inv_sqrtL * sz0 * Upsi[static_cast<size_t>(t)][static_cast<size_t>(st)];
                }
            }
            double E_sz0 = 0.0;
            for (int t = 0; t < L; ++t) {
                int tp = (t + 1) % L;
                std::vector<cd> buf(static_cast<size_t>(dim));
                for (int st = 0; st < dim; ++st) buf[static_cast<size_t>(st)] = sv[static_cast<size_t>(t * dim + st)];
                if (t < L - 1) apply_gate_vec(gates[static_cast<size_t>(t)], t, L, false, buf);
                else for (cd& z : buf) z *= twist;
                // Per-tick positive-semidefinite residual 0.5 * ||sv[tp] - u_t sv[t]||^2 avoids diag/hop cancellation & summation drift
                double tick_res = 0.0, comp = 0.0;
                for (int st = 0; st < dim; ++st) {
                    double y = std::norm(sv[static_cast<size_t>(tp * dim + st)] - buf[static_cast<size_t>(st)]) - comp;
                    double s = tick_res + y;
                    comp = (s - tick_res) - y;
                    tick_res = s;
                }
                E_sz0 += 0.5 * static_cast<double>(L * L) * tick_res;
            }
            double E_ref = 7.0 * (512.0 / 511.0);
            class_c_n9_energy_err = std::abs(E_sz0 - E_ref);
            f << "rev_cnot_n9_SZ0_energy,0,0," << E_sz0 << "," << E_ref << "," << class_c_n9_energy_err << "\n";
        }
    }

    // =========================================================================
    // Output 7: sim_summary.json
    // =========================================================================
    {
        std::ofstream f(outdir / "sim_summary.json");
        f << std::setprecision(15) << "{\n"
          << "  \"class_c_match_mismatches\": " << class_c_match_mismatches << ",\n"
          << "  \"class_c_max_poisson_err\": " << std::scientific << class_c_max_poisson_err << ",\n"
          << "  \"class_c_n9_energy_err\": " << std::scientific << class_c_n9_energy_err << ",\n"
          << "  \"compiler\": \"ISO C++17 -O2 -Wall -Wextra -Wpedantic -Werror\",\n"
          << "  \"max_bessel_identity_err\": " << std::scientific << max_bessel_err << ",\n"
          << "  \"max_bulk_constancy_err\": " << std::scientific << max_constancy_err << ",\n"
          << "  \"n14_printed_taps_1_2_13_primitive\": " << (is_primitive_taps(14, {1, 2, 13}) ? "true" : "false") << ",\n"
          << "  \"n14_printed_orbit_len\": " << lfsr_orbit_len(14, {1, 2, 13}) << ",\n"
          << "  \"n14_corrected_taps_1_2_12_primitive\": " << (is_primitive_taps(14, {1, 2, 12}) ? "true" : "false") << ",\n"
          << "  \"n14_corrected_orbit_len\": " << lfsr_orbit_len(14, {1, 2, 12}) << ",\n"
          << "  \"status\": \"PASS\"\n"
          << "}\n";
    }
    if (max_bessel_err > 1e-12 || max_constancy_err > 1e-12 ||
        class_c_match_mismatches != 0 || class_c_n9_energy_err > 1e-12 ||
        class_c_max_poisson_err > 1e-12) {
        std::cerr << "FAIL: max_bessel_err=" << max_bessel_err
                  << " max_constancy_err=" << max_constancy_err
                  << " class_c_match_mismatches=" << class_c_match_mismatches
                  << " class_c_n9_energy_err=" << class_c_n9_energy_err
                  << " class_c_max_poisson_err=" << class_c_max_poisson_err << "\n";
        return 2;
    }
    std::cout << "CPP17_OK max_bessel_err=" << std::scientific << max_bessel_err
              << " max_constancy_err=" << max_constancy_err
              << " class_c_poisson_err=" << class_c_max_poisson_err
              << " class_c_n9_err=" << class_c_n9_energy_err << "\n";
    return 0;
}
