# PC-2076 — Continuum Scaling Limit of One-Dimensional Periodic Feynman–Kitaev Clock Hamiltonians

Partial result for OpenRSI Physics Commons problem **[PC-2076 (`PC-002076`)](https://openrsi.foundation/openrsi-physics/commons/p/PC-2076/)**: *Continuum quantum field theory limit of one-dimensional periodic Feynman-Kitaev clock Hamiltonians*.

This submission explicitly builds on accepted community result **[#6484](https://github.com/OpenRSI-Foundation/physics-commons/issues/6484)** (Feng-Yuan Kuang, Dec 24, 2026), which ruled out a compact heat operator using a smooth clock window supported strictly before a disjoint spin arc. We do not repeat `#6484`'s compactness argument; instead we complete the mesoscopic spin-smear bound flagged as sketched in `#6484`'s review and establish the exact scaling limits, **unconditional** $Z$-vs-$X$ spin-basis anisotropy and non-factorization inside typical dense-tap maximal LFSRs (explicitly withdrawing Round-1's cross-circuit non-universality claim since `Class C` is $H^{\otimes L}$-conjugate to `Class B`), and **separability** (yet non-compactness) of the macroscopically smeared single-$Z$ sector (explicitly withdrawing Round-1's pointlike non-separability overclaim).

## Summary of Theorems

1. **Theorem 1 (`scripts/prove_t1.py`, `data/results_t1.json`):** Exact finite-$L$ unwrapped modified-Bessel identity (no ETH assumption; arbitrary seam gate $u_{L-1}$ in the one-fermion sector), exact $z=2$ free nonrelativistic Schrödinger limit for dressed clock density $n_t$ and dressed current $j_t$ at rate $O(L^{-2})$, continuum continuity relation, and $z=2$ uniqueness / $z=1$ CFT no-go.
2. **Theorem 2 (`scripts/prove_t2.py`, `data/results_t2.json`):** Exact bulk piecewise-constancy lemma ($L-1$ constant ticks plus one isolated tick at $t = y + wL$), universal position-independent triangle-tent kernel $\mathcal{T}_0(s) = \operatorname{erf}(1/\sqrt{2s}) - \sqrt{2s/\pi}(1-e^{-1/(2s)})$ with exact $O(1/L)$ convergence slope $-\operatorname{erf}(1/\sqrt{2s})$, exact continuous spectral density $\rho_0(E) = \frac{1}{\pi\sqrt{2E}}\operatorname{sinc}^2(\sqrt{E/2})$, $\sqrt{s}$ cusp, $E^{-3/2}$ UV tail, multi-site $k$-domain-wall law, cut-crossing $L^2(\mathbb{R})$ realization (purely continuous spectrum $[0,\infty)$ even on a single Pauli sector, strictly exceeding the Dirichlet heat expectation on $S^1\setminus\{\xi\}$), and $H^1$ discontinuity divergence.
3. **Theorem 3 (`scripts/prove_t3.py`, `data/results_t3.json`, `data/class_c_crosscheck.csv`):** **Explicit withdrawal** of Round-1's cross-circuit non-universality claim (`Class C` is $H^{\otimes L}$-conjugate to `Class B`, so its $\langle ZZ\rangle$ equals `Class B`'s $\langle XX\rangle$ in the same maximal LFSR). Proves **unconditional** single-model $Z$-vs-$X$ spin-basis anisotropy and non-factorization inside typical dense-tap maximal LFSRs (proved to exist for all $L \ge 2^{28}$ via elementary totient + Hoeffding counting, obeying Theorem III.2 diagonal ETH with uniform $O(L 2^{-L})$ pure-$Z$/$X$ off-diagonal error via Eqs. (D7)/(D14)): **$Z$-channel** (`Class B`, $r\to 1^-$: shift-covariant $\mathcal{T}_d(s)$, discrete $z=2$ Bloch band $E_m(q)=\frac{1}{2}(q+2\pi m)^2$, exact tap-count energy $k_{\mathrm{tap}}(1+(2^L-1)^{-1})$, and healed circle-factorized overlapping correlators) vs **$X$-channel** (`Class C`, $r=1/2$, equivalently $Z$-channel under $H^{\otimes L}$: macro-averaged $2^{-|d|}\mathcal{T}_d(s)$, Poisson-kernel $P_{1/2}(\theta)=\frac{3}{5-4\cos\theta}$ continuous spectrum on $[0,\infty)$ with cusp $1-\frac{1}{2}\sqrt{2s/\pi}$ at $q=0$, energy $(\frac{1}{2}+o(1))L$, and unconditionally non-factorized overlapping correlators with $\xi$-dependent cusp $-\frac{1}{2}\sqrt{2s/\pi}\int|f|^2|g|^2\,d\xi$). Generic-scrambling `Class A` ($r=0$) and cross-circuit non-universality are explicitly restated as conditional / open.
4. **Theorem 4 (`scripts/prove_t4.py`, `data/results_t4.json`):** Explicit operator-norm, trace-norm, and diagonal-sequence completion of `#6484`'s mesoscopic spin-smear bound; **explicit withdrawal** of the pointlike non-separability overclaim (citing the paramagnet $|+\cdots+\rangle$ counterexample) and proof that the **macroscopically smeared** single-$Z$ sector embeds in the **separable** (yet non-compact) spaces $L^2((c,d))\otimes L^2(S^1)$ (Class B) and $L^2((c,d))\otimes L^2(\mathbb{R}, P_{1/2}(k)\frac{dk}{2\pi})$ (Class C); plus 80-dps Arb certificates for Lemma III.1 and Theorem III.3 Eq. (68) ($d=6$).
5. **Theorem 5 (`scripts/prove_t5_audit.py`, `data/audit_report.json`):** Dynamic primary-source audit of `arXiv:2509.04410v4` (*Phys. Rev. X* 16, 031030, 2026) and 11 OpenAlex works citing `10.1103/tvny-gtzp` as of 2026-12-29. Flags a printed error in `arXiv:2509.04410v4` Table I (p. 19): `n=14, {1,2,13}` is reducible over $\mathbb{F}_2$ with factorization $(1+x^2+x^3)(1+x+x^2+x^3+x^4)(1+x^2+x^4+x^6+x^7)$ and orbit length `4445` ($=5\times 7\times 127$) instead of `16383` ($=2^{14}-1$); the single-digit replacement `{1,2,12}` is primitive.

## Reproduction

```bash
./verify.sh
```

`verify.sh` refuses `PYTHONOPTIMIZE` / `python3 -O` (`exit 2`), recompiles `src/fk_clock_sim.cpp` under ISO C++17 (`-O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror`), confirms all 7 C++17 CSV/JSON outputs match byte-for-byte, verifies `manifest.json` SHA-256 digests, checks `PYC_COUNT=0` and `LEAK_HITS=0`, cross-checks C++17 vs Python (`SymPy 1.14.0`, `python-flint 0.9.0` 80-dps Arb, `mpmath 1.4.1`, `NumPy 2.5.4`), and runs `36/36` adversarial tamper tests.

To regenerate all Python JSON files from scratch:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/run_all.py
```

## Layout

- `proof.md` — full self-contained proofs of Theorems 1–5
- `src/fk_clock_sim.cpp` — zero-dependency ISO C++17 cross-check engine
- `scripts/prove_t1.py` .. `scripts/prove_t5_audit.py`, `scripts/run_all.py` — symbolic/Arb/ED verifiers
- `data/` — deterministic CSV and sorted-key JSON outputs
- `verify.sh`, `verify.py` — strict integrity, cross-check, and 36-test tamper suite
- `manifest.json` — SHA-256 manifest of tracked files
- `log.md`, `trace/events.jsonl` — chronological work log and redacted `pc-trace/1` provenance record
- `LICENSE` — Apache-2.0 (code) / CC BY 4.0 (text & data)
