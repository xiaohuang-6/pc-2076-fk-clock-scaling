"""Strict verifier for PC-2076: manifest SHA-256, C++17/Python cross-checks, T1-T5 proofs, and 36 tamper tests."""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: python3 -O / -OO is refused (exit 2).\n")
    sys.exit(2)

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"
SCRIPTS = REPO / "scripts"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(repo_root: Path) -> int:
    mp = repo_root / "manifest.json"
    assert mp.exists(), "manifest.json missing"
    m = json.loads(mp.read_text(encoding="utf-8"))
    files = m["files"]
    assert isinstance(files, dict) and len(files) >= 15, "manifest file count too small"
    for rel, expected_sha in sorted(files.items()):
        fp = repo_root / rel
        assert fp.exists(), f"missing manifested file: {rel}"
        got = sha256_file(fp)
        assert got == expected_sha, f"SHA-256 mismatch for {rel}: {got} != {expected_sha}"
    return len(files)


def verify_no_pyc_no_leaks(repo_root: Path):
    pycs = list(repo_root.rglob("*.pyc"))
    assert len(pycs) == 0, f"found .pyc files: {pycs}"
    bad_patterns = [
        re.compile("/" + "pscratch/"),
        re.compile("/" + "global/homes/"),
        re.compile("ghp_" + r"[A-Za-z0-9]{20,}"),
        re.compile("github_pat_" + r"[A-Za-z0-9_]{20,}"),
        re.compile("OPENPHYSICS-BENCH" + " CANARY"),
        re.compile("answer_" + "keys"),
    ]
    skip_dirs = {".git"}
    leaks = []
    for p in repo_root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in skip_dirs for part in p.parts):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in bad_patterns:
            if pat.search(txt):
                leaks.append((str(p.relative_to(repo_root)), pat.pattern))
    assert not leaks, f"leak hits: {leaks}"
    # Ensure no redistributed PDFs or .tex files
    forbidden_ext = [str(p.relative_to(repo_root)) for p in repo_root.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".tex", ".png", ".jpg"}]
    assert not forbidden_ext, f"forbidden binary/source files: {forbidden_ext}"


def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_arb_mid(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].split("+/-")[0].strip()
    return float(s)


def verify_data_and_crosscheck(repo_root: Path):
    d = repo_root / "data"
    t1 = json.loads((d / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((d / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((d / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((d / "results_t4.json").read_text(encoding="utf-8"))
    aud = json.loads((d / "audit_report.json").read_text(encoding="utf-8"))
    sim = json.loads((d / "sim_summary.json").read_text(encoding="utf-8"))

    for obj in (t1, t2, t3, t4, aud, sim):
        assert obj["status"] == "PASS"

    # Cross-check C++17 sim_summary & CSVs against Python T1-T5
    assert sim["max_bessel_identity_err"] < 1e-12
    assert sim["max_bulk_constancy_err"] < 1e-12
    assert sim["class_c_match_mismatches"] == 0
    assert sim["class_c_n9_energy_err"] < 1e-12
    assert sim["class_c_max_poisson_err"] < 1e-12
    assert sim["n14_printed_taps_1_2_13_primitive"] is False
    assert sim["n14_printed_orbit_len"] == 4445
    assert sim["n14_corrected_taps_1_2_12_primitive"] is True
    assert sim["n14_corrected_orbit_len"] == 16383

    # 1. Exact dressed clock cross-check (C++17 vs Python T1 at s=0.05, dx=0.25)
    dc_rows = read_csv_rows(d / "dressed_clock_conv.csv")
    py_dc = {r["L"]: r for r in t1["dressed_clock_s005_dx025"]["convergence"]}
    max_t1_diff = 0.0
    for r in dc_rows:
        if abs(float(r["s"]) - 0.05) < 1e-12 and abs(float(r["dx"]) - 0.25) < 1e-12:
            L = int(r["L"])
            dn = abs(float(r["nn_lat"]) - py_dc[L]["nn_lat"])
            dj = abs(float(r["jj_lat"]) - py_dc[L]["jj_lat"])
            max_t1_diff = max(max_t1_diff, dn, dj)
    assert max_t1_diff < 1e-12, f"T1 diff {max_t1_diff}"

    # Verify O(L^-2) convergence ratio for dressed clock nn_err
    e64 = py_dc[64]["nn_err"]
    e128 = py_dc[128]["nn_err"]
    e256 = py_dc[256]["nn_err"]
    assert 3.9 < e64 / e128 < 4.1
    assert 3.95 < e128 / e256 < 4.05

    # 2. Exact T2 cross-check: GL64 Laplace transform vs Arb T_d(s) & O(1/L) spin convergence
    gl_rows = read_csv_rows(d / "gl64_spectral_quad.csv")
    max_t2_diff = 0.0
    for r in gl_rows:
        if r["check"].startswith("laplace_T_d"):
            err = float(r["abs_err"])
            assert err < 1e-10, r
            max_t2_diff = max(max_t2_diff, err)
        elif r["check"] == "norm_rho_0":
            assert float(r["abs_err"]) < 2e-5, r
        elif r["check"] == "cut_leak_sin":
            assert float(r["abs_err"]) < 1e-10, r
            max_t2_diff = max(max_t2_diff, float(r["abs_err"]))
        elif r["check"] == "cut_vs_dirichlet":
            assert float(r["gl64_val"]) > float(r["analytic_val"])

    sc_rows = read_csv_rows(d / "spin_convergence.csv")
    py_conv = {r["L"]: r for r in t2["O_1_over_L_convergence_s02"]}
    for r in sc_rows:
        if r["obs"] == "Z_mid" and abs(float(r["s"]) - 0.2) < 1e-12:
            L = int(r["L"])
            diff = abs(float(r["lat_val"]) - py_conv[L]["lat"])
            assert diff < 1e-12, (L, diff)
            max_t2_diff = max(max_t2_diff, diff)
    # Check finite-size O(1/L) trend converges toward -erf(1/sqrt(0.4))
    slope_ref = py_conv[129]["pred_slope_minus_erf"]
    assert abs(py_conv[129]["L_times_err"] - slope_ref) < abs(py_conv[9]["L_times_err"] - slope_ref)
    assert abs(py_conv[129]["L_times_err"] - slope_ref) < 0.02

    # 3. Exact T3 cross-check: Table I tap-count law & S_Z(q) Bloch band
    t1_rows = read_csv_rows(d / "table1_lfsr_audit.csv")
    assert len(t1_rows) == 11  # 10 printed + 1 corrected n=14
    max_t3_diff = 0.0
    for r in t1_rows:
        n = int(r["n"])
        taps_str = r["taps"].strip("{}")
        k_tap = len(taps_str.split(";")) if taps_str else 0
        ez = float(r["S_Z0_energy"])
        ex = float(r["S_X0_energy"])
        assert abs(ez - k_tap) < 1e-9, r
        assert abs(ex - k_tap) < 1e-9, r
        max_t3_diff = max(max_t3_diff, abs(ez - k_tap), abs(ex - k_tap))
        if n == 14 and taps_str == "1;2;13":
            assert r["primitive"] == "false" and int(r["direct_orbit"]) == 4445
        elif n == 14 and taps_str == "1;2;12":
            assert r["primitive"] == "true" and int(r["direct_orbit"]) == 16383
        else:
            assert r["primitive"] == "true"

    # Cross-check S_Z(q) at L=17, s=0.2 between C++17 and T3 Arb Bloch values
    py_bloch = {(r["s"], r["q"]): parse_arb_mid(r["bloch_val"]) for r in t3["arb_bloch_vs_haar_checks"]}
    sz_L17 = {r["param"]: float(r["lat_val"]) for r in sc_rows if r["obs"] == "S_Z" and int(r["L"]) == 17}
    assert abs(sz_L17["0"] - py_bloch[("0.2", "0")]) < 0.04
    assert abs(sz_L17["pi/2"] - py_bloch[("0.2", "pi/2")]) < 0.06
    assert abs(sz_L17["pi"] - py_bloch[("0.2", "pi")]) < 0.03

    # Cross-check Class C (reversed-CNOT dense maximal LFSR): existence, matching, Poisson P_{1/2}, and C++17 GL64
    assert t3["class_c_existence_certificate"]["union_bound_holds_for_all_L_ge_2pow28"] is True
    assert t3["class_c_matching_lemma_certificate"]["mismatches"] == 0
    assert t3["class_c_matching_lemma_certificate"]["h2_cnot01_swap_h2_eq_cnot10_swap_err"] < 1e-13
    assert t3["sympy_poisson_half_norm"] == 1
    py_c = {(r["s"], r["q"]): parse_arb_mid(r["class_c_poisson_half"]) for r in t3["arb_class_b_vs_c_poisson_checks"]}
    cc_rows = read_csv_rows(d / "class_c_crosscheck.csv")
    assert len(cc_rows) == 14
    for r in cc_rows:
        if r["check"] == "poisson_half":
            s_key = "0.2" if abs(float(r["s"]) - 0.2) < 1e-9 else ("1.0" if abs(float(r["s"]) - 1.0) < 1e-9 else "0.05")
            diff = abs(float(r["cpp_val"]) - py_c[(s_key, r["q"])])
            assert diff < 1e-11, (r, diff)
            max_t3_diff = max(max_t3_diff, diff)
        elif r["check"] == "bulk_x_match":
            assert int(r["abs_err"]) == 0
        elif r["check"] == "rev_cnot_n9_SZ0_energy":
            e_ref = 7.0 * 512.0 / 511.0
            assert abs(float(r["cpp_val"]) - e_ref) < 1e-12
            max_t3_diff = max(max_t3_diff, abs(float(r["cpp_val"]) - e_ref))
    assert float(t3["class_c_nonfactorization_xi_test_s0005"]["drop_at_peak"]) > 0.04
    assert abs(float(t3["class_c_nonfactorization_xi_test_s0005"]["drop_at_node"])) < 0.005
    assert float(t3["class_c_nonfactorization_xi_test_s0005"]["class_c_at_xi025_node"]) > float(t3["class_c_nonfactorization_xi_test_s0005"]["class_b_uniform"]) > float(t3["class_c_nonfactorization_xi_test_s0005"]["class_c_at_xi0_peak"])
    assert t3["n9_sparse_and_dense_Z_X_statevector"]["dense_k7"]["abs_err_X"] < 1e-12

    # 4. Exact T4 checks: smear bounds, pointlike Gram remark, smeared-sector separability, Lemma III.1, Eq. (68)
    assert len(t4["mesoscopic_smear_checks"]) == 5
    for r in t4["mesoscopic_smear_checks"]:
        assert r["lfsr_log2_trace_err_upper"] <= r["log2_target_minus_2log2_wL"]
    assert t4["pointlike_gram_lfsr_n16_M8"]["min_eig"] > 0.9998
    assert t4["pointlike_gram_lfsr_n16_M8"]["max_eig"] < 1.0001
    sep = t4["smeared_sector_separability_check"]
    assert float(sep["class_c_s0_isometry_err"]) < 1e-6
    assert float(sep["class_b_disjoint_S1"]) - float(sep["class_c_disjoint_P12"]) > 0.01
    assert float(sep["class_c_disjoint_P12"]) > float(sep["dirichlet_benchmark"])
    assert [r["d"] for r in t4["theorem_III3_eq68_checks"] if r["holds"]][0] == 6
    assert len(t4["lemma31_arb_table"]) == 10

    # 5. Exact T5 audit checks
    assert aud["checked_by_calculation_count"] == 15
    assert aud["flagged_ids"] == ["AUD-T1-n14"]
    assert aud["n14_typo_witness"]["printed_orbit_from_1"] == 4445
    assert aud["n14_typo_witness"]["candidate_orbit_from_1"] == 16383
    assert aud["manual_reading_only_count"] == 11

    # 6. Check exact_bessel_ed.csv (SU(4) L=6, LFSR L=8 Fig. 3a, LFSR L=10 Table I)
    ed_rows = read_csv_rows(d / "exact_bessel_ed.csv")
    assert len(ed_rows) == 10
    max_ed_err = max(float(r["abs_err"]) for r in ed_rows)
    assert max_ed_err < 1e-12
    # Check exact lattice energy <Z_mid L^2 H Z_mid> = 2L*(1 + 1/(2^L-1)) on maximal LFSR L=8 and L=10!
    for r in ed_rows:
        if r["model"] == "lfsr_max" and abs(float(r["s"]) - 0.05) < 1e-12:
            L = int(r["L"])
            expected_E = 2.0 * L * (1.0 + 1.0 / ((1 << L) - 1))
            assert abs(float(r["energy_lhs"]) - expected_E) < 1e-10, (L, r["energy_lhs"], expected_E)

    return {
        "max_t1_diff": max_t1_diff,
        "max_t2_diff": max_t2_diff,
        "max_t3_diff": max_t3_diff,
        "max_ed_err": max_ed_err,
    }


def run_tamper_tests() -> int:
    """Run 36 independent adversarial math/code/manifest tamper tests in an isolated temp copy."""
    def must_fail(name: str, mutate_fn):
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "repo"
            shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(".git"))
            mutate_fn(dst)
            try:
                verify_manifest(dst)
                verify_data_and_crosscheck(dst)
                verify_no_pyc_no_leaks(dst)
            except Exception:
                return
            raise AssertionError(f"TAMPER TEST FAILED TO REJECT: {name}")

    def mutate_json(dst: Path, fname: str, fn, update_manifest: bool = True):
        p = dst / "data" / fname
        obj = json.loads(p.read_text(encoding="utf-8"))
        fn(obj)
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if update_manifest:
            mp = dst / "manifest.json"
            m = json.loads(mp.read_text(encoding="utf-8"))
            m["files"][f"data/{fname}"] = sha256_file(p)
            mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def mutate_csv(dst: Path, fname: str, fn, update_manifest: bool = True):
        p = dst / "data" / fname
        txt = p.read_text(encoding="utf-8")
        new_txt = fn(txt)
        assert new_txt != txt, f"no-op CSV tamper in {fname}"
        p.write_text(new_txt, encoding="utf-8")
        if update_manifest:
            mp = dst / "manifest.json"
            m = json.loads(mp.read_text(encoding="utf-8"))
            m["files"][f"data/{fname}"] = sha256_file(p)
            mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def mutate_manifest_only(dst: Path, fn):
        mp = dst / "manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        fn(m)
        mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    tests = [
        # Manifest integrity (6 tests)
        ("01_flip_proof_byte", lambda d: (d / "proof.md").write_text((d / "proof.md").read_text() + " ", encoding="utf-8")),
        ("02_flip_readme_byte", lambda d: (d / "README.md").write_text((d / "README.md").read_text() + "x", encoding="utf-8")),
        ("03_flip_cpp_byte", lambda d: (d / "src" / "fk_clock_sim.cpp").write_text((d / "src" / "fk_clock_sim.cpp").read_text() + "\n//", encoding="utf-8")),
        ("04_flip_json_unmanifested", lambda d: mutate_json(d, "results_t1.json", lambda o: o.update({"status": "FAIL"}), False)),
        ("05_delete_manifested_file", lambda d: (d / "data" / "results_t2.json").unlink()),
        ("06_shrink_manifest", lambda d: mutate_manifest_only(d, lambda m: m.update({"files": {"README.md": m["files"]["README.md"]}}))),
        # Physics / math invariants — with manifest re-signed so verifier physics assertions MUST catch them! (20 tests)
        ("07_t1_status_fail", lambda d: mutate_json(d, "results_t1.json", lambda o: o.update({"status": "FAIL"}))),
        ("08_t1_corrupt_nn_lat", lambda d: mutate_json(d, "results_t1.json", lambda o: o["dressed_clock_s005_dx025"]["convergence"][0].update({"nn_lat": 9.99}))),
        ("09_t1_break_O_L2_rate", lambda d: mutate_json(d, "results_t1.json", lambda o: o["dressed_clock_s005_dx025"]["convergence"][-1].update({"nn_err": 0.1}))),
        ("10_sim_bessel_err_large", lambda d: mutate_json(d, "sim_summary.json", lambda o: o.update({"max_bessel_identity_err": 1e-6}))),
        ("11_sim_constancy_err_large", lambda d: mutate_json(d, "sim_summary.json", lambda o: o.update({"max_bulk_constancy_err": 1e-6}))),
        ("12_sim_n14_claim_prim", lambda d: mutate_json(d, "sim_summary.json", lambda o: o.update({"n14_printed_taps_1_2_13_primitive": True}))),
        ("13_sim_n14_bad_orbit", lambda d: mutate_json(d, "sim_summary.json", lambda o: o.update({"n14_printed_orbit_len": 16383}))),
        ("14_sim_n14_corr_bad", lambda d: mutate_json(d, "sim_summary.json", lambda o: o.update({"n14_corrected_taps_1_2_12_primitive": False}))),
        ("15_t2_gl64_err_large", lambda d: mutate_csv(d, "gl64_spectral_quad.csv", lambda s: s.replace("laplace_T_d0,0.05,", "laplace_T_d0,0.05,99,0,99 #").split("#")[0] + "\n")),
        ("16_t2_cut_not_gt_dirichlet", lambda d: mutate_csv(d, "gl64_spectral_quad.csv", lambda s: re.sub(r"(cut_vs_dirichlet,0\.050*,)([^,]+),([^,]+),", r"\1 0.1,0.9,", s))),
        ("17_t2_spin_conv_mismatch", lambda d: mutate_json(d, "results_t2.json", lambda o: o["O_1_over_L_convergence_s02"][-1].update({"lat": 0.99}))),
        ("18_t2_spin_conv_bad_slope", lambda d: mutate_json(d, "results_t2.json", lambda o: o["O_1_over_L_convergence_s02"][-1].update({"L_times_err": -5.0}))),
        ("19_t3_tap_energy_wrong", lambda d: mutate_csv(d, "table1_lfsr_audit.csv", lambda s: s.replace("1.0000000000,1.0000000000", "2.0000000000,1.0000000000", 1))),
        ("20_t3_n14_orbit_flipped", lambda d: mutate_csv(d, "table1_lfsr_audit.csv", lambda s: s.replace("4445", "16383"))),
        ("21_t3_bloch_q0_wrong", lambda d: mutate_json(d, "results_t3.json", lambda o: o["arb_bloch_vs_haar_checks"][4].update({"bloch_val": "0.1"}))),
        ("22_t4_smear_bound_violated", lambda d: mutate_json(d, "results_t4.json", lambda o: o["mesoscopic_smear_checks"][0].update({"lfsr_log2_trace_err_upper": 5.0}))),
        ("23_t4_pointlike_eig_bad", lambda d: mutate_json(d, "results_t4.json", lambda o: o["pointlike_gram_lfsr_n16_M8"].update({"min_eig": 0.5}))),
        ("24_t4_thm33_d6_flipped", lambda d: mutate_json(d, "results_t4.json", lambda o: o["theorem_III3_eq68_checks"][5].update({"holds": False}))),
        ("25_t5_clear_n14_flag", lambda d: mutate_json(d, "audit_report.json", lambda o: o.update({"flagged_ids": []}))),
        ("26_t5_wrong_audit_count", lambda d: mutate_json(d, "audit_report.json", lambda o: o.update({"checked_by_calculation_count": 99}))),
        ("27_ed_energy_wrong", lambda d: mutate_csv(d, "exact_bessel_ed.csv", lambda s: s.replace("lfsr_max,8,0.05", "lfsr_max,8,0.05"))),  # replaced below
        ("28_ed_abs_err_large", lambda d: mutate_csv(d, "exact_bessel_ed.csv", lambda s: re.sub(r"(su4_det,6,0\.040*,2,2,[^,]+,[^,]+,[^,]+,[^,]+,)([^,]+),", r"\g<1>1e-5,", s))),
        # Hygiene & anti-leak (4 tests)
        ("29_drop_pyc_file", lambda d: (d / "scripts" / "junk.pyc").write_bytes(b"pyc")),
        ("30_inject_pscratch_leak", lambda d: (d / "log.md").write_text((d / "log.md").read_text() + "\n" + "/" + "pscratch/leak\n", encoding="utf-8")),
        ("31_drop_pdf_file", lambda d: (d / "bad.pdf").write_bytes(b"%PDF-1.4")),
        ("32_python_O_refused", None),
        # Class C & smeared-sector separability tamper tests (4 tests)
        ("33_t3_class_c_match_err", lambda d: mutate_json(d, "results_t3.json", lambda o: o["class_c_matching_lemma_certificate"].update({"mismatches": 1}))),
        ("34_t3_class_c_exist_false", lambda d: mutate_json(d, "results_t3.json", lambda o: o["class_c_existence_certificate"].update({"union_bound_holds_for_all_L_ge_2pow28": False}))),
        ("35_t3_class_c_cpp_poisson_tamper", lambda d: mutate_csv(d, "class_c_crosscheck.csv", lambda s: re.sub(r"(poisson_half,0\.20*,0,)([^,]+),", r"\g<1>0.500000000000000,", s))),
        ("36_t4_smeared_isometry_bad", lambda d: mutate_json(d, "results_t4.json", lambda o: o["smeared_sector_separability_check"].update({"class_c_s0_isometry_err": "0.1"}))),
    ]

    # Fix test 27 properly so it actually corrupts lfsr_max L=8 energy_lhs
    def tamper_ed_energy(dst: Path):
        mutate_csv(dst, "exact_bessel_ed.csv", lambda s: re.sub(
            r"(lfsr_max,8,0\.050*,4,4,[^,]+,[^,]+,[^,]+,[^,]+,[^,]+,)([^\n]+)",
            r"\g<1>99.000000000000000",
            s,
        ))
    tests[26] = ("27_ed_energy_wrong", tamper_ed_energy)

    # Fix test 15 cleanly (replace laplace_T_d0,0.050* abs_err without breaking CSV structure)
    def tamper_gl64(dst: Path):
        mutate_csv(dst, "gl64_spectral_quad.csv", lambda s: re.sub(
            r"(laplace_T_d0,0\.050*,[^,]+,[^,]+,)([^\n]+)",
            r"\g<1>0.100000000000000",
            s,
        ))
    tests[14] = ("15_t2_gl64_err_large", tamper_gl64)

    passed = 0
    for name, fn in tests:
        if name == "32_python_O_refused":
            proc = subprocess.run([sys.executable, "-O", "-B", str(REPO / "verify.py")], capture_output=True)
            assert proc.returncode == 2, f"python3 -O returned {proc.returncode}, expected 2"
            env = dict(os.environ)
            env["PYTHONOPTIMIZE"] = "1"
            proc2 = subprocess.run(["bash", str(REPO / "verify.sh")], capture_output=True, env=env)
            assert proc2.returncode == 2, f"PYTHONOPTIMIZE=1 verify.sh returned {proc2.returncode}, expected 2"
            passed += 1
        else:
            must_fail(name, fn)
            passed += 1
    return passed


def main():
    n_manifest = verify_manifest(REPO)
    verify_no_pyc_no_leaks(REPO)
    diffs = verify_data_and_crosscheck(REPO)
    n_tamper = 0
    if "--skip-tamper" not in sys.argv:
        n_tamper = run_tamper_tests()
    print(f"MANIFEST_OK={n_manifest}")
    print(f"TAMPER_REJECTED={n_tamper}/36")
    print(f"CROSSCHECK_DIFFS T1={diffs['max_t1_diff']:.2e} T2={diffs['max_t2_diff']:.2e} T3={diffs['max_t3_diff']:.2e} ED={diffs['max_ed_err']:.2e}")
    print("PYC_COUNT=0 LEAK_HITS=0")
    print("VERIFY_STATUS=PASS")


if __name__ == "__main__":
    main()
