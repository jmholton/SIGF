#!/usr/bin/env python3
"""
Regression, v2.2 golden-parity, packaging, JSON-validity, and real-PDB forensics suite for SIGF.

Runs offline in ~10-25 s under either `pytest -v` or `python -m unittest discover -s tests -v`
(including `/programs/ccp4-9/bin/ccp4-python` with zero third-party test dependencies) using
bundled compressed fixtures in `tests/fixtures/` (`FrightB0.mtz.gz`, `v22_frightb0_golden.json`,
`1AHO-sf.cif.gz`, `101M-sf.cif.gz`, `2V6F-sf.cif.gz`, and `1aho_recal_sigf.mtz.gz`).
Set `SIGF_LIVE_RCSB=1` to additionally fetch and test large multi-MB RCSB SF-mmCIF entries.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Tuple

import gemmi
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import deduce_mtz_params as dm
import sim_reso_mtz as sm


def _strict_json_loads(text: str) -> Any:
    """Parse JSON while rejecting non-RFC-8259 NaN / Infinity / -Infinity tokens."""

    def _reject_nonstandard(token: str) -> None:
        raise ValueError(f"Invalid non-RFC-8259 JSON numeric literal emitted: {token!r}")

    return json.loads(text, parse_constant=_reject_nonstandard)


def _md5_bytes(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _md5_lf_normalized(path: Path) -> str:
    return hashlib.md5(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _gunzip_to(gz_path: Path, dst_path: Path) -> Path:
    dst_path.write_bytes(gzip.decompress(gz_path.read_bytes()))
    return dst_path


def _make_synthetic_f0_mtz(
    out_path: Path,
    sg_name: str = "P 21 21 21",
    cell_pars: Tuple[float, float, float, float, float, float] = (45.9, 40.7, 30.1, 90.0, 90.0, 90.0),
    d_min: float = 1.05,
    anomalous: bool = True,
    with_phi: bool = False,
    freer_mode: str = "none",
    scale_f: float = 1.0,
    b_iso: float = 6.0,
    seed: int = 12345,
) -> Path:
    """Create a realistic synthetic Wilson-distributed ground-truth F0 MTZ and write to out_path."""
    sg = gemmi.find_spacegroup_by_name(sg_name)
    cell = gemmi.UnitCell(*cell_pars)
    asu_hkls, d, err = dm.build_theoretical_asu_lattice(cell, sg, d_min, d_max_limit=35.0)
    assert err is None and len(asu_hkls) > 0, f"Failed to build synthetic ASU: {err}"
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = sg
    mtz.set_cell_for_all(cell)
    ds = mtz.add_dataset("XTAL_TRUTH")
    ds.wavelength = 0.977794

    n_ref = len(asu_hkls)
    s2 = 1.0 / (4.0 * d * d)
    _, _, is_cen, eps = sm.compute_symmetry_factors(sg, asu_hkls)

    rng = np.random.default_rng(seed)
    sigma_w = 2400.0 * eps * (sm.f_prot_sq(s2) / float(sm.f_prot_sq(np.array(0.0)))) * np.exp(-2.0 * b_iso * s2)
    z1 = rng.normal(0.0, 1.0, size=n_ref)
    z2 = rng.normal(0.0, 1.0, size=n_ref)
    i_base = np.where(is_cen, sigma_w * (z1 * z1), 0.5 * sigma_w * (z1 * z1 + z2 * z2))
    f_base = np.sqrt(np.maximum(i_base, 1e-6)) * scale_f

    cols = [
        asu_hkls[:, 0].astype(np.float32),
        asu_hkls[:, 1].astype(np.float32),
        asu_hkls[:, 2].astype(np.float32),
    ]

    if freer_mode != "none":
        mtz.add_column("FreeR_flag", "I", dataset_id=0)
        fr = rng.integers(0, 20, size=n_ref).astype(np.float32)
        if freer_mode == "partial_nan":
            fr[::7] = np.nan
        elif freer_mode == "all_nan":
            fr[:] = np.nan
        cols.append(fr)

    if anomalous:
        ano_delta = np.where(is_cen, 0.0, 0.025 * f_base * rng.normal(0.0, 1.0, size=n_ref))
        fp = np.maximum(f_base + 0.5 * ano_delta, 1e-3)
        fm = np.maximum(f_base - 0.5 * ano_delta, 1e-3)
        mtz.add_column("F0(+)", "G", dataset_id=ds.id)
        mtz.add_column("F0(-)", "G", dataset_id=ds.id)
        cols.extend([fp.astype(np.float32), fm.astype(np.float32)])
    else:
        mtz.add_column("F0", "F", dataset_id=ds.id)
        cols.append(f_base.astype(np.float32))

    if with_phi:
        phi = np.where(is_cen, rng.choice([0.0, 180.0], size=n_ref), rng.uniform(-180.0, 180.0, size=n_ref))
        mtz.add_column("PHIC", "P", dataset_id=ds.id)
        cols.append(phi.astype(np.float32))

    mtz.set_data(np.column_stack(cols))
    mtz.write_to_file(str(out_path))
    return out_path


class TestSIGFMaturitySuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
        cls._tmpdir_obj = tempfile.TemporaryDirectory(prefix="sigf_test_", dir=shm_dir)
        cls.tmpdir = Path(cls._tmpdir_obj.name)
        cls.f0_anom = _make_synthetic_f0_mtz(cls.tmpdir / "f0_1aho_anom.mtz", d_min=1.02, anomalous=True)
        cls.f0_merged = _make_synthetic_f0_mtz(
            cls.tmpdir / "f0_1aho_merged.mtz", d_min=1.05, anomalous=False, with_phi=True
        )
        cls.fright_mtz = _gunzip_to(FIXTURES_DIR / "FrightB0.mtz.gz", cls.tmpdir / "FrightB0.mtz")
        cls.v22_script = _gunzip_to(FIXTURES_DIR / "sim_reso_mtz_v2_2.py.gz", cls.tmpdir / "sim_reso_mtz_v2_2.py")
        # Copy calibration JSON next to extracted v2.2 script in tmpdir so v2.2 finds it automatically
        (cls.tmpdir / "nanobragg2_calibration.json").write_bytes(
            (REPO_ROOT / "nanobragg2_calibration.json").read_bytes()
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir_obj.cleanup()

    # ------------------------------------------------------------------
    # 1. Version Sync, Source Hygiene, Calibration Integrity, & sdist Packaging
    # ------------------------------------------------------------------
    def test_version_consistency_and_calibration_integrity(self) -> None:
        pyproj_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj_txt, re.MULTILINE)
        self.assertIsNotNone(m, "Could not find version in pyproject.toml")
        ver = m.group(1)  # type: ignore[union-attr]

        self.assertEqual(sm.__version__, ver)
        self.assertEqual(dm.__version__, ver)
        self.assertIn(f"(v{ver})", sm.__doc__ or "")
        self.assertIn(f"(v{ver})", dm.__doc__ or "")

        cit_path = REPO_ROOT / "CITATION.cff"
        self.assertTrue(cit_path.is_file(), "CITATION.cff must exist at repository root")
        cit_txt = cit_path.read_text(encoding="utf-8")
        m_cit = re.search(r'^version:\s*"([^"]+)"', cit_txt, re.MULTILINE)
        self.assertIsNotNone(m_cit, "Could not find version in CITATION.cff")
        self.assertEqual(m_cit.group(1), ver)  # type: ignore[union-attr]

        # Ensure no hardcoded personal /home/... paths exist in any tracked Python source file
        forbidden_prefix = "/" + "home/" + "jamesh"
        for py_rel in (
            "setup.py",
            "sim_reso_mtz.py",
            "deduce_mtz_params.py",
            "build_calibration_v2.py",
            "tests/test_sigf.py",
        ):
            src_txt = (REPO_ROOT / py_rel).read_text(encoding="utf-8")
            self.assertNotIn(forbidden_prefix, src_txt, f"Hardcoded user path found in {py_rel}")

        cal_path = REPO_ROOT / "nanobragg2_calibration.json"
        self.assertTrue(cal_path.is_file())
        self.assertEqual(_md5_lf_normalized(cal_path), "31a37527b9f5cadada66534b7654bfbd")
        cal = _strict_json_loads(cal_path.read_text(encoding="utf-8"))
        self.assertEqual(len(cal["rows"]), 115)

    def test_sdist_manifest_and_wheel_build_py_includes_calibration(self) -> None:
        manifest_path = REPO_ROOT / "MANIFEST.in"
        self.assertTrue(manifest_path.is_file(), "MANIFEST.in must exist for sdist builds")
        manifest_txt = manifest_path.read_text(encoding="utf-8")
        self.assertIn("nanobragg2_calibration.json", manifest_txt)

        if importlib.util.find_spec("setuptools") is None:
            self.skipTest("setuptools is not installed in this Python environment")

        sdist_dir = self.tmpdir / "sdist_out"
        unpack_dir = self.tmpdir / "sdist_unpack"
        sdist_dir.mkdir(parents=True, exist_ok=True)
        unpack_dir.mkdir(parents=True, exist_ok=True)

        if importlib.util.find_spec("build") is not None:
            sdist_cmd = [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(sdist_dir)]
        else:
            sdist_cmd = [sys.executable, "setup.py", "sdist", "--dist-dir", str(sdist_dir)]

        proc = subprocess.run(
            sdist_cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"sdist build failed:\n{proc.stderr}\n{proc.stdout}")

        tarballs = list(sdist_dir.glob("sigf-*.tar.gz"))
        self.assertEqual(len(tarballs), 1, f"Expected 1 sdist tarball, got {tarballs}")

        with tarfile.open(tarballs[0], "r:gz") as tf:
            names = [n.replace("\\", "/") for n in tf.getnames()]
            self.assertTrue(
                any(n.endswith("/nanobragg2_calibration.json") for n in names),
                f"nanobragg2_calibration.json missing from sdist tarball! Contents: {names}",
            )
            if "filter" in inspect.signature(tf.extractall).parameters:
                tf.extractall(path=unpack_dir, filter="data")
            else:
                tf.extractall(path=unpack_dir)

        extracted_roots = [p for p in unpack_dir.iterdir() if p.is_dir()]
        self.assertEqual(len(extracted_roots), 1)
        ext_root = extracted_roots[0]

        build_lib = self.tmpdir / "isolated_build_lib"
        proc_b = subprocess.run(
            [sys.executable, "setup.py", "build_py", "--build-lib", str(build_lib)],
            cwd=str(ext_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_b.returncode, 0, msg=f"build_py from sdist failed:\n{proc_b.stderr}")
        built_cal = build_lib / "nanobragg2_calibration.json"
        self.assertTrue(built_cal.is_file(), "build_py from unpacked sdist did not copy calibration JSON")
        self.assertEqual(_md5_lf_normalized(built_cal), "31a37527b9f5cadada66534b7654bfbd")

        # Run CLI from isolated build_lib outside git repo without --cal-file
        out_iso = self.tmpdir / "iso_sim.mtz"
        json_iso = self.tmpdir / "iso_ded.json"
        env_iso = dict(os.environ)
        env_iso["PYTHONPATH"] = str(build_lib)
        p_sim = subprocess.run(
            [sys.executable, "-m", "sim_reso_mtz", str(self.f0_anom), "2.1", "-o", str(out_iso), "--quiet"],
            cwd=str(self.tmpdir),
            env=env_iso,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_sim.returncode, 0, msg=p_sim.stderr)
        p_ded = subprocess.run(
            [sys.executable, "-m", "deduce_mtz_params", str(out_iso), "--json", str(json_iso), "--quiet"],
            cwd=str(self.tmpdir),
            env=env_iso,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_ded.returncode, 0, msg=p_ded.stderr)
        _strict_json_loads(json_iso.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 2. Default Forward Determinism & Frozen v2.2 Parity on FrightB0.mtz
    # ------------------------------------------------------------------
    def test_v22_frightb0_parity(self) -> None:
        """Always-on CI parity check: runs frozen sim_reso_mtz_v2_2.py head-to-head on FrightB0.mtz
        (exact byte-for-byte MD5 equality on every OS/Python) AND verifies golden column values."""
        self.assertEqual(_md5_lf_normalized(self.v22_script), "79ce20d671d5f50f67d1f73cdffe45c9")
        gold = _strict_json_loads((FIXTURES_DIR / "v22_frightb0_golden.json").read_text(encoding="utf-8"))
        self.assertEqual(_md5_bytes(self.fright_mtz), gold["frightb0_md5"])

        for idx, case in enumerate(gold["cases"]):
            extra = case["args"]
            p_old = self.tmpdir / f"v22_ref_{idx}.mtz"
            out_p = self.tmpdir / f"v246_cur_{idx}.mtz"
            subprocess.run(
                [sys.executable, str(self.v22_script), str(self.fright_mtz), *extra, "-o", str(p_old), "--quiet"],
                check=True,
            )
            self.assertEqual(sm.main([str(self.fright_mtz), *extra, "-o", str(out_p), "--quiet"]), 0)

            # Same-interpreter byte-for-byte MD5 equality across all OSes, CPUs, and Python/NumPy/Gemmi versions
            self.assertEqual(
                _md5_bytes(p_old),
                _md5_bytes(out_p),
                f"Byte-for-byte MD5 regression vs frozen v2.2 on FrightB0.mtz case {extra}",
            )

            # Repeatability check on case 0
            if idx == 0:
                out_rep = self.tmpdir / "v246_cur_0_rep.mtz"
                self.assertEqual(sm.main([str(self.fright_mtz), *extra, "-o", str(out_rep), "--quiet"]), 0)
                self.assertEqual(_md5_bytes(out_p), _md5_bytes(out_rep))

            mtz = gemmi.read_mtz_file(str(out_p))
            self.assertEqual(mtz.nreflections, case["nreflections"], f"Row count mismatch on {extra}")
            arr = np.array(mtz, copy=False)
            self.assertEqual([c.label for c in mtz.columns], list(case["columns"].keys()))
            for c in mtz.columns:
                exp_c = case["columns"][c.label]
                v = arr[:, c.idx]
                fin = np.isfinite(v)
                self.assertEqual(int(np.sum(fin)), exp_c["n_finite"], f"NaN-mask mismatch in {c.label} on {extra}")
                s_val = float(np.sum(v[fin], dtype=np.float64))
                if c.label in ("H", "K", "L", "FreeR_flag", "ISYM"):
                    self.assertEqual(s_val, exp_c["sum"], f"Exact integer column mismatch in {c.label} on {extra}")
                else:
                    tol = max(1e-4, 1e-6 * abs(exp_c["sum"]))
                    self.assertAlmostEqual(
                        s_val, exp_c["sum"], delta=tol, msg=f"Column sum drift in {c.label} on {extra}"
                    )
                for r_i, exp_v in enumerate(exp_c["head5"]):
                    got_v = v[r_i]
                    if exp_v is None:
                        self.assertFalse(np.isfinite(got_v), f"Expected NaN at row {r_i} col {c.label} on {extra}")
                    else:
                        self.assertTrue(np.isfinite(got_v), f"Unexpected NaN at row {r_i} col {c.label} on {extra}")
                        self.assertAlmostEqual(
                            float(got_v),
                            float(exp_v),
                            delta=max(1e-5, 1e-6 * abs(float(exp_v))),
                            msg=f"Row {r_i} col {c.label} drift on {extra}",
                        )

    # ------------------------------------------------------------------
    # 3. 17 Nov Code-Review Regression Fixes
    # ------------------------------------------------------------------
    def test_nov17_review_fixes(self) -> None:
        # (a) _crossing_d interpolation sign: 0.5 at 2.2 A -> 0.1 at 2.0 A crosses 0.3 at 2.10 A
        d_cross, crossed = dm._crossing_d(
            np.array([2.2, 2.0], dtype=np.float64),
            np.array([0.5, 0.1], dtype=np.float64),
            0.3,
            d_fallback=2.0,
        )
        self.assertTrue(crossed)
        self.assertAlmostEqual(d_cross, 2.10, places=6)

        # (b) --truncate-mode ccp4 at high resolution (negative raw shell mean <I>) does not NaN-out outer shells
        out_ccp4 = self.tmpdir / "ccp4_115.mtz"
        self.assertEqual(
            sm.main(
                [
                    str(self.f0_merged),
                    "2.50",
                    "--cutoff",
                    "input",
                    "--truncate-mode",
                    "ccp4",
                    "--seed",
                    "11",
                    "-o",
                    str(out_ccp4),
                    "--quiet",
                ]
            ),
            0,
        )
        m_c = gemmi.read_mtz_file(str(out_ccp4))
        a_c = np.array(m_c, copy=False)
        d_c = np.asarray(m_c.make_d_array(), dtype=np.float64)
        f_c = a_c[:, m_c.column_with_label("F").idx]
        im_c = a_c[:, m_c.column_with_label("IMEAN").idx]
        si_c = a_c[:, m_c.column_with_label("SIGIMEAN").idx]
        outer_surv = (d_c < 1.25) & np.isfinite(im_c) & np.isfinite(si_c) & ((im_c / si_c) >= -3.65)
        self.assertGreater(int(np.sum(outer_surv)), 50)
        self.assertEqual(int(np.sum(~np.isfinite(f_c[outer_surv]))), 0, "ccp4 mode wiped out outer reflections!")

        # (c) Untruncated IMEAN/SIGIMEAN minimum must NOT overwrite inferred_min_isigi
        out_ccp4_cut2 = self.tmpdir / "ccp4_cut_m2.mtz"
        self.assertEqual(
            sm.main(
                [
                    str(self.f0_merged),
                    "2.50",
                    "--cutoff",
                    "input",
                    "--truncate-mode",
                    "ccp4",
                    "--fw-min-isigi",
                    "-2.0",
                    "--seed",
                    "11",
                    "-o",
                    str(out_ccp4_cut2),
                    "--quiet",
                ]
            ),
            0,
        )
        ded_ccp4 = dm.deduce_dataset_parameters(str(out_ccp4_cut2))
        self.assertLess(ded_ccp4["amplitude_conversion"]["min_isigi_direct"], -3.2)
        self.assertAlmostEqual(ded_ccp4["amplitude_conversion"]["inferred_min_isigi"], -2.0, delta=0.15)
        out_xc_cut = self.tmpdir / "xdsconv_250.mtz"
        self.assertEqual(
            sm.main([str(self.f0_anom), "2.50", "--cutoff", "input", "--seed", "11", "-o", str(out_xc_cut), "--quiet"]),
            0,
        )
        ded_xc_cut = dm.deduce_dataset_parameters(str(out_xc_cut))
        self.assertLess(ded_xc_cut["amplitude_conversion"]["min_isigi_direct"], -3.15)
        self.assertAlmostEqual(ded_xc_cut["amplitude_conversion"]["inferred_min_isigi"], -3.0, delta=0.05)

        # (d) --scale-by-cell invariance under 10x arbitrary rescaling of F0
        f0_c2_1x = _make_synthetic_f0_mtz(
            self.tmpdir / "c2_1x.mtz",
            sg_name="C 1 2 1",
            cell_pars=(118.0, 74.0, 68.0, 90.0, 106.0, 90.0),
            d_min=2.0,
            anomalous=False,
            scale_f=1.0,
            seed=99,
        )
        f0_c2_10x = _make_synthetic_f0_mtz(
            self.tmpdir / "c2_10x.mtz",
            sg_name="C 1 2 1",
            cell_pars=(118.0, 74.0, 68.0, 90.0, 106.0, 90.0),
            d_min=2.0,
            anomalous=False,
            scale_f=10.0,
            seed=99,
        )
        sim_1x = self.tmpdir / "sim_c2_1x.mtz"
        sim_10x = self.tmpdir / "sim_c2_10x.mtz"
        for src, dst in ((f0_c2_1x, sim_1x), (f0_c2_10x, sim_10x)):
            self.assertEqual(
                sm.main([str(src), "2.3", "--scale-by-cell", "--seed", "5", "-o", str(dst), "--quiet"]), 0
            )
        a1 = np.array(gemmi.read_mtz_file(str(sim_1x)), copy=False)
        a10 = np.array(gemmi.read_mtz_file(str(sim_10x)), copy=False)
        ok = np.isfinite(a1[:, 4]) & np.isfinite(a10[:, 4]) & (a1[:, 4] > 0)
        self.assertAlmostEqual(float(np.median(a10[ok, 4] / a1[ok, 4])), 10.0, places=4)
        self.assertAlmostEqual(float(np.median(a10[ok, 5] / a1[ok, 5])), 10.0, places=4)

        # (e) Input column auto-detection prefers noiseless F0 over observed F/Fplus, and fills single-mate NaNs
        mtz_mix = gemmi.read_mtz_file(str(self.f0_anom))
        arr_mix = np.array(mtz_mix, copy=True)
        arr_mix[:15, 4] = np.nan
        mtz_mix.add_column("F", "F", dataset_id=1)
        mtz_mix.add_column("SIGF", "Q", dataset_id=1)
        noisy_f = np.full((len(arr_mix), 1), 999.0, dtype=np.float32)
        noisy_sf = np.full((len(arr_mix), 1), 10.0, dtype=np.float32)
        mtz_mix.set_data(np.hstack([arr_mix, noisy_f, noisy_sf]))
        mix_path = self.tmpdir / "mix_f0_and_obs.mtz"
        mtz_mix.write_to_file(str(mix_path))
        col_p, col_m, _, _ = sm.detect_input_columns(gemmi.read_mtz_file(str(mix_path)), None, None, None)
        self.assertEqual((col_p, col_m), ("F0(+)", "F0(-)"))
        out_mix = self.tmpdir / "sim_mix.mtz"
        self.assertEqual(
            sm.main([str(mix_path), "2.2", "--cutoff", "input", "--no-corner-drop", "-o", str(out_mix), "--quiet"]), 0
        )
        self.assertEqual(gemmi.read_mtz_file(str(out_mix)).nreflections, len(arr_mix))

        # (f) Partial-NaN FreeR_flag preservation & --freer-seed independence across --seed
        f0_pfr = _make_synthetic_f0_mtz(
            self.tmpdir / "f0_partial_freer.mtz", d_min=2.0, anomalous=False, freer_mode="partial_nan"
        )
        in_pfr = np.array(gemmi.read_mtz_file(str(f0_pfr)), copy=False)[:, 3]
        out_pfr1 = self.tmpdir / "pfr_s1.mtz"
        out_pfr2 = self.tmpdir / "pfr_s2.mtz"
        self.assertEqual(
            sm.main(
                [str(f0_pfr), "2.0", "--cutoff", "input", "--seed", "1", "--freer-seed", "99", "-o", str(out_pfr1), "--quiet"]
            ),
            0,
        )
        self.assertEqual(
            sm.main(
                [str(f0_pfr), "2.0", "--cutoff", "input", "--seed", "2", "--freer-seed", "99", "-o", str(out_pfr2), "--quiet"]
            ),
            0,
        )
        fr1 = np.array(gemmi.read_mtz_file(str(out_pfr1)), copy=False)[:, 3]
        fr2 = np.array(gemmi.read_mtz_file(str(out_pfr2)), copy=False)[:, 3]
        self.assertTrue(np.all(np.isfinite(fr1)))
        np.testing.assert_array_equal(fr1, fr2)
        fin_orig = np.isfinite(in_pfr)
        np.testing.assert_array_equal(fr1[fin_orig], in_pfr[fin_orig])

        # (g) Explicit assumptions block in --deduce (assumed vs user-specified --n-residues)
        ded_assumed = dm.deduce_dataset_parameters(str(out_pfr1))
        ded_known = dm.deduce_dataset_parameters(str(out_pfr1), n_residues=64)
        self.assertTrue(ded_assumed["physical_deduction"]["assumptions"]["scale_is_assumed"])
        self.assertFalse(ded_known["physical_deduction"]["assumptions"]["scale_is_assumed"])

    # ------------------------------------------------------------------
    # 4. Non-Default Forward Modes (Physical d_min=0, Wedge < 180, Multi-Turn, Gaussian)
    # ------------------------------------------------------------------
    def test_nondefault_forward_modes(self) -> None:
        out_phys = self.tmpdir / "sim_phys_d0.mtz"
        self.assertEqual(
            sm.main(
                [
                    str(self.f0_merged),
                    "0",
                    "--B-wilson",
                    "52.0",
                    "--xtal-size-um",
                    "14",
                    "--water-um",
                    "60",
                    "--auto-dose",
                    "--keep-true",
                    "--phi-col",
                    "PHIC",
                    "-o",
                    str(out_phys),
                    "--quiet",
                ]
            ),
            0,
        )
        m_ph = gemmi.read_mtz_file(str(out_phys))
        self.assertIsNotNone(m_ph.column_with_label("F_true"))
        self.assertIsNotNone(m_ph.column_with_label("PHI_true"))
        self.assertEqual(len(m_ph.history), 3)
        self.assertIn("dose=", m_ph.history[2])

        out_w40 = self.tmpdir / "sim_wedge40.mtz"
        self.assertEqual(
            sm.main([str(self.f0_anom), "1.9", "--wedge-deg", "40", "--seed", "8", "-o", str(out_w40), "--quiet"]),
            0,
        )
        m_w = gemmi.read_mtz_file(str(out_w40))
        a_w = np.array(m_w, copy=False)
        isym_w = a_w[:, m_w.column_with_label("ISYM").idx]
        dano_w = a_w[:, m_w.column_with_label("DANO").idx]
        f_w = a_w[:, m_w.column_with_label("F").idx]
        compl_w = float(np.mean(np.isfinite(f_w)))
        self.assertLess(compl_w, 0.90, f"Expected reduced completeness for 40 deg wedge, got {compl_w:.3f}")
        self.assertGreater(int(np.sum(isym_w == 1.0)), 10)
        self.assertGreater(int(np.sum(isym_w == 2.0)), 10)
        unpaired = (isym_w == 1.0) | (isym_w == 2.0)
        self.assertTrue(np.all(~np.isfinite(dano_w[unpaired])), "Unpaired Friedel mates must have NaN DANO")

        out_1pos = self.tmpdir / "sim_3600_1pos.mtz"
        out_4pos = self.tmpdir / "sim_3600_4pos.mtz"
        for npos, dst in (("1", out_1pos), ("4", out_4pos)):
            self.assertEqual(
                sm.main(
                    [
                        str(self.f0_merged),
                        "1.8",
                        "--wedge-deg",
                        "3600",
                        "--exposure-s",
                        "36",
                        "--calib-err",
                        "0.04",
                        "--n-det-pos",
                        npos,
                        "--keep-true",
                        "--seed",
                        "12",
                        "-o",
                        str(dst),
                        "--quiet",
                    ]
                ),
                0,
            )
        r_1pos = dm.deduce_dataset_parameters(str(out_1pos), fc_col="F_true")
        r_4pos = dm.deduce_dataset_parameters(str(out_4pos), fc_col="F_true")
        self.assertLess(
            r_4pos["optional_sdfac_audit"]["overall"]["inferred_c_sysI_pct"],
            r_1pos["optional_sdfac_audit"]["overall"]["inferred_c_sysI_pct"],
        )
        self.assertLess(
            r_4pos["optional_sdfac_audit"]["overall"]["shell_scaled_R_F_pct"],
            r_1pos["optional_sdfac_audit"]["overall"]["shell_scaled_R_F_pct"],
        )

        for nm in ("gaussian-i", "gaussian-f"):
            out_nm = self.tmpdir / f"sim_{nm}.mtz"
            self.assertEqual(
                sm.main([str(self.f0_merged), "2.1", "--noise-model", nm, "-o", str(out_nm), "--quiet"]), 0
            )
            self.assertGreater(gemmi.read_mtz_file(str(out_nm)).nreflections, 100)

    # ------------------------------------------------------------------
    # 5. --deduce Round-Trip Replay & Strict RFC-8259 JSON Serialization
    # ------------------------------------------------------------------
    def test_deduce_roundtrip_replay_and_strict_json(self) -> None:
        dirty = {
            "a": float("nan"),
            "b": float("inf"),
            "c": -float("inf"),
            "d": np.float32(np.nan),
            "e": np.float64(2.5),
            "f": np.int64(42),
            "g": np.bool_(True),
            "arr": np.array([1.0, np.nan, 3.0]),
        }
        clean_txt = json.dumps(dm.sanitize_json_numbers(dirty), allow_nan=False)
        parsed = _strict_json_loads(clean_txt)
        self.assertIsNone(parsed["a"])
        self.assertIsNone(parsed["b"])
        self.assertIsNone(parsed["c"])
        self.assertIsNone(parsed["d"])
        self.assertEqual(parsed["arr"], [1.0, None, 3.0])

        sim_orig = self.tmpdir / "rt_orig.mtz"
        ded_json = self.tmpdir / "rt_deduced.json"
        ded_fonly_json = self.tmpdir / "rt_deduced_fonly.json"
        self.assertEqual(
            sm.main([str(self.f0_anom), "1.95", "--keep-true", "--seed", "21", "-o", str(sim_orig), "--quiet"]), 0
        )
        self.assertEqual(
            sm.main(
                [
                    str(sim_orig),
                    "--deduce",
                    "--n-residues",
                    "64",
                    "--fc-col",
                    "F_true",
                    "--deduce-json",
                    str(ded_json),
                    "--quiet",
                ]
            ),
            0,
        )
        self.assertEqual(
            sm.main(
                [
                    str(sim_orig),
                    "--deduce",
                    "--f-only",
                    "--n-residues",
                    "64",
                    "--deduce-json",
                    str(ded_fonly_json),
                    "--quiet",
                ]
            ),
            0,
        )
        ded = _strict_json_loads(ded_json.read_text(encoding="utf-8"))
        ded_fonly = _strict_json_loads(ded_fonly_json.read_text(encoding="utf-8"))
        self.assertEqual(ded["amplitude_conversion"]["truncate_mode"], "xdsconv")
        self.assertEqual(ded_fonly["amplitude_conversion"]["truncate_mode"], "xdsconv")
        self.assertEqual(ded["geometry_and_passes"]["cutoff_type"], "detector_corners")
        sdfac = ded["optional_sdfac_audit"]["overall"]["true_over_claimed_SDfac_weakFC"]
        self.assertTrue(0.80 <= sdfac <= 1.25, f"Expected SDfac ~ 1.0 on calibrated simulation, got {sdfac}")

        replay_cmd = ded["physical_deduction"]["suggested_replay_command"]
        tokens = shlex.split(replay_cmd)
        f0_idx = tokens.index("F0.mtz")
        replay_mtz = self.tmpdir / "rt_replayed.mtz"
        replay_args = [str(self.f0_anom)] + tokens[f0_idx + 1 :] + ["-o", str(replay_mtz), "--quiet"]
        self.assertEqual(sm.main(replay_args), 0)
        self.assertGreater(gemmi.read_mtz_file(str(replay_mtz)).nreflections, 500)

    # ------------------------------------------------------------------
    # 6. Controlled SF-mmCIF Edge-Case Forensics (Dual Scale, Friedel-Only, STARANISO, Overloads)
    # ------------------------------------------------------------------
    def test_sf_mmcif_synthetic_edge_cases(self) -> None:
        sim_ref = self.tmpdir / "cif_source.mtz"
        self.assertEqual(
            sm.main(
                [
                    str(self.f0_anom),
                    "1.85",
                    "--cutoff",
                    "dmin",
                    "--no-corner-drop",
                    "--truncate-mode",
                    "ccp4",
                    "--seed",
                    "31",
                    "-o",
                    str(sim_ref),
                    "--quiet",
                ]
            ),
            0,
        )
        mtz = gemmi.read_mtz_file(str(sim_ref))
        arr = np.array(mtz, copy=False)
        c = {col.label: col.idx for col in mtz.columns}
        hkls = np.rint(arr[:, :3]).astype(int)
        f_v = arr[:, c["F"]]
        sf_v = arr[:, c["SIGF"]]
        im_v = arr[:, c["IMEAN"]]
        sim_v = arr[:, c["SIGIMEAN"]]
        fp_v = arr[:, c["Fplus"]]
        sfp_v = arr[:, c["SIGFplus"]]
        fm_v = arr[:, c["Fminus"]]
        sfm_v = arr[:, c["SIGFminus"]]
        ok = np.isfinite(f_v) & np.isfinite(sf_v) & (sf_v > 0) & np.isfinite(im_v) & np.isfinite(sim_v) & (sim_v > 0)

        cell = mtz.cell
        sg_hm = mtz.spacegroup.hm

        def _cif_header(block_name: str) -> str:
            return (
                f"data_{block_name}\n"
                f"_cell.length_a {cell.a:.4f}\n"
                f"_cell.length_b {cell.b:.4f}\n"
                f"_cell.length_c {cell.c:.4f}\n"
                f"_cell.angle_alpha {cell.alpha:.2f}\n"
                f"_cell.angle_beta {cell.beta:.2f}\n"
                f"_cell.angle_gamma {cell.gamma:.2f}\n"
                f"_symmetry.space_group_name_H-M '{sg_hm}'\n"
            )

        # (a) Dual (F, I) scale mismatch (F^2 / I = 25,000x, 6V0A-style)
        cif_dual = self.tmpdir / "dual_scale_25000x.cif"
        lines = [
            _cif_header("r6v0asf"),
            "loop_\n_refln.index_h\n_refln.index_k\n_refln.index_l\n"
            "_refln.F_meas_au\n_refln.F_meas_sigma_au\n_refln.intensity_meas\n_refln.intensity_sigma\n",
        ]
        for idx in np.flatnonzero(ok):
            h, k, l = hkls[idx]
            lines.append(
                f"{h} {k} {l} {f_v[idx]:.4f} {sf_v[idx]:.4f} {im_v[idx]/25000.0:.6e} {sim_v[idx]/25000.0:.6e}\n"
            )
        cif_dual.write_text("".join(lines), encoding="utf-8")
        res_base = dm.deduce_dataset_parameters(str(sim_ref), n_residues=64)
        res_dual = dm.deduce_dataset_parameters(str(cif_dual), n_residues=64)
        self.assertAlmostEqual(res_dual["amplitude_conversion"]["f2_over_i_scale_ratio"] / 25000.0, 1.0, delta=0.05)
        self.assertAlmostEqual(
            res_dual["variance_and_anisotropy"]["g_shot_best_e2_per_ph"],
            res_base["variance_and_anisotropy"]["g_shot_best_e2_per_ph"],
            delta=0.15 * max(res_base["variance_and_anisotropy"]["g_shot_best_e2_per_ph"], 0.1),
        )

        # (b) Friedel-only SF-mmCIF (pdbx_F_plus/minus with duplicated centrics, 25HL-style)
        cif_fr = self.tmpdir / "friedel_only.cif"
        _, _, is_cen, _ = sm.compute_symmetry_factors(mtz.spacegroup, hkls)
        lines = [
            _cif_header("r25hlsf"),
            "loop_\n_refln.index_h\n_refln.index_k\n_refln.index_l\n"
            "_refln.pdbx_F_plus\n_refln.pdbx_F_plus_sigma\n_refln.pdbx_F_minus\n_refln.pdbx_F_minus_sigma\n",
        ]
        for idx in np.flatnonzero(ok):
            h, k, l = hkls[idx]
            fp_i = fp_v[idx] if np.isfinite(fp_v[idx]) else f_v[idx]
            sfp_i = sfp_v[idx] if np.isfinite(sfp_v[idx]) else sf_v[idx]
            fm_i = fp_i if is_cen[idx] else (fm_v[idx] if np.isfinite(fm_v[idx]) else f_v[idx])
            sfm_i = sfp_i if is_cen[idx] else (sfm_v[idx] if np.isfinite(sfm_v[idx]) else sf_v[idx])
            lines.append(f"{h} {k} {l} {fp_i:.4f} {sfp_i:.4f} {fm_i:.4f} {sfm_i:.4f}\n")
        cif_fr.write_text("".join(lines), encoding="utf-8")
        res_fr = dm.deduce_dataset_parameters(str(cif_fr), n_residues=64)
        self.assertEqual(res_fr["file_metadata"]["n_valid_reflections"], int(np.sum(ok)))

        # (c) STARANISO ellipsoidal anisotropic cutoff vs spherical cutoff
        cif_aniso = self.tmpdir / "staraniso_ellipsoid.cif"
        d_a, d_b, d_c = 1.85, 2.30, 2.85
        lines = [
            _cif_header("ranisosf"),
            "loop_\n_refln.index_h\n_refln.index_k\n_refln.index_l\n_refln.F_meas_au\n_refln.F_meas_sigma_au\n",
        ]
        for idx in np.flatnonzero(ok):
            h, k, l = hkls[idx]
            ell_r2 = ((h / cell.a) * d_a) ** 2 + ((k / cell.b) * d_b) ** 2 + ((l / cell.c) * d_c) ** 2
            if ell_r2 <= 1.0:
                lines.append(f"{h} {k} {l} {f_v[idx]:.4f} {sf_v[idx]:.4f}\n")
        cif_aniso.write_text("".join(lines), encoding="utf-8")
        res_aniso = dm.deduce_dataset_parameters(str(cif_aniso), n_residues=64)
        self.assertEqual(res_aniso["geometry_and_passes"]["cutoff_type"], "ellipsoidal_anisotropic")
        lims = res_aniso["geometry_and_passes"]["ellipsoidal_principal_d_limits_A"]
        self.assertIsNotNone(lims)
        for obs_l, tru_l in zip(sorted(lims), [1.85, 2.30, 2.85]):
            self.assertAlmostEqual(obs_l, tru_l, delta=0.18)

        # (d) Low-angle detector overload guard
        self.assertFalse(res_base["geometry_and_passes"]["low_angle_overloads"]["detected"])
        d_arr = np.asarray(mtz.make_d_array(), dtype=np.float64)
        low_cand = ok & (d_arr >= 3.4) & (d_arr <= 11.0)
        thresh_ovld = float(np.percentile(f_v[low_cand], 88))
        keep_ovld = ok & ~(low_cand & (f_v >= thresh_ovld))
        cif_ovld = self.tmpdir / "low_angle_overload.cif"
        lines = [
            _cif_header("rovldsf"),
            "loop_\n_refln.index_h\n_refln.index_k\n_refln.index_l\n_refln.F_meas_au\n_refln.F_meas_sigma_au\n",
        ]
        for idx in np.flatnonzero(keep_ovld):
            h, k, l = hkls[idx]
            lines.append(f"{h} {k} {l} {f_v[idx]:.4f} {sf_v[idx]:.4f}\n")
        cif_ovld.write_text("".join(lines), encoding="utf-8")
        res_ovld = dm.deduce_dataset_parameters(str(cif_ovld), n_residues=64)
        self.assertTrue(res_ovld["geometry_and_passes"]["low_angle_overloads"]["detected"])

    # ------------------------------------------------------------------
    # 7. Real PDB Depositions & Recalibrated 1AHO (Bundled Offline Fixtures)
    # ------------------------------------------------------------------
    def test_real_pdb_depositions_and_1aho_recal_bundled(self) -> None:
        # (a) Real PDB 1AHO-sf.cif (1997 Mar IP, 2 crystals, RT silica capillary, c-axis blind cone, 16-bit overloads)
        cif_1aho = _gunzip_to(FIXTURES_DIR / "1AHO-sf.cif.gz", self.tmpdir / "1AHO-sf.cif")
        json_1aho = self.tmpdir / "1AHO.json"
        self.assertEqual(dm.main([str(cif_1aho), "--n-residues", "64", "--json", str(json_1aho), "--quiet"]), 0)
        d_1aho = _strict_json_loads(json_1aho.read_text(encoding="utf-8"))
        self.assertEqual(d_1aho["amplitude_conversion"]["truncate_mode"], "ccp4")
        self.assertTrue(d_1aho["geometry_and_passes"]["spindle_blind_cone"]["detected"])
        self.assertTrue(d_1aho["geometry_and_passes"]["spindle_blind_cone"]["axis"].startswith("c-axis"))
        self.assertTrue(d_1aho["geometry_and_passes"]["low_angle_overloads"]["detected"])
        self.assertGreaterEqual(len(d_1aho["geometry_and_passes"]["pass_boundaries"]), 1)
        self.assertTrue(d_1aho["variance_and_anisotropy"]["background_profile"]["is_rt_capillary"])
        self.assertTrue(d_1aho["physical_deduction"]["wavelength_bounds_A"]["cu_kalpha_1p54A_ruled_out"])

        # (b) Real PDB 101M-sf.cif (legacy sigma-less myoglobin deposition; strict RFC-8259 null for NaN fields)
        cif_101m = _gunzip_to(FIXTURES_DIR / "101M-sf.cif.gz", self.tmpdir / "101M-sf.cif")
        json_101m = self.tmpdir / "101M.json"
        self.assertEqual(dm.main([str(cif_101m), "--json", str(json_101m), "--quiet"]), 0)
        d_101m = _strict_json_loads(json_101m.read_text(encoding="utf-8"))
        self.assertTrue(d_101m["amplitude_conversion"]["sigma_missing_or_zero"])
        self.assertIsNone(d_101m["variance_and_anisotropy"]["global"]["sigma_bg_med_e2"])
        self.assertIn("sigma-less", dm.format_deduction_report(dm.deduce_dataset_parameters(str(cif_101m))).lower())

        # (c) Real PDB 2V6F-sf.cif (amplitudes mislabeled inside _refln.intensity_meas / intensity_sigma)
        cif_2v6f = _gunzip_to(FIXTURES_DIR / "2V6F-sf.cif.gz", self.tmpdir / "2V6F-sf.cif")
        json_2v6f = self.tmpdir / "2V6F.json"
        self.assertEqual(dm.main([str(cif_2v6f), "--json", str(json_2v6f), "--quiet"]), 0)
        d_2v6f = _strict_json_loads(json_2v6f.read_text(encoding="utf-8"))
        self.assertTrue(d_2v6f["amplitude_conversion"]["mislabeled_amplitudes_in_intensity_column"])
        self.assertLess(d_2v6f["amplitude_conversion"]["acentric_second_moment_ratio"], 1.40)

        # (d) Recalibrated experimental 1AHO MTZ (unified smooth SIGFP, zero pass-boundary steps, RT capillary preserved)
        recal_mtz = _gunzip_to(FIXTURES_DIR / "1aho_recal_sigf.mtz.gz", self.tmpdir / "1aho_recal_sigf.mtz")
        json_recal = self.tmpdir / "1aho_recal.json"
        self.assertEqual(dm.main([str(recal_mtz), "--n-residues", "64", "--json", str(json_recal), "--quiet"]), 0)
        d_recal = _strict_json_loads(json_recal.read_text(encoding="utf-8"))
        self.assertEqual(len(d_recal["geometry_and_passes"]["pass_boundaries"]), 0)
        self.assertTrue(d_recal["geometry_and_passes"]["spindle_blind_cone"]["detected"])
        self.assertTrue(d_recal["geometry_and_passes"]["low_angle_overloads"]["detected"])
        self.assertFalse(d_recal["variance_and_anisotropy"]["background_profile"]["has_ice_rings"])

    # ------------------------------------------------------------------
    # 8. Two-Channel Radiation Damage Forward Model & Quartile Forensics
    # ------------------------------------------------------------------
    def test_radiation_damage_forward_and_inverse(self) -> None:
        self.assertAlmostEqual(sm.rad_b_per_mgy_for_temp(100.0), 0.70, places=6)
        self.assertAlmostEqual(sm.rad_b_per_mgy_for_temp(170.0), 0.70, places=6)
        self.assertAlmostEqual(sm.rad_b_per_mgy_for_temp(277.0), 22.9, delta=0.5)
        self.assertAlmostEqual(sm.rad_b_per_mgy_for_temp(293.0), 28.0, places=4)

        # (a) Explicit --dose-mgy 0 must be byte-for-byte identical to omitting --dose-mgy, with zero damage flagged
        out_nodose = self.tmpdir / "rad_nodose.mtz"
        out_zerodose = self.tmpdir / "rad_zerodose.mtz"
        base_args = [str(self.f0_anom), "1.55", "--xtal-size-um", "22", "--seed", "42", "--quiet"]
        self.assertEqual(sm.main([*base_args, "-o", str(out_nodose)]), 0)
        self.assertEqual(sm.main([*base_args, "--dose-mgy", "0", "--temp-k", "293", "-o", str(out_zerodose)]), 0)
        self.assertEqual(_md5_bytes(out_nodose), _md5_bytes(out_zerodose))
        ded_zero = dm.deduce_dataset_parameters(str(out_zerodose), n_residues=64)
        self.assertFalse(ded_zero["variance_and_anisotropy"]["radiation_damage_signature"]["detected"])
        self.assertEqual(len(ded_zero["variance_and_anisotropy"]["radiation_damage_signature"]["quartiles"]), 4)

        # (b) Cryo high-dose sweep (15 MGy @ 100 K -> DeltaB_rad = 10.5 A^2) vs undamaged reference at fixed B0
        out_cryo_0 = self.tmpdir / "rad_cryo_0mgy.mtz"
        out_cryo_15 = self.tmpdir / "rad_cryo_15mgy.mtz"
        self.assertEqual(
            sm.main(
                [
                    str(self.f0_anom),
                    "1.45",
                    "--B-wilson",
                    "22.0",
                    "--dose-mgy",
                    "0",
                    "--keep-true",
                    "--seed",
                    "42",
                    "-o",
                    str(out_cryo_0),
                    "--quiet",
                ]
            ),
            0,
        )
        self.assertEqual(
            sm.main(
                [
                    str(self.f0_anom),
                    "1.45",
                    "--B-wilson",
                    "22.0",
                    "--dose-mgy",
                    "15.0",
                    "--temp-k",
                    "100",
                    "--keep-true",
                    "--seed",
                    "42",
                    "-o",
                    str(out_cryo_15),
                    "--quiet",
                ]
            ),
            0,
        )
        ded_c0 = dm.deduce_dataset_parameters(str(out_cryo_0), n_residues=64, fc_col="F_true")
        ded_c15_json = self.tmpdir / "rad_cryo_15.json"
        self.assertEqual(
            dm.main([str(out_cryo_15), "--n-residues", "64", "--fc-col", "F_true", "--json", str(ded_c15_json), "--quiet"]),
            0,
        )
        ded_c15 = _strict_json_loads(ded_c15_json.read_text(encoding="utf-8"))
        ded_c15_fonly = dm.deduce_dataset_parameters(str(out_cryo_15), f_only=True, n_residues=64)

        self.assertFalse(ded_c0["variance_and_anisotropy"]["radiation_damage_signature"]["detected"])
        rd15 = ded_c15["variance_and_anisotropy"]["radiation_damage_signature"]
        self.assertTrue(rd15["detected"], f"Expected cryo 15 MGy damage signature, got {rd15}")
        self.assertTrue(ded_c15_fonly["variance_and_anisotropy"]["radiation_damage_signature"]["detected"])
        self.assertGreater(rd15["estimated_min_delta_B_rad_A2"], 2.5)
        self.assertGreater(
            ded_c15["wilson_and_resolution"]["B_form_pre_transfer"]
            - ded_c0["wilson_and_resolution"]["B_form_pre_transfer"],
            7.0,
        )
        self.assertGreater(
            ded_c15["optional_sdfac_audit"]["overall"]["inferred_c_sysI_pct"],
            ded_c0["optional_sdfac_audit"]["overall"]["inferred_c_sysI_pct"] + 0.8,
        )

        # (c) Room-temperature sweep (0.45 MGy @ 293 K at 1.85 A -> ~12.6 A^2 global B rise + high-angle strain + Luzzati drift)
        out_rt = self.tmpdir / "rad_rt_450kgy.mtz"
        self.assertEqual(
            sm.main(
                [
                    str(self.f0_anom),
                    "1.85",
                    "--B-wilson",
                    "16.0",
                    "--xtal-size-um",
                    "35",
                    "--dose-mgy",
                    "0.45",
                    "--temp-k",
                    "293",
                    "--seed",
                    "42",
                    "-o",
                    str(out_rt),
                    "--quiet",
                ]
            ),
            0,
        )
        ded_rt = dm.deduce_dataset_parameters(str(out_rt), n_residues=64)
        rd_rt = ded_rt["variance_and_anisotropy"]["radiation_damage_signature"]
        self.assertTrue(rd_rt["detected"], f"Expected 293 K 450 kGy damage signature, got {rd_rt}")
        self.assertGreater(
            max(rd_rt["quartiles"][2]["c_merged_pct"], rd_rt["quartiles"][3]["c_merged_pct"]),
            rd_rt["quartiles"][0]["c_merged_pct"],
        )
        self.assertIn("INTRA-SWEEP RADIATION DAMAGE", dm.format_deduction_report(ded_rt))

    # ------------------------------------------------------------------
    # 7b. Anisotropic F0 blur (--aniso-bcart / --aniso-baxes / --aniso-traceless)
    # ------------------------------------------------------------------
    @staticmethod
    def _truth_by_hkl(path: Path):
        m = gemmi.read_mtz_file(str(path))
        a = np.array(m, copy=False)
        hkl = np.rint(a[:, :3]).astype(np.int64)
        it = a[:, m.column_with_label("I_true").idx].astype(np.float64)
        return m, {tuple(h): v for h, v in zip(hkl.tolist(), it.tolist())}

    def _fit_aniso_from_truth(self, path_aniso: Path, path_plain: Path) -> np.ndarray:
        """Fit ln(I_true_aniso / I_true_plain) = k + b s^2 - 1/2 s^T B_tl s; return traceless B_tl (3x3)."""
        m, ta = self._truth_by_hkl(path_aniso)
        _, tp = self._truth_by_hkl(path_plain)
        keys = [k for k in ta if k in tp and ta[k] > 1e-3 and tp[k] > 1e-3]
        self.assertGreater(len(keys), 500)
        hkl = np.array(keys, dtype=np.float64)
        y = np.log(np.array([ta[k] for k in keys]) / np.array([tp[k] for k in keys]))
        s = hkl @ np.array(m.cell.frac.mat.tolist(), dtype=np.float64)
        sx, sy, sz = s[:, 0], s[:, 1], s[:, 2]
        x = np.column_stack(
            [np.ones_like(sx), sx * sx + sy * sy + sz * sz, sx * sx - sz * sz, sy * sy - sz * sz,
             2 * sx * sy, 2 * sx * sz, 2 * sy * sz]
        )
        c = np.linalg.lstsq(x, y, rcond=None)[0]
        b11, b22, b12, b13, b23 = (-2.0 * c[2:]).tolist()
        return np.array([[b11, b12, b13], [b12, b22, b23], [b13, b23, -b11 - b22]])

    def test_aniso_blur_forward(self) -> None:
        import contextlib
        import io

        f0 = str(self.f0_merged)
        base = [f0, "1.6", "--seed", "3", "--keep-true", "--phi-col", "PHIC", "--quiet"]
        out = {k: self.tmpdir / f"an_{k}.mtz" for k in ("plain", "zero", "iso10", "tl", "offdiag")}
        self.assertEqual(sm.main(base + ["-o", str(out["plain"])]), 0)
        self.assertEqual(sm.main(base + ["--aniso-baxes", "0", "0", "0", "-o", str(out["zero"])]), 0)
        self.assertEqual(sm.main(base + ["--aniso-baxes", "10", "10", "10", "-o", str(out["iso10"])]), 0)
        self.assertEqual(
            sm.main(base + ["--aniso-baxes", "0", "30", "0", "--aniso-traceless", "-o", str(out["tl"])]), 0
        )
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(
                sm.main(base + ["--aniso-bcart", "0", "0", "0", "5", "0", "0", "-o", str(out["offdiag"])]), 0
            )
        self.assertIn("breaks", err.getvalue())

        m_plain = gemmi.read_mtz_file(str(out["plain"]))
        a_plain = np.array(m_plain, copy=True)
        # A zero tensor, and an off-diagonal tensor that P212121 symmetry averages to zero, change no data.
        for k in ("zero", "offdiag"):
            m_k = gemmi.read_mtz_file(str(out[k]))
            np.testing.assert_array_equal(np.array(m_k, copy=False), a_plain)
            self.assertIn("aniso B11..B23 = 0.000 0.000 0.000 0.000 0.000 0.000", m_k.history[-1])

        # An isotropic tensor is absorbed by the d_min-driven B solve: same ground truth up to the solver's
        # tolerance (residual isotropic B well under 0.2 A^2).
        m_iso = gemmi.read_mtz_file(str(out["iso10"]))
        a_iso = np.array(m_iso, copy=False)
        self.assertEqual(a_iso.shape, a_plain.shape)
        ft = m_plain.column_with_label("F_true").idx
        ok = (a_plain[:, ft] > 1e-2) & (a_iso[:, ft] > 1e-2)
        inv_d2 = np.asarray(m_plain.make_1_d2_array(), dtype=np.float64)[ok]
        lr = np.log(a_iso[ok, ft].astype(np.float64) / a_plain[ok, ft])
        slope, icp = np.polyfit(inv_d2, lr, 1)
        self.assertLess(abs(-4.0 * slope), 0.2, f"residual isotropic B {-4.0 * slope:.3f} A^2")
        self.assertLess(abs(icp), 1e-3)

        # A traceless tensor survives the simulation exactly in the noise-free truth columns.
        bt = self._fit_aniso_from_truth(out["tl"], out["plain"])
        np.testing.assert_allclose(bt, np.diag([-10.0, 20.0, -10.0]), atol=0.05)

        # An off-diagonal tensor is kept in P1.
        f0_p1 = _make_synthetic_f0_mtz(
            self.tmpdir / "f0_p1.mtz", sg_name="P 1", cell_pars=(30.0, 34.0, 38.0, 90.0, 90.0, 90.0),
            d_min=1.9, anomalous=False,
        )
        base_p1 = [str(f0_p1), "2.2", "--seed", "4", "--keep-true", "--quiet"]
        out_p1 = self.tmpdir / "an_p1_plain.mtz"
        out_p1b = self.tmpdir / "an_p1_b12.mtz"
        self.assertEqual(sm.main(base_p1 + ["-o", str(out_p1)]), 0)
        self.assertEqual(sm.main(base_p1 + ["--aniso-bcart", "4", "-2", "-2", "6", "0", "-3", "-o", str(out_p1b)]), 0)
        bt1 = self._fit_aniso_from_truth(out_p1b, out_p1)
        np.testing.assert_allclose(bt1, [[4.0, 6.0, 0.0], [6.0, -2.0, -3.0], [0.0, -3.0, -2.0]], atol=0.05)

        # --B-wilson keeps its classic meaning under anisotropy: the 1D Wilson-plot slope (the simulator's own
        # straight-line fit, low resolution excluded) of the noise-free intensities equals the request, with or
        # without a traceless tensor; the tensor's trace/3 is not what is held.
        cal = json.loads((REPO_ROOT / "nanobragg2_calibration.json").read_text(encoding="utf-8"))
        b0_form_ref = float(cal["B0_form_1aho"])
        b0_nom_ref = float(cal.get("B0_nominal_1aho", 18.2))
        fright = str(self.fright_mtz)
        bw_req = 35.0
        b1d = {}
        for k, extra in (("iso", []), ("tl", ["--aniso-baxes", "0", "60", "0", "--aniso-traceless"])):
            p = self.tmpdir / f"an_bw_{k}.mtz"
            self.assertEqual(
                sm.main([fright, "2.0", "--B-wilson", str(bw_req), "--seed", "1", "--keep-true", "--quiet",
                         "-o", str(p)] + extra), 0
            )
            m_k = gemmi.read_mtz_file(str(p))
            a_k = np.array(m_k, copy=False)
            hkl_k = np.rint(a_k[:, :3]).astype(np.int64)
            s2_k = 0.25 * np.asarray(m_k.make_1_d2_array(), dtype=np.float64)
            i_k = a_k[:, m_k.column_with_label("I_true").idx].astype(np.float64)
            eps_k = sm.compute_symmetry_factors(m_k.spacegroup, hkl_k)[3]
            b1d[k] = sm.estimate_f0_wilson_scale(s2_k, i_k, eps_k, b0_form_ref, b0_nom_ref)[2]
        self.assertLess(abs(b1d["iso"] - bw_req), 1.0, f"1D Wilson B {b1d['iso']:.2f} vs {bw_req}")
        self.assertLess(abs(b1d["tl"] - b1d["iso"]), 1.0, f"aniso 1D Wilson B {b1d['tl']:.2f} vs {b1d['iso']:.2f}")

        # Forward-only options.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                sm.main([f0, "--deduce", "--aniso-baxes", "0", "10", "0"])
            with self.assertRaises(SystemExit):
                sm.main([f0, "2.0", "--aniso-traceless"])
            with self.assertRaises(SystemExit):
                sm.main([f0, "2.0", "--aniso-baxes", "0", "10", "0", "--aniso-bcart", "1", "1", "1", "0", "0", "0"])

    # ------------------------------------------------------------------
    # 8. Optional Extended Live-RCSB Deposition Sweep (SIGF_LIVE_RCSB=1)
    # ------------------------------------------------------------------
    @unittest.skipUnless(
        os.environ.get("SIGF_LIVE_RCSB") == "1",
        "Set SIGF_LIVE_RCSB=1 to download and test large multi-MB RCSB SF-mmCIF entries (7KR0, 6V0A, 25HL, 38MS)",
    )
    def test_live_rcsb_extended_depositions(self) -> None:
        live_cases = [
            (
                "7KR0",
                lambda d: d["geometry_and_passes"]["cutoff_type"] == "spherical"
                and not d["geometry_and_passes"]["spindle_blind_cone"]["detected"],
            ),
            ("6V0A", lambda d: d["amplitude_conversion"]["f2_over_i_scale_ratio"] > 10000.0),
            ("25HL", lambda d: d["file_metadata"]["n_valid_reflections"] > 1000),
            ("38MS", lambda d: d["geometry_and_passes"]["cutoff_type"] == "ellipsoidal_anisotropic"),
        ]
        for pid, check_fn in live_cases:
            cif_p = self.tmpdir / f"{pid}-sf.cif"
            json_p = self.tmpdir / f"{pid}_live.json"
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}-sf.cif.gz", timeout=45) as resp:
                cif_p.write_bytes(gzip.decompress(resp.read()))
            self.assertEqual(dm.main([str(cif_p), "--json", str(json_p), "--quiet"]), 0)
            dd = _strict_json_loads(json_p.read_text(encoding="utf-8"))
            self.assertTrue(check_fn(dd), f"Live RCSB forensics check failed on {pid}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
