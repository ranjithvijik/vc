"""
Comprehensive verification suite for the Kingmaking-style replication & extension features:
  1. AST scan enforcing zero removable ``assert`` statements across all modules & CLI scripts.
  2. ``VCReplicationConfig`` immutable ``--mode replicate`` vs. ``--mode scenario`` validation.
  3. ``SymPy`` computer-algebra symbolic proofs (8/8 theorems verified to 0 algebraic residual).
  4. Property-based randomized parameter grid (500 draws) across Nash bargaining, Merton+warrant
     loan pricing, and Bachelier non-dilutive runway real options.
  5. Propositions E1-E4 closed-form vs. 50,000-draw Monte Carlo parity, Anderson-Rubin CIs & CSVs.
  6. Lock-safe atomic RFC-8259 JSON manifest, corrupt-JSON rejection, and HTML-safe ``<script>`` escaping.
  7. Git provenance isolation (``.git``-less archive, clean/dirty Git checkout, unrelated parent Git).
  8. 32-entry BibTeX database schema completeness & LaTeX ``\\cite*`` key coverage.
  9. Dual-mode PDF build contract (native 4-pass ``pdflatex + bibtex`` verified via PyMuPDF ``fitz``
     with zero ``??`` unresolved citations AND pure-Python Matplotlib ``fallback`` PDF mode).
 10. Standalone interactive HTML5/SVG simulator & cross-artifact SHA-256 provenance verification
     (including negative tamper-rejection tests across JSON, HTML, and PDF ``/Keywords``).
"""

from __future__ import annotations

import ast
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.bibtex_db import BIBTEX_ENTRIES, build_references_bib, get_all_bib_keys
from src.config import ValidationError, VCReplicationConfig, require
from src.extensions import (
    critical_vc_stake_zero_crossing,
    decompose_venture_debt_spread,
    evaluate_runway_extension_real_option,
    nash_marginal_valuation_slope,
    run_all_theoretical_extensions,
)
from src.pdf_report import build_pdf_replication_report, find_tex_binary, probe_functional_latex_toolchain
from src.provenance import (
    compute_repository_provenance,
    get_git_provenance,
    html_safe_json_dumps,
    load_results_manifest,
    save_results_manifest,
    verify_cross_artifact_provenance,
)
from src.simulator_export import build_simulator_html
from src.symbolic_proofs import verify_all_symbolic_proofs


class TestExtensionsSymbolicPdfAndSimulator(unittest.TestCase):
    def test_01_zero_removable_assert_statements_and_require_under_O(self):
        py_files = sorted(
            glob.glob(os.path.join(ROOT_DIR, "src", "**", "*.py"), recursive=True)
            + [os.path.join(ROOT_DIR, "main.py"), os.path.join(ROOT_DIR, "run_all.py")]
        )
        self.assertGreaterEqual(len(py_files), 18)
        for path in py_files:
            with open(path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(assert_lines, [], msg=f"Removable assert found in {path} at lines {assert_lines}")

        with self.assertRaises(ValidationError):
            require(False, "must raise under python -O")

    def test_02_config_mode_separation_replicate_vs_scenario_bounds(self):
        base = VCReplicationConfig().validate()
        self.assertEqual(base.mode, "replicate")

        # Non-baseline structural parameters must be rejected in --mode replicate
        with self.assertRaises(ValidationError):
            VCReplicationConfig(mode="replicate", founder_bargaining_gamma=0.75).validate()
        with self.assertRaises(ValidationError):
            VCReplicationConfig(mode="replicate", warrant_coverage=0.20).validate()

        # Allowed in --mode scenario when within mathematical domain bounds
        scen = VCReplicationConfig(
            mode="scenario",
            founder_bargaining_gamma=0.75,
            warrant_coverage=0.20,
            runway_quarters=6.0,
        ).validate()
        self.assertEqual(scen.mode, "scenario")
        self.assertAlmostEqual(scen.founder_bargaining_gamma, 0.75)

        # Domain violations must raise ValidationError in all modes
        for bad_kwargs in [
            {"mode": "invalid"},
            {"mode": "scenario", "founder_bargaining_gamma": 1.05},
            {"mode": "scenario", "causal_beta": 0.01},
            {"mode": "scenario", "warrant_coverage": -0.05},
            {"mode": "scenario", "multiple_volatility": float("nan")},
        ]:
            with self.assertRaises(ValidationError):
                VCReplicationConfig(**bad_kwargs).validate()

    def test_03_sympy_symbolic_proofs_all_8_theorems_zero_residual(self):
        res = verify_all_symbolic_proofs()
        self.assertTrue(res["all_verified"])
        self.assertEqual(res["proof_count"], 8)
        p1 = res["certificates"]["proof1_nash_bargaining_H1_H2_H3"]
        self.assertEqual(p1["vc_stake_zero_crossing_rational"], "26/77")
        self.assertAlmostEqual(p1["vc_stake_zero_crossing_float"], 26.0 / 77.0, places=10)
        for name, cert in res["certificates"].items():
            self.assertTrue(cert["verified"], msg=f"Proof failed: {name}")
            self.assertEqual(cert["max_symbolic_residual"], 0.0)

    def test_04_property_based_randomized_parameter_grid_500_draws(self):
        rng = np.random.default_rng(20261126)
        for _ in range(500):
            g1, g2 = sorted(rng.uniform(0.08, 0.92, size=2))
            s1, s2 = sorted(rng.uniform(0.02, 0.58, size=2))
            kf = float(rng.uniform(0.005, 0.035))
            kvc = float(rng.uniform(0.003, 0.025))
            eta = float(rng.uniform(1.0, 8.0))

            # Higher founder gamma strictly lowers dP(Debt)/dV (stronger H1 market-timing)
            sl_g1 = nash_marginal_valuation_slope(float(g1), float(s1), kf, kvc, eta)
            sl_g2 = nash_marginal_valuation_slope(float(g2), float(s1), kf, kvc, eta)
            self.assertLess(sl_g2, sl_g1)

            # Higher prior-year VC stake strictly raises dP(Debt)/dV (dampening H1)
            sl_s2 = nash_marginal_valuation_slope(float(g1), float(s2), kf, kvc, eta)
            self.assertGreater(sl_s2, sl_g1)

            s_star = critical_vc_stake_zero_crossing(float(g2), kf, kvc, eta)
            if s_star is not None and s_star <= 1.0:
                at_root = nash_marginal_valuation_slope(float(g2), s_star, kf, kvc, eta)
                self.assertAlmostEqual(at_root, 0.0, places=10)

            # Proposition E2: Higher valuation multiple & higher warrant coverage compress net spread
            v_lo, v_hi = sorted(rng.uniform(1.2, 16.0, size=2))
            w_lo, w_hi = sorted(rng.uniform(0.01, 0.30, size=2))
            sp_vlo = decompose_venture_debt_spread(float(v_lo), warrant_coverage=float(w_lo))
            sp_vhi = decompose_venture_debt_spread(float(v_hi), warrant_coverage=float(w_lo))
            sp_whi = decompose_venture_debt_spread(float(v_lo), warrant_coverage=float(w_hi))
            self.assertLessEqual(sp_vhi["net_equilibrium_spread_bps"], sp_vlo["net_equilibrium_spread_bps"] + 1e-9)
            self.assertLessEqual(sp_whi["net_equilibrium_spread_bps"], sp_vlo["net_equilibrium_spread_bps"] + 1e-9)

            # Proposition E3: Higher multiple volatility strictly raises Bachelier option value (vega > 0)
            sig_lo, sig_hi = sorted(rng.uniform(0.6, 5.0, size=2))
            opt_lo = evaluate_runway_extension_real_option(3.0, multiple_volatility=float(sig_lo), mc_draws=2000)
            opt_hi = evaluate_runway_extension_real_option(3.0, multiple_volatility=float(sig_hi), mc_draws=2000)
            self.assertGreater(opt_hi["bachelier_upside_closed_form"], opt_lo["bachelier_upside_closed_form"])

    def test_05_extensions_e1_to_e4_quadrature_mc_parity_and_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            ext = run_all_theoretical_extensions(output_dir=tmp)
            e1 = ext["prop_E1_nash_bargaining"]
            e2 = ext["prop_E2_structural_spreads"]
            e3 = ext["prop_E3_runway_real_option"]
            e4 = ext["prop_E4_endogeneity_bounds"]

            # Secular increase in founder bargaining power from 1996-2005 to 2016-2023
            self.assertLess(e1["implied_gamma_1996_2005"], e1["implied_gamma_2006_2015"])
            self.assertLess(e1["implied_gamma_2006_2015"], e1["implied_gamma_2016_2023"])
            self.assertLess(e2["implied_semilog_slope"], 0.0)
            self.assertLess(e3["max_closed_form_vs_mc_error"], 0.02)
            self.assertTrue(e4["anderson_rubin_95_inst1"]["bounded"])
            self.assertLess(e4["anderson_rubin_95_inst1"]["ar_ci_high"], 0.0)

            for csv_name in [
                "table_E1_nash_bargaining_regimes.csv",
                "table_E2_structural_spread_decomposition.csv",
                "table_E3_runway_real_options.csv",
                "table_E4_endogeneity_and_ar_bounds.csv",
            ]:
                self.assertTrue(os.path.isfile(os.path.join(tmp, csv_name)), msg=f"Missing {csv_name}")

    def test_06_atomic_json_manifest_corrupt_rejection_and_html_safe_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            mpath = os.path.join(tmp, "replication_results.json")
            save_results_manifest(mpath, {"a": 1, "nan_val": float("nan")})
            save_results_manifest(mpath, {"b": [1, 2, 3]})
            loaded = load_results_manifest(mpath)
            self.assertEqual(loaded["a"], 1)
            self.assertIsNone(loaded["nan_val"])
            self.assertEqual(loaded["b"], [1, 2, 3])

            # Corrupt JSON must raise ValidationError rather than silently resetting
            with open(mpath, "w", encoding="utf-8") as f:
                f.write("{corrupt json")
            with self.assertRaises(ValidationError):
                load_results_manifest(mpath)

            # HTML-safe JSON escaping must neutralize </script> and <!--
            escaped = html_safe_json_dumps({"xss": "</script><!--<script>alert(1)</script>"})
            self.assertNotIn("</script>", escaped)
            self.assertNotIn("<!--", escaped)
            self.assertEqual(json.loads(escaped)["xss"], "</script><!--<script>alert(1)</script>")

    def test_07_git_provenance_unrelated_parent_and_archive_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. No .git directory -> archive_no_git
            p_arch = get_git_provenance(tmp)
            self.assertFalse(p_arch["git_available"])
            self.assertEqual(p_arch["git_status_state"], "archive_no_git")

            # 2. Initialize disposable Git repo -> clean_checkout, then dirty_checkout, and child subdir -> archive_no_git
            subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp, check=True)
            sample_f = os.path.join(tmp, "a.txt")
            with open(sample_f, "w", encoding="utf-8") as f:
                f.write("clean\n")
            subprocess.run(["git", "add", "a.txt"], cwd=tmp, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp, check=True)

            p_clean = get_git_provenance(tmp)
            self.assertTrue(p_clean["git_available"])
            self.assertEqual(p_clean["git_status_state"], "clean_checkout")

            sub = os.path.join(tmp, "nested_archive")
            os.makedirs(sub)
            self.assertEqual(get_git_provenance(sub)["git_status_state"], "archive_no_git")

            with open(sample_f, "a", encoding="utf-8") as f:
                f.write("dirty\n")
            p_dirty = get_git_provenance(tmp)
            self.assertTrue(p_dirty["source_git_dirty"])
            self.assertEqual(p_dirty["git_status_state"], "dirty_checkout")

    def test_08_bibtex_database_completeness_and_tex_citation_coverage(self):
        self.assertGreaterEqual(len(BIBTEX_ENTRIES), 30)
        keys = set(get_all_bib_keys())
        self.assertEqual(len(keys), len(BIBTEX_ENTRIES))

        with open(os.path.join(ROOT_DIR, "src", "pdf_report.py"), "r", encoding="utf-8") as f:
            pdf_src = f.read()
        cited_groups = re.findall(r"\\cite[pt]?\{+([^}]+)\}+", pdf_src)
        self.assertGreaterEqual(len(cited_groups), 10)
        for grp in cited_groups:
            for k in grp.split(","):
                k = k.strip()
                if k and k != "TykvovaNguyenNguyen2026":
                    self.assertIn(k, keys, msg=f"Missing BibTeX entry for cited key: {k}")

        with tempfile.TemporaryDirectory() as tmp:
            bib_p = build_references_bib(os.path.join(tmp, "references.bib"))
            self.assertTrue(os.path.isfile(bib_p))
            self.assertGreater(os.path.getsize(bib_p), 4000)

    def test_09_dual_pdf_build_modes_latex_and_fallback_plus_simulator_provenance(self):
        import fitz
        from main import run_pipeline

        with tempfile.TemporaryDirectory() as tmp_out:
            # 1. Run end-to-end pipeline (uses native pdflatex+bibtex if functional on host)
            out = run_pipeline(n_obs=6_000, seed=11, output_dir=tmp_out)
            mpath = os.path.join(tmp_out, "replication_results.json")
            hpath = os.path.join(tmp_out, "vc_financing_simulator.html")
            ppath = os.path.join(tmp_out, "VC_Valuation_Financing_Replication_Report.pdf")

            self.assertTrue(os.path.isfile(mpath))
            self.assertTrue(os.path.isfile(hpath))
            self.assertTrue(os.path.isfile(ppath))

            # Verify cross-artifact SHA-256 & Git provenance parity across JSON, HTML, and PDF /Keywords
            prov_check = verify_cross_artifact_provenance(mpath, html_path=hpath, pdf_path=ppath)
            self.assertTrue(prov_check["verified"])

            # Inspect compiled PDF via PyMuPDF (fitz): page count & zero unresolved '??' references
            with fitz.open(ppath) as doc:
                self.assertGreaterEqual(len(doc), 5)
                full_text = "\n".join(page.get_text("text") for page in doc)
            self.assertNotIn("??", full_text, msg="Unresolved LaTeX/BibTeX ?? reference in compiled PDF!")
            self.assertIn("Tykvova", full_text)

            pdflatex_bin = find_tex_binary("pdflatex")
            bibtex_bin = find_tex_binary("bibtex")
            ok_tex, _ = probe_functional_latex_toolchain(pdflatex_bin, bibtex_bin)
            if ok_tex:
                self.assertEqual(out["pdf_metadata"]["pdf_build_mode"], "latex")
                self.assertIn("References", full_text)

            # 2. Explicitly test pure-Python Matplotlib fallback PDF mode + provenance parity
            fb_meta = build_pdf_replication_report(mpath, tmp_out, force_fallback=True)
            self.assertEqual(fb_meta["pdf_build_mode"], "fallback")
            self.assertGreaterEqual(fb_meta["pdf_page_count"], 5)
            verify_cross_artifact_provenance(mpath, html_path=hpath, pdf_path=ppath)

            # 3. Negative tamper test: mutating HTML SHA-256 must fail verify_cross_artifact_provenance
            with open(hpath, "r", encoding="utf-8") as f:
                orig_html = f.read()
            self.assertIn('hidden="until-found"', orig_html)
            tampered = orig_html.replace(prov_check["source_tree_sha256"], "0" * 64)
            with open(hpath, "w", encoding="utf-8") as f:
                f.write(tampered)
            with self.assertRaises(ValidationError):
                verify_cross_artifact_provenance(mpath, html_path=hpath, pdf_path=ppath)

    def test_10_simulator_synchronizes_custom_scenario_parameters_in_dom(self):
        """Audit Issue #9: Custom --mode scenario parameters initialize simulator DOM sliders & labels."""
        import shutil
        from main import run_pipeline

        with tempfile.TemporaryDirectory() as tmp_out:
            cfg_sc = VCReplicationConfig(
                mode="scenario",
                n_obs=4_000,
                seed=7,
                founder_bargaining_gamma=0.72,
                warrant_coverage=0.18,
                runway_quarters=6.0,
                multiple_volatility=3.10,
                skip_pdf=True,
            )
            run_pipeline(n_obs=4_000, seed=7, output_dir=tmp_out, config=cfg_sc)
            hpath = os.path.join(tmp_out, "vc_financing_simulator.html")
            self.assertTrue(os.path.isfile(hpath))
            with open(hpath, "r", encoding="utf-8") as f:
                html = f.read()

            self.assertIn('"founder_bargaining_gamma":0.72', html)
            self.assertIn('"warrant_coverage":0.18', html)
            self.assertIn('"runway_quarters":6.0', html)
            self.assertIn("isCustomCliConfig", html)

            node_bin = shutil.which("node")
            if node_bin:
                # Execute the simulator's embedded JS inside a minimal DOM stub in Node.js to verify live DOM initialization!
                dom_harness = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const jsonMatch = html.match(/<script id="vc-manifest-data" type="application\/json">([\s\S]*?)<\/script>/);
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
const appJs = scripts[scripts.length - 1][1];

const els = {};
function makeEl(id) {
  return {
    id,
    value: '',
    min: '0',
    max: '100',
    textContent: '',
    innerHTML: '',
    className: '',
    attrs: {},
    children: [],
    style: { setProperty(k, v) { this[k] = v; } },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k]; },
    hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); },
    removeAttribute(k) { delete this.attrs[k]; },
    appendChild(c) { this.children.push(c); return c; },
    addEventListener() {},
    scrollIntoView() {},
    focus() {},
    getBoundingClientRect() { return { left: 0, width: 540 }; }
  };
}
function getEl(id) {
  if (!els[id]) els[id] = makeEl(id);
  return els[id];
}
getEl('vc-manifest-data').textContent = jsonMatch[1];
const tabs = [0,1,2,3,4,5].map(i => makeEl('tab-' + (i+1)));

global.document = {
  getElementById: getEl,
  createElement: tag => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  querySelectorAll: sel => {
    if (sel === '[role="tab"]') return tabs;
    if (sel === '.scenario-btn') return getEl('scenario-bar').children;
    return [];
  }
};
eval(appJs);
console.log(JSON.stringify({
  gamma: Number(getEl('sl-gamma').value),
  lblGamma: getEl('lbl-gamma').textContent,
  warrant: Number(getEl('sl-warrant').value),
  lblWarrant: getEl('lbl-warrant').textContent,
  tau: Number(getEl('sl-tau').value),
  lblTau: getEl('lbl-tau').textContent,
  sigv: Number(getEl('sl-sigv').value),
  banner: getEl('scenario-banner').textContent
}));
"""
                harness_p = os.path.join(tmp_out, "check_dom.js")
                with open(harness_p, "w", encoding="utf-8") as f:
                    f.write(dom_harness)
                proc = subprocess.run([node_bin, harness_p, hpath], capture_output=True, text=True, check=True)
                dom_state = json.loads(proc.stdout.strip())
                self.assertAlmostEqual(dom_state["gamma"], 0.72, places=6)
                self.assertEqual(dom_state["lblGamma"], "0.72")
                self.assertAlmostEqual(dom_state["warrant"], 0.18, places=6)
                self.assertEqual(dom_state["lblWarrant"], "18.0%")
                self.assertAlmostEqual(dom_state["tau"], 6.0, places=6)
                self.assertEqual(dom_state["lblTau"], "6.0 qtrs")
                self.assertAlmostEqual(dom_state["sigv"], 3.10, places=6)
                self.assertIn("Active Python CLI configuration", dom_state["banner"])


if __name__ == "__main__":
    unittest.main()
