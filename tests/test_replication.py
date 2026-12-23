"""
Section-by-section empirical replication tests verifying every section, table, footnote,
economic magnitude calculation, and output artifact of Tykvova, Nguyen, & Nguyen (2026):
  - Section 2: Formal Hypotheses H1, H2, H3, H4
  - Section 3 & Table 1 (Panels A & B) & Table A.2: Sample waterfall, moments, skewness, 2020 Q2 PPP peak
  - Section 4.1.1 & Table 2 & Footnote 1: Baseline OLS, 1-SD magnitudes, Probit AME equivalence
  - Section 4.1.2 & Table 3: Two-instrument 2SLS (frequency & log volume), F-stats, endogeneity wedge
  - Section 4.2 & Tables 4, 5, 6 (Panels A & B), 7: Firm, founder, VC supply, regulatory, regime, VC stake
  - Section 4.3 & Table 8 & Footnote 2 / Table A.3: Multinomial Probit monotonicity, Wald test, hybrid sensitivity
  - Section 4.4 & Table 9: 6-way FE credit spreads, business-status clustering, facility/deal counts
  - Section 4.5 & Table 10 (Panels A, B, C, D): All 16 robustness regressions
  - End-to-end `main.run_pipeline` report, CSV audit, and figure artifact verification
"""

import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import PaperSummaryStats
from src.data_generator import generate_pitchbook_sample
from src.models_ols_fe import OLSFixedEffectsEstimator, compute_summary_stats_table1
from src.models_iv_2sls import IV2SLSEstimator
from src.models_multinomial import MultinomialDealChoiceEstimator
from src.models_credit_spread import CreditSpreadEstimator
from src.robustness import RobustnessSuite
from src.section_diagnostics import compute_section_diagnostics
from main import run_pipeline


class TestSectionBySectionReplication(unittest.TestCase):
    """Comprehensive section-by-section tests on a 40,000-observation calibrated sample."""

    @classmethod
    def setUpClass(cls):
        cls.n_obs = 40_000
        cls.df, cls.spread_df = generate_pitchbook_sample(n_obs=cls.n_obs, seed=42)
        cls.ols = OLSFixedEffectsEstimator(cls.df)
        cls.t1 = compute_summary_stats_table1(cls.df)
        cls.t2 = cls.ols.run_baseline_table2(include_probit_footnote1=True)
        cls.t3 = IV2SLSEstimator(cls.df, cov_type="HC1").run_iv_table3()
        cls.t4 = cls.ols.run_firm_bargaining_table4()
        cls.t5 = cls.ols.run_founder_bargaining_table5()
        cls.t6 = cls.ols.run_vc_supply_table6()
        cls.t7 = cls.ols.run_regimes_and_vc_control_table7()
        cls.mn_est = MultinomialDealChoiceEstimator(cls.df)
        cls.t8 = cls.mn_est.run_multinomial_table8(include_fe=True)
        cls.ta3 = cls.mn_est.run_multinomial_robustness_table_a3(include_fe=True)
        cls.t9 = CreditSpreadEstimator(cls.spread_df).run_spread_table9()
        cls.t10 = RobustnessSuite(cls.df).run_all_robustness_table10()
        cls.diag = compute_section_diagnostics(
            df=cls.df,
            spread_df=cls.spread_df,
            t2_res=cls.t2,
            iv_res=cls.t3,
            t4_res=cls.t4,
            t5_res=cls.t5,
            t6_res=cls.t6,
            t7_res=cls.t7,
            mn_t8=cls.t8,
            mn_a3=cls.ta3,
            t9_res=cls.t9,
            t10_res=cls.t10,
        )

    def test_01_section3_sample_waterfall_and_deal_mix(self):
        self.assertEqual(len(self.df), self.n_obs)
        self.assertEqual(len(self.t1["TableA2_SampleSteps"]), 7)
        pure_debt = self.df["deal_type"] == 1
        hybrid = self.df["deal_type"] == 2
        pure_eq = self.df["deal_type"].isin([3, 4])
        self.assertTrue(((pure_debt | hybrid).astype(int) == self.df["debt_round"]).all())
        self.assertTrue((self.df.loc[pure_debt, "debt_ratio"] == 1.0).all())
        self.assertTrue(((self.df.loc[hybrid, "debt_ratio"] > 0.0) & (self.df.loc[hybrid, "debt_ratio"] < 1.0)).all())
        self.assertTrue((self.df.loc[pure_eq, "debt_ratio"] == 0.0).all())

    def test_02_section3_table1_panel_a_moments_and_skewness(self):
        pa = self.t1["Table1_PanelA"].set_index("Variable")
        self.assertEqual(len(pa), 6)
        self.assertAlmostEqual(pa.loc["Debt round", "Mean"], PaperSummaryStats.DEBT_ROUND_MEAN, delta=0.015)
        self.assertAlmostEqual(pa.loc["Debt ratio", "Mean"], PaperSummaryStats.DEBT_RATIO_MEAN, delta=0.015)
        self.assertAlmostEqual(
            pa.loc["Valuation sales multiple", "Mean"], PaperSummaryStats.VALUATION_SALES_MULTIPLE_MEAN, delta=0.25
        )
        # Valuation multiple is right-skewed (Mean > Median)
        self.assertGreater(pa.loc["Valuation sales multiple", "Mean"], pa.loc["Valuation sales multiple", "P50"])
        # Total equity raised has zero P25 (first rounds) and mean ~ 5.952
        self.assertEqual(pa.loc["Total equity raised", "P25"], 0.0)
        self.assertAlmostEqual(
            pa.loc["Total equity raised", "Mean"], PaperSummaryStats.TOTAL_EQUITY_RAISED_MEAN, delta=0.20
        )
        self.assertAlmostEqual(pa.loc["Firm age >= 5", "Mean"], PaperSummaryStats.FIRM_AGE_GE_5_MEAN, delta=0.02)
        self.assertAlmostEqual(
            pa.loc["Generating revenue", "Mean"], PaperSummaryStats.GENERATING_REVENUE_MEAN, delta=0.02
        )

    def test_03_section3_table1_panel_b_annual_and_2020_surge(self):
        pb = self.t1["Table1_PanelB"]
        self.assertEqual(pb.iloc[-1]["Year"], "Total")
        self.assertEqual(int(pb.iloc[-1]["Observations"]), self.n_obs)
        row_1996 = pb[pb["Year"] == "1996"]
        if len(row_1996) > 0:
            self.assertEqual(float(row_1996["Debt round"].iloc[0]), 0.0)
        row_2020 = pb[pb["Year"] == "2020"]
        self.assertGreater(float(row_2020["Debt round"].iloc[0]), 0.30)
        # Verify 2020 Q2 PPP concentration relative to 2020 Q1
        d20 = self.df[self.df["year"] == 2020]
        self.assertGreater(
            d20.loc[d20["quarter"] == 2, "debt_round"].mean(),
            d20.loc[d20["quarter"] == 1, "debt_round"].mean() + 0.30,
        )

    def test_04_section4_1_1_table2_baseline_and_economic_magnitude(self):
        for col_key in [
            "Table2_Col1_DebtRound_NoControls",
            "Table2_Col2_DebtRound_Controls",
            "Table2_Col3_DebtRatio_NoControls",
            "Table2_Col4_DebtRatio_Controls",
        ]:
            m = self.t2[col_key]
            self.assertLess(m.params["valuation_sales_multiple"], 0.0)
            self.assertLess(m.pvalues["valuation_sales_multiple"], 0.10)
            self.assertGreater(m.rsquared_adj, 0.09)

        c2 = self.t2["Table2_Col2_DebtRound_Controls"]
        self.assertGreater(c2.params["log_total_equity_raised"], 0.010)
        self.assertLess(c2.pvalues["log_total_equity_raised"], 0.001)
        self.assertGreater(c2.params["firm_age_ge_5"], 0.040)
        self.assertLess(c2.pvalues["firm_age_ge_5"], 0.001)

        s411 = self.diag["section_4_1_1_baseline"]
        self.assertLess(s411["one_sd_debt_round_pp"], -0.15)
        self.assertGreater(s411["one_sd_debt_round_pp"], -1.50)

    def test_05_section4_1_1_footnote1_binary_probit_ame_equivalence(self):
        p1 = self.t2["Table2_Footnote1_Col1_Probit_NoControls"]
        p2 = self.t2["Table2_Footnote1_Col2_Probit_Controls"]
        self.assertLess(p1.params["valuation_sales_multiple"], 0.0)
        self.assertLess(p2.params["valuation_sales_multiple"], 0.0)
        # Probit Average Marginal Effect closely matches OLS Linear Probability slope
        ols_b = float(self.t2["Table2_Col2_DebtRound_Controls"].params["valuation_sales_multiple"])
        probit_ame = float(p2.ame["valuation_sales_multiple"])
        self.assertAlmostEqual(ols_b, probit_ame, delta=0.0008)

    def test_06_section4_1_2_table3_two_instruments_and_endogeneity_wedge(self):
        # First stages: both negative, strong F > 25, F1 > F2
        self.assertLess(self.t3["Table3_Col1_FirstStage_SalesNumber"].params["avg_mf_sales_number"], -0.10)
        self.assertLess(self.t3["Table3_Col4_FirstStage_LogSalesVolume"].params["log_avg_mf_sales_volume"], -0.30)
        self.assertGreater(self.t3["First_Stage_F_stat"], 100.0)
        self.assertGreater(self.t3["First_Stage_Inst2_F_stat"], 25.0)
        self.assertGreater(self.t3["First_Stage_F_stat"], self.t3["First_Stage_Inst2_F_stat"])

        # All four second-stage valuation coefficients negative & larger in magnitude than OLS
        ols_b = abs(float(self.t2["Table2_Col2_DebtRound_Controls"].params["valuation_sales_multiple"]))
        for ss_key in [
            "Table3_Col2_SecondStage_DebtRound_SalesNumber",
            "Table3_Col3_SecondStage_DebtRatio_SalesNumber",
            "Table3_Col5_SecondStage_DebtRound_LogSalesVolume",
            "Table3_Col6_SecondStage_DebtRatio_LogSalesVolume",
        ]:
            b_iv = float(self.t3[ss_key].params["valuation_sales_multiple"])
            self.assertLess(b_iv, 0.0, msg=f"Expected negative 2SLS slope in {ss_key}")
            self.assertGreater(abs(b_iv), ols_b, msg=f"Expected |2SLS| > |OLS| in {ss_key}")

    def test_07_section4_2_table4_firm_bargaining_all_6_columns(self):
        self.assertEqual(len([k for k in self.t4 if k.startswith("Table4_Col")]), 6)
        self.assertLess(
            self.t4["Table4_Col1_DebtRound_EquityInteraction"].params["valuation_sales_multiple:log_total_equity_raised"],
            0.0,
        )
        self.assertLess(
            self.t4["Table4_Col4_DebtRatio_EquityInteraction"].params["valuation_sales_multiple:log_total_equity_raised"],
            0.0,
        )
        self.assertGreater(
            self.t4["Table4_Col3_DebtRound_RevenueInteraction"].params["valuation_sales_multiple:generating_revenue"],
            0.0,
        )
        self.assertGreater(
            self.t4["Table4_Col6_DebtRatio_RevenueInteraction"].params["valuation_sales_multiple:generating_revenue"],
            0.0,
        )

    def test_08_section4_2_table5_founder_bargaining_all_8_columns_and_subsamples(self):
        cols = [k for k in self.t5 if k.startswith("Table5_Col")]
        self.assertEqual(len(cols), 8)
        n_main = int(self.t5["Table5_Col1_DebtRound_NumFounders"].nobs)
        n_exp = int(self.t5["Table5_Col4_DebtRound_WorkExp"].nobs)
        self.assertLess(n_exp, n_main)
        self.assertLess(n_main, self.n_obs)
        for k in cols:
            inter = [v for v in self.t5[k].params.index if ":" in v][0]
            self.assertLess(self.t5[k].params[inter], 0.0, msg=f"Expected negative founder interaction in {k}")

    def test_09_section4_2_table6_panel_a_vc_supply_all_8_columns_and_windows(self):
        pa_keys = [k for k in self.t6 if k.startswith("Table6A_")]
        self.assertEqual(len(pa_keys), 8)
        n_commit = int(self.t6["Table6A_Col1_DebtRound_Commitments"].nobs)
        n_nvca = int(self.t6["Table6A_Col2_DebtRound_FundRaised"].nobs)
        n_preqin = int(self.t6["Table6A_Col4_DebtRound_DryPowder"].nobs)
        self.assertEqual(n_commit, self.n_obs)
        self.assertLess(n_nvca, n_preqin)
        self.assertLess(n_preqin, n_commit)
        for k in pa_keys:
            inter = [v for v in self.t6[k].params.index if ":" in v][0]
            self.assertLess(self.t6[k].params[inter], 0.0)
            # Table 6A Col 1 in the paper is significant at 10% (-0.0009*); all others at 1%
            self.assertLess(self.t6[k].pvalues[inter], 0.10)

    def test_10_section4_2_table6_panel_b_regulatory_shifts_all_4_columns(self):
        # Verify exact policy year definitions ("after 2006" -> >2006; "after 2020" -> >2020)
        self.assertTrue((self.df.loc[self.df["year"] == 2006, "pension_protection_act"] == 0).all())
        self.assertTrue((self.df.loc[self.df["year"] == 2007, "pension_protection_act"] == 1).all())
        self.assertTrue((self.df.loc[self.df["year"] == 2020, "volcker_401k"] == 0).all())
        self.assertTrue((self.df.loc[self.df["year"] == 2021, "volcker_401k"] == 1).all())

        for k in [
            "Table6B_Col1_DebtRound_PPA",
            "Table6B_Col2_DebtRound_Volcker401k",
            "Table6B_Col3_DebtRatio_PPA",
            "Table6B_Col4_DebtRatio_Volcker401k",
        ]:
            inter = [v for v in self.t6[k].params.index if ":" in v][0]
            self.assertLess(self.t6[k].params[inter], 0.0)
        # Pre-PPA valuation effect is positive (VC-demand dominated prior to 2006 PPA)
        self.assertGreater(self.t6["Table6B_Col1_DebtRound_PPA"].params["valuation_sales_multiple"], 0.0)

    def test_11_section4_2_table7_historical_regimes_and_vc_ownership_threshold(self):
        s42 = self.diag["section_4_2_bargaining"]
        # Implied valuation effect: positive in 1996-2005, intermediate in 2006-2015, negative in 2016-2023
        self.assertGreater(s42["table7_implied_slope_1996_2005_round"], 0.0)
        self.assertLess(s42["table7_implied_slope_2016_2023_round"], 0.0)
        self.assertGreater(s42["table7_implied_slope_1996_2005_round"], s42["table7_implied_slope_2006_2015_round"])
        self.assertGreater(s42["table7_implied_slope_2006_2015_round"], s42["table7_implied_slope_2016_2023_round"])

        # VC ownership dampens market timing (positive interaction) with zero-crossing around ~0.34
        m73 = self.t7["Table7_Col3_VCOwnership_DebtRound"]
        self.assertLess(m73.params["valuation_sales_multiple"], 0.0)
        self.assertGreater(m73.params["valuation_sales_multiple:vc_ownership"], 0.0)
        self.assertTrue(0.20 <= s42["table7_vc_ownership_zero_crossing_round"] <= 0.50)

    def test_12_section4_3_table8_multinomial_probit_monotonicity_and_wald(self):
        self.assertTrue(self.t8["converged"])
        p_df = self.t8["params"]
        c_pure = float(p_df.loc["valuation_sales_multiple", "Pure debt round"])
        c_hyb = float(p_df.loc["valuation_sales_multiple", "Hybrid round"])
        c_ins = float(p_df.loc["valuation_sales_multiple", "Equity & No new investor"])
        self.assertLess(c_pure, 0.0)
        self.assertLess(c_hyb, 0.0)
        self.assertLess(c_ins, 0.0)
        self.assertLess(c_pure, c_ins)

        # Control signs matching Table 8
        self.assertGreater(float(p_df.loc["log_total_equity_raised", "Pure debt round"]), 0.0)
        self.assertLess(float(p_df.loc["log_total_equity_raised", "Equity & No new investor"]), 0.0)
        self.assertGreater(float(p_df.loc["firm_age_ge_5", "Pure debt round"]), 0.0)
        self.assertLess(float(p_df.loc["generating_revenue", "Equity & No new investor"]), 0.0)

        # Cross-choice Wald z-statistic computed cleanly
        self.assertFalse(np.isnan(self.diag["section_4_3_insider_outsider"]["wald_diff_pure_vs_insider_z"]))

    def test_13_section4_3_footnote2_table_a3_hybrid_reclassification(self):
        for pk in ["PanelA_HybridAsDebt", "PanelB_HybridAsEquity"]:
            pan = self.ta3[pk]
            self.assertEqual(pan["nobs"], self.t8["nobs"])
            for col in pan["params"].columns:
                self.assertLess(float(pan["params"].loc["valuation_sales_multiple", col]), 0.0)

    def test_14_section4_4_table9_credit_spreads_6way_fe_and_clustering(self):
        c1 = self.t9["Table9_Col1_SimpleSpread"]
        c2 = self.t9["Table9_Col2_FullSpread"]
        self.assertEqual(int(c1.nobs), 1420)
        self.assertEqual(int(c2.nobs), 1323)
        self.assertEqual(len(c1.fe_vars), 6)
        self.assertEqual(c1.n_clusters, self.spread_df["business_status"].nunique())
        self.assertLess(c1.params["valuation_sales_multiple"], 0.0)
        self.assertLess(c2.params["valuation_sales_multiple"], 0.0)
        self.assertLess(c2.params["syndicated"], -0.10)
        self.assertLess(c2.params["log_maturity"], -0.05)
        self.assertGreater(c1.rsquared_adj, 0.35)
        self.assertGreater(c2.rsquared_adj, c1.rsquared_adj)

    def test_15_section4_5_table10_all_16_robustness_specifications(self):
        self.assertEqual(len(self.t10), 16)
        for key, m in self.t10.items():
            mult_col = [v for v in m.params.index if "multiple" in v][0]
            self.assertLess(m.params[mult_col], 0.0, msg=f"Expected negative slope in {key}")

        # Panel B EV/Sales multiple has larger slope magnitude than Panel A All-Deals multiple
        self.assertGreater(
            abs(self.t10["PanelB_Col2_DebtRound_Controls"].params["enterprise_value_sales_multiple"]),
            abs(self.t10["PanelA_Col2_DebtRound_Controls"].params["value_sales_multiple_all"]),
        )
        # Panel C positive & significant added controls
        self.assertGreater(self.t10["PanelC_Col1_DebtRound_LogRevenue"].params["log_revenue"], 0.01)
        self.assertGreater(self.t10["PanelC_Col2_DebtRound_LogPriorVal"].params["log_prior_valuation"], 0.01)
        # Panel D excluding 2020 drops Adjusted R^2 sharply relative to Table 2 Col 2
        self.assertLess(
            self.t10["PanelD_Col2_DebtRound_Controls"].rsquared_adj + 0.06,
            self.t2["Table2_Col2_DebtRound_Controls"].rsquared_adj,
        )

    def test_16_end_to_end_pipeline_and_section_diagnostics_artifacts(self):
        s2 = self.diag["section_2_hypotheses"]
        self.assertTrue(s2["H1_market_timing_supported"])
        self.assertTrue(s2["H2_vc_demand_rejected_overall_holds_early_era"])
        self.assertTrue(s2["H3_bargaining_power_supported"])
        self.assertTrue(s2["H4_outsider_round_supported"])

        with tempfile.TemporaryDirectory() as tmp_out:
            out = run_pipeline(n_obs=15_000, seed=7, output_dir=tmp_out)
            self.assertIn("section_diagnostics", out)
            self.assertEqual(len(out["benchmarks"]), 71)
            for fname in [
                "replication_report.md",
                "benchmark_comparison.csv",
                "console_log.txt",
                "replication_overview.png",
                "replication_diagnostics.png",
                os.path.join("diagrams", "theoretical_identification_mechanism.svg"),
                os.path.join("diagrams", "pipeline_process_flow.svg"),
                os.path.join("diagrams", "architecture_tiers.svg"),
                os.path.join("diagrams", "data_to_report_sequence.svg"),
            ]:
                fpath = os.path.join(tmp_out, fname)
                self.assertTrue(os.path.exists(fpath), msg=f"Missing artifact {fname}")
                self.assertGreater(os.path.getsize(fpath), 500)

    def test_17_readme_links_anchors_cli_flags_symbols_and_svgs(self):
        import importlib
        import re
        import xml.etree.ElementTree as ET
        import main as main_mod
        from src.readme_diagrams import (
            build_theoretical_mechanism_svg,
            build_pipeline_process_flow_svg,
            build_architecture_tiers_svg,
            build_data_to_report_sequence_svg,
        )

        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        readme_path = os.path.join(root_dir, "README.md")
        self.assertTrue(os.path.exists(readme_path))
        with open(readme_path, "r", encoding="utf-8") as f:
            readme = f.read()

        # 1. Compute GitHub heading anchor slugs and verify all internal #anchor links resolve
        def gh_slug(heading_text: str) -> str:
            cleaned = re.sub(r"`([^`]*)`", r"\1", heading_text).strip().lower()
            cleaned = re.sub(r"[^\w\s-]", "", cleaned)
            cleaned = re.sub(r"\s", "-", cleaned)
            return cleaned

        headings = re.findall(r"^#{1,6}\s+(.+)$", readme, flags=re.MULTILINE)
        valid_slugs = {gh_slug(h) for h in headings}
        for target in re.findall(r"\]\((#[^)]+)\)", readme):
            slug = target[1:]
            self.assertIn(slug, valid_slugs, msg=f"Broken README anchor: {target}")

        # 2. Verify every relative file/image link in README.md exists on disk
        for target in re.findall(r"!?\[[^\]]*\]\(([^)#]+)\)", readme):
            target = target.strip()
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            full_p = os.path.join(root_dir, target)
            self.assertTrue(os.path.exists(full_p), msg=f"Broken README relative path: {target}")

        # 3. Verify every CLI flag on main.py's ArgumentParser is documented in README.md
        # Inspect main_mod source for all '--flag' definitions
        with open(os.path.join(root_dir, "main.py"), "r", encoding="utf-8") as f:
            main_src = f.read()
        cli_flags = re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', main_src)
        self.assertGreaterEqual(len(cli_flags), 10)
        for flag in cli_flags:
            self.assertIn(flag, readme, msg=f"Undocumented CLI flag in README.md: {flag}")

        # 4. Verify key documented Python symbols resolve cleanly via importlib
        expected_symbols = [
            ("main", ["main", "run_pipeline", "build_arg_parser", "parse_args"]),
            ("run_all", ["main"]),
            ("src.config", [
                "VCReplicationConfig", "ValidationError", "require",
                "PaperSummaryStats", "PaperCoefficients",
            ]),
            ("src.provenance", [
                "advisory_file_lock", "normalize_for_strict_json",
                "load_results_manifest", "save_results_manifest",
                "html_safe_json_dumps", "get_git_provenance",
                "compute_repository_provenance", "verify_cross_artifact_provenance",
            ]),
            ("src.symbolic_proofs", ["verify_all_symbolic_proofs"]),
            ("src.econometrics", [
                "FERegressionResult", "WaldTestResult", "compute_fe_dof",
                "demean_multiway", "fit_ols_fe", "fit_iv_2sls_fe",
                "fit_binary_probit_fe", "fit_multinomial_probit_fe",
            ]),
            ("src.extensions", [
                "nash_marginal_valuation_slope", "critical_vc_stake_zero_crossing",
                "solve_nash_bargaining_frontier", "decompose_venture_debt_spread",
                "evaluate_spread_schedule", "evaluate_runway_extension_real_option",
                "evaluate_runway_option_grid", "analyze_endogeneity_and_confounding_bounds",
                "run_all_theoretical_extensions",
            ]),
            ("src.data_generator", ["generate_pitchbook_sample"]),
            ("src.models_ols_fe", ["OLSFixedEffectsEstimator", "compute_summary_stats_table1"]),
            ("src.models_iv_2sls", ["IV2SLSEstimator"]),
            ("src.models_multinomial", ["MultinomialDealChoiceEstimator"]),
            ("src.models_credit_spread", ["CreditSpreadEstimator"]),
            ("src.robustness", ["RobustnessSuite"]),
            ("src.section_diagnostics", ["compute_section_diagnostics", "format_section_diagnostics_markdown"]),
            ("src.plotting", ["configure_publication_style", "style_axes", "save_publication_figure"]),
            ("src.visualizations", [
                "plot_replication_summary", "plot_bargaining_and_choice_diagnostics",
                "plot_extension_bargaining_and_interactions", "plot_structural_spreads_and_runway_options",
            ]),
            ("src.readme_diagrams", ["export_all_readme_diagrams"]),
            ("src.bibtex_db", ["BIBTEX_ENTRIES", "get_all_bib_keys", "build_references_bib"]),
            ("src.pdf_report", ["find_tex_binary", "probe_functional_latex_toolchain", "build_pdf_replication_report"]),
            ("src.simulator_export", ["build_simulator_html"]),
            ("src.data_sources.pitchbook_loader", [
                "industry_valuation_multiple", "build_sample", "attach_instrument", "build_loan_spread_sample",
            ]),
            ("src.data_sources.wrds_instrument", [
                "normalize_sic4", "normalize_sic2", "pull_from_wrds", "compute_quarterly_fund_flows",
                "compute_mfflow", "aggregate_mfflow_panel", "aggregate_mfflow_sic4_annual",
                "aggregate_mfflow_sic4_prior_year", "aggregate_mfflow_sic4_quarterly_lagged",
            ]),
            ("src.data_sources.fetch_public_data", [
                "fetch_fred", "fetch_damodaran", "fetch_form_d",
            ]),
        ]
        for mod_name, syms in expected_symbols:
            mod = importlib.import_module(mod_name)
            for sym in syms:
                self.assertTrue(hasattr(mod, sym), msg=f"Missing {mod_name}.{sym}")
                self.assertIn(sym, readme, msg=f"Symbol {sym} missing from README.md")

        # 5. Verify all 4 multicolor SVG diagrams exist, parse as valid XML, and match generators byte-for-byte
        expected_svgs = {
            "theoretical_identification_mechanism.svg": build_theoretical_mechanism_svg(),
            "pipeline_process_flow.svg": build_pipeline_process_flow_svg(),
            "architecture_tiers.svg": build_architecture_tiers_svg(),
            "data_to_report_sequence.svg": build_data_to_report_sequence_svg(),
        }
        diag_dir = os.path.join(root_dir, "results", "diagrams")
        for fname, expected_content in expected_svgs.items():
            svg_path = os.path.join(diag_dir, fname)
            self.assertTrue(os.path.exists(svg_path), msg=f"Missing SVG diagram: {fname}")
            with open(svg_path, "r", encoding="utf-8") as f:
                actual_content = f.read()
            ET.fromstring(actual_content)
            self.assertEqual(actual_content, expected_content, msg=f"Stale SVG diagram on disk: {fname}")
            self.assertIn(f"results/diagrams/{fname}", readme)

        # 6. Verify GitHub MathJax / cmark-gfm compatibility across all README.md math blocks
        readme_no_fences = re.sub(r"```.*?```", "", readme, flags=re.S)
        readme_no_code = re.sub(r"`[^`\n]+`", "", readme_no_fences)

        disallowed_macros = [r"\operatorname", r"\mathbb{1}", r"\DeclareMathOperator", r"\newcommand", r"\def"]
        for macro in disallowed_macros:
            self.assertNotIn(macro, readme_no_code, msg=f"GitHub-disallowed LaTeX macro in README.md: {macro}")

        display_blocks = re.findall(r"\$\$(.*?)\$\$", readme_no_code, flags=re.S)
        without_display = re.sub(r"\$\$.*?\$\$", "", readme_no_code, flags=re.S)
        inline_blocks = re.findall(r"\$([^$\n]+)\$", without_display)
        remaining_text = re.sub(r"\$[^$\n]+\$", "", without_display)
        self.assertNotIn("$", remaining_text, msg="Unmatched or unescaped '$' outside code/math in README.md")

        cmark_punct_escapes = [r"\,", r"\;", r"\!", r"\:", r"\|", r"\{", r"\}"]
        for blk in display_blocks + inline_blocks:
            for esc in cmark_punct_escapes:
                self.assertNotIn(
                    esc, blk,
                    msg=f"CommonMark unescapes '{esc}' before MathJax in README.md math block: {blk.strip()}",
                )
        for iblk in inline_blocks:
            self.assertLess(
                iblk.count("}_{"), 2,
                msg=f"Paired '}}_{{' in inline math triggers CommonMark <em> before MathJax: ${iblk}$",
            )


if __name__ == "__main__":
    unittest.main()
