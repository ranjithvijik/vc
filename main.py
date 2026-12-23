"""
Main Orchestration Script for Full Replication and Validation of:
'Term Sheets or Term Loans? How Valuations Shape Financing of Venture-Backed Firms'
Authors: Tereza Tykvova, Giang Nguyen, Hannah Nguyen (2026)

Replicates all 10 main tables (Tables 1-10) and Appendix Tables A.2 & A.3:
  - Table A.2 & Table 1 (Panels A & B): Sample construction, overall summary stats, annual 1996-2023 distribution
  - Table 2 (Cols 1-4 + Footnote 1 Probit): Baseline valuation -> debt round & debt ratio
  - Table 3 (Cols 1-6): 2SLS IV regressions with mutual fund forced sales (frequency & log volume)
  - Table 4 (Cols 1-6): Firm bargaining-power interactions (prior equity, age >= 5, generating revenue)
  - Table 5 (Cols 1-8): Founder bargaining-power interactions (team size, PhD, MBA, work experience)
  - Table 6 (Panel A Cols 1-8; Panel B Cols 1-4): VC capital supply & regulatory shifts (PPA 2006, Volcker/401k 2020)
  - Table 7 (Cols 1-4): Historical regimes (1996-2005, 2006-2015, 2016-2023) & VC ownership stake
  - Table 8 & Table A.3 (Panels A & B): Multinomial Probit across pure debt, hybrid, insider vs. outsider equity
  - Table 9 (Cols 1-2): Facility-level venture debt credit spreads with 6-way fixed effects
  - Table 10 (Panels A, B, C, D - 16 cols): Alt. valuation multiples, revenue/prior-valuation controls, drop 2020
"""

import argparse
import io
import os
import sys
import time
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.config import (
    CONFIG_ENV_VAR,
    PaperCoefficients,
    PaperSummaryStats,
    TABLE_1_PANEL_B_YEARLY,
    VCReplicationConfig,
)
from src.data_generator import generate_pitchbook_sample
from src.data_sources.pitchbook_loader import build_sample, attach_instrument, build_loan_spread_sample
from src.extensions import run_all_theoretical_extensions
from src.models_ols_fe import (
    OLSFixedEffectsEstimator,
    compute_summary_stats_table1,
    format_regression_table,
    format_multicolumn_markdown,
    _stars,
)
from src.models_iv_2sls import IV2SLSEstimator
from src.models_multinomial import MultinomialDealChoiceEstimator
from src.models_credit_spread import CreditSpreadEstimator
from src.pdf_report import build_pdf_replication_report
from src.provenance import (
    MANIFEST_FILENAME,
    compute_repository_provenance,
    save_results_manifest,
    verify_cross_artifact_provenance,
)
from src.robustness import RobustnessSuite
from src.section_diagnostics import compute_section_diagnostics, format_section_diagnostics_markdown
from src.simulator_export import build_simulator_html
from src.symbolic_proofs import verify_all_symbolic_proofs
from src.visualizations import (
    plot_bargaining_and_choice_diagnostics,
    plot_extension_bargaining_and_interactions,
    plot_replication_summary,
    plot_structural_spreads_and_runway_options,
)
from src.readme_diagrams import export_all_readme_diagrams


DEFAULT_N_OBS = int(os.environ.get("N_OBS", PaperSummaryStats.TOTAL_OBS))


class TeeLogger:
    """Simultaneously write stdout output to console and an in-memory buffer for console_log.txt."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = io.StringIO()

    def write(self, data):
        self.stream.write(data)
        self.buffer.write(data)

    def flush(self):
        self.stream.flush()

    def getvalue(self) -> str:
        return self.buffer.getvalue()


def _df_to_gfm_markdown(df: pd.DataFrame) -> str:
    """Dependency-free GitHub-Flavored Markdown table formatter (does not require optional `tabulate`)."""
    cols = [str(c) for c in df.columns]
    align = ["---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(align) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            val = row[c]
            if isinstance(val, (int, np.integer)):
                cells.append(f"{int(val):,}")
            elif isinstance(val, (float, np.floating)):
                cells.append("N/A" if not np.isfinite(float(val)) else (f"{int(val):,}" if float(val).is_integer() else f"{float(val):.4f}"))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_mprobit_markdown(mn_res: Dict[str, Any], row_labels: List[tuple]) -> str:
    cols = list(mn_res["params"].columns)
    md = ["| Variable | " + " | ".join(cols) + " |"]
    md.append("|---|" + "|".join(["---:" for _ in cols]) + "|")
    for raw_v, disp in row_labels:
        if raw_v not in mn_res["params"].index:
            continue
        c_row = [f"*{disp}*"]
        se_row = [""]
        for c in cols:
            val = mn_res["params"].loc[raw_v, c]
            se = mn_res["bse"].loc[raw_v, c]
            pv = mn_res["pvalues"].loc[raw_v, c]
            c_row.append(f"{val:.4f}{_stars(pv)}")
            se_row.append(f"({se:.4f})")
        md.append("| " + " | ".join(c_row) + " |")
        md.append("| " + " | ".join(se_row) + " |")
    md.append("| Quarter-Year FE | " + " | ".join(["Yes" for _ in cols]) + " |")
    md.append("| Industry FE | " + " | ".join(["Yes" for _ in cols]) + " |")
    md.append("| Observations | " + " | ".join([f"{int(mn_res['nobs']):,}" for _ in cols]) + " |")
    return "\n".join(md)


def _record_benchmark(
    rows: List[Dict[str, Any]],
    table: str,
    spec: str,
    param_label: str,
    paper_coef: float,
    est_coef: float,
    est_se: float,
    est_pval: float,
    nobs: int,
):
    same_sign = (np.sign(paper_coef) == np.sign(est_coef)) if paper_coef != 0 else True
    rows.append({
        "Table": table,
        "Specification": spec,
        "Parameter": param_label,
        "Paper_Coef": round(paper_coef, 4),
        "Replicated_Coef": round(float(est_coef), 4),
        "Replicated_SE": round(float(est_se), 4),
        "p_value": round(float(est_pval), 4),
        "Stars": _stars(float(est_pval)),
        "N": int(nobs),
        "Sign_Match": bool(same_sign),
    })


def run_pipeline(
    n_obs: int = DEFAULT_N_OBS,
    seed: int = 42,
    deals_path: Optional[str] = None,
    exits_path: Optional[str] = None,
    companies_path: Optional[str] = None,
    founders_path: Optional[str] = None,
    vc_supply_path: Optional[str] = None,
    mfflow_path: Optional[str] = None,
    sic_xwalk_path: Optional[str] = None,
    loans_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    config: Optional[VCReplicationConfig] = None,
    iv_timing: str = "annual",
) -> Dict[str, Any]:
    cfg = (config or VCReplicationConfig(n_obs=n_obs, seed=seed)).validate(allow_subsample_in_replicate=True)
    n_obs = cfg.n_obs
    seed = cfg.seed
    os.environ[CONFIG_ENV_VAR] = cfg.to_json()

    t0 = time.time()
    out_dir = output_dir or os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    tee = TeeLogger(sys.stdout)
    orig_stdout = sys.stdout
    sys.stdout = tee

    try:
        print("=" * 88)
        print("FULL REPLICATION & EXTENSIONS SUITE: 'Term Sheets or Term Loans?'")
        print(f"Reference: Tereza Tykvova, Giang Nguyen, and Hannah Nguyen (2026) | Mode: {cfg.mode}")
        print("=" * 88)

        print("\n[0/12] Running SymPy Computer-Algebra Symbolic Proofs (Equations & Theorems 1-8)...")
        symbolic_res = verify_all_symbolic_proofs()
        print(f"  -> Verified {symbolic_res['proof_count']}/8 symbolic proofs to 0 algebraic residual.")

        is_synthetic = deals_path is None
        if is_synthetic:
            print(f"\n[1/12] Generating calibrated PitchBook-style synthetic sample (N = {n_obs:,}, seed = {seed})...")
            df, spread_df = generate_pitchbook_sample(
                n_obs=n_obs, seed=seed, include_loan_spread_sample=True, config=cfg
            )
            data_mode_note = (
                f"Calibrated synthetic microdata (N = {len(df):,}, seed = {seed}, mode = {cfg.mode}). "
                "Validates every econometric specification, fixed-effect structure, and inference routine."
            )
        else:
            print(f"\n[1/10] Loading real PitchBook exports from {deals_path} and {exits_path}...")
            df = build_sample(
                deals_path=deals_path,
                exits_path=exits_path,
                companies_path=companies_path,
                founders_path=founders_path,
                vc_supply_path=vc_supply_path,
            )
            if mfflow_path is not None:
                df = attach_instrument(
                    df,
                    mfflow_path=mfflow_path,
                    sic_to_sector_path=sic_xwalk_path,
                    iv_timing=iv_timing,
                )
            spread_df = build_loan_spread_sample(loans_path, df) if loans_path is not None else None
            data_mode_note = f"Empirical PitchBook/WRDS dataset loaded from {deals_path} (N = {len(df):,})."

        print(f"-> Estimation sample shape: {df.shape}")
        if spread_df is not None:
            print(f"-> Venture debt facility spread subsample shape: {spread_df.shape}")

        # --- Table 1 & Table A.2: Summary Statistics ---
        t1_tables = compute_summary_stats_table1(df)
        panel_a = t1_tables["Table1_PanelA"]
        panel_b = t1_tables["Table1_PanelB"]
        table_a2 = t1_tables["TableA2_SampleSteps"]

        print("\n[Table 1 Panel A: Summary Statistics vs. Paper Benchmarks]")
        print(panel_a.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

        benchmarks: List[Dict[str, Any]] = []

        # --- Table 2: Baseline OLS & Footnote 1 Binary Probit ---
        print("\n[2/10] Estimating Table 2: Industry Valuation and Debt Financing (Cols 1-4 + Footnote 1 Probit)...")
        ols_est = OLSFixedEffectsEstimator(df)
        t2_res = ols_est.run_baseline_table2(include_probit_footnote1=True)

        for col_key, spec_label, paper_b in [
            ("Table2_Col1_DebtRound_NoControls", "Col (1) Debt round (no controls)", PaperCoefficients.TABLE_2_COL1_DEBT_ROUND_VALUATION),
            ("Table2_Col2_DebtRound_Controls", "Col (2) Debt round (controls)", PaperCoefficients.TABLE_2_DEBT_ROUND_VALUATION),
            ("Table2_Col3_DebtRatio_NoControls", "Col (3) Debt ratio (no controls)", PaperCoefficients.TABLE_2_COL3_DEBT_RATIO_VALUATION),
            ("Table2_Col4_DebtRatio_Controls", "Col (4) Debt ratio (controls)", PaperCoefficients.TABLE_2_DEBT_RATIO_VALUATION),
        ]:
            m = t2_res[col_key]
            _record_benchmark(
                benchmarks, "Table 2", spec_label, "Valuation sales multiple",
                paper_b, m.params["valuation_sales_multiple"], m.bse["valuation_sales_multiple"],
                m.pvalues["valuation_sales_multiple"], int(m.nobs),
            )
            print(
                f"  {spec_label:<36} beta = {m.params['valuation_sales_multiple']:.4f}{_stars(m.pvalues['valuation_sales_multiple']):<3} "
                f"(SE {m.bse['valuation_sales_multiple']:.4f}) | Paper: {paper_b:.4f} | Adj R2 = {m.rsquared_adj:.3f}"
            )

        m_p2 = t2_res["Table2_Footnote1_Col2_Probit_Controls"]
        print(
            f"  {'Footnote 1 Probit Col (2)':<36} beta = {m_p2.params['valuation_sales_multiple']:.4f}{_stars(m_p2.pvalues['valuation_sales_multiple']):<3} "
            f"(SE {m_p2.bse['valuation_sales_multiple']:.4f}, N = {int(m_p2.nobs):,})"
        )

        # --- Table 3: Instrumental Variables (2SLS, all 6 columns) ---
        print("\n[3/10] Estimating Table 3: 2SLS IV Regressions (Mutual Fund Forced Sales, Cols 1-6)...")
        iv_res = {}
        if "avg_mf_sales_number" in df.columns and df["avg_mf_sales_number"].notna().any():
            iv_est = IV2SLSEstimator(df, cov_type="HC1")
            iv_res = iv_est.run_iv_table3()

            fs1 = iv_res["Table3_Col1_FirstStage_SalesNumber"]
            ss1_r = iv_res["Table3_Col2_SecondStage_DebtRound_SalesNumber"]
            ss1_q = iv_res["Table3_Col3_SecondStage_DebtRatio_SalesNumber"]
            print(
                f"  Col (1) First Stage (Avg MF sales #):   {fs1.params['avg_mf_sales_number']:.4f}{_stars(fs1.pvalues['avg_mf_sales_number'])} "
                f"(SE {fs1.bse['avg_mf_sales_number']:.4f}) | F = {iv_res['First_Stage_F_stat']:.2f} (Paper: -0.1468, F = 717.71)"
            )
            print(
                f"  Col (2) 2SLS Debt Round (Inst 1):       {ss1_r.params['valuation_sales_multiple']:.4f}{_stars(ss1_r.pvalues['valuation_sales_multiple'])} "
                f"(SE {ss1_r.bse['valuation_sales_multiple']:.4f}) | Paper: -0.0111"
            )
            print(
                f"  Col (3) 2SLS Debt Ratio (Inst 1):       {ss1_q.params['valuation_sales_multiple']:.4f}{_stars(ss1_q.pvalues['valuation_sales_multiple'])} "
                f"(SE {ss1_q.bse['valuation_sales_multiple']:.4f}) | Paper: -0.0123"
            )
            _record_benchmark(
                benchmarks, "Table 3", "Col (1) First Stage (MF sales #)", "Average MF sales number",
                PaperCoefficients.TABLE_3_FIRST_STAGE_COEF, fs1.params["avg_mf_sales_number"],
                fs1.bse["avg_mf_sales_number"], fs1.pvalues["avg_mf_sales_number"], int(fs1.nobs),
            )
            _record_benchmark(
                benchmarks, "Table 3", "Col (2) 2SLS Debt round (MF sales #)", "Valuation sales multiple",
                PaperCoefficients.TABLE_3_SECOND_STAGE_DEBT_ROUND, ss1_r.params["valuation_sales_multiple"],
                ss1_r.bse["valuation_sales_multiple"], ss1_r.pvalues["valuation_sales_multiple"], int(ss1_r.nobs),
            )
            _record_benchmark(
                benchmarks, "Table 3", "Col (3) 2SLS Debt ratio (MF sales #)", "Valuation sales multiple",
                PaperCoefficients.TABLE_3_SECOND_STAGE_DEBT_RATIO, ss1_q.params["valuation_sales_multiple"],
                ss1_q.bse["valuation_sales_multiple"], ss1_q.pvalues["valuation_sales_multiple"], int(ss1_q.nobs),
            )

            if "Table3_Col4_FirstStage_LogSalesVolume" in iv_res:
                fs2 = iv_res["Table3_Col4_FirstStage_LogSalesVolume"]
                ss2_r = iv_res["Table3_Col5_SecondStage_DebtRound_LogSalesVolume"]
                ss2_q = iv_res["Table3_Col6_SecondStage_DebtRatio_LogSalesVolume"]
                print(
                    f"  Col (4) First Stage (Log MF sales vol): {fs2.params['log_avg_mf_sales_volume']:.4f}{_stars(fs2.pvalues['log_avg_mf_sales_volume'])} "
                    f"(SE {fs2.bse['log_avg_mf_sales_volume']:.4f}) | F = {iv_res['First_Stage_Inst2_F_stat']:.2f} (Paper: -0.5177, F = 129.29)"
                )
                print(
                    f"  Col (5) 2SLS Debt Round (Inst 2):       {ss2_r.params['valuation_sales_multiple']:.4f}{_stars(ss2_r.pvalues['valuation_sales_multiple'])} "
                    f"(SE {ss2_r.bse['valuation_sales_multiple']:.4f}) | Paper: -0.0228"
                )
                print(
                    f"  Col (6) 2SLS Debt Ratio (Inst 2):       {ss2_q.params['valuation_sales_multiple']:.4f}{_stars(ss2_q.pvalues['valuation_sales_multiple'])} "
                    f"(SE {ss2_q.bse['valuation_sales_multiple']:.4f}) | Paper: -0.0192"
                )
                _record_benchmark(
                    benchmarks, "Table 3", "Col (4) First Stage (Log MF vol)", "Log(Average MF sales volume)",
                    PaperCoefficients.TABLE_3_VOL_FIRST_STAGE_COEF, fs2.params["log_avg_mf_sales_volume"],
                    fs2.bse["log_avg_mf_sales_volume"], fs2.pvalues["log_avg_mf_sales_volume"], int(fs2.nobs),
                )
                _record_benchmark(
                    benchmarks, "Table 3", "Col (5) 2SLS Debt round (Log MF vol)", "Valuation sales multiple",
                    PaperCoefficients.TABLE_3_VOL_SECOND_STAGE_DEBT_ROUND, ss2_r.params["valuation_sales_multiple"],
                    ss2_r.bse["valuation_sales_multiple"], ss2_r.pvalues["valuation_sales_multiple"], int(ss2_r.nobs),
                )
                _record_benchmark(
                    benchmarks, "Table 3", "Col (6) 2SLS Debt ratio (Log MF vol)", "Valuation sales multiple",
                    PaperCoefficients.TABLE_3_VOL_SECOND_STAGE_DEBT_RATIO, ss2_q.params["valuation_sales_multiple"],
                    ss2_q.bse["valuation_sales_multiple"], ss2_q.pvalues["valuation_sales_multiple"], int(ss2_q.nobs),
                )

        # --- Table 4: Firm Bargaining Power (Cols 1-6) ---
        print("\n[4/10] Estimating Table 4: Firm Bargaining Power Interactions (Cols 1-6)...")
        t4_res = ols_est.run_firm_bargaining_table4()
        for key, label, term, pb in [
            ("Table4_Col1_DebtRound_EquityInteraction", "Col (1) Debt round x Log(Equity)", "valuation_sales_multiple:log_total_equity_raised", PaperCoefficients.TABLE_4_LOG_EQUITY_INTERACTION_ROUND),
            ("Table4_Col2_DebtRound_AgeInteraction", "Col (2) Debt round x Age >= 5", "valuation_sales_multiple:firm_age_ge_5", PaperCoefficients.TABLE_4_AGE_GE_5_INTERACTION_ROUND),
            ("Table4_Col3_DebtRound_RevenueInteraction", "Col (3) Debt round x Gen Revenue", "valuation_sales_multiple:generating_revenue", PaperCoefficients.TABLE_4_GEN_REV_INTERACTION_ROUND),
            ("Table4_Col4_DebtRatio_EquityInteraction", "Col (4) Debt ratio x Log(Equity)", "valuation_sales_multiple:log_total_equity_raised", PaperCoefficients.TABLE_4_LOG_EQUITY_INTERACTION_RATIO),
            ("Table4_Col5_DebtRatio_AgeInteraction", "Col (5) Debt ratio x Age >= 5", "valuation_sales_multiple:firm_age_ge_5", PaperCoefficients.TABLE_4_AGE_GE_5_INTERACTION_RATIO),
            ("Table4_Col6_DebtRatio_RevenueInteraction", "Col (6) Debt ratio x Gen Revenue", "valuation_sales_multiple:generating_revenue", PaperCoefficients.TABLE_4_GEN_REV_INTERACTION_RATIO),
        ]:
            m = t4_res[key]
            _record_benchmark(benchmarks, "Table 4", label, term, pb, m.params[term], m.bse[term], m.pvalues[term], int(m.nobs))
            print(f"  {label:<36} interaction = {m.params[term]:.4f}{_stars(m.pvalues[term]):<3} (SE {m.bse[term]:.4f}) | Paper: {pb:.4f}")

        # --- Table 5: Founder Characteristics (Cols 1-8) ---
        print("\n[5/10] Estimating Table 5: Founder Bargaining Power Interactions (Cols 1-8)...")
        t5_res = {}
        if "log_num_founders" in df.columns and df["log_num_founders"].notna().any():
            t5_res = ols_est.run_founder_bargaining_table5()
            for key, label, term, pb in [
                ("Table5_Col1_DebtRound_NumFounders", "Col (1) Debt round x Log(Founders)", "valuation_sales_multiple:log_num_founders", PaperCoefficients.TABLE_5_LOG_FOUNDERS_INTERACTION_ROUND),
                ("Table5_Col2_DebtRound_PhD", "Col (2) Debt round x PhD", "valuation_sales_multiple:phd_founder", PaperCoefficients.TABLE_5_PHD_INTERACTION_ROUND),
                ("Table5_Col3_DebtRound_MBA", "Col (3) Debt round x MBA", "valuation_sales_multiple:mba_founder", PaperCoefficients.TABLE_5_MBA_INTERACTION_ROUND),
                ("Table5_Col4_DebtRound_WorkExp", "Col (4) Debt round x Log(Work exp)", "valuation_sales_multiple:log_founder_work_exp", PaperCoefficients.TABLE_5_LOG_EXP_INTERACTION_ROUND),
                ("Table5_Col5_DebtRatio_NumFounders", "Col (5) Debt ratio x Log(Founders)", "valuation_sales_multiple:log_num_founders", PaperCoefficients.TABLE_5_LOG_FOUNDERS_INTERACTION_RATIO),
                ("Table5_Col6_DebtRatio_PhD", "Col (6) Debt ratio x PhD", "valuation_sales_multiple:phd_founder", PaperCoefficients.TABLE_5_PHD_INTERACTION_RATIO),
                ("Table5_Col7_DebtRatio_MBA", "Col (7) Debt ratio x MBA", "valuation_sales_multiple:mba_founder", PaperCoefficients.TABLE_5_MBA_INTERACTION_RATIO),
                ("Table5_Col8_DebtRatio_WorkExp", "Col (8) Debt ratio x Log(Work exp)", "valuation_sales_multiple:log_founder_work_exp", PaperCoefficients.TABLE_5_LOG_EXP_INTERACTION_RATIO),
            ]:
                m = t5_res[key]
                _record_benchmark(benchmarks, "Table 5", label, term, pb, m.params[term], m.bse[term], m.pvalues[term], int(m.nobs))
                print(
                    f"  {label:<36} interaction = {m.params[term]:.4f}{_stars(m.pvalues[term]):<3} "
                    f"(SE {m.bse[term]:.4f}, N = {int(m.nobs):,}) | Paper: {pb:.4f}"
                )

        # --- Table 6: VC Capital Supply & Regulatory Shifts (Panels A & B, 12 columns) ---
        print("\n[6/10] Estimating Table 6: VC Capital Supply (Panel A, 8 cols) & Regulations (Panel B, 4 cols)...")
        t6_res = {}
        if "log_total_vc_commitments" in df.columns and df["log_total_vc_commitments"].notna().any():
            t6_res = ols_est.run_vc_supply_table6()
            for key, label, term, pb in [
                ("Table6A_Col1_DebtRound_Commitments", "Panel A Col (1) Round x Commitments", "valuation_sales_multiple:log_total_vc_commitments", PaperCoefficients.TABLE_6A_COMMITMENTS_INTERACTION_ROUND),
                ("Table6A_Col2_DebtRound_FundRaised", "Panel A Col (2) Round x Fund Raised", "valuation_sales_multiple:log_us_vc_fund_raised", PaperCoefficients.TABLE_6A_FUND_RAISED_INTERACTION_ROUND),
                ("Table6A_Col3_DebtRound_NumFunds", "Panel A Col (3) Round x Num Funds", "valuation_sales_multiple:log_num_vc_funds", PaperCoefficients.TABLE_6A_NUM_FUNDS_INTERACTION_ROUND),
                ("Table6A_Col4_DebtRound_DryPowder", "Panel A Col (4) Round x Dry Powder", "valuation_sales_multiple:log_vc_dry_powder", PaperCoefficients.TABLE_6A_DRY_POWDER_INTERACTION_ROUND),
                ("Table6A_Col5_DebtRatio_Commitments", "Panel A Col (5) Ratio x Commitments", "valuation_sales_multiple:log_total_vc_commitments", PaperCoefficients.TABLE_6A_COMMITMENTS_INTERACTION_RATIO),
                ("Table6A_Col6_DebtRatio_FundRaised", "Panel A Col (6) Ratio x Fund Raised", "valuation_sales_multiple:log_us_vc_fund_raised", PaperCoefficients.TABLE_6A_FUND_RAISED_INTERACTION_RATIO),
                ("Table6A_Col7_DebtRatio_NumFunds", "Panel A Col (7) Ratio x Num Funds", "valuation_sales_multiple:log_num_vc_funds", PaperCoefficients.TABLE_6A_NUM_FUNDS_INTERACTION_RATIO),
                ("Table6A_Col8_DebtRatio_DryPowder", "Panel A Col (8) Ratio x Dry Powder", "valuation_sales_multiple:log_vc_dry_powder", PaperCoefficients.TABLE_6A_DRY_POWDER_INTERACTION_RATIO),
                ("Table6B_Col1_DebtRound_PPA", "Panel B Col (1) Round x PPA (>2006)", "valuation_sales_multiple:pension_protection_act", PaperCoefficients.TABLE_6B_PPA_INTERACTION_ROUND),
                ("Table6B_Col2_DebtRound_Volcker401k", "Panel B Col (2) Round x Volcker/401k", "valuation_sales_multiple:volcker_401k", PaperCoefficients.TABLE_6B_VOLCKER_INTERACTION_ROUND),
                ("Table6B_Col3_DebtRatio_PPA", "Panel B Col (3) Ratio x PPA (>2006)", "valuation_sales_multiple:pension_protection_act", PaperCoefficients.TABLE_6B_PPA_INTERACTION_RATIO),
                ("Table6B_Col4_DebtRatio_Volcker401k", "Panel B Col (4) Ratio x Volcker/401k", "valuation_sales_multiple:volcker_401k", PaperCoefficients.TABLE_6B_VOLCKER_INTERACTION_RATIO),
            ]:
                m = t6_res[key]
                if term not in m.params:
                    continue
                _record_benchmark(benchmarks, "Table 6", label, term, pb, m.params[term], m.bse[term], m.pvalues[term], int(m.nobs))
                print(
                    f"  {label:<38} interaction = {m.params[term]:.4f}{_stars(m.pvalues[term]):<3} "
                    f"(SE {m.bse[term]:.4f}, N = {int(m.nobs):,}) | Paper: {pb:.4f}"
                )

        # --- Table 7: Historical Period Regimes & VC Ownership (Cols 1-4) ---
        print("\n[7/10] Estimating Table 7: Historical Regimes & VC Ownership Control (Cols 1-4)...")
        t7_res = ols_est.run_regimes_and_vc_control_table7()
        m7_1 = t7_res["Table7_Col1_PeriodRegimes_DebtRound"]
        m7_3 = t7_res["Table7_Col3_VCOwnership_DebtRound"]
        for key, label, term, pb in [
            ("Table7_Col1_PeriodRegimes_DebtRound", "Col (1) Round: Valuation (2016-2023)", "valuation_sales_multiple", PaperCoefficients.TABLE_7_MODERN_BASE_ROUND),
            ("Table7_Col1_PeriodRegimes_DebtRound", "Col (1) Round: x 1996-2005", "valuation_sales_multiple:period_1996_2005", PaperCoefficients.TABLE_7_PERIOD_1996_2005_INTERACTION),
            ("Table7_Col1_PeriodRegimes_DebtRound", "Col (1) Round: x 2006-2015", "valuation_sales_multiple:period_2006_2015", PaperCoefficients.TABLE_7_PERIOD_2006_2015_INTERACTION),
            ("Table7_Col2_PeriodRegimes_DebtRatio", "Col (2) Ratio: Valuation (2016-2023)", "valuation_sales_multiple", PaperCoefficients.TABLE_7_MODERN_BASE_RATIO),
            ("Table7_Col2_PeriodRegimes_DebtRatio", "Col (2) Ratio: x 1996-2005", "valuation_sales_multiple:period_1996_2005", PaperCoefficients.TABLE_7_PERIOD_1996_2005_INTERACTION_RATIO),
            ("Table7_Col2_PeriodRegimes_DebtRatio", "Col (2) Ratio: x 2006-2015", "valuation_sales_multiple:period_2006_2015", PaperCoefficients.TABLE_7_PERIOD_2006_2015_INTERACTION_RATIO),
            ("Table7_Col3_VCOwnership_DebtRound", "Col (3) Round: Valuation base", "valuation_sales_multiple", PaperCoefficients.TABLE_7_VALUATION_BASE),
            ("Table7_Col3_VCOwnership_DebtRound", "Col (3) Round: x VC ownership", "valuation_sales_multiple:vc_ownership", PaperCoefficients.TABLE_7_VC_OWNERSHIP_INTERACTION),
            ("Table7_Col4_VCOwnership_DebtRatio", "Col (4) Ratio: Valuation base", "valuation_sales_multiple", PaperCoefficients.TABLE_7_VALUATION_BASE_RATIO),
            ("Table7_Col4_VCOwnership_DebtRatio", "Col (4) Ratio: x VC ownership", "valuation_sales_multiple:vc_ownership", PaperCoefficients.TABLE_7_VC_OWNERSHIP_INTERACTION_RATIO),
        ]:
            m = t7_res[key]
            if term not in m.params:
                continue
            _record_benchmark(benchmarks, "Table 7", label, term, pb, m.params[term], m.bse[term], m.pvalues[term], int(m.nobs))
            print(f"  {label:<38} coef = {m.params[term]:.4f}{_stars(m.pvalues[term]):<3} (SE {m.bse[term]:.4f}) | Paper: {pb:.4f}")

        if "valuation_sales_multiple:vc_ownership" in m7_3.params:
            zero_cross = -m7_3.params["valuation_sales_multiple"] / max(m7_3.params["valuation_sales_multiple:vc_ownership"], 1e-8)
            print(f"  -> Implied VC stake where market-timing vanishes: {zero_cross:.2f} (Paper Section 4.2: ~0.34)")

        # --- Table 8 & Appendix Table A.3: Multinomial Probit ---
        print("\n[8/10] Estimating Table 8 & Appendix Table A.3: Multinomial Probit with FEs & Clustered SEs...")
        mn_est = MultinomialDealChoiceEstimator(df)
        mn_t8 = mn_est.run_multinomial_table8(include_fe=True)
        mn_a3 = mn_est.run_multinomial_robustness_table_a3(include_fe=True)

        t8_pbs = [
            PaperCoefficients.TABLE_8_PURE_DEBT_VALUATION,
            PaperCoefficients.TABLE_8_HYBRID_VALUATION,
            PaperCoefficients.TABLE_8_INSIDER_EQUITY_VALUATION,
        ]
        for col_name, pb in zip(mn_t8["params"].columns, t8_pbs):
            c_val = mn_t8["params"].loc["valuation_sales_multiple", col_name]
            se_val = mn_t8["bse"].loc["valuation_sales_multiple", col_name]
            p_val = mn_t8["pvalues"].loc["valuation_sales_multiple", col_name]
            _record_benchmark(benchmarks, "Table 8", col_name, "Valuation sales multiple", pb, c_val, se_val, p_val, int(mn_t8["nobs"]))
            print(
                f"  Table 8 {col_name:<26} valuation = {c_val:.4f}{_stars(p_val):<3} "
                f"(SE {se_val:.4f}, N = {int(mn_t8['nobs']):,}) | Paper: {pb:.4f}"
            )

        for panel_key, label_prefix, pbs in [
            ("PanelA_HybridAsDebt", "Table A.3 Panel A", [PaperCoefficients.TABLE_A3_PANELA_DEBT_VALUATION, PaperCoefficients.TABLE_A3_PANELA_INSIDER_VALUATION]),
            ("PanelB_HybridAsEquity", "Table A.3 Panel B", [PaperCoefficients.TABLE_A3_PANELB_DEBT_VALUATION, PaperCoefficients.TABLE_A3_PANELB_INSIDER_VALUATION]),
        ]:
            pan = mn_a3[panel_key]
            for col_name, pb in zip(pan["params"].columns, pbs):
                c_val = pan["params"].loc["valuation_sales_multiple", col_name]
                se_val = pan["bse"].loc["valuation_sales_multiple", col_name]
                p_val = pan["pvalues"].loc["valuation_sales_multiple", col_name]
                _record_benchmark(benchmarks, label_prefix, col_name, "Valuation sales multiple", pb, c_val, se_val, p_val, int(pan["nobs"]))
                print(
                    f"  {label_prefix} {col_name:<35} valuation = {c_val:.4f}{_stars(p_val):<3} "
                    f"(SE {se_val:.4f}) | Paper: {pb:.4f}"
                )

        # --- Table 9: Venture Debt Credit Spreads ---
        print("\n[9/10] Estimating Table 9: Venture Debt Credit Spreads (6-way FEs, Business-Status Clustering)...")
        t9_res = {}
        if spread_df is not None and len(spread_df) > 0:
            sp_est = CreditSpreadEstimator(spread_df)
            t9_res = sp_est.run_spread_table9()
            m9_1 = t9_res["Table9_Col1_SimpleSpread"]
            m9_2 = t9_res["Table9_Col2_FullSpread"]
            _record_benchmark(
                benchmarks, "Table 9", "Col (1) Log(Spread) baseline", "Valuation sales multiple",
                PaperCoefficients.TABLE_9_LOG_SPREAD_VALUATION, m9_1.params["valuation_sales_multiple"],
                m9_1.bse["valuation_sales_multiple"], m9_1.pvalues["valuation_sales_multiple"], int(m9_1.nobs),
            )
            _record_benchmark(
                benchmarks, "Table 9", "Col (2) Log(Spread) full controls", "Valuation sales multiple",
                PaperCoefficients.TABLE_9_COL2_VALUATION, m9_2.params["valuation_sales_multiple"],
                m9_2.bse["valuation_sales_multiple"], m9_2.pvalues["valuation_sales_multiple"], int(m9_2.nobs),
            )
            print(
                f"  Col (1) Log(Spread) ~ Valuation:     {m9_1.params['valuation_sales_multiple']:.4f}{_stars(m9_1.pvalues['valuation_sales_multiple'])} "
                f"(SE {m9_1.bse['valuation_sales_multiple']:.4f}, N = {int(m9_1.nobs):,}, Adj R2 = {m9_1.rsquared_adj:.3f}) | Paper: -0.0086"
            )
            print(
                f"  Col (2) Log(Spread) + Loan Controls: {m9_2.params['valuation_sales_multiple']:.4f}{_stars(m9_2.pvalues['valuation_sales_multiple'])} "
                f"(SE {m9_2.bse['valuation_sales_multiple']:.4f}, N = {int(m9_2.nobs):,}, Adj R2 = {m9_2.rsquared_adj:.3f}) | Paper: -0.0059"
            )

        # --- Table 10: Robustness Suite (16 regressions across Panels A, B, C, D) ---
        print("\n[10/10] Estimating Table 10: Full 16-Column Robustness Suite (Panels A-D) & Generating Figures...")
        rob_est = RobustnessSuite(df)
        if not rob_est.ev_available:
            print("  [Data Availability Flag] 'Enterprise Value' absent in input dataset: Table 10 Panel B flagged as Value/Sales fallback proxy.")
        t10_res = rob_est.run_all_robustness_table10()
        t10_specs = [
            ("PanelA_Col1_DebtRound_NoControls", "value_sales_multiple_all", PaperCoefficients.TABLE_10A_COL1_ROUND_NO_CTRL),
            ("PanelA_Col2_DebtRound_Controls", "value_sales_multiple_all", PaperCoefficients.TABLE_10A_COL2_ROUND_CTRL),
            ("PanelA_Col3_DebtRatio_NoControls", "value_sales_multiple_all", PaperCoefficients.TABLE_10A_COL3_RATIO_NO_CTRL),
            ("PanelA_Col4_DebtRatio_Controls", "value_sales_multiple_all", PaperCoefficients.TABLE_10A_COL4_RATIO_CTRL),
            ("PanelB_Col1_DebtRound_NoControls", "enterprise_value_sales_multiple", PaperCoefficients.TABLE_10B_COL1_ROUND_NO_CTRL),
            ("PanelB_Col2_DebtRound_Controls", "enterprise_value_sales_multiple", PaperCoefficients.TABLE_10B_COL2_ROUND_CTRL),
            ("PanelB_Col3_DebtRatio_NoControls", "enterprise_value_sales_multiple", PaperCoefficients.TABLE_10B_COL3_RATIO_NO_CTRL),
            ("PanelB_Col4_DebtRatio_Controls", "enterprise_value_sales_multiple", PaperCoefficients.TABLE_10B_COL4_RATIO_CTRL),
            ("PanelC_Col1_DebtRound_LogRevenue", "valuation_sales_multiple", PaperCoefficients.TABLE_10C_COL1_VALUATION),
            ("PanelC_Col2_DebtRound_LogPriorVal", "valuation_sales_multiple", PaperCoefficients.TABLE_10C_COL2_VALUATION),
            ("PanelC_Col3_DebtRatio_LogRevenue", "valuation_sales_multiple", PaperCoefficients.TABLE_10C_COL3_VALUATION),
            ("PanelC_Col4_DebtRatio_LogPriorVal", "valuation_sales_multiple", PaperCoefficients.TABLE_10C_COL4_VALUATION),
            ("PanelD_Col1_DebtRound_NoControls", "valuation_sales_multiple", PaperCoefficients.TABLE_10D_COL1_ROUND_NO_CTRL),
            ("PanelD_Col2_DebtRound_Controls", "valuation_sales_multiple", PaperCoefficients.TABLE_10D_COL2_ROUND_CTRL),
            ("PanelD_Col3_DebtRatio_NoControls", "valuation_sales_multiple", PaperCoefficients.TABLE_10D_COL3_RATIO_NO_CTRL),
            ("PanelD_Col4_DebtRatio_Controls", "valuation_sales_multiple", PaperCoefficients.TABLE_10D_COL4_RATIO_CTRL),
        ]
        for key, var_name, pb in t10_specs:
            m = t10_res[key]
            spec_lbl = (
                f"{key} [EV unavailable: fallback]"
                if (key.startswith("PanelB_") and not rob_est.ev_available)
                else key
            )
            _record_benchmark(benchmarks, "Table 10", spec_lbl, var_name, pb, m.params[var_name], m.bse[var_name], m.pvalues[var_name], int(m.nobs))
            print(
                f"  {spec_lbl:<36} {var_name:<31} = {m.params[var_name]:.4f}{_stars(m.pvalues[var_name]):<3} "
                f"(SE {m.bse[var_name]:.4f}, N = {int(m.nobs):,}) | Paper: {pb:.4f}"
            )

        # Generate Visualizations
        b7 = m7_1.params
        regime_slopes = [
            float(b7["valuation_sales_multiple"] + b7.get("valuation_sales_multiple:period_1996_2005", 0.0)),
            float(b7["valuation_sales_multiple"] + b7.get("valuation_sales_multiple:period_2006_2015", 0.0)),
            float(b7["valuation_sales_multiple"]),
        ]
        plot_replication_summary(df, output_dir=out_dir, regime_slopes=regime_slopes)
        if iv_res:
            plot_bargaining_and_choice_diagnostics(
                t2_res=t2_res, iv_res=iv_res, t7_res=t7_res, mn_res=mn_t8, spread_df=spread_df, output_dir=out_dir
            )
        export_all_readme_diagrams(os.path.join(out_dir, "diagrams"))

        bench_df = pd.DataFrame(benchmarks)
        bench_csv = os.path.join(out_dir, "benchmark_comparison.csv")
        bench_df.to_csv(bench_csv, index=False)
        sign_rate = 100.0 * bench_df["Sign_Match"].mean() if len(bench_df) > 0 else 100.0

        section_diag = compute_section_diagnostics(
            df=df,
            spread_df=spread_df,
            t2_res=t2_res,
            iv_res=iv_res,
            t4_res=t4_res,
            t5_res=t5_res,
            t6_res=t6_res,
            t7_res=t7_res,
            mn_t8=mn_t8,
            mn_a3=mn_a3,
            t9_res=t9_res,
            t10_res=t10_res,
        )
        s2_v = section_diag["section_2_hypotheses"]
        s411_v = section_diag["section_4_1_1_baseline"]
        s43_v = section_diag["section_4_3_insider_outsider"]
        print("\n[Section-by-Section Prose & Hypothesis Verification]")
        print(
            f"  Hypotheses H1-H4 verified: H1={s2_v['H1_market_timing_supported']}, "
            f"H2_early_era={s2_v['H2_vc_demand_rejected_overall_holds_early_era']}, "
            f"H3={s2_v['H3_bargaining_power_supported']}, H4={s2_v['H4_outsider_round_supported']}"
        )
        print(
            f"  Section 4.1.1 1-SD Valuation Effect: Debt round = {s411_v['one_sd_debt_round_pp']:.2f} pp "
            f"({s411_v['one_sd_debt_round_rel_pct']:.1f}% rel; Paper: -0.49 pp / -3.5%) | "
            f"Debt ratio = {s411_v['one_sd_debt_ratio_pp']:.2f} pp ({s411_v['one_sd_debt_ratio_rel_pct']:.1f}% rel; Paper: -0.38 pp / -3.4%)"
        )
        print(
            f"  Section 4.1.1 Footnote 1 Probit AME = {s411_v['footnote1_probit_col2_ame']:.4f} vs OLS = {s411_v['beta_col2_debt_round']:.4f}"
        )
        print(
            f"  Section 4.3 Table 8 Strict Monotonicity (Pure Debt < Hybrid < Insider < 0): {s43_v['strict_monotonicity']} "
            f"(Wald z = {s43_v['wald_diff_pure_vs_insider_z']:.2f}, p = {s43_v['wald_diff_pure_vs_insider_p']:.4f})"
        )

        # --- Stage 11: Formalized Structural Extensions (Propositions E1-E4) & Figures 3-4 ---
        print("\n[11/12] Solving Formalized Structural Extensions (Propositions E1-E4) & Vector Figures 3-4...")
        ext_res = run_all_theoretical_extensions(config=cfg, section_diag=section_diag, output_dir=out_dir)
        plot_extension_bargaining_and_interactions(ext_res=ext_res, t4_res=t4_res, t5_res=t5_res, t6_res=t6_res, output_dir=out_dir)
        plot_structural_spreads_and_runway_options(ext_res=ext_res, output_dir=out_dir)

        # --- Stage 12: JSON State Bus, SHA-256 Provenance, BibTeX/pdflatex PDF & HTML Simulator ---
        print("\n[12/12] Stamping SHA-256 Provenance, Compiling Journal PDF & Exporting Interactive HTML Simulator...")
        prov = compute_repository_provenance(ROOT)
        panel_b_records: List[Dict[str, Any]] = []
        for _, row in panel_b.iterrows():
            yr_str = str(row["Year"])
            pap_dr = TABLE_1_PANEL_B_YEARLY[int(yr_str)][1] if yr_str.isdigit() and int(yr_str) in TABLE_1_PANEL_B_YEARLY else PaperSummaryStats.DEBT_ROUND_EXACT_MEAN
            panel_b_records.append({
                "Year": yr_str,
                "Observations": int(row["Observations"]),
                "Debt_round": float(row["Debt round"]),
                "Debt_ratio": float(row["Debt ratio"]),
                "Paper_Debt_round": float(pap_dr),
            })

        manifest_path = os.path.join(out_dir, MANIFEST_FILENAME)
        save_results_manifest(
            manifest_path,
            {
                "config": cfg.to_dict(),
                "provenance": prov,
                "data_mode_note": data_mode_note,
                "symbolic_proofs": symbolic_res,
                "table1_panel_a": panel_a.to_dict(orient="records"),
                "table1_panel_b": panel_b_records,
                "section_diagnostics": section_diag,
                "theoretical_extensions": ext_res,
                "benchmark_summary": {
                    "matched_count": int(bench_df["Sign_Match"].sum()) if len(bench_df) > 0 else 0,
                    "total_count": int(len(bench_df)),
                    "sign_match_pct": float(sign_rate),
                },
                "benchmarks": benchmarks,
            },
        )

        pdf_meta: Dict[str, Any] = {"pdf_build_mode": "skipped"}
        pdf_path_for_verify: Optional[str] = None
        if not cfg.skip_pdf:
            pdf_meta = build_pdf_replication_report(
                manifest_path=manifest_path,
                output_dir=out_dir,
                force_fallback=cfg.force_pdf_fallback,
            )
            pdf_path_for_verify = pdf_meta["pdf_path"]
            print(f"  -> Compiled PDF report ({pdf_meta['pdf_build_mode']}, {pdf_meta['pdf_page_count']} pages): {pdf_meta['pdf_path']}")

        html_sim_path = build_simulator_html(manifest_path=manifest_path, output_dir=out_dir)
        print(f"  -> Exported standalone HTML5/SVG simulator: {html_sim_path}")

        prov_audit = verify_cross_artifact_provenance(
            manifest_path=manifest_path,
            html_path=html_sim_path,
            pdf_path=pdf_path_for_verify,
        )
        print(f"  -> Verified cross-artifact SHA-256 provenance ({prov_audit['source_tree_sha256'][:16]}..., git={prov_audit['git_status_state']}).")

        elapsed = time.time() - t0
        print(f"\n-> Benchmark audit saved to {bench_csv} ({int(bench_df['Sign_Match'].sum())}/{len(bench_df)} directional matches, {sign_rate:.1f}%)")
        print(f"-> Full pipeline completed in {elapsed:.1f}s. Writing publication tables to {out_dir}/replication_report.md...")

        # Build comprehensive Markdown replication report containing every table & section audit
        report_md = _build_full_markdown_report(
            data_mode_note=data_mode_note,
            section_diag=section_diag,
            panel_a=panel_a,
            panel_b=panel_b,
            table_a2=table_a2,
            t2_res=t2_res,
            iv_res=iv_res,
            t4_res=t4_res,
            t5_res=t5_res,
            t6_res=t6_res,
            t7_res=t7_res,
            mn_t8=mn_t8,
            mn_a3=mn_a3,
            t9_res=t9_res,
            t10_res=t10_res,
            bench_df=bench_df,
            elapsed=elapsed,
        )
        with open(os.path.join(out_dir, "replication_report.md"), "w", encoding="utf-8") as f:
            f.write(report_md)

    finally:
        sys.stdout = orig_stdout
        with open(os.path.join(out_dir, "console_log.txt"), "w", encoding="utf-8") as f:
            f.write(tee.getvalue())

    return {
        "config": cfg,
        "symbolic_proofs": symbolic_res,
        "summary": t1_tables,
        "section_diagnostics": section_diag,
        "theoretical_extensions": ext_res,
        "table2": t2_res,
        "table3": iv_res,
        "table4": t4_res,
        "table5": t5_res,
        "table6": t6_res,
        "table7": t7_res,
        "table8": mn_t8,
        "table_a3": mn_a3,
        "table9": t9_res,
        "table10": t10_res,
        "benchmarks": bench_df,
        "pdf_metadata": pdf_meta,
        "simulator_path": html_sim_path,
        "provenance": prov_audit,
    }


def _build_full_markdown_report(
    data_mode_note: str,
    section_diag: Dict[str, Any],
    panel_a: pd.DataFrame,
    panel_b: pd.DataFrame,
    table_a2: pd.DataFrame,
    t2_res: Dict[str, Any],
    iv_res: Dict[str, Any],
    t4_res: Dict[str, Any],
    t5_res: Dict[str, Any],
    t6_res: Dict[str, Any],
    t7_res: Dict[str, Any],
    mn_t8: Dict[str, Any],
    mn_a3: Dict[str, Any],
    t9_res: Dict[str, Any],
    t10_res: Dict[str, Any],
    bench_df: pd.DataFrame,
    elapsed: float,
) -> str:
    sections: List[str] = []
    sections.append("# Complete Replication Report: *Term Sheets or Term Loans? How Valuations Shape Financing of Venture-Backed Firms*")
    sections.append("**Authors:** Tereza Tykvova, Giang Nguyen, and Hannah Nguyen (2026)  ")
    sections.append(f"**Data Mode:** {data_mode_note}  ")
    sections.append(
        f"**Validation Summary:** {int(bench_df['Sign_Match'].sum())}/{len(bench_df)} ({100.0 * bench_df['Sign_Match'].mean():.1f}%) "
        f"key parameters match published signs across Tables 2–10 and Appendix Table A.3 (runtime: {elapsed:.1f}s).\n"
    )
    sections.append(format_section_diagnostics_markdown(section_diag))

    # Table A.2
    sections.append("## Table A.2: Sample Construction Waterfall\n")
    sections.append(_df_to_gfm_markdown(table_a2))

    # Table 1 Panel A & B
    sections.append("\n## Table 1: Summary Statistics")
    sections.append("### Panel A. Overall Sample\n")
    pa_lines = ["| Variable | Count | Mean | SD | P25 | P50 | P75 | P95 | Paper Mean | Paper SD |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in panel_a.iterrows():
        pa_lines.append(
            f"| *{r['Variable']}* | {int(r['Count']):,} | {r['Mean']:.3f} | {r['SD']:.3f} | {r['P25']:.3f} | "
            f"{r['P50']:.3f} | {r['P75']:.3f} | {r['P95']:.3f} | {r['Paper_Mean']:.3f} | {r['Paper_SD']:.3f} |"
        )
    sections.append("\n".join(pa_lines))

    sections.append("\n### Panel B. Year-by-Year Distribution (1996–2023)\n")
    pb_lines = ["| Year | Observations | Debt round | Debt ratio |", "|---|---:|---:|---:|"]
    for _, r in panel_b.iterrows():
        pb_lines.append(f"| {r['Year']} | {int(r['Observations']):,} | {r['Debt round']:.4f} | {r['Debt ratio']:.4f} |")
    sections.append("\n".join(pb_lines))

    # Table 2
    sections.append("\n## Table 2: Industry Valuation and the Use of Debt Financing\n")
    sections.append(format_multicolumn_markdown(
        models=[
            ("(1) Debt round", t2_res["Table2_Col1_DebtRound_NoControls"]),
            ("(2) Debt round", t2_res["Table2_Col2_DebtRound_Controls"]),
            ("(3) Debt ratio", t2_res["Table2_Col3_DebtRatio_NoControls"]),
            ("(4) Debt ratio", t2_res["Table2_Col4_DebtRatio_Controls"]),
            ("Fn.1 Probit (1)", t2_res["Table2_Footnote1_Col1_Probit_NoControls"]),
            ("Fn.1 Probit (2)", t2_res["Table2_Footnote1_Col2_Probit_Controls"]),
        ],
        row_vars=[
            ("valuation_sales_multiple", "Valuation sales multiple"),
            ("log_total_equity_raised", "Log(Total equity raised)"),
            ("firm_age_ge_5", "Firm age >= 5"),
            ("generating_revenue", "Generating revenue"),
        ],
        extra_footer=[("Quarter-Year FE", ["Yes"] * 6), ("Industry FE", ["Yes"] * 6)],
    ))

    # Table 3
    if iv_res:
        sections.append("\n## Table 3: Instrumented Regressions (2SLS — Mutual Fund Forced Sales)\n")
        t3_models = [
            ("(1) 1st Stage", iv_res["Table3_Col1_FirstStage_SalesNumber"]),
            ("(2) 2SLS Debt round", iv_res["Table3_Col2_SecondStage_DebtRound_SalesNumber"]),
            ("(3) 2SLS Debt ratio", iv_res["Table3_Col3_SecondStage_DebtRatio_SalesNumber"]),
        ]
        f_row = [f"{iv_res['First_Stage_F_stat']:.2f}", "", ""]
        if "Table3_Col4_FirstStage_LogSalesVolume" in iv_res:
            t3_models.extend([
                ("(4) 1st Stage", iv_res["Table3_Col4_FirstStage_LogSalesVolume"]),
                ("(5) 2SLS Debt round", iv_res["Table3_Col5_SecondStage_DebtRound_LogSalesVolume"]),
                ("(6) 2SLS Debt ratio", iv_res["Table3_Col6_SecondStage_DebtRatio_LogSalesVolume"]),
            ])
            f_row.extend([f"{iv_res['First_Stage_Inst2_F_stat']:.2f}", "", ""])
        sections.append(format_multicolumn_markdown(
            models=t3_models,
            row_vars=[
                ("avg_mf_sales_number", "Average MF sales number"),
                ("log_avg_mf_sales_volume", "Log(Average MF sales volume)"),
                ("valuation_sales_multiple", "Valuation sales multiple"),
                ("log_total_equity_raised", "Log(Total equity raised)"),
                ("firm_age_ge_5", "Firm age >= 5"),
                ("generating_revenue", "Generating revenue"),
            ],
            extra_footer=[
                ("Year FE", ["Yes"] * len(t3_models)),
                ("SIC4 Industry FE", ["Yes"] * len(t3_models)),
                ("First-stage F-statistic", f_row),
            ],
        ))
        if "lagged_iv_robustness" in iv_res and iv_res["lagged_iv_robustness"]:
            sections.append("\n### Table 3B: Zero-Lookahead Strictly Lagged 2SLS Robustness (Prior-Year $t-1$ & Prior-Quarter $q-1$)\n")
            lag_rows_md = [
                "| Lagged IV Specification | Instrument | Fixed Effects | $N$ | 1st Stage Slope | 1st Stage $F$ | 2SLS Debt Round | 2SLS Debt Ratio |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
            for ltag, lsd in iv_res["lagged_iv_robustness"].items():
                icol = lsd["instrument_col"]
                fs_m = lsd["first_stage"]
                ssr_m = lsd["second_stage_debt_round"]
                ssq_m = lsd["second_stage_debt_ratio"]
                lag_rows_md.append(
                    f"| `{ltag}` | `{icol}` | `{', '.join(lsd['fe_vars'])}` | {int(ssr_m.nobs):,} | "
                    f"{fs_m.params[icol]:.4f}{_stars(fs_m.pvalues[icol])} | {lsd['first_stage_f']:.2f} | "
                    f"{ssr_m.params['valuation_sales_multiple']:.4f}{_stars(ssr_m.pvalues['valuation_sales_multiple'])} | "
                    f"{ssq_m.params['valuation_sales_multiple']:.4f}{_stars(ssq_m.pvalues['valuation_sales_multiple'])} |"
                )
            sections.append("\n".join(lag_rows_md))

    # Table 4
    sections.append("\n## Table 4: Firms' Bargaining Power and the Valuation–Debt Financing Relation\n")
    sections.append(format_multicolumn_markdown(
        models=[
            ("(1) Debt round", t4_res["Table4_Col1_DebtRound_EquityInteraction"]),
            ("(2) Debt round", t4_res["Table4_Col2_DebtRound_AgeInteraction"]),
            ("(3) Debt round", t4_res["Table4_Col3_DebtRound_RevenueInteraction"]),
            ("(4) Debt ratio", t4_res["Table4_Col4_DebtRatio_EquityInteraction"]),
            ("(5) Debt ratio", t4_res["Table4_Col5_DebtRatio_AgeInteraction"]),
            ("(6) Debt ratio", t4_res["Table4_Col6_DebtRatio_RevenueInteraction"]),
        ],
        row_vars=[
            ("valuation_sales_multiple", "Valuation sales multiple"),
            ("valuation_sales_multiple:log_total_equity_raised", "... x Log(Total equity raised)"),
            ("valuation_sales_multiple:firm_age_ge_5", "... x Firm age >= 5"),
            ("valuation_sales_multiple:generating_revenue", "... x Generating revenue"),
            ("log_total_equity_raised", "Log(Total equity raised)"),
            ("firm_age_ge_5", "Firm age >= 5"),
            ("generating_revenue", "Generating revenue"),
        ],
        extra_footer=[("Quarter-Year FE", ["Yes"] * 6), ("Industry FE", ["Yes"] * 6)],
    ))

    # Table 5
    if t5_res:
        sections.append("\n## Table 5: Founder Characteristics and the Valuation–Debt Financing Relation\n")
        sections.append(format_multicolumn_markdown(
            models=[
                ("(1) Round", t5_res["Table5_Col1_DebtRound_NumFounders"]),
                ("(2) Round", t5_res["Table5_Col2_DebtRound_PhD"]),
                ("(3) Round", t5_res["Table5_Col3_DebtRound_MBA"]),
                ("(4) Round", t5_res["Table5_Col4_DebtRound_WorkExp"]),
                ("(5) Ratio", t5_res["Table5_Col5_DebtRatio_NumFounders"]),
                ("(6) Ratio", t5_res["Table5_Col6_DebtRatio_PhD"]),
                ("(7) Ratio", t5_res["Table5_Col7_DebtRatio_MBA"]),
                ("(8) Ratio", t5_res["Table5_Col8_DebtRatio_WorkExp"]),
            ],
            row_vars=[
                ("valuation_sales_multiple", "Valuation sales multiple"),
                ("valuation_sales_multiple:log_num_founders", "... x Log(Number of founders)"),
                ("valuation_sales_multiple:phd_founder", "... x PhD founder dummy"),
                ("valuation_sales_multiple:mba_founder", "... x MBA founder dummy"),
                ("valuation_sales_multiple:log_founder_work_exp", "... x Log(Founder's work experience)"),
                ("log_num_founders", "Log(Number of founders)"),
                ("phd_founder", "PhD founder dummy"),
                ("mba_founder", "MBA founder dummy"),
                ("log_founder_work_exp", "Log(Founder's work experience)"),
            ],
            extra_footer=[("Control variables", ["Yes"] * 8), ("Quarter-Year FE", ["Yes"] * 8), ("Industry FE", ["Yes"] * 8)],
        ))

    # Table 6
    if t6_res:
        sections.append("\n## Table 6: VC Capital Supply and the Valuation–Debt Financing Relation")
        sections.append("### Panel A. VC Capital Supply Proxies\n")
        sections.append(format_multicolumn_markdown(
            models=[
                ("(1) Round", t6_res["Table6A_Col1_DebtRound_Commitments"]),
                ("(2) Round", t6_res["Table6A_Col2_DebtRound_FundRaised"]),
                ("(3) Round", t6_res["Table6A_Col3_DebtRound_NumFunds"]),
                ("(4) Round", t6_res["Table6A_Col4_DebtRound_DryPowder"]),
                ("(5) Ratio", t6_res["Table6A_Col5_DebtRatio_Commitments"]),
                ("(6) Ratio", t6_res["Table6A_Col6_DebtRatio_FundRaised"]),
                ("(7) Ratio", t6_res["Table6A_Col7_DebtRatio_NumFunds"]),
                ("(8) Ratio", t6_res["Table6A_Col8_DebtRatio_DryPowder"]),
            ],
            row_vars=[
                ("valuation_sales_multiple", "Valuation sales multiple"),
                ("valuation_sales_multiple:log_total_vc_commitments", "... x Log(Total VC commitments)"),
                ("valuation_sales_multiple:log_us_vc_fund_raised", "... x Log(U.S. VC fund raised)"),
                ("valuation_sales_multiple:log_num_vc_funds", "... x Log(Number of VC funds)"),
                ("valuation_sales_multiple:log_vc_dry_powder", "... x Log(VC dry powder)"),
                ("log_total_equity_raised", "Log(Total equity raised)"),
                ("firm_age_ge_5", "Firm age >= 5"),
                ("generating_revenue", "Generating revenue"),
            ],
            extra_footer=[("Quarter-Year FE", ["Yes"] * 8), ("Industry FE", ["Yes"] * 8)],
        ))
        sections.append("\n### Panel B. Regulatory Shifts Affecting VC Capital Supply\n")
        sections.append(format_multicolumn_markdown(
            models=[
                ("(1) Debt round", t6_res["Table6B_Col1_DebtRound_PPA"]),
                ("(2) Debt round", t6_res["Table6B_Col2_DebtRound_Volcker401k"]),
                ("(3) Debt ratio", t6_res["Table6B_Col3_DebtRatio_PPA"]),
                ("(4) Debt ratio", t6_res["Table6B_Col4_DebtRatio_Volcker401k"]),
            ],
            row_vars=[
                ("valuation_sales_multiple", "Valuation sales multiple"),
                ("valuation_sales_multiple:pension_protection_act", "... x Pension Protection Act"),
                ("valuation_sales_multiple:volcker_401k", "... x Volcker Rule & 401(k)"),
                ("log_total_equity_raised", "Log(Total equity raised)"),
                ("firm_age_ge_5", "Firm age >= 5"),
                ("generating_revenue", "Generating revenue"),
            ],
            extra_footer=[("Quarter-Year FE", ["Yes"] * 4), ("Industry FE", ["Yes"] * 4)],
        ))

    # Table 7
    sections.append("\n## Table 7: VC Control and the Valuation–Debt Financing Relation\n")
    sections.append(format_multicolumn_markdown(
        models=[
            ("(1) Debt round", t7_res["Table7_Col1_PeriodRegimes_DebtRound"]),
            ("(2) Debt ratio", t7_res["Table7_Col2_PeriodRegimes_DebtRatio"]),
            ("(3) Debt round", t7_res["Table7_Col3_VCOwnership_DebtRound"]),
            ("(4) Debt ratio", t7_res["Table7_Col4_VCOwnership_DebtRatio"]),
        ],
        row_vars=[
            ("valuation_sales_multiple", "Valuation sales multiple"),
            ("valuation_sales_multiple:period_1996_2005", "... x 1996-2005 period"),
            ("valuation_sales_multiple:period_2006_2015", "... x 2006-2015 period"),
            ("valuation_sales_multiple:vc_ownership", "... x VC ownership"),
            ("vc_ownership", "VC ownership"),
            ("log_total_equity_raised", "Log(Total equity raised)"),
            ("firm_age_ge_5", "Firm age >= 5"),
            ("generating_revenue", "Generating revenue"),
        ],
        extra_footer=[("Quarter-Year FE", ["Yes"] * 4), ("Industry FE", ["Yes"] * 4)],
    ))

    # Table 8 & Table A.3
    mn_rows = [
        ("valuation_sales_multiple", "Valuation sales multiple"),
        ("log_total_equity_raised", "Log(Total equity raised)"),
        ("firm_age_ge_5", "Firm age >= 5"),
        ("generating_revenue", "Generating revenue"),
    ]
    sections.append("\n## Table 8: Multinomial Probit Regression of Firms' Financing Decisions\n")
    sections.append(_format_mprobit_markdown(mn_t8, mn_rows))

    sections.append("\n## Appendix Table A.3: Multinomial Probit Sensitivity to Hybrid Classification")
    sections.append("### Panel A. Hybrid Deals Classified as Debt Deals\n")
    sections.append(_format_mprobit_markdown(mn_a3["PanelA_HybridAsDebt"], mn_rows))
    sections.append("\n### Panel B. Hybrid Deals Classified as Equity Deals\n")
    sections.append(_format_mprobit_markdown(mn_a3["PanelB_HybridAsEquity"], mn_rows))

    # Table 9
    if t9_res:
        sections.append("\n## Table 9: Industry Valuation and Venture Debt Credit Spread\n")
        sections.append(format_multicolumn_markdown(
            models=[
                ("(1) Log(Spread)", t9_res["Table9_Col1_SimpleSpread"]),
                ("(2) Log(Spread)", t9_res["Table9_Col2_FullSpread"]),
            ],
            row_vars=[
                ("valuation_sales_multiple", "Valuation sales multiple"),
                ("log_debt_size", "Log(Debt size)"),
                ("syndicated", "Syndicated"),
                ("firm_age_ge_5", "Firm age >= 5"),
                ("log_maturity", "Log(Maturity)"),
            ],
            extra_footer=[
                ("Quarter-Year FE", ["Yes", "Yes"]),
                ("Business status FE", ["Yes", "Yes"]),
                ("Industry FE", ["Yes", "Yes"]),
                ("Spread reference FE", ["Yes", "Yes"]),
                ("Security FE", ["Yes", "Yes"]),
                ("Rate FE", ["Yes", "Yes"]),
            ],
        ))

    # Table 10
    sections.append("\n## Table 10: Robustness Tests")
    sections.append("### Panel A. Alternative Proxy: Value Sales Multiple (All Deals)\n")
    sections.append(format_multicolumn_markdown(
        models=[
            ("(1) Debt round", t10_res["PanelA_Col1_DebtRound_NoControls"]),
            ("(2) Debt round", t10_res["PanelA_Col2_DebtRound_Controls"]),
            ("(3) Debt ratio", t10_res["PanelA_Col3_DebtRatio_NoControls"]),
            ("(4) Debt ratio", t10_res["PanelA_Col4_DebtRatio_Controls"]),
        ],
        row_vars=[("value_sales_multiple_all", "Value sales multiple (all)")],
        extra_footer=[("Control variables", ["No", "Yes", "No", "Yes"]), ("Quarter-Year FE", ["Yes"] * 4), ("Industry FE", ["Yes"] * 4)],
    ))
    sections.append("\n### Panel B. Alternative Proxy: Enterprise Value Sales Multiples\n")
    if not section_diag.get("section_4_5_robustness", {}).get("enterprise_value_available", True):
        sections.append(
            "> **Data Availability Flag:** `Enterprise Value` was absent or empty in the input exports; "
            "Panel B specifications below use the `Value sales multiple (all)` fallback proxy and are flagged as unavailable for distinct EV/Sales inference.\n"
        )
    sections.append(format_multicolumn_markdown(
        models=[
            ("(1) Debt round", t10_res["PanelB_Col1_DebtRound_NoControls"]),
            ("(2) Debt round", t10_res["PanelB_Col2_DebtRound_Controls"]),
            ("(3) Debt ratio", t10_res["PanelB_Col3_DebtRatio_NoControls"]),
            ("(4) Debt ratio", t10_res["PanelB_Col4_DebtRatio_Controls"]),
        ],
        row_vars=[("enterprise_value_sales_multiple", "Enterprise value sales multiples")],
        extra_footer=[("Control variables", ["No", "Yes", "No", "Yes"]), ("Quarter-Year FE", ["Yes"] * 4), ("Industry FE", ["Yes"] * 4)],
    ))
    sections.append("\n### Panel C. Further Firm-Level Controls\n")
    sections.append(format_multicolumn_markdown(
        models=[
            ("(1) Debt round", t10_res["PanelC_Col1_DebtRound_LogRevenue"]),
            ("(2) Debt round", t10_res["PanelC_Col2_DebtRound_LogPriorVal"]),
            ("(3) Debt ratio", t10_res["PanelC_Col3_DebtRatio_LogRevenue"]),
            ("(4) Debt ratio", t10_res["PanelC_Col4_DebtRatio_LogPriorVal"]),
        ],
        row_vars=[
            ("valuation_sales_multiple", "Valuation sales multiple"),
            ("log_revenue", "Log(Revenue)"),
            ("log_prior_valuation", "Log(Prior valuation)"),
        ],
        extra_footer=[("Control variables", ["Yes"] * 4), ("Quarter-Year FE", ["Yes"] * 4), ("Industry FE", ["Yes"] * 4)],
    ))
    sections.append("\n### Panel D. Sample Excluding Observations in Year 2020\n")
    sections.append(format_multicolumn_markdown(
        models=[
            ("(1) Debt round", t10_res["PanelD_Col1_DebtRound_NoControls"]),
            ("(2) Debt round", t10_res["PanelD_Col2_DebtRound_Controls"]),
            ("(3) Debt ratio", t10_res["PanelD_Col3_DebtRatio_NoControls"]),
            ("(4) Debt ratio", t10_res["PanelD_Col4_DebtRatio_Controls"]),
        ],
        row_vars=[("valuation_sales_multiple", "Valuation sales multiple")],
        extra_footer=[("Control variables", ["No", "Yes", "No", "Yes"]), ("Quarter-Year FE", ["Yes"] * 4), ("Industry FE", ["Yes"] * 4)],
    ))

    return "\n\n".join(sections) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Replicate and extend Tykvova, Nguyen, & Nguyen (2026).")
    ap.add_argument("--mode", choices=["replicate", "scenario"], default="replicate", help="Execution mode: immutable paper baseline ('replicate') or custom counterfactual ('scenario')")
    ap.add_argument("--n-obs", type=int, default=DEFAULT_N_OBS, help="Synthetic sample size (default: 129,965)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for synthetic generator")
    ap.add_argument("--causal-beta", type=float, default=-0.0175, help="True structural valuation slope on debt propensity (scenario mode)")
    ap.add_argument("--target-ols-slope", type=float, default=-0.00285, help="Pre-clip OLS valuation slope (scenario mode)")
    ap.add_argument("--ppp-2020-q2-rate", type=float, default=0.676, help="2020 Q2 CARES Act PPP debt surge rate (scenario mode)")
    ap.add_argument("--founder-gamma", type=float, default=0.62, help="Modern-regime founder Nash bargaining weight gamma in (0, 1)")
    ap.add_argument("--vc-entry-sensitivity", type=float, default=0.0231, help="Prior-year seed VC stake moderation slope")
    ap.add_argument("--warrant-coverage", type=float, default=0.12, help="Venture debt equity-warrant coverage ratio in [0, 0.50]")
    ap.add_argument("--asset-volatility", type=float, default=0.55, help="Merton borrower enterprise volatility sigma_A > 0")
    ap.add_argument("--runway-quarters", type=float, default=4.0, help="Non-dilutive venture-debt bridge runway horizon tau (quarters)")
    ap.add_argument("--multiple-volatility", type=float, default=2.40, help="Bachelier sector valuation-multiple volatility sigma_V > 0")
    ap.add_argument("--risk-free-rate", type=float, default=0.042, help="Annualized risk-free benchmark rate")
    ap.add_argument("--force-pdf-fallback", action="store_true", help="Force pure-Python Matplotlib PdfPages build even if TeX is installed")
    ap.add_argument("--skip-pdf", action="store_true", help="Skip PDF report compilation for fast exploratory sweeps")
    ap.add_argument("--output-dir", type=str, default=None, help="Output directory (default: results/)")
    ap.add_argument("--deals", type=str, default=None, help="Path to real PitchBook deals CSV/XLSX")
    ap.add_argument("--exits", type=str, default=None, help="Path to real PitchBook IPO/M&A exits CSV/XLSX")
    ap.add_argument("--companies", type=str, default=None, help="Optional companies CSV/XLSX")
    ap.add_argument("--founders", type=str, default=None, help="Optional Crunchbase/PitchBook founders CSV/XLSX")
    ap.add_argument("--vc-supply", type=str, default=None, help="Optional annual VC supply CSV")
    ap.add_argument("--mfflow", type=str, default=None, help="Optional WRDS MFFlow CSV")
    ap.add_argument("--iv-timing", choices=["annual", "lag1y", "lag1q", "quarterly"], default="annual", help="Primary IV timing for empirical MFFlow ('annual' paper baseline, 'lag1y' prior-year, 'lag1q' strictly lagged quarter)")
    ap.add_argument("--sic-xwalk", type=str, default=None, help="Optional SIC-to-PitchBook sector crosswalk CSV")
    ap.add_argument("--loans", type=str, default=None, help="Optional facility-level loans CSV/XLSX for Table 9")
    return ap


def parse_args(argv: Optional[List[str]] = None):
    return build_arg_parser().parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    cfg = VCReplicationConfig(
        mode=args.mode,
        n_obs=args.n_obs,
        seed=args.seed,
        causal_beta=args.causal_beta,
        target_ols_slope=args.target_ols_slope,
        ppp_2020_q2_rate=args.ppp_2020_q2_rate,
        founder_bargaining_gamma=args.founder_gamma,
        vc_entry_sensitivity=args.vc_entry_sensitivity,
        warrant_coverage=args.warrant_coverage,
        asset_volatility=args.asset_volatility,
        runway_quarters=args.runway_quarters,
        multiple_volatility=args.multiple_volatility,
        risk_free_rate=args.risk_free_rate,
        force_pdf_fallback=bool(args.force_pdf_fallback),
        skip_pdf=bool(args.skip_pdf),
    ).validate(allow_subsample_in_replicate=True)
    return run_pipeline(
        n_obs=cfg.n_obs,
        seed=cfg.seed,
        deals_path=args.deals,
        exits_path=args.exits,
        companies_path=args.companies,
        founders_path=args.founders,
        vc_supply_path=args.vc_supply,
        mfflow_path=args.mfflow,
        sic_xwalk_path=args.sic_xwalk,
        loans_path=args.loans,
        output_dir=args.output_dir,
        config=cfg,
        iv_timing=args.iv_timing,
    )


if __name__ == "__main__":
    main()
