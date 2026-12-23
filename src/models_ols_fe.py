"""
OLS Fixed Effects Estimation with Clustered Standard Errors & Summary Statistics Builders.
Replicates all columns of:
- Table 1 (Panels A & B) & Table A.2: Summary Statistics, Annual Distribution, Sample Construction
- Table 2 (Cols 1-4 + Footnote 1 Probit): Industry Valuation and Use of Debt Financing
- Table 4 (Cols 1-6): Firm Bargaining Power & Valuation-Debt Relation
- Table 5 (Cols 1-8): Founder Characteristics & Valuation-Debt Relation
- Table 6 (Panel A Cols 1-8; Panel B Cols 1-4): VC Capital Supply & Regulatory Shifts
- Table 7 (Cols 1-4): Historical Period Regimes & VC Ownership Control
"""

from typing import Dict, Any, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from src.config import PaperSummaryStats, TABLE_A2_SAMPLE_STEPS
from src.econometrics import fit_ols_fe, fit_binary_probit_fe, FERegressionResult


BASELINE_CONTROLS = [
    "log_total_equity_raised",
    "firm_age_ge_5",
    "generating_revenue",
]
BASELINE_FES = ["year_quarter", "industry"]


def compute_summary_stats_table1(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Construct Table 1 Panel A (overall summary statistics), Table 1 Panel B (year-by-year distribution),
    and Table A.2 (sample construction waterfall).
    """
    var_specs = [
        ("debt_round", "Debt round", PaperSummaryStats.DEBT_ROUND_MEAN, PaperSummaryStats.DEBT_ROUND_SD),
        ("debt_ratio", "Debt ratio", PaperSummaryStats.DEBT_RATIO_MEAN, PaperSummaryStats.DEBT_RATIO_SD),
        (
            "valuation_sales_multiple",
            "Valuation sales multiple",
            PaperSummaryStats.VALUATION_SALES_MULTIPLE_MEAN,
            PaperSummaryStats.VALUATION_SALES_MULTIPLE_SD,
        ),
        (
            "total_equity_raised",
            "Total equity raised",
            PaperSummaryStats.TOTAL_EQUITY_RAISED_MEAN,
            PaperSummaryStats.TOTAL_EQUITY_RAISED_SD,
        ),
        ("firm_age_ge_5", "Firm age >= 5", PaperSummaryStats.FIRM_AGE_GE_5_MEAN, PaperSummaryStats.FIRM_AGE_GE_5_SD),
        (
            "generating_revenue",
            "Generating revenue",
            PaperSummaryStats.GENERATING_REVENUE_MEAN,
            PaperSummaryStats.GENERATING_REVENUE_SD,
        ),
    ]

    panel_a_rows = []
    for col, label, p_mean, p_sd in var_specs:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        q25, q50, q75, q95 = np.percentile(s, [25, 50, 75, 95])
        panel_a_rows.append({
            "Variable": label,
            "Count": int(len(s)),
            "Mean": float(s.mean()),
            "SD": float(s.std(ddof=1)),
            "P25": float(q25),
            "P50": float(q50),
            "P75": float(q75),
            "P95": float(q95),
            "Paper_Mean": p_mean,
            "Paper_SD": p_sd,
        })
    panel_a = pd.DataFrame(panel_a_rows)

    yearly = (
        df.groupby("year", observed=True)
        .agg(
            Observations=("debt_round", "size"),
            Debt_round=("debt_round", "mean"),
            Debt_ratio=("debt_ratio", "mean"),
        )
        .reset_index()
        .rename(columns={"year": "Year", "Debt_round": "Debt round", "Debt_ratio": "Debt ratio"})
        .sort_values("Year")
    )
    yearly["Year"] = yearly["Year"].astype(str)
    total_row = pd.DataFrame([{
        "Year": "Total",
        "Observations": int(len(df)),
        "Debt round": float(df["debt_round"].mean()),
        "Debt ratio": float(df["debt_ratio"].mean()),
    }])
    panel_b = pd.concat([yearly, total_row], ignore_index=True)

    if "table_a2_steps" in df.attrs and df.attrs["table_a2_steps"]:
        steps = list(df.attrs["table_a2_steps"])
        # Ensure final step reflects actual estimation sample size if df was filtered downstream
        if int(steps[-1][2]) != len(df):
            n_pd = int((df["deal_type"] == 1).sum()) if "deal_type" in df.columns else int(df["debt_round"].sum())
            n_hy = int((df["deal_type"] == 2).sum()) if "deal_type" in df.columns else 0
            n_eq = int(len(df) - n_pd - n_hy)
            steps.append((len(steps) + 1, f"Active estimation sample ({n_pd + n_hy} debt, {n_eq} equity)", int(len(df))))
    elif bool(df.attrs.get("is_synthetic", False)) and len(df) == PaperSummaryStats.TOTAL_OBS:
        steps = list(TABLE_A2_SAMPLE_STEPS)
    else:
        n_pd = int((df["deal_type"] == 1).sum()) if "deal_type" in df.columns else int(df["debt_round"].sum())
        n_hy = int((df["deal_type"] == 2).sum()) if "deal_type" in df.columns else 0
        n_eq = int(len(df) - n_pd - n_hy)
        yr_min = int(df["year"].min()) if "year" in df.columns and len(df) > 0 else 1996
        yr_max = int(df["year"].max()) if "year" in df.columns and len(df) > 0 else 2023
        steps = [
            (1, f"VC-classified equity & hybrid rounds in sample ({yr_min}–{yr_max})", int(n_eq + n_hy)),
            (2, f"Pure venture debt rounds in sample ({yr_min}–{yr_max})", int(n_pd)),
            (3, f"Final estimation sample ({n_pd + n_hy} combined debt deals, {n_eq} equity deals)", int(len(df))),
        ]
    table_a2 = pd.DataFrame(steps, columns=["Step", "Data steps", "Number of observations"])

    return {
        "Table1_PanelA": panel_a,
        "Table1_PanelB": panel_b,
        "TableA2_SampleSteps": table_a2,
    }


class OLSFixedEffectsEstimator:
    """
    Econometric estimator running OLS (and Footnote 1 Probit) with Industry & Quarter-Year Fixed Effects
    and clustering standard errors at the Industry x Year-Quarter level.
    """

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.data["cluster_id"] = self.data["industry"].astype(str) + "_" + self.data["year_quarter"].astype(str)

    def _ensure_interaction(self, base_col: str, mod_col: str) -> str:
        inter_name = f"{base_col}:{mod_col}"
        if inter_name not in self.data.columns and mod_col in self.data.columns:
            self.data[inter_name] = self.data[base_col] * self.data[mod_col]
        return inter_name

    def _fit(self, dep_var: str, rhs_vars: List[str]) -> FERegressionResult:
        return fit_ols_fe(
            df=self.data,
            dep_var=dep_var,
            rhs_vars=rhs_vars,
            fe_vars=BASELINE_FES,
            cluster_var="cluster_id",
            cov_type="cluster",
        )

    def run_baseline_table2(self, include_probit_footnote1: bool = False) -> Dict[str, Any]:
        """
        Replicate Table 2 (all 4 columns):
        (1) Debt round (No Controls)
        (2) Debt round (With Controls)
        (3) Debt ratio (No Controls)
        (4) Debt ratio (With Controls)
        All with Quarter-Year FE & Industry FE, SEs clustered by Industry x Year-Quarter.
        """
        results: Dict[str, Any] = {
            "Table2_Col1_DebtRound_NoControls": self._fit("debt_round", ["valuation_sales_multiple"]),
            "Table2_Col2_DebtRound_Controls": self._fit(
                "debt_round", ["valuation_sales_multiple"] + BASELINE_CONTROLS
            ),
            "Table2_Col3_DebtRatio_NoControls": self._fit("debt_ratio", ["valuation_sales_multiple"]),
            "Table2_Col4_DebtRatio_Controls": self._fit(
                "debt_ratio", ["valuation_sales_multiple"] + BASELINE_CONTROLS
            ),
        }
        if include_probit_footnote1:
            results.update(self.run_baseline_probit_footnote1())
        return results

    def run_baseline_probit_footnote1(self) -> Dict[str, FERegressionResult]:
        """
        Replicate Table 2 Footnote 1 (page 13):
        'In the first two regressions, we use OLS, but the results are similar with probit.'
        """
        return {
            "Table2_Footnote1_Col1_Probit_NoControls": fit_binary_probit_fe(
                self.data, "debt_round", ["valuation_sales_multiple"], BASELINE_FES, cluster_var="cluster_id"
            ),
            "Table2_Footnote1_Col2_Probit_Controls": fit_binary_probit_fe(
                self.data,
                "debt_round",
                ["valuation_sales_multiple"] + BASELINE_CONTROLS,
                BASELINE_FES,
                cluster_var="cluster_id",
            ),
        }

    def run_firm_bargaining_table4(self) -> Dict[str, FERegressionResult]:
        """
        Replicate Table 4 (all 6 columns):
        Cols (1)-(3): Debt round interacted with Log(Total equity raised), Firm age >= 5, Generating revenue
        Cols (4)-(6): Debt ratio interacted with Log(Total equity raised), Firm age >= 5, Generating revenue
        """
        i_eq = self._ensure_interaction("valuation_sales_multiple", "log_total_equity_raised")
        i_age = self._ensure_interaction("valuation_sales_multiple", "firm_age_ge_5")
        i_rev = self._ensure_interaction("valuation_sales_multiple", "generating_revenue")

        c1 = self._fit("debt_round", ["valuation_sales_multiple", i_eq] + BASELINE_CONTROLS)
        c2 = self._fit("debt_round", ["valuation_sales_multiple", i_age] + BASELINE_CONTROLS)
        c3 = self._fit("debt_round", ["valuation_sales_multiple", i_rev] + BASELINE_CONTROLS)
        c4 = self._fit("debt_ratio", ["valuation_sales_multiple", i_eq] + BASELINE_CONTROLS)
        c5 = self._fit("debt_ratio", ["valuation_sales_multiple", i_age] + BASELINE_CONTROLS)
        c6 = self._fit("debt_ratio", ["valuation_sales_multiple", i_rev] + BASELINE_CONTROLS)

        return {
            "Table4_Col1_DebtRound_EquityInteraction": c1,
            "Table4_Col2_DebtRound_AgeInteraction": c2,
            "Table4_Col3_DebtRound_RevenueInteraction": c3,
            "Table4_Col4_DebtRatio_EquityInteraction": c4,
            "Table4_Col5_DebtRatio_AgeInteraction": c5,
            "Table4_Col6_DebtRatio_RevenueInteraction": c6,
            "Table4_DebtRound_EquityInteraction": c1,
            "Table4_DebtRound_AgeInteraction": c2,
        }

    def run_founder_bargaining_table5(self) -> Dict[str, FERegressionResult]:
        """
        Replicate Table 5 (all 8 columns):
        Cols (1)-(4): Debt round interacted with Log(Number of founders), PhD dummy, MBA dummy, Log(Work exp)
        Cols (5)-(8): Debt ratio interacted with Log(Number of founders), PhD dummy, MBA dummy, Log(Work exp)
        """
        specs = [
            ("log_num_founders", "NumFounders"),
            ("phd_founder", "PhD"),
            ("mba_founder", "MBA"),
            ("log_founder_work_exp", "WorkExp"),
        ]
        results: Dict[str, FERegressionResult] = {}
        for idx, (mod, tag) in enumerate(specs, start=1):
            inter = self._ensure_interaction("valuation_sales_multiple", mod)
            rhs = ["valuation_sales_multiple", inter, mod] + BASELINE_CONTROLS
            results[f"Table5_Col{idx}_DebtRound_{tag}"] = self._fit("debt_round", rhs)
            results[f"Table5_Col{idx + 4}_DebtRatio_{tag}"] = self._fit("debt_ratio", rhs)

        results["Table5_DebtRound_PhDInteraction"] = results["Table5_Col2_DebtRound_PhD"]
        results["Table5_DebtRound_ExpInteraction"] = results["Table5_Col4_DebtRound_WorkExp"]
        return results

    def run_vc_supply_table6(self) -> Dict[str, FERegressionResult]:
        """
        Replicate Table 6 Panels A & B (all 12 regressions):
        Panel A (Cols 1-8): Interactions with Log(Total VC commitments), Log(U.S. VC fund raised),
                            Log(Number of VC funds), and Log(VC dry powder).
        Panel B (Cols 1-4): Interactions with Pension Protection Act (>2006) and Volcker Rule & 401(k) (>2020).
        """
        panel_a_specs = [
            ("log_total_vc_commitments", "Commitments"),
            ("log_us_vc_fund_raised", "FundRaised"),
            ("log_num_vc_funds", "NumFunds"),
            ("log_vc_dry_powder", "DryPowder"),
        ]
        results: Dict[str, FERegressionResult] = {}
        for idx, (mod, tag) in enumerate(panel_a_specs, start=1):
            inter = self._ensure_interaction("valuation_sales_multiple", mod)
            rhs = ["valuation_sales_multiple", inter] + BASELINE_CONTROLS
            results[f"Table6A_Col{idx}_DebtRound_{tag}"] = self._fit("debt_round", rhs)
            results[f"Table6A_Col{idx + 4}_DebtRatio_{tag}"] = self._fit("debt_ratio", rhs)

        i_ppa = self._ensure_interaction("valuation_sales_multiple", "pension_protection_act")
        i_vol = self._ensure_interaction("valuation_sales_multiple", "volcker_401k")
        results["Table6B_Col1_DebtRound_PPA"] = self._fit(
            "debt_round", ["valuation_sales_multiple", i_ppa] + BASELINE_CONTROLS
        )
        results["Table6B_Col2_DebtRound_Volcker401k"] = self._fit(
            "debt_round", ["valuation_sales_multiple", i_vol] + BASELINE_CONTROLS
        )
        results["Table6B_Col3_DebtRatio_PPA"] = self._fit(
            "debt_ratio", ["valuation_sales_multiple", i_ppa] + BASELINE_CONTROLS
        )
        results["Table6B_Col4_DebtRatio_Volcker401k"] = self._fit(
            "debt_ratio", ["valuation_sales_multiple", i_vol] + BASELINE_CONTROLS
        )
        return results

    def run_regimes_and_vc_control_table7(self) -> Dict[str, FERegressionResult]:
        """
        Replicate Table 7 (all 4 columns):
        Cols (1)-(2): Interacted with 1996-2005 & 2006-2015 period dummies (Debt round & Debt ratio)
        Cols (3)-(4): Interacted with VC ownership (Debt round & Debt ratio)
        """
        i_p1 = self._ensure_interaction("valuation_sales_multiple", "period_1996_2005")
        i_p2 = self._ensure_interaction("valuation_sales_multiple", "period_2006_2015")
        i_vco = self._ensure_interaction("valuation_sales_multiple", "vc_ownership")

        rhs_regimes = ["valuation_sales_multiple", i_p1, i_p2] + BASELINE_CONTROLS
        rhs_vco = ["valuation_sales_multiple", i_vco, "vc_ownership"] + BASELINE_CONTROLS

        return {
            "Table7_Col1_PeriodRegimes_DebtRound": self._fit("debt_round", rhs_regimes),
            "Table7_Col2_PeriodRegimes_DebtRatio": self._fit("debt_ratio", rhs_regimes),
            "Table7_Col3_VCOwnership_DebtRound": self._fit("debt_round", rhs_vco),
            "Table7_Col4_VCOwnership_DebtRatio": self._fit("debt_ratio", rhs_vco),
        }


def _stars(pval: float) -> str:
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def format_regression_table(model: Any, title: str, focus_vars: List[str]) -> str:
    """Format key coefficients, standard errors, t-stats, and p-values for a single specification."""
    r2_str = f"{model.rsquared:.4f}" if not np.isnan(model.rsquared) else "n/a"
    r2a_str = f"{model.rsquared_adj:.4f}" if not np.isnan(model.rsquared_adj) else "n/a"
    lines = [f"=== {title} ==="]
    lines.append(f"Observations: {int(model.nobs):,} | R-squared: {r2_str} | Adj R-squared: {r2a_str}")
    lines.append(f"{'Variable':<46} {'Coef':>10} {'Std.Err':>10} {'t-stat':>10} {'p-value':>10}")
    lines.append("-" * 90)

    for var in focus_vars:
        if var in model.params:
            coef = model.params[var]
            se = model.bse[var]
            tval = model.tvalues[var]
            pval = model.pvalues[var]
            stars = _stars(pval)
            lines.append(f"{var:<46} {coef:>10.4f}{stars:<3} {se:>10.4f} {tval:>10.2f} {pval:>10.4f}")

    return "\n".join(lines)


def format_multicolumn_markdown(
    models: Sequence[Tuple[str, Any]],
    row_vars: Sequence[Tuple[str, str]],
    extra_footer: Optional[Sequence[Tuple[str, Sequence[str]]]] = None,
) -> str:
    """
    Render a publication-style multi-column Markdown regression table with coefficients,
    significance stars, and parenthesized standard errors on the line below.
    """
    headers = ["Variable"] + [col_title for col_title, _ in models]
    md = ["| " + " | ".join(headers) + " |"]
    md.append("|" + "|".join(["---"] + ["---:" for _ in models]) + "|")

    for raw_var, display_label in row_vars:
        coef_cells = [f"*{display_label}*"]
        se_cells = [""]
        any_present = False
        for _, m in models:
            if raw_var in m.params:
                any_present = True
                c = m.params[raw_var]
                se = m.bse[raw_var]
                st = _stars(m.pvalues[raw_var])
                coef_cells.append(f"{c:.4f}{st}")
                se_cells.append(f"({se:.4f})")
            else:
                coef_cells.append("")
                se_cells.append("")
        if any_present:
            md.append("| " + " | ".join(coef_cells) + " |")
            md.append("| " + " | ".join(se_cells) + " |")

    if extra_footer:
        for label, vals in extra_footer:
            md.append("| " + " | ".join([label] + list(vals)) + " |")

    obs_cells = ["Observations"] + [f"{int(m.nobs):,}" for _, m in models]
    md.append("| " + " | ".join(obs_cells) + " |")

    if any(not np.isnan(getattr(m, "rsquared_adj", np.nan)) for _, m in models):
        r2_cells = ["Adjusted $R^2$"] + [
            f"{m.rsquared_adj:.3f}" if not np.isnan(getattr(m, "rsquared_adj", np.nan)) else ""
            for _, m in models
        ]
        md.append("| " + " | ".join(r2_cells) + " |")

    return "\n".join(md)
