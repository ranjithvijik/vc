"""
Robustness Checks and Sensitivity Suite.
Replicates all 16 regressions across Panels A, B, C, and D of Table 10 (pages 41-42):
- Panel A (Cols 1-4): Alternative industry valuation measure: Value sales multiple (all deals)
- Panel B (Cols 1-4): Alternative industry valuation measure: Enterprise value sales multiples
- Panel C (Cols 1-4): Further controls — Log(Revenue) (Cols 1 & 3, N = 14,490) and
                      Log(Prior valuation) (Cols 2 & 4, N = 46,301) estimated separately
- Panel D (Cols 1-4): Sample excluding observations in year 2020 (N = 117,304)
"""

from typing import Dict
import pandas as pd
from src.econometrics import fit_ols_fe, FERegressionResult


BASELINE_CONTROLS = [
    "log_total_equity_raised",
    "firm_age_ge_5",
    "generating_revenue",
]
BASELINE_FES = ["year_quarter", "industry"]


class RobustnessSuite:
    """Full 16-column Table 10 robustness estimation suite."""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        if "enterprise_value_available" in data.attrs:
            self.ev_available = bool(data.attrs["enterprise_value_available"])
        elif "enterprise_value_available" in data.columns:
            self.ev_available = bool(pd.Series(data["enterprise_value_available"]).any())
        else:
            self.ev_available = True
        self.data["cluster_id"] = self.data["industry"].astype(str) + "_" + self.data["year_quarter"].astype(str)

    def _fit(self, df_sub: pd.DataFrame, dep_var: str, rhs_vars: list) -> FERegressionResult:
        return fit_ols_fe(
            df=df_sub,
            dep_var=dep_var,
            rhs_vars=rhs_vars,
            fe_vars=BASELINE_FES,
            cluster_var="cluster_id",
            cov_type="cluster",
        )

    def run_all_robustness_table10(self) -> Dict[str, FERegressionResult]:
        results: Dict[str, FERegressionResult] = {}

        # Panel A: Alternative industry valuation measure — Value sales multiple (all)
        v_all = "value_sales_multiple_all"
        results["PanelA_Col1_DebtRound_NoControls"] = self._fit(self.data, "debt_round", [v_all])
        results["PanelA_Col2_DebtRound_Controls"] = self._fit(self.data, "debt_round", [v_all] + BASELINE_CONTROLS)
        results["PanelA_Col3_DebtRatio_NoControls"] = self._fit(self.data, "debt_ratio", [v_all])
        results["PanelA_Col4_DebtRatio_Controls"] = self._fit(self.data, "debt_ratio", [v_all] + BASELINE_CONTROLS)

        # Panel B: Alternative industry valuation measure — Enterprise value sales multiples
        v_ev = "enterprise_value_sales_multiple"
        pb_keys = [
            ("PanelB_Col1_DebtRound_NoControls", "debt_round", [v_ev]),
            ("PanelB_Col2_DebtRound_Controls", "debt_round", [v_ev] + BASELINE_CONTROLS),
            ("PanelB_Col3_DebtRatio_NoControls", "debt_ratio", [v_ev]),
            ("PanelB_Col4_DebtRatio_Controls", "debt_ratio", [v_ev] + BASELINE_CONTROLS),
        ]
        for k, dep, rhs in pb_keys:
            res_ev = self._fit(self.data, dep, rhs)
            res_ev.enterprise_value_available = self.ev_available
            if not self.ev_available:
                res_ev.unavailable_warning = (
                    "Enterprise Value column absent/empty in input dataset; Panel B reflects Value/Sales fallback proxy."
                )
            results[k] = res_ev

        # Panel C: Further firm-level controls estimated separately (matching Table 10 Panel C Cols 1-4)
        v_base = "valuation_sales_multiple"
        results["PanelC_Col1_DebtRound_LogRevenue"] = self._fit(
            self.data, "debt_round", [v_base, "log_revenue"] + BASELINE_CONTROLS
        )
        results["PanelC_Col2_DebtRound_LogPriorVal"] = self._fit(
            self.data, "debt_round", [v_base, "log_prior_valuation"] + BASELINE_CONTROLS
        )
        results["PanelC_Col3_DebtRatio_LogRevenue"] = self._fit(
            self.data, "debt_ratio", [v_base, "log_revenue"] + BASELINE_CONTROLS
        )
        results["PanelC_Col4_DebtRatio_LogPriorVal"] = self._fit(
            self.data, "debt_ratio", [v_base, "log_prior_valuation"] + BASELINE_CONTROLS
        )

        # Panel D: Exclude year 2020 observations (COVID-19 financing surge)
        data_no_2020 = self.data[self.data["year"] != 2020]
        results["PanelD_Col1_DebtRound_NoControls"] = self._fit(data_no_2020, "debt_round", [v_base])
        results["PanelD_Col2_DebtRound_Controls"] = self._fit(
            data_no_2020, "debt_round", [v_base] + BASELINE_CONTROLS
        )
        results["PanelD_Col3_DebtRatio_NoControls"] = self._fit(data_no_2020, "debt_ratio", [v_base])
        results["PanelD_Col4_DebtRatio_Controls"] = self._fit(
            data_no_2020, "debt_ratio", [v_base] + BASELINE_CONTROLS
        )

        return results
