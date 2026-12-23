"""
Instrumental Variables (2SLS) Estimation.
Replicates all 6 columns of Table 3:
Isolating non-fundamental price pressure using Mutual Fund Forced Sales (Liu & Tian 2022 / Edmans et al. 2012).
Instruments (aggregated at SIC4 x Year level, with Year FE + SIC4 Industry FE):
  - Cols (1)-(3): Average MF sales number (Frequency of fire-sale events)
  - Cols (4)-(6): Log(Average MF sales volume) (Volume intensity of fire-sale pressure)
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from src.econometrics import fit_iv_2sls_fe


BASELINE_CONTROLS = [
    "log_total_equity_raised",
    "firm_age_ge_5",
    "generating_revenue",
]


def corrected_2sls_cluster_se(fit, data, hat_col, actual_col, groups):
    """
    Backward-compatible helper computing cluster-robust SE for manual two-step 2SLS:
    residuals use the ACTUAL regressor, scores use the fitted regressor.
    """
    Xh = pd.DataFrame(fit.model.exog, columns=fit.model.exog_names)
    Xa = Xh.copy()
    Xa[hat_col] = data[actual_col].values
    e = fit.model.endog - Xa.values @ fit.params.values
    bread = np.linalg.pinv(Xh.values.T @ Xh.values)
    S = pd.DataFrame(Xh.values * e[:, None]).groupby(np.asarray(groups)).sum().values
    G, (n, k) = S.shape[0], Xh.shape
    V = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1)) * bread @ (S.T @ S) @ bread
    i = list(fit.params.index).index(hat_col)
    return float(np.sqrt(V[i, i]))


class IV2SLSEstimator:
    """
    Two-Stage Least Squares (2SLS) with Year Fixed Effects and SIC4 Industry Fixed Effects
    matching Table 3 of Tykvova, Nguyen, & Nguyen (2026).
    """

    def __init__(self, data: pd.DataFrame, cov_type: str = "HC1"):
        self.data = data.copy()
        self.cov_type = cov_type
        self.ind_fe_col = "sic4" if "sic4" in self.data.columns else "industry"
        self.data["cluster_id"] = (
            self.data[self.ind_fe_col].astype(str) + "_" + self.data["year"].astype(str)
        )

    def run_iv_table3(self) -> Dict[str, Any]:
        """
        Execute all 6 columns of Table 3:
          Col (1): First Stage - Valuation sales multiple on Average MF sales number
          Col (2): Second Stage - Debt round (instrumented by Average MF sales number)
          Col (3): Second Stage - Debt ratio (instrumented by Average MF sales number)
          Col (4): First Stage - Valuation sales multiple on Log(Average MF sales volume)
          Col (5): Second Stage - Debt round (instrumented by Log(Average MF sales volume))
          Col (6): Second Stage - Debt ratio (instrumented by Log(Average MF sales volume))
        All specifications include firm controls, Year FE, and SIC4 Industry FE.
        """
        fe_cols = ["year", self.ind_fe_col]
        cluster_col = "cluster_id" if self.cov_type == "cluster" else None

        # --- Instrument 1: Average MF sales number (Cols 1-3) ---
        fs1, ss1_round = fit_iv_2sls_fe(
            df=self.data,
            dep_var="debt_round",
            endog_var="valuation_sales_multiple",
            instrument_vars=["avg_mf_sales_number"],
            exog_vars=BASELINE_CONTROLS,
            fe_vars=fe_cols,
            cluster_var=cluster_col,
            cov_type=self.cov_type,
        )
        _, ss1_ratio = fit_iv_2sls_fe(
            df=self.data,
            dep_var="debt_ratio",
            endog_var="valuation_sales_multiple",
            instrument_vars=["avg_mf_sales_number"],
            exog_vars=BASELINE_CONTROLS,
            fe_vars=fe_cols,
            cluster_var=cluster_col,
            cov_type=self.cov_type,
        )

        results: Dict[str, Any] = {
            "Table3_Col1_FirstStage_SalesNumber": fs1,
            "Table3_Col2_SecondStage_DebtRound_SalesNumber": ss1_round,
            "Table3_Col3_SecondStage_DebtRatio_SalesNumber": ss1_ratio,
            # Backward-compatible keys
            "First_Stage_Inst1": fs1,
            "First_Stage_F_stat": float(fs1.first_stage_f),
            "First_Stage_p_val": float(fs1.first_stage_p),
            "Second_Stage_DebtRound_Inst1": ss1_round,
            "Second_Stage_DebtRatio_Inst1": ss1_ratio,
            "Second_Stage_DebtRound_Inst1_corrected_se": float(ss1_round.bse["valuation_sales_multiple"]),
            "Second_Stage_DebtRatio_Inst1_corrected_se": float(ss1_ratio.bse["valuation_sales_multiple"]),
        }

        # --- Instrument 2: Log(Average MF sales volume) (Cols 4-6) ---
        if "log_avg_mf_sales_volume" in self.data.columns and self.data["log_avg_mf_sales_volume"].notna().any():
            fs2, ss2_round = fit_iv_2sls_fe(
                df=self.data,
                dep_var="debt_round",
                endog_var="valuation_sales_multiple",
                instrument_vars=["log_avg_mf_sales_volume"],
                exog_vars=BASELINE_CONTROLS,
                fe_vars=fe_cols,
                cluster_var=cluster_col,
                cov_type=self.cov_type,
            )
            _, ss2_ratio = fit_iv_2sls_fe(
                df=self.data,
                dep_var="debt_ratio",
                endog_var="valuation_sales_multiple",
                instrument_vars=["log_avg_mf_sales_volume"],
                exog_vars=BASELINE_CONTROLS,
                fe_vars=fe_cols,
                cluster_var=cluster_col,
                cov_type=self.cov_type,
            )
            results.update({
                "Table3_Col4_FirstStage_LogSalesVolume": fs2,
                "Table3_Col5_SecondStage_DebtRound_LogSalesVolume": ss2_round,
                "Table3_Col6_SecondStage_DebtRatio_LogSalesVolume": ss2_ratio,
                "First_Stage_Inst2": fs2,
                "First_Stage_Inst2_F_stat": float(fs2.first_stage_f),
                "First_Stage_Inst2_p_val": float(fs2.first_stage_p),
                "Second_Stage_DebtRound_Inst2": ss2_round,
                "Second_Stage_DebtRatio_Inst2": ss2_ratio,
            })

        lagged_rob = self.run_lagged_iv_robustness()
        if lagged_rob:
            results["lagged_iv_robustness"] = lagged_rob

        return results

    def run_lagged_iv_robustness(self) -> Dict[str, Any]:
        """
        Independent zero-lookahead 2SLS robustness checks complementing the annual Table 3 baseline:
          1. Prior-Year Lagged IV (`avg_mf_sales_number_lag1y`, `log_avg_mf_sales_volume_lag1y` from year t-1)
             with Year FE + SIC4 Industry FE.
          2. Strictly Lagged Quarterly IV (`avg_mf_sales_number_lag1q`, `log_avg_mf_sales_volume_lag1q` from quarter q-1)
             with Quarter-Year FE (if available, else Year FE) + SIC4 Industry FE.
        """
        rob: Dict[str, Any] = {}
        cluster_col = "cluster_id" if self.cov_type == "cluster" else None

        specs = [
            ("Lag1Y_SalesNumber", "avg_mf_sales_number_lag1y", ["year", self.ind_fe_col]),
            ("Lag1Y_LogSalesVolume", "log_avg_mf_sales_volume_lag1y", ["year", self.ind_fe_col]),
            (
                "Lag1Q_SalesNumber",
                "avg_mf_sales_number_lag1q",
                ["year_quarter" if "year_quarter" in self.data.columns else "year", self.ind_fe_col],
            ),
            (
                "Lag1Q_LogSalesVolume",
                "log_avg_mf_sales_volume_lag1q",
                ["year_quarter" if "year_quarter" in self.data.columns else "year", self.ind_fe_col],
            ),
        ]

        for tag, inst_col, fe_cols in specs:
            if inst_col not in self.data.columns:
                continue
            valid = self.data[inst_col].dropna()
            if len(valid) < 25 or valid.nunique() < 2:
                continue
            try:
                fs, ss_round = fit_iv_2sls_fe(
                    df=self.data,
                    dep_var="debt_round",
                    endog_var="valuation_sales_multiple",
                    instrument_vars=[inst_col],
                    exog_vars=BASELINE_CONTROLS,
                    fe_vars=fe_cols,
                    cluster_var=cluster_col,
                    cov_type=self.cov_type,
                )
                _, ss_ratio = fit_iv_2sls_fe(
                    df=self.data,
                    dep_var="debt_ratio",
                    endog_var="valuation_sales_multiple",
                    instrument_vars=[inst_col],
                    exog_vars=BASELINE_CONTROLS,
                    fe_vars=fe_cols,
                    cluster_var=cluster_col,
                    cov_type=self.cov_type,
                )
                rob[tag] = {
                    "instrument_col": inst_col,
                    "fe_vars": fe_cols,
                    "first_stage": fs,
                    "second_stage_debt_round": ss_round,
                    "second_stage_debt_ratio": ss_ratio,
                    "first_stage_f": float(fs.first_stage_f),
                }
            except Exception:
                continue
        return rob
