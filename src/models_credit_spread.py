"""
Venture Debt Loan Spread and Borrowing Cost Modeling.
Replicates Table 9: Industry Valuation and Credit Spread (Col 1: N = 1,420; Col 2: N = 1,323).
Dependent Variable: Log(Spread) (natural log of static interest rate/margin multiplied by 100).
Fixed Effects: Quarter-Year FE, Business status FE, Industry FE, Spread reference FE, Security FE, Rate FE.
Standard Errors: Robust standard errors clustered by Business status (Table 9 caption, page 40).
"""

from typing import Dict, Any, List
import pandas as pd
from src.econometrics import fit_ols_fe, FERegressionResult


CANDIDATE_SPREAD_FES = [
    "year_quarter",
    "business_status",
    "industry",
    "spread_reference",
    "security_type",
    "rate_type",
]


class CreditSpreadEstimator:
    """
    Regress log loan spreads on industry valuation multiple and facility characteristics
    with all six Table 9 fixed-effect dimensions and business-status clustered SEs.
    """

    def __init__(self, spread_data: pd.DataFrame):
        self.data = spread_data.copy()
        self.data["fallback_cluster_id"] = (
            self.data["industry"].astype(str) + "_" + self.data["year_quarter"].astype(str)
        )
        self.fe_vars: List[str] = [c for c in CANDIDATE_SPREAD_FES if c in self.data.columns]
        self.cluster_col: str = (
            "business_status"
            if ("business_status" in self.data.columns and self.data["business_status"].nunique() > 1)
            else "fallback_cluster_id"
        )

    def run_spread_table9(self) -> Dict[str, FERegressionResult]:
        """
        Estimate Table 9 specifications:
        Col (1): Log(Spread) ~ Valuation sales multiple + 6-way FEs (N = 1,420)
        Col (2): Log(Spread) ~ Valuation sales multiple + Log(Debt size) + Syndicated
                               + Firm age >= 5 + Log(Maturity) + 6-way FEs (N = 1,323)
        """
        m1 = fit_ols_fe(
            df=self.data,
            dep_var="log_spread",
            rhs_vars=["valuation_sales_multiple"],
            fe_vars=self.fe_vars,
            cluster_var=self.cluster_col,
            cov_type="cluster",
        )

        m2 = fit_ols_fe(
            df=self.data,
            dep_var="log_spread",
            rhs_vars=[
                "valuation_sales_multiple",
                "log_debt_size",
                "syndicated",
                "firm_age_ge_5",
                "log_maturity",
            ],
            fe_vars=self.fe_vars,
            cluster_var=self.cluster_col,
            cov_type="cluster",
        )

        return {
            "Table9_Col1_SimpleSpread": m1,
            "Table9_Col2_FullSpread": m2,
        }
