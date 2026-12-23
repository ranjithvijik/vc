"""
Configuration parameters, validation helpers, variable specifications, and
published empirical benchmarks matching Tykvova, Nguyen, and Nguyen (2026):
'Term Sheets or Term Loans? How Valuations Shape Financing of Venture-Backed Firms'
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from typing import Any, Dict, Optional, Tuple


class ValidationError(ValueError):
    """Explicit validation exception immune to ``python3 -O`` stripping."""


def require(condition: bool, message: str) -> None:
    """Unconditional runtime check that never disappears under ``python3 -O``."""
    if not condition:
        raise ValidationError(message)


# Exact year-by-year distribution from Table 1 Panel B (page 31)
# Format: year -> (observations, debt_round_mean, debt_ratio_mean)
TABLE_1_PANEL_B_YEARLY: Dict[int, Tuple[int, float, float]] = {
    1996: (24, 0.0000, 0.0000),
    1997: (89, 0.0112, 0.0014),
    1998: (264, 0.0152, 0.0080),
    1999: (544, 0.0313, 0.0252),
    2000: (1693, 0.0254, 0.0196),
    2001: (860, 0.0442, 0.0301),
    2002: (785, 0.0650, 0.0510),
    2003: (242, 0.0579, 0.0530),
    2004: (1866, 0.0788, 0.0609),
    2005: (2341, 0.0961, 0.0795),
    2006: (2457, 0.0867, 0.0706),
    2007: (3272, 0.0926, 0.0778),
    2008: (3422, 0.0999, 0.0844),
    2009: (1159, 0.1001, 0.0834),
    2010: (3640, 0.0989, 0.0883),
    2011: (4208, 0.0891, 0.0751),
    2012: (4843, 0.1039, 0.0887),
    2013: (6011, 0.0942, 0.0766),
    2014: (7053, 0.1073, 0.0851),
    2015: (7413, 0.1105, 0.0851),
    2016: (7194, 0.1166, 0.0883),
    2017: (8004, 0.1032, 0.0773),
    2018: (8920, 0.1187, 0.0879),
    2019: (9606, 0.1326, 0.0977),
    2020: (12661, 0.3786, 0.3469),
    2021: (13623, 0.1357, 0.0926),
    2022: (12419, 0.1327, 0.0986),
    2023: (5352, 0.1433, 0.1218),
}


# Table A.2 Sample construction waterfall counts (page 26)
TABLE_A2_SAMPLE_STEPS: Tuple[Tuple[int, str, int], ...] = (
    (1, "All VC-classified equity deals (10,386 hybrid; 148,377 pure equity; founded >= 1995)", 158_763),
    (2, "All debt deals to borrowers founded in 1995 or later", 68_557),
    (3, "Combine equity, hybrid, and debt deals collected above", 227_320),
    (4, "Restrict to VC-backed startups", 171_444),
    (5, "Keep financing rounds between 1996 and 2023", 163_758),
    (6, "Drop missing information (9,492 pure debt; 112,017 pure equity; 8,456 hybrid)", 129_965),
    (7, "Combine pure debt and hybrid into 17,948 debt deals vs 112,017 equity deals", 129_965),
)


@dataclass(frozen=True)
class PaperSummaryStats:
    """Benchmark summary statistics from Table 1 Panel A & Section 3 (N = 129,965)."""
    TOTAL_OBS: int = 129_965
    PURE_DEBT_OBS: int = 9_492
    HYBRID_OBS: int = 8_456
    PURE_EQUITY_OBS: int = 112_017
    COMBINED_DEBT_OBS: int = 17_948

    DEBT_ROUND_MEAN: float = 0.138
    DEBT_ROUND_EXACT_MEAN: float = 0.1381
    DEBT_ROUND_SD: float = 0.345
    DEBT_ROUND_P25: float = 0.000
    DEBT_ROUND_P50: float = 0.000
    DEBT_ROUND_P75: float = 0.000
    DEBT_ROUND_P95: float = 1.000

    DEBT_RATIO_MEAN: float = 0.112
    DEBT_RATIO_EXACT_MEAN: float = 0.1116
    DEBT_RATIO_SD: float = 0.305
    DEBT_RATIO_P25: float = 0.000
    DEBT_RATIO_P50: float = 0.000
    DEBT_RATIO_P75: float = 0.000
    DEBT_RATIO_P95: float = 1.000

    VALUATION_SALES_MULTIPLE_MEAN: float = 4.828
    VALUATION_SALES_MULTIPLE_SD: float = 3.759
    VALUATION_SALES_MULTIPLE_P25: float = 2.213
    VALUATION_SALES_MULTIPLE_P50: float = 3.729
    VALUATION_SALES_MULTIPLE_P75: float = 5.883
    VALUATION_SALES_MULTIPLE_P95: float = 12.570

    TOTAL_EQUITY_RAISED_MEAN: float = 5.952
    TOTAL_EQUITY_RAISED_SD: float = 15.130
    TOTAL_EQUITY_RAISED_P25: float = 0.000
    TOTAL_EQUITY_RAISED_P50: float = 0.600
    TOTAL_EQUITY_RAISED_P75: float = 5.000
    TOTAL_EQUITY_RAISED_P95: float = 28.300

    FIRM_AGE_GE_5_MEAN: float = 0.422
    FIRM_AGE_GE_5_SD: float = 0.494
    FIRM_AGE_GE_5_P25: float = 0.000
    FIRM_AGE_GE_5_P50: float = 0.000
    FIRM_AGE_GE_5_P75: float = 1.000
    FIRM_AGE_GE_5_P95: float = 1.000

    GENERATING_REVENUE_MEAN: float = 0.738
    GENERATING_REVENUE_SD: float = 0.440
    GENERATING_REVENUE_P25: float = 0.000
    GENERATING_REVENUE_P50: float = 1.000
    GENERATING_REVENUE_P75: float = 1.000
    GENERATING_REVENUE_P95: float = 1.000

    # Subsample observation counts across paper tables
    TABLE_5_FOUNDER_MAIN_OBS: int = 38_145
    TABLE_5_FOUNDER_EXP_OBS: int = 16_868
    TABLE_6_NVCA_OBS: int = 125_464
    TABLE_6_DRY_POWDER_OBS: int = 129_044
    TABLE_8_MULTINOMIAL_OBS: int = 129_588
    TABLE_9_SPREAD_COL1_OBS: int = 1_420
    TABLE_9_SPREAD_COL2_OBS: int = 1_323
    TABLE_10C_REVENUE_OBS: int = 14_490
    TABLE_10C_PRIOR_VAL_OBS: int = 46_301
    TABLE_10D_NO_2020_OBS: int = 117_304


@dataclass(frozen=True)
class PaperCoefficients:
    """Published regression point estimates across Tables 2-10 and Table A.3."""
    # Table 2: Baseline OLS (Columns 1-4)
    TABLE_2_COL1_DEBT_ROUND_VALUATION: float = -0.0015
    TABLE_2_DEBT_ROUND_VALUATION: float = -0.0013
    TABLE_2_DEBT_ROUND_LOG_EQUITY: float = 0.0188
    TABLE_2_DEBT_ROUND_AGE_GE_5: float = 0.0696
    TABLE_2_DEBT_ROUND_GEN_REV: float = 0.0034

    TABLE_2_COL3_DEBT_RATIO_VALUATION: float = -0.0012
    TABLE_2_DEBT_RATIO_VALUATION: float = -0.0010
    TABLE_2_DEBT_RATIO_LOG_EQUITY: float = 0.0139
    TABLE_2_DEBT_RATIO_AGE_GE_5: float = 0.0683
    TABLE_2_DEBT_RATIO_GEN_REV: float = 0.0009

    # Table 3: IV 2SLS (Cols 1-3: Average MF sales number; Cols 4-6: Log Average MF sales volume)
    TABLE_3_FIRST_STAGE_COEF: float = -0.1468
    TABLE_3_FIRST_STAGE_F: float = 717.71
    TABLE_3_SECOND_STAGE_DEBT_ROUND: float = -0.0111
    TABLE_3_SECOND_STAGE_DEBT_RATIO: float = -0.0123

    TABLE_3_VOL_FIRST_STAGE_COEF: float = -0.5177
    TABLE_3_VOL_FIRST_STAGE_F: float = 129.29
    TABLE_3_VOL_SECOND_STAGE_DEBT_ROUND: float = -0.0228
    TABLE_3_VOL_SECOND_STAGE_DEBT_RATIO: float = -0.0192

    # Table 4: Firm bargaining power interactions
    TABLE_4_LOG_EQUITY_INTERACTION_ROUND: float = -0.0011
    TABLE_4_AGE_GE_5_INTERACTION_ROUND: float = -0.0006
    TABLE_4_GEN_REV_INTERACTION_ROUND: float = 0.0020
    TABLE_4_LOG_EQUITY_INTERACTION_RATIO: float = -0.0011
    TABLE_4_AGE_GE_5_INTERACTION_RATIO: float = -0.0009
    TABLE_4_GEN_REV_INTERACTION_RATIO: float = 0.0017

    # Table 5: Founder characteristics interactions
    TABLE_5_LOG_FOUNDERS_INTERACTION_ROUND: float = -0.0028
    TABLE_5_PHD_INTERACTION_ROUND: float = -0.0020
    TABLE_5_MBA_INTERACTION_ROUND: float = -0.0037
    TABLE_5_LOG_EXP_INTERACTION_ROUND: float = -0.0031
    TABLE_5_LOG_FOUNDERS_INTERACTION_RATIO: float = -0.0035
    TABLE_5_PHD_INTERACTION_RATIO: float = -0.0029
    TABLE_5_MBA_INTERACTION_RATIO: float = -0.0032
    TABLE_5_LOG_EXP_INTERACTION_RATIO: float = -0.0021

    # Table 6 Panel A: VC capital supply interactions
    TABLE_6A_COMMITMENTS_INTERACTION_ROUND: float = -0.0009
    TABLE_6A_FUND_RAISED_INTERACTION_ROUND: float = -0.0019
    TABLE_6A_NUM_FUNDS_INTERACTION_ROUND: float = -0.0020
    TABLE_6A_DRY_POWDER_INTERACTION_ROUND: float = -0.0027
    TABLE_6A_COMMITMENTS_INTERACTION_RATIO: float = -0.0011
    TABLE_6A_FUND_RAISED_INTERACTION_RATIO: float = -0.0016
    TABLE_6A_NUM_FUNDS_INTERACTION_RATIO: float = -0.0018
    TABLE_6A_DRY_POWDER_INTERACTION_RATIO: float = -0.0023

    # Table 6 Panel B: Regulatory shift interactions
    TABLE_6B_PPA_INTERACTION_ROUND: float = -0.0030
    TABLE_6B_VOLCKER_INTERACTION_ROUND: float = -0.0018
    TABLE_6B_PPA_INTERACTION_RATIO: float = -0.0029
    TABLE_6B_VOLCKER_INTERACTION_RATIO: float = -0.0012

    # Table 7: Period regimes and VC ownership interaction
    TABLE_7_MODERN_BASE_ROUND: float = -0.0020
    TABLE_7_PERIOD_1996_2005_INTERACTION: float = 0.0039
    TABLE_7_PERIOD_2006_2015_INTERACTION: float = 0.0025
    TABLE_7_MODERN_BASE_RATIO: float = -0.0017
    TABLE_7_PERIOD_1996_2005_INTERACTION_RATIO: float = 0.0037
    TABLE_7_PERIOD_2006_2015_INTERACTION_RATIO: float = 0.0026

    TABLE_7_VALUATION_BASE: float = -0.0078
    TABLE_7_VC_OWNERSHIP_INTERACTION: float = 0.0231
    TABLE_7_VC_OWNERSHIP_MAIN_ROUND: float = -0.2831
    TABLE_7_VALUATION_BASE_RATIO: float = -0.0073
    TABLE_7_VC_OWNERSHIP_INTERACTION_RATIO: float = 0.0228
    TABLE_7_VC_OWNERSHIP_MAIN_RATIO: float = -0.1424

    # Table 8: Multinomial Probit (Base = Equity & New investor)
    TABLE_8_PURE_DEBT_VALUATION: float = -0.0163
    TABLE_8_HYBRID_VALUATION: float = -0.0086
    TABLE_8_INSIDER_EQUITY_VALUATION: float = -0.0071

    # Table A.3: Multinomial Probit sensitivity to hybrid deal classification
    TABLE_A3_PANELA_DEBT_VALUATION: float = -0.0121
    TABLE_A3_PANELA_INSIDER_VALUATION: float = -0.0070
    TABLE_A3_PANELB_DEBT_VALUATION: float = -0.0160
    TABLE_A3_PANELB_INSIDER_VALUATION: float = -0.0071

    # Table 9: Loan Spread
    TABLE_9_LOG_SPREAD_VALUATION: float = -0.0086
    TABLE_9_COL2_VALUATION: float = -0.0059
    TABLE_9_COL2_LOG_DEBT_SIZE: float = 0.0072
    TABLE_9_COL2_SYNDICATED: float = -0.1771
    TABLE_9_COL2_AGE_GE_5: float = 0.0214
    TABLE_9_COL2_LOG_MATURITY: float = -0.1244

    # Table 10: Robustness checks (with controls: Cols 2 & 4; Panel C Cols 1-4)
    TABLE_10A_COL1_ROUND_NO_CTRL: float = -0.0022
    TABLE_10A_COL2_ROUND_CTRL: float = -0.0019
    TABLE_10A_COL3_RATIO_NO_CTRL: float = -0.0022
    TABLE_10A_COL4_RATIO_CTRL: float = -0.0020

    TABLE_10B_COL1_ROUND_NO_CTRL: float = -0.0071
    TABLE_10B_COL2_ROUND_CTRL: float = -0.0060
    TABLE_10B_COL3_RATIO_NO_CTRL: float = -0.0058
    TABLE_10B_COL4_RATIO_CTRL: float = -0.0049

    TABLE_10C_COL1_VALUATION: float = -0.0046
    TABLE_10C_COL1_LOG_REV: float = 0.0257
    TABLE_10C_COL2_VALUATION: float = -0.0025
    TABLE_10C_COL2_LOG_PRIOR_VAL: float = 0.0235
    TABLE_10C_COL3_VALUATION: float = -0.0039
    TABLE_10C_COL3_LOG_REV: float = 0.0213
    TABLE_10C_COL4_VALUATION: float = -0.0017
    TABLE_10C_COL4_LOG_PRIOR_VAL: float = 0.0217

    TABLE_10D_COL1_ROUND_NO_CTRL: float = -0.0020
    TABLE_10D_COL2_ROUND_CTRL: float = -0.0018
    TABLE_10D_COL3_RATIO_NO_CTRL: float = -0.0015
    TABLE_10D_COL4_RATIO_CTRL: float = -0.0014


CONFIG_ENV_VAR = "VC_REPLICATION_CONFIG_JSON"


@dataclass(frozen=True)
class VCReplicationConfig:
    """
    Master configuration separating immutable paper replication (``mode='replicate'``)
    from custom counterfactual exploration (``mode='scenario'``).
    """
    mode: str = "replicate"
    n_obs: int = PaperSummaryStats.TOTAL_OBS
    seed: int = 42

    # Structural & DGP calibration parameters
    causal_beta: float = -0.0175
    target_ols_slope: float = -0.00285
    ppp_2020_q2_rate: float = 0.676

    # Formalized Theoretical Extension parameters (Propositions E1-E4)
    founder_bargaining_gamma: float = 0.62
    vc_entry_sensitivity: float = 0.0231
    warrant_coverage: float = 0.12
    asset_volatility: float = 0.55
    runway_quarters: float = 4.0
    multiple_volatility: float = 2.40
    risk_free_rate: float = 0.042

    # Build flags
    force_pdf_fallback: bool = False
    skip_pdf: bool = False

    def validate(self, allow_subsample_in_replicate: bool = True) -> "VCReplicationConfig":
        require(
            self.mode in ("replicate", "scenario"),
            f"mode must be 'replicate' or 'scenario', got {self.mode!r}.",
        )
        require(isinstance(self.n_obs, int) and self.n_obs >= 2_500, f"n_obs must be >= 2500, got {self.n_obs}.")
        require(isinstance(self.seed, int) and 0 <= self.seed <= (2**63 - 1), f"seed out of bounds: {self.seed}.")

        numeric_fields = [
            ("causal_beta", self.causal_beta),
            ("target_ols_slope", self.target_ols_slope),
            ("ppp_2020_q2_rate", self.ppp_2020_q2_rate),
            ("founder_bargaining_gamma", self.founder_bargaining_gamma),
            ("vc_entry_sensitivity", self.vc_entry_sensitivity),
            ("warrant_coverage", self.warrant_coverage),
            ("asset_volatility", self.asset_volatility),
            ("runway_quarters", self.runway_quarters),
            ("multiple_volatility", self.multiple_volatility),
            ("risk_free_rate", self.risk_free_rate),
        ]
        for name, val in numeric_fields:
            require(math.isfinite(float(val)), f"Parameter {name} must be finite, got {val!r}.")

        require(-0.20 <= self.causal_beta < 0.0, f"causal_beta must lie in [-0.20, 0), got {self.causal_beta}.")
        require(
            self.causal_beta <= self.target_ols_slope <= 0.05,
            f"target_ols_slope ({self.target_ols_slope}) must satisfy causal_beta <= target_ols_slope <= 0.05.",
        )
        require(0.05 <= self.ppp_2020_q2_rate <= 0.95, f"ppp_2020_q2_rate must be in [0.05, 0.95], got {self.ppp_2020_q2_rate}.")
        require(0.0 < self.founder_bargaining_gamma < 1.0, f"founder_bargaining_gamma must be in (0, 1), got {self.founder_bargaining_gamma}.")
        require(0.001 <= self.vc_entry_sensitivity <= 0.25, f"vc_entry_sensitivity must be in [0.001, 0.25], got {self.vc_entry_sensitivity}.")
        require(0.0 <= self.warrant_coverage <= 0.50, f"warrant_coverage must be in [0, 0.50], got {self.warrant_coverage}.")
        require(0.05 <= self.asset_volatility <= 2.50, f"asset_volatility must be in [0.05, 2.50], got {self.asset_volatility}.")
        require(0.25 <= self.runway_quarters <= 16.0, f"runway_quarters must be in [0.25, 16.0], got {self.runway_quarters}.")
        require(0.10 <= self.multiple_volatility <= 15.0, f"multiple_volatility must be in [0.10, 15.0], got {self.multiple_volatility}.")
        require(0.0 <= self.risk_free_rate <= 0.25, f"risk_free_rate must be in [0, 0.25], got {self.risk_free_rate}.")

        if self.mode == "replicate":
            baseline = VCReplicationConfig()
            locked_fields = [
                "causal_beta",
                "target_ols_slope",
                "ppp_2020_q2_rate",
                "founder_bargaining_gamma",
                "vc_entry_sensitivity",
                "warrant_coverage",
                "asset_volatility",
                "runway_quarters",
                "multiple_volatility",
                "risk_free_rate",
            ]
            if not allow_subsample_in_replicate:
                locked_fields.extend(["n_obs", "seed"])
            diffs = [
                f"{k}={getattr(self, k)!r} (baseline {getattr(baseline, k)!r})"
                for k in locked_fields
                if getattr(self, k) != getattr(baseline, k)
            ]
            require(
                len(diffs) == 0,
                "Non-baseline model parameters require '--mode scenario': " + ", ".join(diffs),
            )
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_env(cls) -> Optional["VCReplicationConfig"]:
        raw = os.environ.get(CONFIG_ENV_VAR)
        if not raw:
            return None
        data = json.loads(raw)
        cfg = cls(**data)
        return cfg.validate(allow_subsample_in_replicate=True)
