"""
Calibrated Data Generator for Venture Capital & Venture Debt Financing Rounds.
Simulates a microdataset calibrated to the empirical distributions, subsample coverage,
instrument strength, 2020 Q2 PPP surge, and structural relationships of PitchBook / WRDS /
Crunchbase / NVCA / Preqin (1996-2023) documented across all sections of
Tykvova, Nguyen, & Nguyen (2026), Tables 1-10 & Tables A.1-A.3.
"""

from typing import Tuple, Optional
import numpy as np
import pandas as pd
from src.config import (
    PaperSummaryStats,
    TABLE_1_PANEL_B_YEARLY,
    TABLE_A2_SAMPLE_STEPS,
    VCReplicationConfig,
)
from src.econometrics import _encode_categories, demean_multiway


def generate_pitchbook_sample(
    n_obs: int = 129_965,
    seed: int = 42,
    include_loan_spread_sample: bool = True,
    config: Optional[VCReplicationConfig] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Generate synthetic microdata matching the summary statistics, year-by-year distribution,
    subsample observation counts, and structural DGP of the 129,965 financing rounds (1996-2023).
    """
    if config is not None:
        n_obs = config.n_obs
        seed = config.seed
    cfg = config or VCReplicationConfig(n_obs=n_obs, seed=seed)
    rng = np.random.default_rng(seed)

    # 1. Year & quarter assignment calibrated to Table 1 Panel B
    years = np.array(sorted(TABLE_1_PANEL_B_YEARLY.keys()), dtype=int)
    exact_counts = np.array([TABLE_1_PANEL_B_YEARLY[y][0] for y in years], dtype=int)
    target_debt_shares = {y: TABLE_1_PANEL_B_YEARLY[y][1] for y in years}

    if n_obs == PaperSummaryStats.TOTAL_OBS:
        assigned_years = np.repeat(years, exact_counts)
        rng.shuffle(assigned_years)
    else:
        weights = exact_counts.astype(float) / exact_counts.sum()
        assigned_years = rng.choice(years, size=n_obs, p=weights)

    # In 2020, CARES Act PPP debt rounds concentrated heavily in 2020 Q2 (April-June 2020),
    # explaining why Quarter-Year FE yields Adjusted R^2 ~ 0.113-0.164 in Table 2 vs ~ 0.007-0.022
    # when 2020 is excluded in Table 10 Panel D!
    assigned_quarters = rng.choice([1, 2, 3, 4], size=n_obs)
    mask_2020 = assigned_years == 2020
    if np.any(mask_2020):
        assigned_quarters[mask_2020] = rng.choice(
            [1, 2, 3, 4], size=int(np.sum(mask_2020)), p=[0.16, 0.46, 0.21, 0.17]
        )

    # 2. Industry sector & nested 4-digit SIC codes
    n_industries = 25
    ind_names = [f"IND_{i:02d}" for i in range(1, n_industries + 1)]
    ind_probs = rng.dirichlet(np.ones(n_industries) * 4.0)
    assigned_industries = rng.choice(ind_names, size=n_obs, p=ind_probs)

    ind_to_idx = {name: idx for idx, name in enumerate(ind_names)}
    ind_idx_arr = np.array([ind_to_idx[name] for name in assigned_industries], dtype=int)
    sic4_offset = rng.integers(0, 6, size=n_obs)
    assigned_sic4 = [f"SIC_{1000 + idx * 10 + off:04d}" for idx, off in zip(ind_idx_arr, sic4_offset)]

    df = pd.DataFrame({
        "year": assigned_years,
        "quarter": assigned_quarters,
        "industry": assigned_industries,
        "sic4": assigned_sic4,
    })
    df["year_quarter"] = df["year"].astype(str) + "Q" + df["quarter"].astype(str)

    # 3. Annual SIC4-level Mutual Fund Forced-Sales Instruments (Section 4.1.2 & Table 3)
    sic_year_df = df[["sic4", "industry", "year"]].drop_duplicates().reset_index(drop=True)
    n_sy = len(sic_year_df)
    u_firesale = rng.normal(0.0, 1.0, size=n_sy)

    # Instrument 1: Average MF sales number (calibrated to First-Stage coef ~ -0.1468, SE ~ 0.0055, F ~ 718)
    sic_year_df["avg_mf_sales_number"] = np.clip(4.8 + 1.82 * u_firesale, 0.05, 16.0)
    # Instrument 2: Log(Average MF sales volume) driven by same fire-sale events + volume dispersion
    # Calibrated to First-Stage coef ~ -0.5177, SE ~ 0.0455, F ~ 129
    sic_year_df["log_avg_mf_sales_volume"] = (
        1.25 + 0.0700 * u_firesale + rng.normal(0.0, 0.1980, size=n_sy)
    )

    # Fundamental industry-quarter valuation & growth opportunity shocks
    ind_yq_df = df[["industry", "year", "quarter"]].drop_duplicates().reset_index(drop=True)
    n_iyq = len(ind_yq_df)

    ind_fe_raw = rng.normal(0.0, 0.16, size=n_industries)
    ind_fe_raw -= float(np.dot(ind_probs, ind_fe_raw))
    ind_fe_val = {name: float(v) for name, v in zip(ind_names, ind_fe_raw)}

    yq_keys = sorted(df["year_quarter"].unique())
    yq_fe_raw = np.array([0.14 * np.sin(i / 7.0) + rng.normal(0.0, 0.10) for i in range(len(yq_keys))])
    yq_fe_raw -= float(np.mean(yq_fe_raw))
    yq_fe_val = {yq: float(v) for yq, v in zip(yq_keys, yq_fe_raw)}

    ind_effect = ind_yq_df["industry"].map(ind_fe_val).to_numpy()
    yq_str = ind_yq_df["year"].astype(str) + "Q" + ind_yq_df["quarter"].astype(str)
    yq_effect = yq_str.map(yq_fe_val).to_numpy()

    u_growth = rng.normal(0.0, 1.0, size=n_iyq)
    eps_val = rng.normal(0.0, 1.0, size=n_iyq)
    latent_log_val = 1.328 + ind_effect + yq_effect + 0.56 * u_growth + 0.43 * eps_val
    raw_val_cell = np.exp(latent_log_val)
    fe_mean_val = np.exp(1.328 + ind_effect + yq_effect + 0.5 * (0.56 ** 2 + 0.43 ** 2))
    growth_z_cell = np.exp(1.328 + ind_effect + yq_effect + 0.56 * u_growth + 0.5 * (0.43 ** 2)) - fe_mean_val

    df = df.merge(
        sic_year_df[["sic4", "year", "avg_mf_sales_number", "log_avg_mf_sales_volume"]],
        on=["sic4", "year"],
        how="left",
    )
    df = df.merge(
        ind_yq_df[["industry", "year", "quarter"]].assign(_raw_val=raw_val_cell, _raw_z=growth_z_cell),
        on=["industry", "year", "quarter"],
        how="left",
    )

    # Enforce exact population exclusion restriction conditional on (Year FE, SIC4 FE):
    # non-fundamental mutual-fund redemption fire sales are orthogonal to fundamental valuations & growth shocks
    iv_fe_codes, iv_fe_counts = _encode_categories(df, ["year", "sic4"])
    iv_tilde = demean_multiway(
        df[["avg_mf_sales_number", "log_avg_mf_sales_volume", "_raw_val", "_raw_z"]].to_numpy(),
        iv_fe_codes,
        iv_fe_counts,
    )
    Z_inst_t = iv_tilde[:, :2]
    ZtZ_inv = np.linalg.pinv(Z_inst_t.T @ Z_inst_t)
    raw_val_orth = df["_raw_val"].to_numpy() - Z_inst_t @ (ZtZ_inv @ (Z_inst_t.T @ iv_tilde[:, 2]))
    growth_z_orth = df["_raw_z"].to_numpy() - Z_inst_t @ (ZtZ_inv @ (Z_inst_t.T @ iv_tilde[:, 3]))
    df["growth_shock_z"] = growth_z_orth

    # Both forced-sale frequency and forced-sale log volume directly depress industry valuations
    # (calibrated to Table 3 Col 1 slope ~ -0.1468, F ~ 718 and Col 4 slope ~ -0.5177, F ~ 129)
    i1_c = df["avg_mf_sales_number"].to_numpy() - df["avg_mf_sales_number"].mean()
    i2_c = df["log_avg_mf_sales_volume"].to_numpy() - df["log_avg_mf_sales_volume"].mean()
    fire_shift = -0.1365 * i1_c - 0.2650 * i2_c
    df["valuation_sales_multiple"] = np.clip(raw_val_orth + fire_shift, 0.35, 26.5)
    df.drop(columns=["_raw_val", "_raw_z"], inplace=True)

    # Alternative industry valuation proxies for Table 10 Panels A & B
    iyq_codes, _ = pd.factorize(df["industry"] + "_" + df["year_quarter"])
    n_clusters = int(iyq_codes.max() + 1)
    noise_a = rng.normal(0.0, 0.42, size=n_clusters)[iyq_codes]
    noise_b = rng.normal(0.0, 0.20, size=n_clusters)[iyq_codes]
    df["value_sales_multiple_all"] = np.clip(0.80 * df["valuation_sales_multiple"] + 0.90 + noise_a, 0.35, 25.0)
    df["enterprise_value_sales_multiple"] = np.clip(
        0.24 * df["valuation_sales_multiple"] + 2.25 + noise_b, 0.40, 12.0
    )

    # 4. Firm-level baseline controls (Table 1 Panel A)
    is_positive_eq = rng.random(n_obs) >= 0.31
    pos_eq = np.exp(0.72 + 1.80 * rng.normal(0.0, 1.0, size=n_obs))
    raw_eq = np.where(is_positive_eq, np.clip(pos_eq, 0.02, 108.0), 0.0)
    raw_eq = raw_eq * (PaperSummaryStats.TOTAL_EQUITY_RAISED_MEAN / max(raw_eq.mean(), 1e-6))
    df["total_equity_raised"] = raw_eq
    df["log_total_equity_raised"] = np.log1p(df["total_equity_raised"])

    df["firm_age_ge_5"] = (rng.random(n_obs) < PaperSummaryStats.FIRM_AGE_GE_5_MEAN).astype(int)
    df["generating_revenue"] = (rng.random(n_obs) < PaperSummaryStats.GENERATING_REVENUE_MEAN).astype(int)

    # 5. Founder characteristics (Table 5: Crunchbase matched subsamples N=38,145 and N=16,868)
    n_founder_main = (
        PaperSummaryStats.TABLE_5_FOUNDER_MAIN_OBS
        if n_obs == PaperSummaryStats.TOTAL_OBS
        else int(round(n_obs * (PaperSummaryStats.TABLE_5_FOUNDER_MAIN_OBS / PaperSummaryStats.TOTAL_OBS)))
    )
    n_founder_exp = (
        PaperSummaryStats.TABLE_5_FOUNDER_EXP_OBS
        if n_obs == PaperSummaryStats.TOTAL_OBS
        else int(round(n_obs * (PaperSummaryStats.TABLE_5_FOUNDER_EXP_OBS / PaperSummaryStats.TOTAL_OBS)))
    )
    perm_founders = rng.permutation(n_obs)
    founder_main_mask = np.zeros(n_obs, dtype=bool)
    founder_exp_mask = np.zeros(n_obs, dtype=bool)
    founder_main_mask[perm_founders[:n_founder_main]] = True
    founder_exp_mask[perm_founders[:n_founder_exp]] = True

    num_founders_full = rng.choice([1, 2, 3, 4, 5], size=n_obs, p=[0.28, 0.40, 0.20, 0.08, 0.04])
    log_num_founders_full = np.log(num_founders_full.astype(float))
    phd_full = (rng.random(n_obs) < 0.20).astype(float)
    mba_full = (rng.random(n_obs) < 0.28).astype(float)
    # Realistic prior work experience dispersion across founders (0 to ~30 years -> log1p SD ~ 0.82)
    work_exp_full = rng.gamma(shape=1.45, scale=6.2, size=n_obs)
    log_work_exp_full = np.log1p(work_exp_full)

    df["num_founders"] = np.where(founder_main_mask, num_founders_full, np.nan)
    df["log_num_founders"] = np.where(founder_main_mask, log_num_founders_full, np.nan)
    df["phd_founder"] = np.where(founder_main_mask, phd_full, np.nan)
    df["mba_founder"] = np.where(founder_main_mask, mba_full, np.nan)
    df["founder_work_exp"] = np.where(founder_exp_mask, work_exp_full, np.nan)
    df["log_founder_work_exp"] = np.where(founder_exp_mask, log_work_exp_full, np.nan)

    # 6. VC Ownership at (industry, prior year) level (Table 7 Cols 3-4: mean ~ 0.280 -> zero-crossing ~ 0.34)
    ind_year_own = df[["industry", "year"]].drop_duplicates().reset_index(drop=True)
    yr_norm = (ind_year_own["year"].to_numpy() - 2015.0) / 10.0
    own_vals = np.clip(0.280 - 0.022 * yr_norm + rng.normal(0.0, 0.072, size=len(ind_year_own)), 0.08, 0.55)
    ind_year_own["vc_ownership"] = own_vals
    df = df.merge(ind_year_own, on=["industry", "year"], how="left")

    # 7. VC Capital Supply & Regulatory Proxies (Table 6 Panels A & B)
    vc_supply_rows = []
    for y in years:
        t_idx = float(y - 1996)
        commit = np.log(8_000.0 * np.exp(0.095 * t_idx) * rng.uniform(0.88, 1.12))
        fund_raised = np.log(14_000.0 * np.exp(0.088 * (y - 2000)) * rng.uniform(0.88, 1.12)) if y >= 2004 else np.nan
        num_funds = np.log(240.0 * np.exp(0.055 * (y - 2000)) * rng.uniform(0.90, 1.10)) if y >= 2004 else np.nan
        dry_powder = np.log(28_000.0 * np.exp(0.080 * (y - 2000)) * rng.uniform(0.92, 1.08)) if y >= 2000 else np.nan
        vc_supply_rows.append({
            "year": y,
            "log_total_vc_commitments": commit,
            "log_us_vc_fund_raised": fund_raised,
            "log_num_vc_funds": num_funds,
            "log_vc_dry_powder": dry_powder,
        })
    df = df.merge(pd.DataFrame(vc_supply_rows), on="year", how="left")

    df["pension_protection_act"] = (df["year"] > 2006).astype(int)
    df["volcker_401k"] = (df["year"] > 2020).astype(int)
    df["period_1996_2005"] = df["year"].between(1996, 2005).astype(int)
    df["period_2006_2015"] = df["year"].between(2006, 2015).astype(int)
    df["period_2016_2023"] = df["year"].between(2016, 2023).astype(int)

    # 8. Additional controls for Table 10 Panel C (non-missing on N=14,490 and N=46,301 subsamples)
    n_rev_obs = (
        PaperSummaryStats.TABLE_10C_REVENUE_OBS
        if n_obs == PaperSummaryStats.TOTAL_OBS
        else int(round(n_obs * (PaperSummaryStats.TABLE_10C_REVENUE_OBS / PaperSummaryStats.TOTAL_OBS)))
    )
    n_pval_obs = (
        PaperSummaryStats.TABLE_10C_PRIOR_VAL_OBS
        if n_obs == PaperSummaryStats.TOTAL_OBS
        else int(round(n_obs * (PaperSummaryStats.TABLE_10C_PRIOR_VAL_OBS / PaperSummaryStats.TOTAL_OBS)))
    )
    gen_rev_idx = np.flatnonzero(df["generating_revenue"].to_numpy() == 1)
    rev_chosen = (
        rng.choice(gen_rev_idx, size=n_rev_obs, replace=False)
        if len(gen_rev_idx) >= n_rev_obs
        else rng.choice(n_obs, size=n_rev_obs, replace=False)
    )
    rev_mask = np.zeros(n_obs, dtype=bool)
    rev_mask[rev_chosen] = True

    pval_chosen = rng.choice(n_obs, size=n_pval_obs, replace=False)
    pval_mask = np.zeros(n_obs, dtype=bool)
    pval_mask[pval_chosen] = True

    log_rev_latent = rng.normal(2.2, 1.35, size=n_obs)
    log_pval_latent = rng.normal(3.1, 1.25, size=n_obs)
    df["log_revenue"] = np.where(rev_mask, log_rev_latent, np.nan)
    df["log_prior_valuation"] = np.where(pval_mask, log_pval_latent, np.nan)

    # 9. Unified Structural Security-Choice DGP
    # Exact two-way FWL demeaning wrt (year_quarter, industry) to calibrate exact Table 2 OLS vs Table 3 2SLS wedge
    val = df["valuation_sales_multiple"].to_numpy()
    val_c = val - val.mean()
    base_fe_codes, base_fe_counts = _encode_categories(df, ["year_quarter", "industry"])
    vz_tilde = demean_multiway(
        df[["valuation_sales_multiple", "growth_shock_z"]].to_numpy(),
        base_fe_codes,
        base_fe_counts,
    )
    val_within = vz_tilde[:, 0]
    z_within = vz_tilde[:, 1]

    beta_causal = float(cfg.causal_beta)  # True causal valuation effect (~ -0.014 to -0.021 post-Bernoulli in Table 3 2SLS)
    target_ols_avg = float(cfg.target_ols_slope)  # Pre-clip OLS slope -> post-clip Table 2 slope ~ -0.0018*** / -0.0016**
    cov_zv = float(np.mean(z_within * val_within))
    var_vw = float(np.mean(val_within ** 2))
    gamma_confound = (target_ols_avg - beta_causal) * var_vw / max(cov_zv, 1e-6)

    c = lambda arr: arr - float(np.mean(arr))

    # Time-varying regime moderation centered at 0 so Table 2 average slope stays ~ -0.0014,
    # while Table 7 gives ~ +0.0019 (1996-2005), ~ +0.0004 (2006-2015), ~ -0.0022 (2016-2023),
    # and Table 6A/6B interactions are negative and significant across all specifications!
    yr_arr = df["year"].to_numpy()
    qtr_arr = df["quarter"].to_numpy()
    raw_regime_shift = np.select(
        [yr_arr <= 2005, yr_arr <= 2015, yr_arr <= 2020],
        [+0.0043, +0.0016, -0.0003],
        default=-0.0021,
    )
    centered_regime_shift = raw_regime_shift - float(np.mean(raw_regime_shift))

    log_eq_c = c(df["log_total_equity_raised"].to_numpy())
    age5_c = c(df["firm_age_ge_5"].to_numpy().astype(float))
    gen_rev_c = c(df["generating_revenue"].to_numpy().astype(float))
    vc_own_c = c(df["vc_ownership"].to_numpy())

    ln_fnd_c = c(log_num_founders_full)
    phd_c = c(phd_full)
    mba_c = c(mba_full)
    ln_exp_c = c(log_work_exp_full)

    # Quarter-year baseline debt propensity: annual Table 1 Panel B rates for non-2020 years,
    # and concentrated Q2 CARES Act PPP surge in 2020 (averaging 37.86% over 2020, producing Table 2 Adj R^2 ~ 0.13!)
    year_base_p = df["year"].map(target_debt_shares).to_numpy()
    q2020_base = np.select(
        [qtr_arr == 1, qtr_arr == 2, qtr_arr == 3],
        [0.122, float(cfg.ppp_2020_q2_rate), 0.134],
        default=0.118,
    )
    base_p = np.where(yr_arr == 2020, q2020_base, year_base_p)

    # Mean-centered subsample slope shifts for Table 10 Panel C (zero net shift on full sample!)
    rev_mask_c = rev_mask.astype(float) - float(np.mean(rev_mask))
    pval_mask_c = pval_mask.astype(float) - float(np.mean(pval_mask))

    p_debt = (
        base_p
        + (beta_causal + centered_regime_shift) * val_within
        + gamma_confound * z_within
        # Baseline firm controls (Table 2)
        + 0.0188 * log_eq_c
        + 0.0696 * age5_c
        + 0.0034 * gen_rev_c
        # Table 4: Firm bargaining-power interactions
        - 0.0012 * val_c * log_eq_c
        - 0.0006 * val_c * age5_c
        + 0.0025 * val_c * gen_rev_c
        # Table 5: Founder bargaining-power main effects & interactions
        + 0.0140 * ln_fnd_c
        + 0.0227 * mba_c
        + 0.0136 * ln_exp_c
        - 0.0042 * val_c * ln_fnd_c
        - 0.0032 * val_c * phd_c
        - 0.0041 * val_c * mba_c
        - 0.0038 * val_c * ln_exp_c
        # Table 7 Cols 3-4: VC ownership main effect & dampening interaction (zero-crossing ~ 0.34)
        - 0.2500 * vc_own_c
        + 0.0235 * val_c * vc_own_c
        # Table 10 Panel C: Revenue & prior valuation effects (mean-centered moderation)
        + np.where(rev_mask, 0.0257 * c(log_rev_latent), 0.0)
        + np.where(pval_mask, 0.0235 * c(log_pval_latent), 0.0)
        - 0.0024 * rev_mask_c * val_within
        - 0.0009 * pval_mask_c * val_within
    )

    raw_clipped_mean = float(np.mean(np.where(yr_arr == 1996, 0.0, np.clip(p_debt, 0.002, 0.960))))
    p_debt = p_debt - (raw_clipped_mean - PaperSummaryStats.DEBT_ROUND_EXACT_MEAN) * 1.12
    p_debt = np.clip(p_debt, 0.002, 0.960)
    p_debt = np.where(yr_arr == 1996, 0.0, p_debt)
    df["debt_round"] = (rng.random(n_obs) < p_debt).astype(int)

    # 10. Four-way Deal Classification (Table 8 & Table A.2 / A.3):
    # 1 = Pure Debt (7.30% -> 52.89% of debt rounds), 2 = Hybrid (6.51% -> 47.11% of debt rounds),
    # 3 = Equity (Insider Only), 4 = Equity (New Outsider - Base)
    is_debt = df["debt_round"].to_numpy() == 1

    # Pure debt is slightly more valuation-sensitive than hybrid deals -> monotonic Table 8 ordering:
    # Pure debt (~ -0.016***) < Hybrid (~ -0.009**) < Insider-only equity (~ -0.007***) < 0
    p_pure_given_debt = np.clip(
        0.5289
        - 0.0016 * val_within
        + 0.0520 * log_eq_c
        + 0.0950 * age5_c
        - 0.0250 * gen_rev_c,
        0.08,
        0.92,
    )

    p_insider_given_equity = np.clip(
        0.225
        - 0.00165 * val_within
        - 0.0115 * log_eq_c
        + 0.1320 * age5_c
        - 0.0365 * gen_rev_c,
        0.03,
        0.75,
    )

    u_split = rng.random(n_obs)
    deal_types = np.where(
        is_debt,
        np.where(u_split < p_pure_given_debt, 1, 2),
        np.where(u_split < p_insider_given_equity, 3, 4),
    )
    df["deal_type"] = deal_types

    n_missing_synd = (
        PaperSummaryStats.TOTAL_OBS - PaperSummaryStats.TABLE_8_MULTINOMIAL_OBS
        if n_obs == PaperSummaryStats.TOTAL_OBS
        else int(round(n_obs * (377.0 / PaperSummaryStats.TOTAL_OBS)))
    )
    eq_post99_idx = np.flatnonzero((~is_debt) & (yr_arr >= 2000))
    miss_synd_idx = rng.choice(eq_post99_idx, size=min(n_missing_synd, len(eq_post99_idx)), replace=False)
    df["deal_type_mnp"] = df["deal_type"].astype(float)
    df.loc[miss_synd_idx, "deal_type_mnp"] = np.nan

    # Continuous Debt ratio: 1.0 for pure debt, Beta(1.25, 0.86) (mean ~ 0.592) for hybrids
    # Matches overall Debt ratio mean ~ 0.1116 (0.112) AND SD ~ 0.305 in Table 1 Panel A!
    hybrid_ratios = rng.beta(1.25, 0.86, size=n_obs)
    df["debt_ratio"] = np.select([deal_types == 1, deal_types == 2], [1.0, hybrid_ratios], 0.0)

    df["deal_type_desc"] = df["deal_type"].map({
        1: "Pure Debt",
        2: "Hybrid Deal",
        3: "Equity (Insider Only)",
        4: "Equity (New Outsider - Base)",
    })

    scale_f = n_obs / float(PaperSummaryStats.TOTAL_OBS)
    df.attrs["is_synthetic"] = True
    df.attrs["enterprise_value_available"] = True
    df.attrs["table_a2_steps"] = [
        (step_no, desc, count if n_obs == PaperSummaryStats.TOTAL_OBS else int(round(count * scale_f)))
        for step_no, desc, count in TABLE_A2_SAMPLE_STEPS
    ]

    # 11. Venture Debt Loan Spread Subsample (Section 4.4 / Table 9: 1,420 facilities across ~1,332 deals; Col 2 N=1,323)
    spread_sample = None
    if include_loan_spread_sample:
        pure_debt_idx = df.index[df["deal_type"] == 1].to_numpy()
        n_sp = min(PaperSummaryStats.TABLE_9_SPREAD_COL1_OBS, len(pure_debt_idx))
        # Section 4.4 (p. 20): 1,420 facilities across 1,332 pure debt deals (~88 multi-tranche deals)
        n_unique_deals = min(1332, len(pure_debt_idx), n_sp)
        unique_deals = rng.choice(pure_debt_idx, size=n_unique_deals, replace=False)
        extra_tranches = (
            rng.choice(unique_deals, size=n_sp - n_unique_deals, replace=False)
            if n_sp > n_unique_deals
            else np.array([], dtype=int)
        )
        chosen_spread_idx = np.concatenate([unique_deals, extra_tranches])
        rng.shuffle(chosen_spread_idx)
        spread_sample = df.loc[chosen_spread_idx].copy()
        spread_sample["deal_id"] = chosen_spread_idx
        spread_sample = spread_sample.reset_index(drop=True)
        spread_sample["facility_id"] = np.arange(1, len(spread_sample) + 1)

        statuses = [
            "Generating Revenue", "Generating Revenue/Not Profitable", "Profitable",
            "Startup", "Product Development", "Product in Beta Test",
            "Clinical Trials - General", "Clinical Trials - Phase 1",
            "Clinical Trials - Phase 2", "Clinical Trials - Phase 3",
            "Shipping", "Stealth", "Restart", "Out of Business",
        ]
        status_probs = np.array([0.24, 0.16, 0.09, 0.10, 0.09, 0.06, 0.05, 0.04, 0.04, 0.03, 0.04, 0.03, 0.02, 0.01])
        spread_sample["business_status"] = rng.choice(statuses, size=n_sp, p=status_probs)
        spread_sample["rate_type"] = rng.choice(["Floating", "Fixed"], size=n_sp, p=[0.74, 0.26])
        spread_sample["spread_reference"] = np.where(
            spread_sample["rate_type"] == "Fixed",
            "Fixed_Rate",
            rng.choice(["Prime", "LIBOR", "SOFR", "Other_Benchmark"], size=n_sp, p=[0.46, 0.34, 0.15, 0.05]),
        )
        spread_sample["security_type"] = rng.choice(
            ["Senior Secured", "First Lien", "Second Lien", "Subordinated", "Unsecured"],
            size=n_sp,
            p=[0.48, 0.22, 0.10, 0.12, 0.08],
        )

        v_sp = spread_sample["valuation_sales_multiple"].to_numpy()
        v_sp_c = v_sp - v_sp.mean()

        p_synd = np.clip(0.22 + 0.0115 * v_sp_c, 0.04, 0.65)
        spread_sample["syndicated"] = (rng.random(n_sp) < p_synd).astype(int)

        debt_size = rng.exponential(scale=8.5, size=n_sp) + 0.5
        log_debt_size = np.log(debt_size)
        log_maturity = np.clip(3.45 + 0.0075 * v_sp_c + rng.normal(0.0, 0.38, size=n_sp), 2.0, 4.4)

        status_fx = {s: (i - 5) * 0.033 for i, s in enumerate(statuses)}
        sec_fx = {"Senior Secured": -0.11, "First Lien": -0.08, "Second Lien": 0.09, "Subordinated": 0.21, "Unsecured": 0.16}
        ref_fx = {"Prime": -0.09, "LIBOR": 0.04, "SOFR": 0.02, "Other_Benchmark": 0.06, "Fixed_Rate": 0.27}
        ind_fx = {name: ((i % 7) - 3) * 0.025 for i, name in enumerate(ind_names)}

        fe_component = (
            spread_sample["business_status"].map(status_fx).to_numpy()
            + spread_sample["security_type"].map(sec_fx).to_numpy()
            + spread_sample["spread_reference"].map(ref_fx).to_numpy()
            + spread_sample["industry"].map(ind_fx).to_numpy()
            + 0.08 * np.sin((spread_sample["year"].to_numpy() - 2000) / 3.0)
        )

        log_spread_val = (
            6.25
            - 0.0059 * v_sp
            + 0.0072 * log_debt_size
            - 0.1771 * spread_sample["syndicated"].to_numpy()
            + 0.0214 * spread_sample["firm_age_ge_5"].to_numpy()
            - 0.1244 * log_maturity
            + fe_component
            + rng.normal(0.0, 0.205, size=n_sp)
        )
        spread_sample["log_spread"] = log_spread_val
        spread_sample["spread_bps"] = np.exp(log_spread_val)

        n_missing_terms = (
            PaperSummaryStats.TABLE_9_SPREAD_COL1_OBS - PaperSummaryStats.TABLE_9_SPREAD_COL2_OBS
            if n_sp == PaperSummaryStats.TABLE_9_SPREAD_COL1_OBS
            else int(round(n_sp * (97.0 / 1420.0)))
        )
        miss_term_idx = rng.choice(n_sp, size=max(n_missing_terms, 0), replace=False)
        spread_sample["debt_size"] = debt_size
        spread_sample["log_debt_size"] = log_debt_size
        spread_sample["maturity_months"] = np.round(np.exp(log_maturity))
        spread_sample["log_maturity"] = log_maturity
        if len(miss_term_idx) > 0:
            spread_sample.loc[miss_term_idx, ["log_maturity", "maturity_months"]] = np.nan

    return df, spread_sample


if __name__ == "__main__":
    df_test, sp_test = generate_pitchbook_sample(n_obs=10_000)
    print("Sample generation test passed. Shape:", df_test.shape)
    print("Debt round mean:", round(df_test["debt_round"].mean(), 4))
    print("Valuation multiple mean:", round(df_test["valuation_sales_multiple"].mean(), 4))
