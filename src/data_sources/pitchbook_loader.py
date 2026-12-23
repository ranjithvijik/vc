"""
Build the estimation sample from PitchBook exports, following Section 3, Table A.1, and Table A.2
of Tykvova, Nguyen, & Nguyen (2026).

Inputs (CSV/XLSX exported from PitchBook; rename columns via COLUMN_MAP if your export differs):
  deals.csv     all VC equity deals + debt deals for companies founded >= 1995/1996
  exits.csv     IPO and M&A deals that have both a valuation and revenue (for the industry multiple)
  companies.csv optional: company ID, year founded, SIC4 code
  founders.csv  optional: Crunchbase/PitchBook founder education, team size, experience (Table 5)
  vc_supply.csv optional: annual VC commitments, NVCA fundraising/fund counts, Preqin dry powder (Table 6)
  loans.csv     optional: facility-level spread, debt size, maturity, syndication, rate/security metadata (Table 9)
"""

import copy
from typing import Optional, Union
import numpy as np
import pandas as pd

from src.data_sources.wrds_instrument import (
    aggregate_mfflow_panel,
    normalize_sic2,
    normalize_sic4,
)


COLUMN_MAP = {
    "Deal ID": "deal_id",
    "Company ID": "company_id",
    "Facility ID": "facility_id",
    "Loan ID": "facility_id",
    "Tranche ID": "facility_id",
    "Deal Date": "deal_date",
    "Loan Date": "loan_date",
    "Issue Date": "loan_date",
    "Deal Type": "deal_type_raw",
    "Deal Type 2": "deal_type2_raw",
    "Deal Class": "deal_class",
    "Deal Size": "deal_size",
    "Debt Raised in Round": "debt_in_round",
    "Primary Industry Sector": "industry",
    "Primary Industry Code": "sic4",
    "Primary Industry Code (SIC4)": "sic4",
    "SIC Code": "sic4",
    "Revenue": "revenue",
    "Enterprise Value": "enterprise_value",
    "Post Valuation": "post_valuation",
    "Pre-money Valuation": "pre_valuation",
    "VC Raised": "vc_raised",
    "New Investors": "new_investors",
    "Investors": "investors",
    "Year Founded": "year_founded",
    "Business Status": "business_status",
    "Spread": "spread_bps",
    "Interest Rate Spread": "spread_bps",
    "Maturity": "maturity_months",
    "Syndicated": "syndicated",
    "Spread Reference": "spread_reference",
    "Security": "security_type",
    "Rate Type": "rate_type",
}

EQUITY_STAGES = ("early stage vc", "later stage vc", "seed round")
DEBT_PURPOSES = (
    "convertible debt",
    "merger & acquisition",
    "general",
    "ppp",
    "debt conversion",
    "refinancing",
    "repayment",
    "leveraged recapitalization",
    "mezzanine",
)


def _read(path: Union[str, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(path, pd.DataFrame):
        df = path.copy()
    else:
        df = pd.read_excel(path) if str(path).endswith(("xlsx", "xls")) else pd.read_csv(path, low_memory=False)
    return df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})


def _num_col(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    """Series-safe numeric column extractor that never returns a Python/NumPy scalar."""
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        if not np.isnan(default):
            s = s.fillna(default)
        return s
    return pd.Series(default, index=df.index, dtype=float)


def industry_valuation_multiple(
    exits: pd.DataFrame,
    min_obs: int = 10,
    lag_quarters: int = 1,
    val_col: str = "post_valuation",
    out_col: str = "valuation_sales_multiple",
) -> pd.DataFrame:
    """
    Median valuation / sales of deals by sector-quarter, requiring >= min_obs observations.
    Default lag_quarters=1 matches each financing round in quarter t to the industry multiple in quarter t-1
    (Section 3, page 12 & Table A.1).
    """
    req_cols = [val_col, "revenue", "industry", "deal_date"]
    if any(c not in exits.columns for c in req_cols):
        return pd.DataFrame(columns=["industry", "year", "quarter", out_col])

    e = exits.dropna(subset=req_cols).copy()
    e[val_col] = pd.to_numeric(e[val_col], errors="coerce")
    e["revenue"] = pd.to_numeric(e["revenue"], errors="coerce")
    e = e[(e[val_col] > 0) & (e["revenue"] > 0)].copy()
    if len(e) == 0:
        return pd.DataFrame(columns=["industry", "year", "quarter", out_col])

    e["multiple"] = e[val_col] / e["revenue"]
    dt = pd.to_datetime(e["deal_date"], errors="coerce")
    e = e[dt.notna()].copy()
    dt = dt[dt.notna()]
    e["year"], e["quarter"] = dt.dt.year.astype(int), dt.dt.quarter.astype(int)

    g = e.groupby(["industry", "year", "quarter"], observed=True)["multiple"].agg(["median", "size"]).reset_index()
    g = g[g["size"] >= min_obs].rename(columns={"median": out_col, "size": f"n_obs_{out_col}"})
    if lag_quarters:
        t = g["year"] * 4 + (g["quarter"] - 1) + lag_quarters
        g["year"], g["quarter"] = t // 4, (t % 4) + 1
    return g[["industry", "year", "quarter", out_col]]


def build_sample(
    deals_path,
    exits_path,
    companies_path: Optional[str] = None,
    founders_path: Optional[str] = None,
    vc_supply_path: Optional[str] = None,
    start: int = 1996,
    end: int = 2023,
    min_founded_year: int = 1995,
    min_exit_obs: int = 10,
    lag_quarters: int = 1,
    cumulative_prior_equity: bool = False,
) -> pd.DataFrame:
    """
    Construct the deal-level estimation DataFrame following Table A.2 Steps 1-7.
    """
    d = _read(deals_path)
    exits_df = _read(exits_path)
    if companies_path is not None:
        comp = _read(companies_path)
        comp = comp.drop_duplicates(subset=["company_id"], keep="last") if "company_id" in comp.columns else comp
        keep_c = [c for c in ["company_id", "year_founded", "sic4"] if c in comp.columns]
        d = d.merge(comp[keep_c], on="company_id", how="left", suffixes=("", "_c"))
        for col in ["year_founded", "sic4"]:
            if f"{col}_c" in d.columns:
                if col in d.columns:
                    d[col] = d[col].fillna(d[f"{col}_c"])
                else:
                    d[col] = d[f"{col}_c"]
                d.drop(columns=[f"{col}_c"], inplace=True)

    d["deal_date"] = pd.to_datetime(d["deal_date"], errors="coerce")
    d["year_founded"] = _num_col(d, "year_founded")
    d = d[d["deal_date"].notna() & (d["year_founded"] >= min_founded_year)].copy()

    t1 = d["deal_type_raw"].fillna("").astype(str).str.lower()
    t2 = d["deal_type2_raw"].fillna("").astype(str).str.lower() if "deal_type2_raw" in d.columns else pd.Series("", index=d.index)

    is_equity = t1.str.contains("|".join(EQUITY_STAGES), regex=True)
    if "deal_class" in d.columns:
        dc = d["deal_class"].fillna("").astype(str).str.lower()
        has_dc = dc.ne("")
        is_equity = is_equity & (~has_dc | dc.str.contains("venture capital"))

    purpose_pattern = "|".join(p.replace("&", r"\&") for p in DEBT_PURPOSES)
    has_t2 = t2.str.strip().ne("")
    is_debt = t1.str.contains("debt") & (
        t2.isin(DEBT_PURPOSES)
        | t2.str.contains(purpose_pattern, regex=True)
        | ((~has_t2) & t1.str.contains(purpose_pattern, regex=True))
    )

    step1_equity_count = int(is_equity.sum())
    step2_debt_count = int(is_debt.sum())

    d = d[is_equity | is_debt].copy()
    is_equity = is_equity.loc[d.index]
    is_debt = is_debt.loc[d.index]
    step3_combined_count = len(d)

    # Step 4: Restrict to VC-backed startups (companies that receive at least one VC equity round)
    vc_backed_companies = set(d.loc[is_equity, "company_id"].dropna().unique())
    d = d[d["company_id"].isin(vc_backed_companies)].copy()
    is_equity = is_equity.loc[d.index]
    is_debt = is_debt.loc[d.index]
    step4_vc_backed_count = len(d)

    # Step 5: Keep financing rounds between start (1996) and end (2023)
    d["year"] = d["deal_date"].dt.year.astype(int)
    d["quarter"] = d["deal_date"].dt.quarter.astype(int)
    d = d[d["year"].between(start, end)].copy()
    is_equity = is_equity.loc[d.index]
    is_debt = is_debt.loc[d.index]
    step5_window_count = len(d)

    # Reclassify equity deals with debt_in_round > 0 as hybrid deals (safe when debt_in_round column is absent)
    debt_amt = _num_col(d, "debt_in_round", default=0.0)
    size = _num_col(d, "deal_size")
    hybrid = is_equity & (debt_amt > 0)
    pure_debt = is_debt & (~hybrid)

    d["debt_round"] = (pure_debt | hybrid).astype(int)
    d["debt_ratio"] = np.where(
        pure_debt,
        1.0,
        np.where(hybrid & (size > 0), (debt_amt / size).clip(0.0, 1.0), 0.0),
    )
    d["debt_ratio"] = pd.Series(d["debt_ratio"], index=d.index).fillna(0.0)

    # Sort chronologically within firm to compute prior-deal controls without lookahead leakage
    sort_cols = ["company_id", "deal_date"] + (["deal_id"] if "deal_id" in d.columns else [])
    d = d.sort_values(sort_cols).copy()
    pure_debt = pure_debt.loc[d.index]
    hybrid = hybrid.loc[d.index]
    is_equity = is_equity.loc[d.index]
    size = _num_col(d, "deal_size")
    debt_amt = _num_col(d, "debt_in_round", default=0.0)

    # Table A.1: "Total equity raised: The total amount of equity capital raised in the prior deal ($M)"
    equity_in_deal = pd.Series(
        np.where(is_equity, (size.fillna(0.0) - debt_amt).clip(lower=0.0), 0.0),
        index=d.index,
    )
    if cumulative_prior_equity:
        d["total_equity_raised"] = equity_in_deal.groupby(d["company_id"]).cumsum() - equity_in_deal
    else:
        d["total_equity_raised"] = equity_in_deal.groupby(d["company_id"]).shift(1).fillna(0.0)
    d["log_total_equity_raised"] = np.log1p(d["total_equity_raised"].clip(lower=0.0))

    d["firm_age_ge_5"] = ((d["year"] - d["year_founded"]) >= 5).astype(int)

    rev = _num_col(d, "revenue")
    prior_rev_pos = rev.groupby(d["company_id"]).shift(1).gt(0)
    if "business_status" in d.columns:
        bs = d["business_status"].fillna("").astype(str).str.lower()
        status_rev = bs.str.contains("generating revenue|profitable")
        d["generating_revenue"] = (status_rev | prior_rev_pos).astype(int)
    else:
        d["generating_revenue"] = (prior_rev_pos | rev.fillna(0.0).gt(0)).astype(int)

    # Table 10 Panel C: natural logarithm of positive current revenue and prior valuation (NaN when <= 0 / missing)
    d["log_revenue"] = np.where(rev > 0, np.log(rev.where(rev > 0)), np.nan)
    post_val = _num_col(d, "post_valuation")
    prior_val = post_val.groupby(d["company_id"]).shift(1)
    d["log_prior_valuation"] = np.where(prior_val > 0, np.log(prior_val.where(prior_val > 0)), np.nan)

    # Table 8 deal categories: 1 pure debt, 2 hybrid, 3 insider-only equity, 4 outsider equity (new investor)
    new_inv = d["new_investors"] if "new_investors" in d.columns else pd.Series(np.nan, index=d.index)
    new_inv_clean = new_inv.fillna("").astype(str).str.strip()
    is_num_zero = pd.to_numeric(new_inv, errors="coerce").fillna(-1).eq(0)
    no_new_investor = new_inv_clean.eq("") | is_num_zero
    d["deal_type"] = np.select([pure_debt, hybrid, no_new_investor], [1, 2, 3], default=4)
    d["deal_type_mnp"] = d["deal_type"].astype(float)
    d["deal_type_desc"] = d["deal_type"].map({
        1: "Pure Debt",
        2: "Hybrid Deal",
        3: "Equity (Insider Only)",
        4: "Equity (New Outsider - Base)",
    })

    # Table 7 Cols 3-4: VC ownership = median(VC raised / post_valuation) in Angel/Seed rounds in sector in PRIOR year
    t1_sorted = d["deal_type_raw"].fillna("").astype(str).str.lower()
    seed = d[t1_sorted.str.contains("seed|angel")].copy()
    vc_r = _num_col(seed, "vc_raised") if "vc_raised" in seed.columns else _num_col(seed, "deal_size")
    if "deal_size" in seed.columns:
        vc_r = vc_r.fillna(_num_col(seed, "deal_size"))
    pv_s = _num_col(seed, "post_valuation")
    seed["stake"] = np.where((vc_r > 0) & (pv_s > 0), (vc_r / pv_s).clip(0.0, 1.0), np.nan)
    own = seed.dropna(subset=["stake"]).groupby(["industry", "year"], observed=True)["stake"].median().reset_index()
    own["year"] = own["year"] + 1  # match to deals in the following year (prior-year industry stake)
    d = d.merge(own.rename(columns={"stake": "vc_ownership"}), on=["industry", "year"], how="left")

    # Industry valuation multiple (IPO & M&A deals in previous quarter, >= min_exit_obs observations)
    mult_ipo_ma = industry_valuation_multiple(
        exits_df, min_obs=min_exit_obs, lag_quarters=lag_quarters, out_col="valuation_sales_multiple"
    )
    d = d.merge(mult_ipo_ma, on=["industry", "year", "quarter"], how="inner")

    # Table 10 Panel A & B alternative valuation multiples (explicitly preserving enterprise_value!)
    mult_cols_d = [c for c in ["deal_date", "industry", "post_valuation", "enterprise_value", "revenue"] if c in d.columns]
    mult_cols_e = [c for c in ["deal_date", "industry", "post_valuation", "enterprise_value", "revenue"] if c in exits_df.columns]
    all_deals_for_mult = pd.concat([d[mult_cols_d], exits_df[mult_cols_e]], ignore_index=True)

    mult_all = industry_valuation_multiple(
        all_deals_for_mult,
        min_obs=max(min_exit_obs // 2, 1),
        lag_quarters=lag_quarters,
        val_col="post_valuation",
        out_col="value_sales_multiple_all",
    )
    d = d.merge(mult_all, on=["industry", "year", "quarter"], how="left")
    d["value_sales_multiple_all"] = d["value_sales_multiple_all"].fillna(d["valuation_sales_multiple"])

    has_ev_input = (
        "enterprise_value" in all_deals_for_mult.columns
        and pd.to_numeric(all_deals_for_mult["enterprise_value"], errors="coerce").gt(0).any()
    )
    if has_ev_input:
        mult_ev = industry_valuation_multiple(
            all_deals_for_mult,
            min_obs=max(min_exit_obs // 2, 1),
            lag_quarters=lag_quarters,
            val_col="enterprise_value",
            out_col="enterprise_value_sales_multiple",
        )
        d = d.merge(mult_ev, on=["industry", "year", "quarter"], how="left")
        ev_available = bool(d["enterprise_value_sales_multiple"].notna().any())
    else:
        d["enterprise_value_sales_multiple"] = np.nan
        ev_available = False

    if not ev_available:
        # Fallback kept for pipeline execution continuity on exports lacking Enterprise Value,
        # paired with explicit unavailability flags so Panel B is never misrepresented as distinct EV/Sales.
        d["enterprise_value_sales_multiple"] = d["value_sales_multiple_all"]
    d["enterprise_value_available"] = bool(ev_available)

    # Optional founder data (Table 5) and VC supply data (Table 6)
    if founders_path is not None:
        fnd = _read(founders_path)
        if "company_id" in fnd.columns:
            fnd = fnd.drop_duplicates(subset=["company_id"], keep="last")
        if "num_founders" in fnd.columns and "log_num_founders" not in fnd.columns:
            fnd["log_num_founders"] = np.log(pd.to_numeric(fnd["num_founders"], errors="coerce").where(lambda s: s > 0))
        if "founder_work_exp" in fnd.columns and "log_founder_work_exp" not in fnd.columns:
            fnd["log_founder_work_exp"] = np.log1p(pd.to_numeric(fnd["founder_work_exp"], errors="coerce").clip(lower=0))
        d = d.merge(fnd, on="company_id", how="left")

    if vc_supply_path is not None:
        vcs = _read(vc_supply_path)
        if "year" in vcs.columns:
            vcs = vcs.drop_duplicates(subset=["year"], keep="last")
        d = d.merge(vcs, on="year", how="left")

    # Time & policy indicators (Tables 6B & 7)
    d["year_quarter"] = d["year"].astype(str) + "Q" + d["quarter"].astype(str)
    d["pension_protection_act"] = (d["year"] > 2006).astype(int)
    d["volcker_401k"] = (d["year"] > 2020).astype(int)
    for a, b in [(1996, 2005), (2006, 2015), (2016, 2023)]:
        d[f"period_{a}_{b}"] = d["year"].between(a, b).astype(int)

    if "sic4" in d.columns:
        norm_s4 = normalize_sic4(d["sic4"])
        d["sic4"] = norm_s4.where(norm_s4.notna(), d["industry"])
    else:
        d["sic4"] = d["industry"]

    d = d.dropna(subset=["valuation_sales_multiple", "log_total_equity_raised", "firm_age_ge_5", "generating_revenue"])
    d = d.reset_index(drop=True)

    n_pure_debt = int((d["deal_type"] == 1).sum())
    n_hybrid = int((d["deal_type"] == 2).sum())
    n_pure_eq = int(d["deal_type"].isin([3, 4]).sum())
    d.attrs["is_synthetic"] = False
    d.attrs["enterprise_value_available"] = bool(ev_available)
    d.attrs["table_a2_steps"] = [
        (1, "All VC-classified equity deals", step1_equity_count),
        (2, "All qualifying debt deals", step2_debt_count),
        (3, "Combined equity, hybrid, and debt deals", step3_combined_count),
        (4, "Restrict to VC-backed startups", step4_vc_backed_count),
        (5, f"Keep financing rounds between {start} and {end}", step5_window_count),
        (6, f"Non-missing baseline sample ({n_pure_debt} debt, {n_pure_eq} equity, {n_hybrid} hybrid)", len(d)),
        (7, f"Final sample ({n_pure_debt + n_hybrid} combined debt deals, {n_pure_eq} equity deals)", len(d)),
    ]
    return d


def attach_instrument(
    sample: pd.DataFrame,
    mfflow_path: Union[str, pd.DataFrame],
    sic_to_sector_path: Optional[Union[str, pd.DataFrame]] = None,
    annual_aggregation: bool = True,
    iv_timing: str = "annual",
) -> pd.DataFrame:
    """
    Merge WRDS mutual-fund fire-sale pressure (`wrds_instrument.py`) onto the deal sample,
    using the canonical `aggregate_mfflow_panel()` estimator and preserving `sample.attrs`.

    Always attaches strictly lagged zero-lookahead robustness instruments alongside the
    primary instrument specification:
      - `avg_mf_sales_number_lag1y`, `log_avg_mf_sales_volume_lag1y` (strictly lagged prior calendar year y-1)
      - `avg_mf_sales_number_lag1q`, `log_avg_mf_sales_volume_lag1q` (strictly lagged prior quarter q-1, when `quarter` present)

    Parameters
    ----------
    iv_timing : {'annual', 'quarterly', 'lag1y', 'lag1q'}
        Controls which timing populates the primary `avg_mf_sales_number` and
        `log_avg_mf_sales_volume` columns (default `'annual'` for Table 3 paper comparability;
        if `annual_aggregation=False` and `iv_timing=='annual'`, uses contemporaneous `'quarterly'`).
    """
    if iv_timing not in {"annual", "quarterly", "lag1y", "lag1q"}:
        raise ValueError(f"Unsupported iv_timing='{iv_timing}'. Choose from 'annual', 'quarterly', 'lag1y', 'lag1q'.")

    saved_attrs = copy.deepcopy(sample.attrs)
    mf = _read(mfflow_path)
    sic_src = mf["sic4"] if "sic4" in mf.columns else mf["sic"]
    mf["sic4"] = normalize_sic4(sic_src)
    mf["year"] = pd.to_numeric(mf["year"], errors="coerce")
    mf = mf.dropna(subset=["sic4", "year"]).copy()
    mf["year"] = mf["year"].astype(int)
    has_mf_quarter = "quarter" in mf.columns
    if has_mf_quarter:
        mf["quarter"] = pd.to_numeric(mf["quarter"], errors="coerce")

    out = sample.copy()
    out_norm_sic4 = normalize_sic4(out["sic4"]) if "sic4" in out.columns else pd.Series(np.nan, index=out.index, dtype="object")
    mf_sic4_set = set(mf["sic4"].dropna().unique())
    out_sic4_set = set(out_norm_sic4.dropna().unique())

    use_sic4_direct = (
        sic_to_sector_path is None
        and "sic4" in out.columns
        and bool(out_sic4_set & mf_sic4_set)
    )

    if use_sic4_direct:
        fallback_lbl = out["industry"].astype(str) if "industry" in out.columns else out["sic4"].astype(str)
        out["sic4"] = out_norm_sic4.where(out_norm_sic4.notna(), fallback_lbl)
        key_col = "sic4"
    else:
        if sic_to_sector_path is None:
            raise ValueError("Provide sic_to_sector_path when sample does not share 4-digit SIC codes with mfflow.")
        xw = _read(sic_to_sector_path)
        if "sic4" in xw.columns:
            xw["sic4"] = normalize_sic4(xw["sic4"])
            xw_clean = xw.dropna(subset=["sic4", "industry"]).drop_duplicates(subset=["sic4"], keep="first")
            mf = mf.merge(xw_clean[["sic4", "industry"]], on="sic4", how="inner")
        else:
            xw["sic2"] = normalize_sic2(xw["sic2"])
            mf["sic2"] = normalize_sic2(mf["sic4"])
            xw_clean = xw.dropna(subset=["sic2", "industry"]).drop_duplicates(subset=["sic2"], keep="first")
            mf = mf.merge(xw_clean[["sic2", "industry"]], on="sic2", how="inner")
        key_col = "industry"

    # 1. Annual (year t) paper-comparable panel
    agg_ann = aggregate_mfflow_panel(mf, [key_col, "year"])[
        [key_col, "year", "avg_mf_sales_number", "log_avg_mf_sales_volume"]
    ]

    # 2. Strictly lagged prior-year (year t - 1 -> year t) zero-lookahead panel
    agg_lag1y = agg_ann.copy()
    agg_lag1y["year"] = agg_lag1y["year"] + 1
    agg_lag1y = agg_lag1y.rename(columns={
        "avg_mf_sales_number": "avg_mf_sales_number_lag1y",
        "log_avg_mf_sales_volume": "log_avg_mf_sales_volume_lag1y",
    })

    # 3. Quarterly contemporaneous & strictly lagged prior-quarter (q - 1 -> q) panels
    agg_qtr = None
    agg_lag1q = None
    if has_mf_quarter and "quarter" in out.columns:
        mf_q = mf.dropna(subset=["quarter"]).copy()
        mf_q["quarter"] = mf_q["quarter"].astype(int)
        if len(mf_q) > 0:
            agg_qtr = aggregate_mfflow_panel(mf_q, [key_col, "year", "quarter"])[
                [key_col, "year", "quarter", "avg_mf_sales_number", "log_avg_mf_sales_volume"]
            ]
            agg_lag1q = agg_qtr.copy()
            t_q = agg_lag1q["year"] * 4 + (agg_lag1q["quarter"] - 1) + 1
            agg_lag1q["year"], agg_lag1q["quarter"] = t_q // 4, (t_q % 4) + 1
            agg_lag1q = agg_lag1q.rename(columns={
                "avg_mf_sales_number": "avg_mf_sales_number_lag1q",
                "log_avg_mf_sales_volume": "log_avg_mf_sales_volume_lag1q",
            })

    effective_timing = "quarterly" if (not annual_aggregation and iv_timing == "annual") else iv_timing

    drop_existing = [
        c for c in [
            "avg_mf_sales_number", "log_avg_mf_sales_volume",
            "avg_mf_sales_number_lag1y", "log_avg_mf_sales_volume_lag1y",
            "avg_mf_sales_number_lag1q", "log_avg_mf_sales_volume_lag1q",
        ]
        if c in out.columns
    ]
    if drop_existing:
        out = out.drop(columns=drop_existing)

    # Attach lagged robustness instruments first
    out = out.merge(agg_lag1y, on=[key_col, "year"], how="left", validate="many_to_one")
    if agg_lag1q is not None:
        out = out.merge(agg_lag1q, on=[key_col, "year", "quarter"], how="left", validate="many_to_one")

    # Attach primary `avg_mf_sales_number` and `log_avg_mf_sales_volume` according to `effective_timing`
    if effective_timing == "annual":
        out = out.merge(agg_ann, on=[key_col, "year"], how="left", validate="many_to_one")
    elif effective_timing == "lag1y":
        out["avg_mf_sales_number"] = out["avg_mf_sales_number_lag1y"]
        out["log_avg_mf_sales_volume"] = out["log_avg_mf_sales_volume_lag1y"]
    elif effective_timing == "quarterly":
        if agg_qtr is None:
            raise ValueError("Quarterly MFFlow aggregation requested, but 'quarter' column is missing.")
        out = out.merge(agg_qtr, on=[key_col, "year", "quarter"], how="left", validate="many_to_one")
    elif effective_timing == "lag1q":
        if agg_lag1q is None:
            raise ValueError("Strictly lagged quarterly MFFlow ('lag1q') requested, but 'quarter' column is missing.")
        out["avg_mf_sales_number"] = out["avg_mf_sales_number_lag1q"]
        out["log_avg_mf_sales_volume"] = out["log_avg_mf_sales_volume_lag1q"]

    out.attrs = copy.deepcopy(saved_attrs)
    out.attrs["iv_timing"] = effective_timing
    return out


def build_loan_spread_sample(loans_path: Union[str, pd.DataFrame], sample: pd.DataFrame) -> pd.DataFrame:
    """
    Build the facility-level venture debt credit spread subsample for Table 9.
    Merges facility-level terms (spread, debt size, maturity, syndication, spread reference,
    security, rate type, business status) with pure debt deals in `sample` while strictly
    preventing duplicate deal rows or multi-deal company Cartesian expansion from duplicating
    any single loan facility observation.
    """
    loans = _read(loans_path)
    if "facility_id" in loans.columns:
        loans = loans.drop_duplicates(subset=["facility_id"], keep="first").copy()
    else:
        loans = loans.drop_duplicates().copy()

    pure_debt = sample[sample["deal_type"] == 1].copy()
    if "deal_date" in pure_debt.columns:
        pure_debt = pure_debt.sort_values("deal_date").copy()

    if "deal_id" in loans.columns and "deal_id" in pure_debt.columns:
        pure_debt_unique = pure_debt.drop_duplicates(subset=["deal_id"], keep="last")
        overlap_cols = [c for c in loans.columns if c in pure_debt_unique.columns and c != "deal_id"]
        sp = loans.merge(
            pure_debt_unique.drop(columns=overlap_cols),
            on="deal_id",
            how="inner",
            validate="many_to_one",
        )
    elif "company_id" in loans.columns and "company_id" in pure_debt.columns:
        loan_dt_col = "loan_date" if "loan_date" in loans.columns else ("deal_date" if "deal_date" in loans.columns else None)
        if loan_dt_col is not None and "deal_date" in pure_debt.columns:
            l_tmp = loans.copy()
            l_tmp["_loan_dt"] = pd.to_datetime(l_tmp[loan_dt_col], errors="coerce")
            p_tmp = pure_debt.copy()
            p_tmp["_deal_dt"] = pd.to_datetime(p_tmp["deal_date"], errors="coerce")
            l_valid = l_tmp[l_tmp["_loan_dt"].notna()].sort_values("_loan_dt")
            p_valid = p_tmp[p_tmp["_deal_dt"].notna()].sort_values("_deal_dt")
            overlap_cols = [c for c in l_valid.columns if c in p_valid.columns and c != "company_id"]
            sp = pd.merge_asof(
                l_valid,
                p_valid.drop(columns=overlap_cols),
                left_on="_loan_dt",
                right_on="_deal_dt",
                by="company_id",
                direction="nearest",
            )
            sp = sp.dropna(subset=["_deal_dt"]).drop(columns=["_loan_dt", "_deal_dt"])
        else:
            pure_debt_unique = pure_debt.drop_duplicates(subset=["company_id"], keep="last")
            overlap_cols = [c for c in loans.columns if c in pure_debt_unique.columns and c != "company_id"]
            sp = loans.merge(
                pure_debt_unique.drop(columns=overlap_cols),
                on="company_id",
                how="inner",
                validate="many_to_one",
            )
    else:
        raise ValueError("Loans and sample DataFrames must share either 'deal_id' or 'company_id'.")

    spread_bps = pd.to_numeric(sp["spread_bps"], errors="coerce")
    sp = sp[spread_bps > 0].copy()
    sp["log_spread"] = np.log(spread_bps.loc[sp.index])
    if "deal_size" in sp.columns and "log_debt_size" not in sp.columns:
        ds = pd.to_numeric(sp["deal_size"], errors="coerce")
        sp["log_debt_size"] = np.where(ds > 0, np.log(ds.where(ds > 0)), np.nan)
    if "maturity_months" in sp.columns and "log_maturity" not in sp.columns:
        mat = pd.to_numeric(sp["maturity_months"], errors="coerce")
        sp["log_maturity"] = np.where(mat > 0, np.log(mat.where(mat > 0)), np.nan)
    if "syndicated" in sp.columns:
        sp["syndicated"] = pd.to_numeric(sp["syndicated"], errors="coerce").fillna(0).astype(int)
    sp.attrs = copy.deepcopy(sample.attrs)
    return sp.reset_index(drop=True)
