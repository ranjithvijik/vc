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

from typing import Optional
import numpy as np
import pandas as pd


COLUMN_MAP = {
    "Deal ID": "deal_id",
    "Company ID": "company_id",
    "Deal Date": "deal_date",
    "Deal Type": "deal_type_raw",
    "Deal Type 2": "deal_type2_raw",
    "Deal Class": "deal_class",
    "Deal Size": "deal_size",
    "Debt Raised in Round": "debt_in_round",
    "Primary Industry Sector": "industry",
    "Primary Industry Code": "sic4",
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


def _read(path) -> pd.DataFrame:
    df = pd.read_excel(path) if str(path).endswith(("xlsx", "xls")) else pd.read_csv(path, low_memory=False)
    return df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})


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
    e = exits.dropna(subset=[val_col, "revenue", "industry", "deal_date"]).copy()
    e[val_col] = pd.to_numeric(e[val_col], errors="coerce")
    e["revenue"] = pd.to_numeric(e["revenue"], errors="coerce")
    e = e[(e[val_col] > 0) & (e["revenue"] > 0)].copy()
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
        keep_c = [c for c in ["company_id", "year_founded", "sic4"] if c in comp.columns]
        d = d.merge(comp[keep_c], on="company_id", how="left", suffixes=("", "_c"))
        for col in ["year_founded", "sic4"]:
            if f"{col}_c" in d.columns:
                d[col] = d[col].fillna(d[f"{col}_c"])
                d.drop(columns=[f"{col}_c"], inplace=True)

    d["deal_date"] = pd.to_datetime(d["deal_date"], errors="coerce")
    d["year_founded"] = pd.to_numeric(d.get("year_founded"), errors="coerce")
    d = d[d["deal_date"].notna() & (d["year_founded"] >= min_founded_year)].copy()

    t1 = d["deal_type_raw"].astype(str).str.lower()
    t2 = d.get("deal_type2_raw", pd.Series("", index=d.index)).fillna("").astype(str).str.lower()

    is_equity = t1.str.contains("|".join(EQUITY_STAGES), regex=True)
    if "deal_class" in d.columns:
        dc = d["deal_class"].fillna("").astype(str).str.lower()
        has_dc = dc.ne("")
        is_equity = is_equity & (~has_dc | dc.str.contains("venture capital"))

    purpose_pattern = "|".join(p.replace("&", r"\&") for p in DEBT_PURPOSES)
    is_debt = t1.str.contains("debt") & (t2.isin(DEBT_PURPOSES) | t2.str.contains(purpose_pattern, regex=True))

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

    # Reclassify equity deals with debt_in_round > 0 as hybrid deals
    debt_amt = pd.to_numeric(d.get("debt_in_round", 0), errors="coerce").fillna(0.0)
    size = pd.to_numeric(d["deal_size"], errors="coerce")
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
    d = d.sort_values(["company_id", "deal_date"]).copy()
    pure_debt = pure_debt.loc[d.index]
    hybrid = hybrid.loc[d.index]
    is_equity = is_equity.loc[d.index]
    size = pd.to_numeric(d["deal_size"], errors="coerce")
    debt_amt = pd.to_numeric(d.get("debt_in_round", 0), errors="coerce").fillna(0.0)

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

    rev = pd.to_numeric(d.get("revenue"), errors="coerce")
    prior_rev_pos = rev.groupby(d["company_id"]).shift(1).gt(0)
    if "business_status" in d.columns:
        bs = d["business_status"].fillna("").astype(str).str.lower()
        status_rev = bs.str.contains("generating revenue|profitable")
        d["generating_revenue"] = (status_rev | prior_rev_pos).astype(int)
    else:
        d["generating_revenue"] = (prior_rev_pos | rev.fillna(0).gt(0)).astype(int)

    # Table 10 Panel C: natural logarithm of positive current revenue and prior valuation (NaN when <= 0 / missing)
    d["log_revenue"] = np.where(rev > 0, np.log(rev.where(rev > 0)), np.nan)
    post_val = pd.to_numeric(d.get("post_valuation"), errors="coerce")
    prior_val = post_val.groupby(d["company_id"]).shift(1)
    d["log_prior_valuation"] = np.where(prior_val > 0, np.log(prior_val.where(prior_val > 0)), np.nan)

    # Table 8 deal categories: 1 pure debt, 2 hybrid, 3 insider-only equity, 4 outsider equity (new investor)
    new_inv = d.get("new_investors", pd.Series(np.nan, index=d.index))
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
    t1_sorted = d["deal_type_raw"].astype(str).str.lower()
    seed = d[t1_sorted.str.contains("seed|angel")].copy()
    vc_r = pd.to_numeric(seed.get("vc_raised", seed.get("deal_size")), errors="coerce")
    pv_s = pd.to_numeric(seed.get("post_valuation"), errors="coerce")
    seed["stake"] = np.where((vc_r > 0) & (pv_s > 0), (vc_r / pv_s).clip(0.0, 1.0), np.nan)
    own = seed.dropna(subset=["stake"]).groupby(["industry", "year"], observed=True)["stake"].median().reset_index()
    own["year"] = own["year"] + 1  # match to deals in the following year (prior-year industry stake)
    d = d.merge(own.rename(columns={"stake": "vc_ownership"}), on=["industry", "year"], how="left")

    # Industry valuation multiple (IPO & M&A deals in previous quarter, >= min_exit_obs observations)
    mult_ipo_ma = industry_valuation_multiple(
        exits_df, min_obs=min_exit_obs, lag_quarters=lag_quarters, out_col="valuation_sales_multiple"
    )
    d = d.merge(mult_ipo_ma, on=["industry", "year", "quarter"], how="inner")

    # Table 10 Panel A & B alternative valuation multiples
    all_deals_for_mult = pd.concat(
        [
            d[["deal_date", "industry", "post_valuation", "revenue"]],
            exits_df[[c for c in ["deal_date", "industry", "post_valuation", "revenue"] if c in exits_df.columns]],
        ],
        ignore_index=True,
    )
    mult_all = industry_valuation_multiple(
        all_deals_for_mult,
        min_obs=max(min_exit_obs // 2, 1),
        lag_quarters=lag_quarters,
        out_col="value_sales_multiple_all",
    )
    d = d.merge(mult_all, on=["industry", "year", "quarter"], how="left")
    d["value_sales_multiple_all"] = d["value_sales_multiple_all"].fillna(d["valuation_sales_multiple"])

    ev_col = "enterprise_value" if "enterprise_value" in all_deals_for_mult.columns else "post_valuation"
    mult_ev = industry_valuation_multiple(
        all_deals_for_mult,
        min_obs=max(min_exit_obs // 2, 1),
        lag_quarters=lag_quarters,
        val_col=ev_col,
        out_col="enterprise_value_sales_multiple",
    )
    d = d.merge(mult_ev, on=["industry", "year", "quarter"], how="left")
    d["enterprise_value_sales_multiple"] = d["enterprise_value_sales_multiple"].fillna(d["value_sales_multiple_all"])

    # Optional founder data (Table 5) and VC supply data (Table 6)
    if founders_path is not None:
        fnd = _read(founders_path)
        if "num_founders" in fnd.columns and "log_num_founders" not in fnd.columns:
            fnd["log_num_founders"] = np.log(pd.to_numeric(fnd["num_founders"], errors="coerce").where(lambda s: s > 0))
        if "founder_work_exp" in fnd.columns and "log_founder_work_exp" not in fnd.columns:
            fnd["log_founder_work_exp"] = np.log1p(pd.to_numeric(fnd["founder_work_exp"], errors="coerce").clip(lower=0))
        d = d.merge(fnd, on="company_id", how="left")

    if vc_supply_path is not None:
        vcs = pd.read_csv(vc_supply_path)
        d = d.merge(vcs, on="year", how="left")

    # Time & policy indicators (Tables 6B & 7)
    d["year_quarter"] = d["year"].astype(str) + "Q" + d["quarter"].astype(str)
    d["pension_protection_act"] = (d["year"] > 2006).astype(int)
    d["volcker_401k"] = (d["year"] > 2020).astype(int)
    for a, b in [(1996, 2005), (2006, 2015), (2016, 2023)]:
        d[f"period_{a}_{b}"] = d["year"].between(a, b).astype(int)

    if "sic4" not in d.columns:
        d["sic4"] = d["industry"]

    d = d.dropna(subset=["valuation_sales_multiple", "log_total_equity_raised", "firm_age_ge_5", "generating_revenue"])
    d = d.reset_index(drop=True)

    n_pure_debt = int((d["deal_type"] == 1).sum())
    n_hybrid = int((d["deal_type"] == 2).sum())
    n_pure_eq = int(d["deal_type"].isin([3, 4]).sum())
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
    mfflow_path: str,
    sic_to_sector_path: Optional[str] = None,
    annual_aggregation: bool = True,
) -> pd.DataFrame:
    """
    Merge WRDS mutual-fund fire-sale pressure (wrds_instrument.py) onto the deal sample.
    Supports:
      1. Direct 4-digit SIC x Year aggregation (matching Table 3 & Table A.1 when sample has `sic4`), or
      2. SIC2 -> PitchBook sector crosswalk aggregation (annual or quarterly) when `sic_to_sector_path` is supplied.
    """
    mf = pd.read_csv(mfflow_path)
    mf["sic"] = pd.to_numeric(mf["sic"], errors="coerce")
    mf = mf.dropna(subset=["sic", "year"]).copy()
    mf["sic4"] = mf["sic"].astype(int).astype(str).str.zfill(4)

    out = sample.copy()
    use_sic4_direct = (
        sic_to_sector_path is None
        and "sic4" in out.columns
        and set(out["sic4"].astype(str).unique()) & set(mf["sic4"].unique())
    )

    if use_sic4_direct:
        out["sic4"] = out["sic4"].astype(str).str.zfill(4)
        grp_cols = ["sic4", "year"] if annual_aggregation else ["sic4", "year", "quarter"]
        agg = (
            mf.groupby(grp_cols, observed=True)
            .agg(avg_mf_sales_number=("fire_sale", "mean"), avg_mf_sales_volume=("mfflow_abs", "mean"))
            .reset_index()
        )
    else:
        if sic_to_sector_path is None:
            raise ValueError("Provide sic_to_sector_path when sample does not share 4-digit SIC codes with mfflow.")
        xw = pd.read_csv(sic_to_sector_path)
        if "sic4" in xw.columns:
            xw["sic4"] = xw["sic4"].astype(int).astype(str).str.zfill(4)
            mf = mf.merge(xw[["sic4", "industry"]], on="sic4", how="inner")
        else:
            mf["sic2"] = mf["sic"].astype(int) // 100
            mf = mf.merge(xw[["sic2", "industry"]], on="sic2", how="inner")
        grp_cols = ["industry", "year"] if annual_aggregation else ["industry", "year", "quarter"]
        agg = (
            mf.groupby(grp_cols, observed=True)
            .agg(avg_mf_sales_number=("fire_sale", "mean"), avg_mf_sales_volume=("mfflow_abs", "mean"))
            .reset_index()
        )

    vol = agg.pop("avg_mf_sales_volume")
    # Table A.1: natural logarithm of industry average magnitude of hypothetical mutual fund sales
    agg["log_avg_mf_sales_volume"] = np.where(vol > 0, np.log(vol.where(vol > 0)), np.log1p(vol.clip(lower=0)))
    return out.merge(agg, on=grp_cols, how="left")


def build_loan_spread_sample(loans_path: str, sample: pd.DataFrame) -> pd.DataFrame:
    """
    Build the facility-level venture debt credit spread subsample for Table 9.
    Merges facility-level terms (spread, debt size, maturity, syndication, spread reference,
    security, rate type, business status) with pure debt deals in `sample`.
    """
    loans = _read(loans_path)
    pure_debt = sample[sample["deal_type"] == 1].copy()
    merge_key = "deal_id" if ("deal_id" in loans.columns and "deal_id" in pure_debt.columns) else "company_id"
    sp = loans.merge(
        pure_debt.drop(columns=[c for c in loans.columns if c in pure_debt.columns and c != merge_key]),
        on=merge_key,
        how="inner",
    )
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
    return sp.reset_index(drop=True)
