"""
Edmans, Goldstein & Jiang (2012) / Liu & Tian (2022) mutual-fund fire-sale pressure (MFFlow),
built from WRDS data (CRSP Mutual Funds + Thomson Reuters S12 + MFLINKS + CRSP Stock File).

Formula (Section 4.1.2, page 15):
  Flow_{f,q} = (TNA_{f,q} - TNA_{f,q-1} * (1 + R_{f,q})) / TNA_{f,q-1}
  Distressed funds: Flow_{f,q} <= -0.05 (net quarterly outflow >= 5% of lagged TNA), excluding sector funds.
  MFFlow_{i,q} = sum_{f: Flow_{f,q} <= -0.05} [Flow_{f,q} * (Shares_{f,i,q-1} * P_{i,q-1}) / DollarVolume_{i,q}]

Aggregated to 4-digit SIC x Year for Table 3:
  - Average MF sales number: frequency of forced-sale events across stocks in the SIC4 industry
  - Log(Average MF sales volume): natural log of average hypothetical selling intensity
"""

import numpy as np
import pandas as pd


def compute_quarterly_fund_flows(monthly_tna_ret: pd.DataFrame) -> pd.DataFrame:
    """
    Convert CRSP monthly TNA and return data (`fundno, caldt, mtna, mret`) into quarterly net flows:
      Flow_{f,q} = (TNA_{f,q} - TNA_{f,q-1} * (1 + R_{f,q})) / TNA_{f,q-1}.
    """
    df = monthly_tna_ret.copy()
    df["caldt"] = pd.to_datetime(df["caldt"])
    df["mtna"] = pd.to_numeric(df["mtna"], errors="coerce")
    df["mret"] = pd.to_numeric(df["mret"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["fundno", "caldt", "mtna"]).sort_values(["fundno", "caldt"])
    df["year"] = df["caldt"].dt.year.astype(int)
    df["quarter"] = df["caldt"].dt.quarter.astype(int)
    df["gross_r"] = 1.0 + df["mret"]

    q = (
        df.groupby(["fundno", "year", "quarter"], observed=True)
        .agg(tna_end=("mtna", "last"), qret=("gross_r", "prod"))
        .reset_index()
        .sort_values(["fundno", "year", "quarter"])
    )
    q["qret"] -= 1.0
    q["tna_lag"] = q.groupby("fundno")["tna_end"].shift(1)
    # Ensure consecutive quarters
    t_idx = q["year"] * 4 + q["quarter"]
    consec = t_idx - t_idx.groupby(q["fundno"]).shift(1) == 1
    q = q[consec & (q["tna_lag"] > 0)].copy()
    q["flow"] = (q["tna_end"] - q["tna_lag"] * (1.0 + q["qret"])) / q["tna_lag"]
    if "is_sector_fund" not in q.columns:
        q["is_sector_fund"] = False
    return q[["fundno", "year", "quarter", "flow", "is_sector_fund"]]


def compute_mfflow(
    fund_flows: pd.DataFrame,
    holdings: pd.DataFrame,
    stock_q: pd.DataFrame,
    outflow_cut: float = -0.05,
) -> pd.DataFrame:
    """
    Compute stock-quarter hypothetical selling pressure MFFlow_{i,q}.

    Parameters
    ----------
    fund_flows : DataFrame with [fundno, year, quarter, flow, is_sector_fund]
    holdings   : DataFrame with [fundno, permno, year, quarter, shares] (as of quarter-end q-1)
    stock_q    : DataFrame with [permno, year, quarter, prc_lag, dollar_volume, sic]
    outflow_cut: Severe distress cutoff (-0.05 = 5% quarterly outflow, Edmans et al. 2012)
    """
    f = fund_flows[(~fund_flows["is_sector_fund"]) & (fund_flows["flow"] <= outflow_cut)].copy()
    h = holdings.copy()
    # Roll quarter-end q-1 holdings forward by 1 quarter to match quarter-q fund outflows
    t = h["year"] * 4 + (h["quarter"] - 1) + 1
    h["year"], h["quarter"] = t // 4, (t % 4) + 1

    m = h.merge(f, on=["fundno", "year", "quarter"], how="inner").merge(
        stock_q, on=["permno", "year", "quarter"], how="inner"
    )
    m = m[m["dollar_volume"] > 0].copy()
    m["press"] = m["flow"] * m["shares"] * m["prc_lag"].abs()
    m["n_distressed_funds"] = 1

    out = (
        m.groupby(["permno", "year", "quarter", "sic", "dollar_volume"], observed=True)
        .agg(press=("press", "sum"), fire_sale_count=("n_distressed_funds", "sum"))
        .reset_index()
    )
    out["mfflow"] = out["press"] / out["dollar_volume"]
    out["mfflow_abs"] = out["mfflow"].abs()
    cut = out.groupby(["year", "quarter"], observed=True)["mfflow"].transform(lambda s: s.quantile(0.10))
    out["fire_sale"] = (out["mfflow"] <= cut).astype(int)
    return out


def aggregate_mfflow_sic4_annual(mfflow_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate stock-quarter MFFlow shocks to the 4-digit SIC x Year level as in Table 3 & Table A.1:
      - avg_mf_sales_number: industry average frequency of hypothetical mutual fund forced sales
      - log_avg_mf_sales_volume: natural log of industry average magnitude of hypothetical mutual fund sales
    """
    df = mfflow_df.copy()
    df["sic4"] = pd.to_numeric(df["sic"], errors="coerce").dropna().astype(int).astype(str).str.zfill(4)
    count_col = "fire_sale_count" if "fire_sale_count" in df.columns else "fire_sale"
    agg = (
        df.groupby(["sic4", "year"], observed=True)
        .agg(avg_mf_sales_number=(count_col, "mean"), avg_mf_sales_volume=("mfflow_abs", "mean"))
        .reset_index()
    )
    vol = agg["avg_mf_sales_volume"]
    agg["log_avg_mf_sales_volume"] = np.where(vol > 0, np.log(vol.where(vol > 0)), np.nan)
    return agg


def pull_from_wrds(start: int = 1995, end: int = 2023):  # pragma: no cover - needs WRDS credentials
    import wrds

    db = wrds.Connection()
    flows = db.raw_sql(
        f"""SELECT crsp_fundno AS fundno, caldt, mtna, mret
            FROM crsp.monthly_tna_ret_nav
            WHERE caldt BETWEEN '{start}-01-01' AND '{end}-12-31'"""
    )
    s12 = db.raw_sql(
        f"""SELECT fundno AS s12_fundno, rdate, cusip, shares
            FROM tfn.s12
            WHERE rdate BETWEEN '{start}-01-01' AND '{end}-12-31'"""
    )
    msf = db.raw_sql(
        f"""SELECT permno, cusip, date, prc, vol, hsiccd AS sic
            FROM crsp.msf
            WHERE date BETWEEN '{start}-01-01' AND '{end}-12-31'"""
    )
    return flows, s12, msf
