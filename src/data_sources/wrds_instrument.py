"""
Edmans, Goldstein & Jiang (2012) / Liu & Tian (2022) mutual-fund fire-sale pressure (MFFlow),
built from WRDS data (CRSP Mutual Funds + Thomson Reuters S12 + MFLINKS + CRSP Stock File).

Formula (Section 4.1.2, page 15):
  Flow_{f,q} = (TNA_{f,q} - TNA_{f,q-1} * (1 + R_{f,q})) / TNA_{f,q-1}
  Distressed funds: Flow_{f,q} <= -0.05 (net quarterly outflow >= 5% of lagged TNA), excluding sector funds.
  MFFlow_{i,q} = sum_{f: Flow_{f,q} <= -0.05} [Flow_{f,q} * (Shares_{f,i,q-1} * P_{i,q-1}) / DollarVolume_{i,q}]

Aggregated to 4-digit SIC x Year for Table 3 (plus strictly lagged prior-year y-1 and prior-quarter q-1
specifications for zero-lookahead causal robustness):
  - Average MF sales number: average distressed-fund forced-sale count across stocks in the industry
  - Log(Average MF sales volume): natural log of average hypothetical selling intensity
"""

import re
from typing import Sequence
import numpy as np
import pandas as pd


_SECTOR_LIPPER_CODES = {
    "S", "H", "TK", "UT", "FS", "NR", "RE", "TL", "GL", "AU", "BM", "CG", "CH", "CS", "ID",
}
_SECTOR_NAME_RE = re.compile(
    r"\b("
    r"sector|health|healthcare|biotech|biotechnology|pharma|pharmaceutical|"
    r"technology|tech|energy|oil|gas|utilities|utility|real\s+estate|reit|"
    r"financials|financial\s+services|banking|precious\s+metals|gold|"
    r"natural\s+resources|telecommunications|telecom|communications|"
    r"consumer\s+staples|consumer\s+discretionary|industrials|materials|aerospace|defense"
    r")\b",
    re.IGNORECASE,
)
_SIC_PREFIX_RE = re.compile(r"^(?:sic\s*[:#-]?\s*)?(\d{1,4})(?:\.0+)?(?:\s*$|(?=\s*[-:/]))", re.IGNORECASE)


def normalize_sic4(series: pd.Series) -> pd.Series:
    """
    Canonical 4-digit SIC normalizer handling ints (737 -> '0737'), floats/NaN-promoted
    columns (7372.0 -> '7372'), padded strings (' 7372.0 ' -> '7372'), and labeled
    PitchBook SIC strings ('7372 - Prepackaged Software' -> '7372'). Non-SIC labels
    (e.g. sector names like 'Information Technology') map cleanly to NaN.
    """
    out = pd.Series(np.nan, index=series.index, dtype="object")
    num = pd.to_numeric(series, errors="coerce")
    valid_num = num.notna() & (num >= 1) & (num <= 9999) & np.isclose(num, np.round(num))
    if valid_num.any():
        out.loc[valid_num] = (
            np.round(num.loc[valid_num]).astype(int).astype(str).str.zfill(4)
        )

    rem_mask = (~valid_num) & series.notna()
    if rem_mask.any():
        def _parse_str(val) -> object:
            s = str(val).strip()
            if not s or s.lower() in {"nan", "none", "<na>"}:
                return np.nan
            m = _SIC_PREFIX_RE.match(s)
            if m:
                code_int = int(m.group(1))
                if 1 <= code_int <= 9999:
                    return f"{code_int:04d}"
            return np.nan

        out.loc[rem_mask] = series.loc[rem_mask].map(_parse_str)
    return out


def normalize_sic2(series: pd.Series) -> pd.Series:
    """
    Canonical 2-digit SIC normalizer: accepts either 1-2 digit SIC2 codes (7 -> '07', 73.0 -> '73')
    or 3-4 digit SIC4 codes (737 -> '07', 7372 -> '73').
    """
    out = pd.Series(np.nan, index=series.index, dtype="object")
    num = pd.to_numeric(series, errors="coerce")
    valid_2 = num.notna() & (num >= 1) & (num <= 99) & np.isclose(num, np.round(num))
    if valid_2.any():
        out.loc[valid_2] = np.round(num.loc[valid_2]).astype(int).astype(str).str.zfill(2)

    rem = ~valid_2
    if rem.any():
        sic4 = normalize_sic4(series.loc[rem])
        has_4 = sic4.notna()
        if has_4.any():
            out.loc[sic4.index[has_4]] = sic4.loc[has_4].astype(str).str.slice(0, 2)
    return out


def _detect_sector_fund(df: pd.DataFrame) -> pd.Series:
    """
    Identify sector/industry-specialized mutual funds from explicit `is_sector_fund` flags,
    CRSP/Lipper objective codes (`crsp_obj_cd` starting with 'ES', Lipper sector codes),
    or fund names, following Edmans, Goldstein & Jiang (2012).
    """
    is_sec = pd.Series(False, index=df.index, dtype=bool)

    if "is_sector_fund" in df.columns:
        col = df["is_sector_fund"]
        if pd.api.types.is_bool_dtype(col):
            is_sec = is_sec | col.fillna(False)
        else:
            num = pd.to_numeric(col, errors="coerce")
            str_flag = col.fillna("").astype(str).str.strip().str.lower().isin({"true", "t", "yes", "y", "1"})
            is_sec = is_sec | num.fillna(0.0).ne(0.0) | str_flag

    if "crsp_obj_cd" in df.columns:
        obj = df["crsp_obj_cd"].fillna("").astype(str).str.strip().str.upper()
        is_sec = is_sec | obj.str.startswith("ES")

    for obj_col in ("lipper_obj_cd", "lipper_class", "lipper_class_name", "wbrger_obj_cd", "si_obj_cd"):
        if obj_col in df.columns:
            lval = df[obj_col].fillna("").astype(str).str.strip()
            l_up = lval.str.upper()
            is_sec = is_sec | l_up.isin(_SECTOR_LIPPER_CODES) | lval.str.contains("sector|specialty", case=False, regex=True)

    if "fund_name" in df.columns:
        fn = df["fund_name"].fillna("").astype(str)
        is_sec = is_sec | fn.str.contains(_SECTOR_NAME_RE)

    return is_sec.astype(bool)


def compute_quarterly_fund_flows(monthly_tna_ret: pd.DataFrame) -> pd.DataFrame:
    """
    Convert CRSP monthly TNA and return data (`fundno, caldt, mtna, mret` plus optional
    `is_sector_fund`, `crsp_obj_cd`, `lipper_obj_cd`, `fund_name`) into quarterly net flows:
      Flow_{f,q} = (TNA_{f,q} - TNA_{f,q-1} * (1 + R_{f,q})) / TNA_{f,q-1}.
    Preserves sector-fund classifications across monthly-to-quarterly aggregation.
    """
    df = monthly_tna_ret.copy()
    df["caldt"] = pd.to_datetime(df["caldt"])
    df["mtna"] = pd.to_numeric(df["mtna"], errors="coerce")
    df["mret"] = pd.to_numeric(df["mret"], errors="coerce").fillna(0.0)
    df["_is_sector_fund"] = _detect_sector_fund(df)
    df = df.dropna(subset=["fundno", "caldt", "mtna"]).sort_values(["fundno", "caldt"])
    df["year"] = df["caldt"].dt.year.astype(int)
    df["quarter"] = df["caldt"].dt.quarter.astype(int)
    df["gross_r"] = 1.0 + df["mret"]

    q = (
        df.groupby(["fundno", "year", "quarter"], observed=True)
        .agg(
            tna_end=("mtna", "last"),
            qret=("gross_r", "prod"),
            is_sector_fund=("_is_sector_fund", "any"),
        )
        .reset_index()
        .sort_values(["fundno", "year", "quarter"])
    )
    # If a fund is classified as a sector fund in any period, exclude it consistently across quarters
    q["is_sector_fund"] = q.groupby("fundno", observed=True)["is_sector_fund"].transform("any").astype(bool)
    q["qret"] -= 1.0
    q["tna_lag"] = q.groupby("fundno")["tna_end"].shift(1)
    # Ensure consecutive quarters
    t_idx = q["year"] * 4 + q["quarter"]
    consec = t_idx - t_idx.groupby(q["fundno"]).shift(1) == 1
    q = q[consec & (q["tna_lag"] > 0)].copy()
    q["flow"] = (q["tna_end"] - q["tna_lag"] * (1.0 + q["qret"])) / q["tna_lag"]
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
    fund_flows : DataFrame with [fundno, year, quarter, flow] (+ optional sector-fund indicators)
    holdings   : DataFrame with [fundno, permno, year, quarter, shares] (as of quarter-end q-1)
    stock_q    : DataFrame with [permno, year, quarter, prc_lag, dollar_volume, sic]
    outflow_cut: Severe distress cutoff (-0.05 = 5% quarterly outflow, Edmans et al. 2012)
    """
    is_sec = _detect_sector_fund(fund_flows)
    f = fund_flows[(~is_sec) & (fund_flows["flow"] <= outflow_cut)].copy()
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
    if len(out) > 0:
        cut = out.groupby(["year", "quarter"], observed=True)["mfflow"].transform(lambda s: s.quantile(0.10))
        out["fire_sale"] = (out["mfflow"] <= cut).astype(int)
    else:
        out["fire_sale"] = pd.Series(dtype=int)
    return out


def aggregate_mfflow_panel(mfflow_df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """
    Canonical mutual-fund forced-sales aggregator shared across WRDS extraction and
    PitchBook sample attachment (`attach_instrument`), guaranteeing identical values:
      - avg_mf_sales_number: mean distressed-fund sales count (`fire_sale_count` when present,
        else pre-aggregated `avg_mf_sales_number`, else `fire_sale` indicator)
      - avg_mf_sales_volume: mean `mfflow_abs` (or `avg_mf_sales_volume`)
      - log_avg_mf_sales_volume: natural log of strictly positive `avg_mf_sales_volume` (NaN if <= 0)
    """
    df = mfflow_df.copy()
    gcols = list(group_cols)

    if "avg_mf_sales_number" in df.columns and "fire_sale_count" not in df.columns:
        count_col = "avg_mf_sales_number"
    elif "fire_sale_count" in df.columns:
        count_col = "fire_sale_count"
    elif "fire_sale" in df.columns:
        count_col = "fire_sale"
    else:
        raise ValueError("MFFlow DataFrame must contain 'fire_sale_count', 'fire_sale', or 'avg_mf_sales_number'.")

    df[count_col] = pd.to_numeric(df[count_col], errors="coerce")

    if "avg_mf_sales_volume" in df.columns and "mfflow_abs" not in df.columns:
        vol_col = "avg_mf_sales_volume"
        df[vol_col] = pd.to_numeric(df[vol_col], errors="coerce")
        agg = (
            df.groupby(gcols, observed=True)
            .agg(avg_mf_sales_number=(count_col, "mean"), avg_mf_sales_volume=(vol_col, "mean"))
            .reset_index()
        )
        vol = agg["avg_mf_sales_volume"]
        agg["log_avg_mf_sales_volume"] = np.where(vol > 0, np.log(vol.where(vol > 0)), np.nan)
    elif "mfflow_abs" in df.columns:
        df["mfflow_abs"] = pd.to_numeric(df["mfflow_abs"], errors="coerce")
        agg = (
            df.groupby(gcols, observed=True)
            .agg(avg_mf_sales_number=(count_col, "mean"), avg_mf_sales_volume=("mfflow_abs", "mean"))
            .reset_index()
        )
        vol = agg["avg_mf_sales_volume"]
        agg["log_avg_mf_sales_volume"] = np.where(vol > 0, np.log(vol.where(vol > 0)), np.nan)
    elif "log_avg_mf_sales_volume" in df.columns:
        df["log_avg_mf_sales_volume"] = pd.to_numeric(df["log_avg_mf_sales_volume"], errors="coerce")
        agg = (
            df.groupby(gcols, observed=True)
            .agg(
                avg_mf_sales_number=(count_col, "mean"),
                log_avg_mf_sales_volume=("log_avg_mf_sales_volume", "mean"),
            )
            .reset_index()
        )
        agg["avg_mf_sales_volume"] = np.exp(agg["log_avg_mf_sales_volume"])
    else:
        raise ValueError("MFFlow DataFrame must contain 'mfflow_abs', 'avg_mf_sales_volume', or 'log_avg_mf_sales_volume'.")

    return agg


def aggregate_mfflow_sic4_annual(mfflow_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate stock-quarter MFFlow shocks to the 4-digit SIC x Year level as in Table 3 & Table A.1.
    """
    df = mfflow_df.copy()
    sic_src = df["sic4"] if "sic4" in df.columns else df["sic"]
    df["sic4"] = normalize_sic4(sic_src)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["sic4", "year"]).copy()
    df["year"] = df["year"].astype(int)
    return aggregate_mfflow_panel(df, ["sic4", "year"])


def aggregate_mfflow_sic4_prior_year(mfflow_df: pd.DataFrame, lag_years: int = 1) -> pd.DataFrame:
    """
    Aggregate MFFlow shocks to 4-digit SIC x Year and shift forward by `lag_years` (default 1)
    so calendar year t-1 forced sales instrument year-t deals with zero intra-year look-ahead.
    """
    agg = aggregate_mfflow_sic4_annual(mfflow_df).copy()
    agg["year"] = agg["year"] + int(lag_years)
    return agg


def aggregate_mfflow_sic4_quarterly_lagged(mfflow_df: pd.DataFrame, lag_quarters: int = 1) -> pd.DataFrame:
    """
    Aggregate stock-quarter MFFlow shocks to 4-digit SIC x Quarter and shift forward by `lag_quarters`
    (default 1 quarter, matching `industry_valuation_multiple(lag_quarters=1)`), eliminating any
    intra-year forward-looking information.
    """
    if "quarter" not in mfflow_df.columns:
        raise ValueError("Quarterly lagged MFFlow aggregation requires a 'quarter' column.")
    df = mfflow_df.copy()
    sic_src = df["sic4"] if "sic4" in df.columns else df["sic"]
    df["sic4"] = normalize_sic4(sic_src)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["quarter"] = pd.to_numeric(df["quarter"], errors="coerce")
    df = df.dropna(subset=["sic4", "year", "quarter"]).copy()
    df["year"] = df["year"].astype(int)
    df["quarter"] = df["quarter"].astype(int)

    agg = aggregate_mfflow_panel(df, ["sic4", "year", "quarter"])
    if lag_quarters:
        t = agg["year"] * 4 + (agg["quarter"] - 1) + int(lag_quarters)
        agg["year"], agg["quarter"] = t // 4, (t % 4) + 1
    return agg


def pull_from_wrds(start: int = 1995, end: int = 2023):  # pragma: no cover - needs WRDS credentials
    import wrds

    db = wrds.Connection()
    flows = db.raw_sql(
        f"""SELECT m.crsp_fundno AS fundno, m.caldt, m.mtna, m.mret,
                   s.crsp_obj_cd, s.lipper_obj_cd, s.lipper_class_name, h.fund_name
            FROM crsp.monthly_tna_ret_nav AS m
            LEFT JOIN crsp.fund_style AS s
              ON m.crsp_fundno = s.crsp_fundno
             AND m.caldt BETWEEN s.begdt AND COALESCE(s.enddt, '9999-12-31')
            LEFT JOIN crsp.fund_hdr AS h
              ON m.crsp_fundno = h.crsp_fundno
            WHERE m.caldt BETWEEN '{start}-01-01' AND '{end}-12-31'"""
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
