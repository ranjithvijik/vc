# Data Sources: Obtaining Inputs for an Empirical Replication

The paper's core deal-level dataset comes from proprietary **PitchBook**, **WRDS (CRSP / Thomson Reuters S12)**, **Crunchbase**, **NVCA**, and **Preqin** extracts that require institutional or commercial licenses and cannot be redistributed. This document details what to export from each source, where to save it, and how to run the full replication pipeline (`main.py`) directly on real data.

| Input | Paper Tables | Source | Access | Loader / Function |
|---|---|---|---|---|
| VC equity, hybrid, and debt deals (1996–2023) | All | PitchBook | University or commercial license | `pitchbook_loader.build_sample()` |
| IPO and M&A valuations & revenue (lagged $t-1$ multiple) | All | PitchBook | Same | `industry_valuation_multiple(lag_quarters=1)` |
| Founder team size, PhD/MBA degrees, work experience | Table 5 | Crunchbase / PitchBook People | License (`N = 38,145` / `16,868`) | `build_sample(..., founders_path=...)` |
| Annual VC commitments, fundraising, fund count, dry powder | Table 6A | PitchBook / NVCA / Preqin | NVCA Yearbook free; Preqin licensed | `build_sample(..., vc_supply_path=...)` |
| Mutual-fund fire-sale instruments (`MFFlow`, count & log vol) | Table 3 | CRSP MF + Thomson S12 + CRSP Stock | WRDS license | `wrds_instrument.py` + `attach_instrument()` |
| SIC4 (or SIC2) → PitchBook sector crosswalk | Table 3 | Direct `sic4` or CSV crosswalk | Built locally if SIC4 absent in PitchBook | `attach_instrument()` |
| Loan facility terms: spread, size, maturity, syndication, FEs | Table 9 | PitchBook (Debt facility details) | Same (`N = 1,420` / `1,323`) | `build_loan_spread_sample()` |
| Form D private offerings (2008+) | Optional proxy | SEC EDGAR | Free | `fetch_public_data.py` |
| Public P/S and EV/S multiples by industry | Optional proxy | Damodaran, NYU Stern | Free | `fetch_public_data.py` |
| Prime rate, 10-year Treasury, Baa spread | Macro context | FRED | Free | `fetch_public_data.py` |

---

## 1. PitchBook Exports

Save your exported CSV or Excel files under `data/raw/pitchbook/` (ignored by `.gitignore`):

1. **`deals.csv`** — Financing rounds completed between 1996 and 2023 for North American companies founded in 1995 or later (Table A.2 Steps 1–5):
   - **Equity deals:** `Deal Class = Venture Capital` and `Deal Type` in `{Early Stage VC, Later Stage VC, Seed Round}`. Deals with `Debt Raised in Round > 0` are automatically reclassified as **hybrid deals** (and combined into `debt_round = 1` with `0 < debt_ratio < 1`).
   - **Debt deals:** `Deal Type = Debt` with purpose (`Deal Type 2`) in `{Convertible Debt, Merger & Acquisition, General, PPP, Debt Conversion, Refinancing, Repayment, Leveraged Recapitalization, Mezzanine}`.
   - **Columns:** `Deal ID, Company ID, Deal Date, Deal Type, Deal Type 2, Deal Class, Deal Size, Debt Raised in Round, Primary Industry Sector, Primary Industry Code (SIC4), Revenue, Post Valuation, Enterprise Value, VC Raised, New Investors, Investors, Year Founded, Business Status`.
   - `build_sample()` automatically enforces Table A.2 Step 4 (restricting to companies that receive at least one VC equity round), preserves `Enterprise Value` across `deals.csv` and `exits.csv` for Table 10 Panel B (explicitly flagging Panel B if `Enterprise Value` is omitted), computes `total_equity_raised` as equity raised in the **prior deal** (Table A.1), and computes `log_revenue` and `log_prior_valuation` on positive values for Table 10 Panel C.
2. **`exits.csv`** — Completed IPO and M&A deals with both `Post Valuation` and positive `Revenue`:
   - **Columns:** `Deal Date, Primary Industry Sector, Post Valuation, Revenue` (plus `Enterprise Value` if available for Table 10 Panel B).
   - `industry_valuation_multiple(..., min_obs=10, lag_quarters=1)` requires at least 10 observations per sector-quarter and matches each financing round in quarter $t$ to its sector's median multiple in quarter $t-1$.
3. **`loans.csv`** (for Table 9) — Debt facility terms linked by `Deal ID`:
   - **Columns:** `Deal ID, Spread, Deal Size, Maturity, Syndicated, Business Status, Spread Reference, Security, Rate Type`.
4. **`founders.csv`** (optional, for Table 5) — Company-level founder attributes from Crunchbase:
   - **Columns:** `Company ID, num_founders, phd_founder, mba_founder, founder_work_exp`.
5. **`vc_supply.csv`** (optional, for Table 6 Panel A) — Annual aggregate VC capital supply series keyed by `year`:
   - **Columns:** `year, log_total_vc_commitments, log_us_vc_fund_raised, log_num_vc_funds, log_vc_dry_powder`.

If your PitchBook export uses different headers, update `COLUMN_MAP` in `src/data_sources/pitchbook_loader.py`.

### Verification Against Table A.2
Before running regressions on a full North American PitchBook extract, compare `sample.attrs["table_a2_steps"]` against Table A.2:
- Step 1: `158,763` VC equity deals (`10,386` hybrid + `148,377` pure equity)
- Step 2: `68,557` debt deals
- Step 3: `227,320` combined deals
- Step 4: `171,444` restricted to VC-backed startups
- Step 5: `163,758` rounds in 1996–2023
- Steps 6–7: **`129,965`** final observations (`9,492` pure debt + `8,456` hybrid = `17,948` debt deals [13.81%], and `112,017` pure equity deals [86.19%])

---

## 2. Mutual-Fund Forced-Sales Instrument (WRDS)

Following Edmans, Goldstein & Jiang (2012) and Liu & Tian (2022), Table 3 instruments industry valuations with non-fundamental price pressure from distressed mutual funds experiencing quarterly net outflows of at least 5% of lagged TNA:

1. `wrds_instrument.compute_quarterly_fund_flows()` converts CRSP monthly fund TNA and returns (`crsp.monthly_tna_ret_nav` joined with `crsp.fund_style` / `crsp.fund_hdr`) into quarterly net flows while strictly preserving sector-fund exclusions (`is_sector_fund`, `ES*` CRSP objective codes, Lipper sector codes, and sector fund names).
2. `wrds_instrument.compute_mfflow()` merges distressed non-sector fund flows (`flow <= -0.05`) with lagged Thomson Reuters S12 holdings (`tfn.s12` linked via `MFLINKS`) and CRSP stock volume (`crsp.msf`).
3. `wrds_instrument.aggregate_mfflow_panel()` (shared identically by `aggregate_mfflow_sic4_annual()` and `pitchbook_loader.attach_instrument()`) aggregates stock-quarter shocks to the **4-digit SIC × Year** level (`avg_mf_sales_number` and `log_avg_mf_sales_volume`) alongside strictly lagged zero-lookahead **prior-year (`y - 1`)** and **prior-quarter (`q - 1`)** instruments (`--iv-timing {annual,lag1y,lag1q,quarterly}`), preserving `sample.attrs["table_a2_steps"]` throughout.

---

## 3. Free Public Auxiliary Series

On a machine with internet access:

```bash
python -m src.data_sources.fetch_public_data --email you@university.edu
```

This downloads SEC Form D private-offering filings (2008Q1+), Damodaran public-company price-to-sales benchmarks, and quarterly FRED interest-rate series (`DPRIME`, `DGS10`, `BAA10Y`). Note that Form D lacks valuations and VC-backing indicators, and Damodaran multiples are annual public-market aggregates rather than quarterly IPO/M&A exit multiples.

---

## 4. Running the Full Pipeline on Real Data

Once your extracts are saved in `data/raw/`, run all 10 main tables and Appendix Tables A.2–A.3 in one command:

```bash
python main.py \
  --deals data/raw/pitchbook/deals.csv \
  --exits data/raw/pitchbook/exits.csv \
  --companies data/raw/pitchbook/companies.csv \
  --founders data/raw/crunchbase/founders.csv \
  --vc-supply data/raw/vc_supply.csv \
  --mfflow data/raw/wrds/mfflow.csv \
  --loans data/raw/pitchbook/loans.csv
```

**Data-use reminder:** PitchBook, WRDS, Crunchbase, and Preqin licenses prohibit redistributing raw microdata. Keep `data/raw/` local and untracked.
