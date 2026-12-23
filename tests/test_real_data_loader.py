"""
Comprehensive data-engineering and integration tests for real PitchBook & WRDS data loaders
(`src/data_sources/pitchbook_loader.py`, `src/data_sources/wrds_instrument.py`, and CLI pipeline).
Can be executed via `python -m unittest tests/test_real_data_loader.py` or as a CLI script:
`python tests/test_real_data_loader.py /tmp/mock_pitchbook_dir`.
"""

import io
import os
import re
import sys
import tempfile
import unittest
import zipfile
from unittest import mock
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import VCReplicationConfig
from src.data_sources.pitchbook_loader import (
    build_sample,
    attach_instrument,
    build_loan_spread_sample,
    industry_valuation_multiple,
)
from src.data_sources.wrds_instrument import (
    compute_quarterly_fund_flows,
    compute_mfflow,
    aggregate_mfflow_sic4_annual,
    aggregate_mfflow_sic4_prior_year,
    aggregate_mfflow_sic4_quarterly_lagged,
    normalize_sic4,
)
from src.data_sources import fetch_public_data
from src.models_ols_fe import OLSFixedEffectsEstimator, compute_summary_stats_table1
from src.models_iv_2sls import IV2SLSEstimator
from src.robustness import RobustnessSuite
from src.pdf_report import build_pdf_replication_report
from main import run_pipeline, _df_to_gfm_markdown


def make_mock(tmp: str) -> None:
    rng = np.random.default_rng(0)
    n = 6000
    secs = ["Information Technology", "Healthcare", "B2B", "B2C", "Energy"]
    dates = pd.to_datetime("2010-01-01") + pd.to_timedelta(rng.integers(0, 365 * 12, n), "D")
    kind = rng.choice(["Early Stage VC", "Later Stage VC", "Seed Round", "Debt - General"], n, p=[0.4, 0.3, 0.2, 0.1])

    deals_df = pd.DataFrame({
        "Deal ID": np.arange(n),
        "Company ID": rng.integers(0, 1500, n),
        "Deal Date": dates,
        "Deal Type": kind,
        "Deal Type 2": np.where(kind == "Debt - General", "General", ""),
        "Deal Size": rng.gamma(2, 5, n),
        "Debt Raised in Round": np.where((kind != "Debt - General") & (rng.random(n) < 0.08), rng.gamma(2, 1, n), 0.0),
        "Primary Industry Sector": rng.choice(secs, n),
        "Revenue": np.where(rng.random(n) < 0.7, rng.gamma(2, 3, n), 0.0),
        "Post Valuation": rng.gamma(3, 20, n),
        "VC Raised": rng.gamma(2, 3, n),
        "New Investors": np.where(rng.random(n) < 0.7, "Fund X", ""),
        "Year Founded": rng.integers(1998, 2012, n),
        "Business Status": rng.choice(["Generating Revenue", "Startup", "Profitable", "Product Development"], n),
    })
    # Append 50 pure-debt deals to a non-VC-backed borrower (Company ID = 999999) to test Table A.2 Step 4
    non_vc_debt = deals_df.iloc[:50].copy()
    non_vc_debt["Deal ID"] = np.arange(n, n + 50)
    non_vc_debt["Company ID"] = 999999
    non_vc_debt["Deal Type"] = "Debt - General"
    non_vc_debt["Deal Type 2"] = "General"
    pd.concat([deals_df, non_vc_debt], ignore_index=True).to_csv(f"{tmp}/deals.csv", index=False)

    m = 8000
    pd.DataFrame({
        "Deal Date": pd.to_datetime("2009-01-01") + pd.to_timedelta(rng.integers(0, 365 * 14, m), "D"),
        "Primary Industry Sector": rng.choice(secs, m),
        "Post Valuation": rng.gamma(3, 100, m),
        "Revenue": rng.gamma(2, 30, m),
    }).to_csv(f"{tmp}/exits.csv", index=False)

    q = pd.MultiIndex.from_product(
        [range(2009, 2024), [1, 2, 3, 4], range(250)], names=["year", "quarter", "permno"]
    ).to_frame(index=False)
    q["sic"] = rng.choice([3570, 7370, 2830, 8000, 1311, 5900, 5000], len(q))
    q["mfflow"] = rng.normal(size=len(q))
    q["mfflow_abs"] = q["mfflow"].abs() + 0.05
    q["fire_sale"] = (q["mfflow"] < -1.28).astype(int)
    q.to_csv(f"{tmp}/mfflow.csv", index=False)

    pd.DataFrame({
        "sic2": [35, 73, 28, 80, 13, 59, 50],
        "industry": [
            "Information Technology", "Information Technology", "Healthcare", "Healthcare", "Energy", "B2C", "B2B"
        ],
    }).to_csv(f"{tmp}/xwalk.csv", index=False)

    # Mock founders (Table 5) and annual VC supply (Table 6)
    comp_ids = np.arange(0, 1500)
    pd.DataFrame({
        "Company ID": comp_ids,
        "num_founders": rng.choice([1, 2, 3, 4], len(comp_ids)),
        "phd_founder": rng.integers(0, 2, len(comp_ids)),
        "mba_founder": rng.integers(0, 2, len(comp_ids)),
        "founder_work_exp": rng.gamma(2.0, 4.0, len(comp_ids)),
    }).to_csv(f"{tmp}/founders.csv", index=False)

    yrs = np.arange(2009, 2024)
    pd.DataFrame({
        "year": yrs,
        "log_total_vc_commitments": np.linspace(9.5, 11.5, len(yrs)),
        "log_us_vc_fund_raised": np.linspace(9.6, 11.7, len(yrs)),
        "log_num_vc_funds": np.linspace(5.5, 6.8, len(yrs)),
        "log_vc_dry_powder": np.linspace(10.2, 12.1, len(yrs)),
    }).to_csv(f"{tmp}/vc_supply.csv", index=False)

    debt_ids = deals_df.loc[deals_df["Deal Type"] == "Debt - General", "Deal ID"].to_numpy()
    pd.DataFrame({
        "Deal ID": debt_ids,
        "Spread": rng.uniform(250, 950, len(debt_ids)),
        "Deal Size": rng.gamma(2, 4, len(debt_ids)) + 0.5,
        "Maturity": rng.choice([24, 36, 48, 60], len(debt_ids)),
        "Syndicated": rng.integers(0, 2, len(debt_ids)),
        "Spread Reference": rng.choice(["Prime", "LIBOR", "SOFR"], len(debt_ids)),
        "Security": rng.choice(["Senior Secured", "Subordinated"], len(debt_ids)),
        "Rate Type": rng.choice(["Floating", "Fixed"], len(debt_ids)),
    }).to_csv(f"{tmp}/loans.csv", index=False)


class TestRealDataLoader(unittest.TestCase):
    def test_01_lagged_industry_multiple_cross_year_boundary_and_min_obs(self):
        exits = pd.DataFrame({
            # 12 exits in 2019 Q4 (multiple = 4.0) -> should map to 2020 Q1!
            # 11 exits in 2020 Q1 (multiple = 7.0) -> should map to 2020 Q2!
            # Only 9 exits in 2020 Q2 (multiple = 99.0) -> must be DROPPED by min_obs=10!
            "deal_date": ["2019-11-15"] * 12 + ["2020-02-10"] * 11 + ["2020-05-10"] * 9,
            "industry": ["Tech"] * 32,
            "post_valuation": [40.0] * 12 + [70.0] * 11 + [990.0] * 9,
            "revenue": [10.0] * 32,
        })
        mult = industry_valuation_multiple(exits, min_obs=10, lag_quarters=1)
        self.assertEqual(len(mult), 2)
        q1_2020 = mult[(mult["year"] == 2020) & (mult["quarter"] == 1)]
        q2_2020 = mult[(mult["year"] == 2020) & (mult["quarter"] == 2)]
        q3_2020 = mult[(mult["year"] == 2020) & (mult["quarter"] == 3)]
        self.assertAlmostEqual(float(q1_2020["valuation_sales_multiple"].iloc[0]), 4.0)
        self.assertAlmostEqual(float(q2_2020["valuation_sales_multiple"].iloc[0]), 7.0)
        self.assertEqual(len(q3_2020), 0)

    def test_02_table_a2_vc_backed_filter_and_hybrid_reclassification(self):
        with tempfile.TemporaryDirectory() as tmp:
            deals = pd.DataFrame({
                "Deal ID": [1, 2, 3, 4],
                "Company ID": [10, 10, 10, 99],  # Company 99 only has debt (no VC backing!)
                "Deal Date": ["2020-04-10", "2020-05-15", "2020-06-20", "2020-05-01"],
                "Deal Type": ["Seed Round", "Early Stage VC", "Debt - General", "Debt - General"],
                "Deal Type 2": ["", "", "General", "General"],
                "Deal Class": ["Venture Capital", "Venture Capital", "Debt", "Debt"],
                "Deal Size": [2.0, 10.0, 5.0, 4.0],
                "Debt Raised in Round": [0.0, 3.0, 0.0, 0.0],  # Deal 2 is hybrid (3 / 10 = 0.30)!
                "Primary Industry Sector": ["Tech"] * 4,
                "Revenue": [1.0, 2.0, 3.0, 2.0],
                "Post Valuation": [8.0, 40.0, 45.0, 20.0],
                "VC Raised": [2.0, 7.0, 0.0, 0.0],
                "New Investors": ["VC_A", "", "", ""],
                "Year Founded": [2018, 2018, 2018, 2017],
            })
            exits = pd.DataFrame({
                "Deal Date": ["2020-02-01"] * 12,
                "Primary Industry Sector": ["Tech"] * 12,
                "Post Valuation": [60.0] * 12,
                "Revenue": [10.0] * 12,
            })
            deals.to_csv(f"{tmp}/deals.csv", index=False)
            exits.to_csv(f"{tmp}/exits.csv", index=False)

            s = build_sample(f"{tmp}/deals.csv", f"{tmp}/exits.csv")
            self.assertNotIn(99, set(s["company_id"].unique()))
            self.assertEqual(len(s), 3)
            s = s.sort_values("deal_date").reset_index(drop=True)
            # Deal 1: Pure equity outsider (deal_type=4, debt_round=0, debt_ratio=0)
            self.assertEqual(int(s.loc[0, "deal_type"]), 4)
            self.assertEqual(int(s.loc[0, "debt_round"]), 0)
            self.assertAlmostEqual(float(s.loc[0, "debt_ratio"]), 0.0)
            # Deal 2: Hybrid (deal_type=2, debt_round=1, debt_ratio=0.30)
            self.assertEqual(int(s.loc[1, "deal_type"]), 2)
            self.assertEqual(int(s.loc[1, "debt_round"]), 1)
            self.assertAlmostEqual(float(s.loc[1, "debt_ratio"]), 0.30)
            # Deal 3: Pure debt (deal_type=1, debt_round=1, debt_ratio=1.0)
            self.assertEqual(int(s.loc[2, "deal_type"]), 1)
            self.assertAlmostEqual(float(s.loc[2, "debt_ratio"]), 1.0)

    def test_03_prior_deal_equity_vs_cumulative_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            deals = pd.DataFrame({
                "Deal ID": [1, 2, 3],
                "Company ID": [10, 10, 10],
                "Deal Date": ["2020-04-05", "2020-05-05", "2020-06-05"],
                "Deal Type": ["Seed Round", "Early Stage VC", "Later Stage VC"],
                "Deal Type 2": ["", "", ""],
                "Deal Size": [2.0, 5.0, 12.0],
                "Debt Raised in Round": [0.0, 0.0, 0.0],
                "Primary Industry Sector": ["Tech"] * 3,
                "Revenue": [1.0, 2.0, 4.0],
                "Post Valuation": [10.0, 25.0, 60.0],
                "Year Founded": [2016, 2016, 2016],
            })
            exits = pd.DataFrame({
                "Deal Date": ["2020-02-01"] * 12,
                "Primary Industry Sector": ["Tech"] * 12,
                "Post Valuation": [50.0] * 12,
                "Revenue": [10.0] * 12,
            })
            deals.to_csv(f"{tmp}/deals.csv", index=False)
            exits.to_csv(f"{tmp}/exits.csv", index=False)

            s_prior = build_sample(f"{tmp}/deals.csv", f"{tmp}/exits.csv", cumulative_prior_equity=False)
            s_cum = build_sample(f"{tmp}/deals.csv", f"{tmp}/exits.csv", cumulative_prior_equity=True)
            # On 3rd deal: prior-deal equity = 5.0, whereas cumulative prior equity = 2.0 + 5.0 = 7.0
            self.assertAlmostEqual(float(s_prior.sort_values("deal_date")["total_equity_raised"].iloc[2]), 5.0)
            self.assertAlmostEqual(float(s_cum.sort_values("deal_date")["total_equity_raised"].iloc[2]), 7.0)

    def test_04_log_revenue_and_log_prior_valuation_nan_on_zeros(self):
        with tempfile.TemporaryDirectory() as tmp:
            deals = pd.DataFrame({
                "Deal ID": [1, 2],
                "Company ID": [10, 10],
                "Deal Date": ["2020-04-05", "2020-05-05"],
                "Deal Type": ["Seed Round", "Early Stage VC"],
                "Deal Type 2": ["", ""],
                "Deal Size": [2.0, 5.0],
                "Debt Raised in Round": [0.0, 0.0],
                "Primary Industry Sector": ["Tech", "Tech"],
                "Revenue": [0.0, 10.0],
                "Post Valuation": [15.0, 40.0],
                "Year Founded": [2018, 2018],
            })
            exits = pd.DataFrame({
                "Deal Date": ["2020-02-01"] * 12,
                "Primary Industry Sector": ["Tech"] * 12,
                "Post Valuation": [50.0] * 12,
                "Revenue": [10.0] * 12,
            })
            deals.to_csv(f"{tmp}/deals.csv", index=False)
            exits.to_csv(f"{tmp}/exits.csv", index=False)

            s = build_sample(f"{tmp}/deals.csv", f"{tmp}/exits.csv").sort_values("deal_date").reset_index(drop=True)
            # Deal 1 has Revenue=0 and no prior round -> both log_revenue and log_prior_valuation must be NaN
            self.assertTrue(np.isnan(s.loc[0, "log_revenue"]))
            self.assertTrue(np.isnan(s.loc[0, "log_prior_valuation"]))
            # Deal 2 has Revenue=10 and prior valuation=15 -> log(10) and log(15)
            self.assertAlmostEqual(float(s.loc[1, "log_revenue"]), np.log(10.0))
            self.assertAlmostEqual(float(s.loc[1, "log_prior_valuation"]), np.log(15.0))

    def test_05_vc_ownership_prior_year_no_contemporaneous_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            deals = pd.DataFrame({
                "Deal ID": [1, 2],
                "Company ID": [10, 20],
                "Deal Date": ["2019-05-01", "2020-05-01"],
                "Deal Type": ["Seed Round", "Early Stage VC"],
                "Deal Type 2": ["", ""],
                "Deal Size": [2.5, 8.0],
                "Debt Raised in Round": [0.0, 0.0],
                "Primary Industry Sector": ["Tech", "Tech"],
                "Revenue": [1.0, 3.0],
                "Post Valuation": [10.0, 40.0],
                "VC Raised": [2.5, 8.0],  # 2019 Seed stake = 2.5 / 10.0 = 0.25
                "Year Founded": [2017, 2016],
            })
            exits = pd.DataFrame({
                "Deal Date": ["2019-02-01"] * 12 + ["2020-02-01"] * 12,
                "Primary Industry Sector": ["Tech"] * 24,
                "Post Valuation": [50.0] * 24,
                "Revenue": [10.0] * 24,
            })
            deals.to_csv(f"{tmp}/deals.csv", index=False)
            exits.to_csv(f"{tmp}/exits.csv", index=False)

            s = build_sample(f"{tmp}/deals.csv", f"{tmp}/exits.csv").sort_values("year").reset_index(drop=True)
            self.assertTrue(np.isnan(s.loc[0, "vc_ownership"]))  # 2019 has no 2018 seed stake
            self.assertAlmostEqual(float(s.loc[1, "vc_ownership"]), 0.25)  # 2020 gets 2019 seed stake (0.25)

    def test_06_direct_sic4_annual_instrument_attachment_and_sic2_crosswalk(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = pd.DataFrame({
                "company_id": [1, 2],
                "industry": ["Tech", "Health"],
                "sic4": ["7372", "2834"],
                "year": [2020, 2020],
                "quarter": [2, 3],
            })
            mff = pd.DataFrame({
                "sic": [7372, 7372, 2834],
                "year": [2020, 2020, 2020],
                "quarter": [1, 2, 1],
                "fire_sale": [1, 0, 1],
                "mfflow_abs": [0.10, 0.30, 0.50],
            })
            mff.to_csv(f"{tmp}/mf.csv", index=False)
            merged_direct = attach_instrument(sample, f"{tmp}/mf.csv", sic_to_sector_path=None)
            self.assertAlmostEqual(float(merged_direct.loc[0, "avg_mf_sales_number"]), 0.50)
            self.assertAlmostEqual(float(merged_direct.loc[0, "log_avg_mf_sales_volume"]), np.log(0.20))

            pd.DataFrame({"sic2": [73, 28], "industry": ["Tech", "Health"]}).to_csv(f"{tmp}/xw.csv", index=False)
            merged_xw = attach_instrument(sample.drop(columns=["sic4"]), f"{tmp}/mf.csv", f"{tmp}/xw.csv")
            self.assertAlmostEqual(float(merged_xw.loc[1, "avg_mf_sales_number"]), 1.0)

    def test_07_wrds_quarterly_flows_sector_exclusion_and_mfflow(self):
        monthly = pd.DataFrame({
            "fundno": [1] * 6 + [2] * 6 + [3] * 6,
            "caldt": ["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30", "2020-05-31", "2020-06-30"] * 3,
            # Fund 1: 10% return in Q2, TNA drops from 100 to 98 -> flow = (98 - 110)/100 = -0.12 (distressed!)
            # Fund 2: 0% return, TNA drops 100 -> 97 -> flow = -0.03 (mild outflow, > -0.05 -> excluded!)
            # Fund 3: distressed (-0.20) but sector fund -> excluded!
            "mtna": [100, 100, 100, 99, 98, 98] + [100, 100, 100, 99, 98, 97] + [100, 100, 100, 85, 82, 80],
            "mret": [0, 0, 0, 0.10, 0.0, 0.0] + [0.0] * 12,
        })
        qf = compute_quarterly_fund_flows(monthly)
        qf.loc[qf["fundno"] == 3, "is_sector_fund"] = True
        self.assertAlmostEqual(float(qf.loc[qf["fundno"] == 1, "flow"].iloc[0]), -0.12)

        holdings = pd.DataFrame({
            "fundno": [1, 2, 3],
            "permno": [10001, 10001, 10001],
            "year": [2020, 2020, 2020],
            "quarter": [1, 1, 1],
            "shares": [10.0, 50.0, 100.0],
        })
        stock_q = pd.DataFrame({
            "permno": [10001], "year": [2020], "quarter": [2], "prc_lag": [50.0], "dollar_volume": [1000.0], "sic": [7372]
        })
        mff = compute_mfflow(qf, holdings, stock_q)
        # Only Fund 1 qualifies: press = -0.12 * 10 * 50 = -60 -> mfflow = -60 / 1000 = -0.06
        self.assertEqual(len(mff), 1)
        self.assertAlmostEqual(float(mff["mfflow"].iloc[0]), -0.06)
        agg = aggregate_mfflow_sic4_annual(mff)
        self.assertEqual(agg["sic4"].iloc[0], "7372")

    def test_08_full_mock_real_data_cli_pipeline_end_to_end(self):
        import fitz

        with tempfile.TemporaryDirectory() as tmp:
            make_mock(tmp)
            out_dir = os.path.join(tmp, "out")
            # Force fallback PDF mode explicitly on partial-subperiod (2010-2022) empirical mock data
            # so unavailable 1996-2005 slopes (`None` in JSON) are tested in Matplotlib PdfPages!
            cfg_fb = VCReplicationConfig(force_pdf_fallback=True)
            res = run_pipeline(
                deals_path=f"{tmp}/deals.csv",
                exits_path=f"{tmp}/exits.csv",
                founders_path=f"{tmp}/founders.csv",
                vc_supply_path=f"{tmp}/vc_supply.csv",
                mfflow_path=f"{tmp}/mfflow.csv",
                sic_xwalk_path=f"{tmp}/xwalk.csv",
                loans_path=f"{tmp}/loans.csv",
                output_dir=out_dir,
                config=cfg_fb,
            )
            self.assertIn("table2", res)
            self.assertIn("table3", res)
            self.assertIn("table5", res)
            self.assertIn("table6", res)
            self.assertIn("table8", res)
            self.assertIn("table9", res)
            self.assertIn("table10", res)
            self.assertEqual(res["pdf_metadata"]["pdf_build_mode"], "fallback")

            rep_md_path = os.path.join(out_dir, "replication_report.md")
            pdf_path = os.path.join(out_dir, "VC_Valuation_Financing_Replication_Report.pdf")
            manifest_path = os.path.join(out_dir, "replication_results.json")
            self.assertTrue(os.path.exists(rep_md_path))
            self.assertTrue(os.path.exists(pdf_path))

            with open(rep_md_path, "r", encoding="utf-8") as f:
                md_text = f.read()
            # Must NOT display +nan / -nan / standalone nan or false 129,965 sample count!
            self.assertIsNone(re.search(r"(?<![A-Za-z])[+-]?nan(?![A-Za-z])", md_text, flags=re.IGNORECASE))
            self.assertNotIn("129,965", md_text)
            actual_n = int(res["section_diagnostics"]["section_3_data"]["total_obs"])
            self.assertIn(f"{actual_n:,}", md_text)
            # Mock CSV omits Enterprise Value -> Panel B must be explicitly flagged
            self.assertIn("Data Availability Flag", md_text)

            with fitz.open(pdf_path) as doc:
                self.assertGreaterEqual(len(doc), 5)
                fb_pdf_text = "\n".join(p.get_text("text") for p in doc)
            self.assertIsNone(re.search(r"(?<![A-Za-z])[+-]?nan(?![A-Za-z])", fb_pdf_text, flags=re.IGNORECASE))

            # Also test native/default PDF builder on the exact same partial-subperiod manifest
            build_pdf_replication_report(manifest_path=manifest_path, output_dir=out_dir, force_fallback=False)

    def test_09_enterprise_value_preserved_and_unavailable_flagged(self):
        """Audit Issue #1: Preserve Enterprise Value in Table 10 Panel B and flag when absent."""
        with tempfile.TemporaryDirectory() as tmp:
            make_mock(tmp)
            # 1. Without Enterprise Value column -> explicitly flagged as unavailable
            s_no_ev = build_sample(f"{tmp}/deals.csv", f"{tmp}/exits.csv")
            self.assertFalse(bool(s_no_ev.attrs.get("enterprise_value_available")))
            rob_no_ev = RobustnessSuite(s_no_ev)
            self.assertFalse(rob_no_ev.ev_available)
            t10_no_ev = rob_no_ev.run_all_robustness_table10()
            self.assertFalse(t10_no_ev["PanelB_Col2_DebtRound_Controls"].enterprise_value_available)

            # 2. Supply Enterprise Value = 10 * Post Valuation -> 0% identical to Panel A, slope scales by 1/10!
            deals_ev = pd.read_csv(f"{tmp}/deals.csv")
            exits_ev = pd.read_csv(f"{tmp}/exits.csv")
            deals_ev["Enterprise Value"] = deals_ev["Post Valuation"] * 10.0
            exits_ev["Enterprise Value"] = exits_ev["Post Valuation"] * 10.0
            deals_ev.to_csv(f"{tmp}/deals_ev.csv", index=False)
            exits_ev.to_csv(f"{tmp}/exits_ev.csv", index=False)

            s_ev = build_sample(f"{tmp}/deals_ev.csv", f"{tmp}/exits_ev.csv")
            self.assertTrue(bool(s_ev.attrs.get("enterprise_value_available")))
            pct_identical = float((s_ev["enterprise_value_sales_multiple"] == s_ev["value_sales_multiple_all"]).mean())
            self.assertEqual(pct_identical, 0.0)
            np.testing.assert_allclose(
                s_ev["enterprise_value_sales_multiple"].to_numpy(),
                10.0 * s_ev["value_sales_multiple_all"].to_numpy(),
                rtol=1e-10,
            )
            t10_ev = RobustnessSuite(s_ev).run_all_robustness_table10()
            b_a = float(t10_ev["PanelA_Col2_DebtRound_Controls"].params["value_sales_multiple_all"])
            b_b = float(t10_ev["PanelB_Col2_DebtRound_Controls"].params["enterprise_value_sales_multiple"])
            self.assertAlmostEqual(b_a, 10.0 * b_b, places=10)

    def test_10_sector_fund_exclusion_preserved_in_quarterly_aggregation(self):
        """Audit Issue #2: Sector-fund flags/codes/names on monthly input survive quarterly aggregation."""
        monthly = pd.DataFrame({
            "fundno": [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6,
            "caldt": ["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30", "2020-05-31", "2020-06-30"] * 4,
            "mtna": [100, 100, 100, 88, 86, 85] * 4,  # All 4 funds suffer -15% Q2 outflow
            "mret": [0.0] * 24,
            "is_sector_fund": [False] * 6 + [True] * 6 + [False] * 12,
            "crsp_obj_cd": ["EDYG"] * 12 + ["EST"] * 6 + ["EDYG"] * 6,
            "fund_name": ["Diversified Growth"] * 18 + ["Fidelity Select Biotechnology Portfolio"] * 6,
        })
        qf = compute_quarterly_fund_flows(monthly)
        # Do NOT mutate qf["is_sector_fund"] post-hoc: verify compute_quarterly_fund_flows preserved all 3 sector funds!
        self.assertFalse(bool(qf.loc[qf["fundno"] == 1, "is_sector_fund"].iloc[0]))
        self.assertTrue(bool(qf.loc[qf["fundno"] == 2, "is_sector_fund"].iloc[0]))
        self.assertTrue(bool(qf.loc[qf["fundno"] == 3, "is_sector_fund"].iloc[0]))
        self.assertTrue(bool(qf.loc[qf["fundno"] == 4, "is_sector_fund"].iloc[0]))

        holdings = pd.DataFrame({
            "fundno": [1, 2, 3, 4],
            "permno": [10001] * 4,
            "year": [2020] * 4,
            "quarter": [1] * 4,
            "shares": [10.0, 100.0, 100.0, 100.0],
        })
        stock_q = pd.DataFrame({
            "permno": [10001], "year": [2020], "quarter": [2],
            "prc_lag": [20.0], "dollar_volume": [1000.0], "sic": [7372],
        })
        mff = compute_mfflow(qf, holdings, stock_q)
        # Only Fund 1 (diversified, 10 shares * $20 * -0.15 = -30 / 1000 = -0.03) is eligible!
        self.assertEqual(int(mff["fire_sale_count"].iloc[0]), 1)
        self.assertAlmostEqual(float(mff["mfflow"].iloc[0]), -0.03, places=10)

    def test_11_unified_mfflow_instrument_parity_wrds_vs_attach_instrument(self):
        """Audit Issue #3: aggregate_mfflow_sic4_annual() and attach_instrument() return identical values (2.00 == 2.00)."""
        with tempfile.TemporaryDirectory() as tmp:
            # 2 stock-quarters in SIC 7372, each hit by 2 distressed funds (`fire_sale_count = 2`),
            # while binary 10th-pct `fire_sale` averages 0.50 ([1, 0]). Both functions must yield 2.00!
            mff = pd.DataFrame({
                "permno": [101, 102],
                "sic": [7372, 7372],
                "year": [2020, 2020],
                "quarter": [1, 2],
                "fire_sale_count": [2, 2],
                "fire_sale": [1, 0],
                "mfflow_abs": [0.10, 0.30],
            })
            mff_csv = os.path.join(tmp, "mff_out.csv")
            mff.to_csv(mff_csv, index=False)

            agg_wrds = aggregate_mfflow_sic4_annual(mff)
            sample = pd.DataFrame({"company_id": [1], "industry": ["Tech"], "sic4": ["7372"], "year": [2020], "quarter": [2]})
            attached_raw = attach_instrument(sample, mff_csv)

            agg_csv = os.path.join(tmp, "mff_pre_agg.csv")
            agg_wrds.to_csv(agg_csv, index=False)
            attached_from_agg = attach_instrument(sample, agg_csv)

            self.assertAlmostEqual(float(agg_wrds.loc[0, "avg_mf_sales_number"]), 2.00, places=12)
            self.assertAlmostEqual(float(attached_raw.loc[0, "avg_mf_sales_number"]), 2.00, places=12)
            self.assertAlmostEqual(float(attached_from_agg.loc[0, "avg_mf_sales_number"]), 2.00, places=12)
            self.assertAlmostEqual(
                float(agg_wrds.loc[0, "log_avg_mf_sales_volume"]),
                float(attached_raw.loc[0, "log_avg_mf_sales_volume"]),
                places=12,
            )

    def test_12_zero_lookahead_lagged_iv_invariance_to_q4_shocks(self):
        """Audit Issue #4: Adding Q4 shocks of year t leaves strictly lagged Q1/year-t instruments invariant."""
        sample = pd.DataFrame({
            "company_id": [1, 2],
            "industry": ["Tech", "Tech"],
            "sic4": ["7372", "7372"],
            "year": [2020, 2020],
            "quarter": [1, 2],
        })
        mf_q1_only = pd.DataFrame({
            "sic": [7372, 7372],
            "year": [2019, 2020],
            "quarter": [4, 1],
            "fire_sale_count": [3.0, 1.0],
            "mfflow_abs": [0.25, 0.10],
        })
        mf_with_q4 = pd.concat([
            mf_q1_only,
            pd.DataFrame({"sic": [7372], "year": [2020], "quarter": [4], "fire_sale_count": [0.0], "mfflow_abs": [0.90]}),
        ], ignore_index=True)

        s_q1 = attach_instrument(sample, mf_q1_only)
        s_q1_q4 = attach_instrument(sample, mf_with_q4)

        # Strictly lagged quarterly (`_lag1q`: 2019Q4 -> 2020Q1 = 3.0; 2020Q1 -> 2020Q2 = 1.0) is 100% invariant to 2020Q4!
        np.testing.assert_allclose(
            s_q1["avg_mf_sales_number_lag1q"].to_numpy(),
            s_q1_q4["avg_mf_sales_number_lag1q"].to_numpy(),
            rtol=0.0, atol=1e-15,
        )
        self.assertAlmostEqual(float(s_q1_q4.loc[0, "avg_mf_sales_number_lag1q"]), 3.0, places=12)
        self.assertAlmostEqual(float(s_q1_q4.loc[1, "avg_mf_sales_number_lag1q"]), 1.0, places=12)

        # Strictly lagged prior-year (`_lag1y`: 2019 -> 2020 = 3.0) is 100% invariant to 2020Q4!
        np.testing.assert_allclose(
            s_q1["avg_mf_sales_number_lag1y"].to_numpy(),
            s_q1_q4["avg_mf_sales_number_lag1y"].to_numpy(),
            rtol=0.0, atol=1e-15,
        )
        self.assertAlmostEqual(float(s_q1_q4.loc[0, "avg_mf_sales_number_lag1y"]), 3.0, places=12)

        # Primary column switching via iv_timing='lag1q' and standalone WRDS helpers also match
        s_mode_lag1q = attach_instrument(sample, mf_with_q4, iv_timing="lag1q")
        self.assertAlmostEqual(float(s_mode_lag1q.loc[0, "avg_mf_sales_number"]), 3.0, places=12)
        self.assertEqual(len(aggregate_mfflow_sic4_prior_year(mf_with_q4)), 2)
        self.assertEqual(len(aggregate_mfflow_sic4_quarterly_lagged(mf_with_q4, lag_quarters=1)), 3)

    def test_13_empirical_sample_counts_preserved_across_instrument_merge(self):
        """Audit Issue #5: Sample-selection attrs survive attach_instrument() and never fall back to 129,965."""
        with tempfile.TemporaryDirectory() as tmp:
            make_mock(tmp)
            s = build_sample(f"{tmp}/deals.csv", f"{tmp}/exits.csv")
            s_iv = attach_instrument(s, f"{tmp}/mfflow.csv", f"{tmp}/xwalk.csv")
            self.assertIn("table_a2_steps", s_iv.attrs)
            t1 = compute_summary_stats_table1(s_iv)
            a2 = t1["TableA2_SampleSteps"]
            self.assertEqual(int(a2["Number of observations"].iloc[-1]), len(s_iv))
            self.assertNotIn(129965, set(a2["Number of observations"].astype(int)))

            # Even if attrs are manually stripped, non-synthetic DataFrames must report actual len(df), never 129,965
            s_stripped = s_iv.copy()
            s_stripped.attrs = {}
            a2_stripped = compute_summary_stats_table1(s_stripped)["TableA2_SampleSteps"]
            self.assertEqual(int(a2_stripped["Number of observations"].iloc[-1]), len(s_stripped))
            self.assertNotIn(129965, set(a2_stripped["Number of observations"].astype(int)))

    def test_14_loan_spread_sample_prevents_duplicate_facility_observations(self):
        """Audit Issue #6: Prevent 1 loan becoming 2 rows from duplicate deal_id or multi-deal company_id fallback."""
        sample_dup_deal = pd.DataFrame({
            "deal_id": [100, 100, 200],
            "company_id": [10, 10, 10],
            "deal_date": pd.to_datetime(["2020-03-01", "2020-03-01", "2021-06-01"]),
            "deal_type": [1, 1, 1],
            "industry": ["Tech", "Tech", "Tech"],
            "year": [2020, 2020, 2021],
            "quarter": [1, 1, 2],
            "year_quarter": ["2020Q1", "2020Q1", "2021Q2"],
            "valuation_sales_multiple": [5.0, 5.0, 6.0],
            "firm_age_ge_5": [1, 1, 1],
            "business_status": ["Generating Revenue"] * 3,
        })
        # 1. Single loan on duplicated deal_id=100 -> must produce exactly 1 row (not 2),
        #    while 2 distinct facilities on deal_id=200 must produce 2 rows (total 3, matching 3 facilities!)
        loans_by_deal = pd.DataFrame({
            "Facility ID": [1, 2, 3],
            "Deal ID": [100, 200, 200],
            "Spread": [450.0, 500.0, 625.0],
            "Deal Size": [5.0, 4.0, 3.0],
            "Maturity": [36, 36, 48],
            "Syndicated": [1, 0, 0],
        })
        sp_deal = build_loan_spread_sample(loans_by_deal, sample_dup_deal)
        self.assertEqual(len(sp_deal), 3)

        # 2. Fallback company_id merge when company 10 has 2 pure-debt deals -> 1 loan must NOT become 2 rows!
        loans_by_comp = pd.DataFrame({
            "Company ID": [10],
            "Spread": [475.0],
            "Deal Size": [5.0],
            "Maturity": [36],
            "Syndicated": [0],
        })
        sp_comp = build_loan_spread_sample(loans_by_comp, sample_dup_deal.drop(columns=["deal_id"]))
        self.assertEqual(len(sp_comp), 1)

    def test_15_requirements_tabulate_and_dependency_free_gfm_table(self):
        """Audit Issue #8: requirements.txt declares tabulate and _df_to_gfm_markdown has zero tabulate dependency."""
        req_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "requirements.txt")
        with open(req_path, "r", encoding="utf-8") as f:
            req_txt = f.read().lower()
        self.assertIn("tabulate", req_txt)

        df_demo = pd.DataFrame({"Step": [1, 2], "Data steps": ["Raw", "Final"], "Number of observations": [1200, 950]})
        md = _df_to_gfm_markdown(df_demo)
        self.assertIn("| 1 | Raw | 1,200 |", md)
        self.assertIn("| 2 | Final | 950 |", md)

    def test_16_sic_code_normalization_floats_leading_zeros_and_labels(self):
        """Audit Issue #10: Normalize float/3-digit/padded/labeled SIC codes so matching SICs are never rejected."""
        raw_sics = pd.Series([737, 737.0, "737", "0737", 7372.0, " 7372.0 ", "7372 - Prepackaged Software", "Tech", np.nan])
        normed = normalize_sic4(raw_sics)
        self.assertEqual(list(normed.iloc[:7]), ["0737", "0737", "0737", "0737", "7372", "7372", "7372"])
        self.assertTrue(pd.isna(normed.iloc[7]))
        self.assertTrue(pd.isna(normed.iloc[8]))

        sample = pd.DataFrame({
            "company_id": [1, 2, 3],
            "industry": ["AgTech", "Software", "Software"],
            "sic4": [737.0, "7372.0", " 7372 - Software "],
            "year": [2020, 2020, 2020],
            "quarter": [2, 2, 3],
        })
        mf = pd.DataFrame({
            "sic": [737, 7372],
            "year": [2020, 2020],
            "quarter": [1, 1],
            "fire_sale_count": [1.5, 4.0],
            "mfflow_abs": [0.12, 0.25],
        })
        merged = attach_instrument(sample, mf, sic_to_sector_path=None)
        self.assertAlmostEqual(float(merged.loc[0, "avg_mf_sales_number"]), 1.5, places=12)
        self.assertAlmostEqual(float(merged.loc[1, "avg_mf_sales_number"]), 4.0, places=12)
        self.assertAlmostEqual(float(merged.loc[2, "avg_mf_sales_number"]), 4.0, places=12)

    def test_17_missing_optional_columns_no_attribute_error(self):
        """Audit Issue #11: Omitting 'Debt Raised in Round' and other optional columns raises no AttributeError."""
        deals_minimal = pd.DataFrame({
            "Deal ID": [1, 2, 3],
            "Company ID": [10, 10, 10],
            "Deal Date": ["2020-04-10", "2020-05-15", "2020-06-20"],
            "Deal Type": ["Seed Round", "Early Stage VC", "Debt - General"],
            "Deal Size": [2.0, 8.0, 3.0],
            "Primary Industry Sector": ["Tech"] * 3,
            "Year Founded": [2017, 2017, 2017],
        })
        exits = pd.DataFrame({
            "Deal Date": ["2020-02-01"] * 12,
            "Primary Industry Sector": ["Tech"] * 12,
            "Post Valuation": [60.0] * 12,
            "Revenue": [10.0] * 12,
        })
        s = build_sample(deals_minimal, exits)
        self.assertEqual(len(s), 3)
        self.assertEqual(int(s["debt_round"].sum()), 1)

    def test_18_fetch_form_d_writes_valid_non_empty_zip_archives(self):
        """Audit Issue #12: fetch_form_d() writes valid non-empty ZIP files rather than 0-byte markers."""
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("OFFERING.TSV", "ACCESSIONNUMBER\tTOTALOFFERINGAMOUNT\n0001\t5000000\n")
                zf.writestr("FORMDSUBMISSION.TSV", "ACCESSIONNUMBER\tSUBMISSIONTYPE\n0001\tD\n")
            valid_zip_bytes = buf.getvalue()
            index_html = '<a href="/files/2022q1_d.zip">2022 Q1</a>'.encode("utf-8")

            def fake_get(url, email, retries=3):
                return valid_zip_bytes if url.endswith(".zip") else index_html

            with mock.patch.object(fetch_public_data, "RAW", fetch_public_data.Path(tmp)), \
                 mock.patch.object(fetch_public_data, "_get", side_effect=fake_get):
                fetch_public_data.fetch_form_d("audit@university.edu", start=2022, end=2022)

            saved_zip = os.path.join(tmp, "form_d", "2022q1_d.zip")
            self.assertTrue(os.path.isfile(saved_zip))
            self.assertGreater(os.path.getsize(saved_zip), 0)
            self.assertTrue(zipfile.is_zipfile(saved_zip))


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        tmp_dir = sys.argv[1]
        os.makedirs(tmp_dir, exist_ok=True)
        make_mock(tmp_dir)
        s_cli = build_sample(f"{tmp_dir}/deals.csv", f"{tmp_dir}/exits.csv")
        s_cli = attach_instrument(s_cli, f"{tmp_dir}/mfflow.csv", f"{tmp_dir}/xwalk.csv").dropna(subset=["avg_mf_sales_number"])
        print("rows", len(s_cli), "| debt share", round(s_cli.debt_round.mean(), 3))
        m_cli = OLSFixedEffectsEstimator(s_cli).run_baseline_table2()["Table2_Col2_DebtRound_Controls"]
        print("Table 2 runs: coef", round(m_cli.params["valuation_sales_multiple"], 4), "N", int(m_cli.nobs))
        iv_cli = IV2SLSEstimator(s_cli).run_iv_table3()
        print("Table 3 runs: first-stage F", round(iv_cli["First_Stage_F_stat"], 2))
    else:
        unittest.main()
