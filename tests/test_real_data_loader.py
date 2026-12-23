"""
Comprehensive data-engineering and integration tests for real PitchBook & WRDS data loaders
(`src/data_sources/pitchbook_loader.py`, `src/data_sources/wrds_instrument.py`, and CLI pipeline).
Can be executed via `python -m unittest tests/test_real_data_loader.py` or as a CLI script:
`python tests/test_real_data_loader.py /tmp/mock_pitchbook_dir`.
"""

import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
)
from src.models_ols_fe import OLSFixedEffectsEstimator
from src.models_iv_2sls import IV2SLSEstimator
from main import run_pipeline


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
        with tempfile.TemporaryDirectory() as tmp:
            make_mock(tmp)
            out_dir = os.path.join(tmp, "out")
            res = run_pipeline(
                deals_path=f"{tmp}/deals.csv",
                exits_path=f"{tmp}/exits.csv",
                founders_path=f"{tmp}/founders.csv",
                vc_supply_path=f"{tmp}/vc_supply.csv",
                mfflow_path=f"{tmp}/mfflow.csv",
                sic_xwalk_path=f"{tmp}/xwalk.csv",
                loans_path=f"{tmp}/loans.csv",
                output_dir=out_dir,
            )
            self.assertIn("table2", res)
            self.assertIn("table3", res)
            self.assertIn("table5", res)
            self.assertIn("table6", res)
            self.assertIn("table8", res)
            self.assertIn("table9", res)
            self.assertIn("table10", res)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "replication_report.md")))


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
