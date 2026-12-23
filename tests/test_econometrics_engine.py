"""
Mathematical & numerical equivalence tests for `src/econometrics.py`:
Verifies FWL multi-way FE absorption, connected-component degree-of-freedom rank,
collinear variable detection, 2SLS structural covariance, Wald F-tests, Binary Probit
MLE + Average Marginal Effects, and Multinomial Probit analytic gradients/Hessians
and parameter recovery.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from scipy import special
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.econometrics import (
    fit_ols_fe,
    fit_iv_2sls_fe,
    fit_binary_probit_fe,
    fit_multinomial_probit_fe,
    _mprobit_loglik_and_grad_v,
)
from src.models_iv_2sls import corrected_2sls_cluster_se


class TestEconometricEngineEquivalence(unittest.TestCase):
    """Exact numerical verification of custom high-speed estimators against statsmodels and calculus."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2026)
        n = 2400
        cls.df = pd.DataFrame({
            "ind": rng.choice(["IND1", "IND2", "IND3", "IND4", "IND5"], n),
            "yq": rng.choice([f"2019Q{q}" for q in range(1, 5)] + [f"2020Q{q}" for q in range(1, 5)], n),
            "status": rng.choice(["S1", "S2", "S3", "S4", "S5", "S6"], n),
            "ref": rng.choice(["Prime", "SOFR", "LIBOR"], n),
            "sec": rng.choice(["Senior", "Sub"], n),
            "rate": rng.choice(["Float", "Fixed"], n),
            "z": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.integers(0, 2, n).astype(float),
        })
        cls.df["cid"] = cls.df["ind"] + "_" + cls.df["yq"]
        u = rng.normal(size=n)
        cls.df["x1"] = -0.38 * cls.df["z"] + 0.45 * u + rng.normal(size=n)
        cls.df["y"] = -0.15 * cls.df["x1"] + 0.25 * cls.df["x2"] + 0.10 * cls.df["x3"] + 0.40 * u + rng.normal(size=n)
        cls.df["yb"] = (cls.df["y"] > 0.15).astype(int)

    def test_01_two_way_fe_ols_cluster_and_hc1_exact(self):
        m_sm = smf.ols("y ~ x1 + x2 + x3 + C(yq) + C(ind)", data=self.df).fit(
            cov_type="cluster", cov_kwds={"groups": self.df["cid"]}
        )
        m_fe = fit_ols_fe(self.df, "y", ["x1", "x2", "x3"], ["yq", "ind"], cluster_var="cid", cov_type="cluster")
        for v in ["x1", "x2", "x3"]:
            self.assertAlmostEqual(m_sm.params[v], m_fe.params[v], places=10)
            self.assertAlmostEqual(m_sm.bse[v], m_fe.bse[v], places=10)
            self.assertAlmostEqual(m_sm.tvalues[v], m_fe.tvalues[v], places=9)
            self.assertAlmostEqual(m_sm.pvalues[v], m_fe.pvalues[v], places=10)
        self.assertAlmostEqual(m_sm.rsquared, m_fe.rsquared, places=10)
        self.assertAlmostEqual(m_sm.rsquared_adj, m_fe.rsquared_adj, places=10)

        m_sm_hc1 = smf.ols("y ~ x1 + x2 + x3 + C(yq) + C(ind)", data=self.df).fit(cov_type="HC1")
        m_fe_hc1 = fit_ols_fe(self.df, "y", ["x1", "x2", "x3"], ["yq", "ind"], cov_type="HC1")
        for v in ["x1", "x2", "x3"]:
            self.assertAlmostEqual(m_sm_hc1.bse[v], m_fe_hc1.bse[v], places=10)

    def test_02_disconnected_bipartite_fe_dof_exact(self):
        """Two disconnected industry-quarter components absorb G1 + G2 - 2 degrees of freedom."""
        d1 = self.df.iloc[:600].copy()
        d1["ind"] = np.where(np.arange(len(d1)) % 2 == 0, "A1", "A2")
        d1["yq"] = np.where(np.arange(len(d1)) % 3 == 0, "Q1", "Q2")
        d2 = self.df.iloc[600:1200].copy()
        d2["ind"] = np.where(np.arange(len(d2)) % 2 == 0, "B1", "B2")
        d2["yq"] = np.where(np.arange(len(d2)) % 3 == 0, "Q3", "Q4")
        disconn = pd.concat([d1, d2], ignore_index=True)
        disconn["cid"] = disconn["ind"] + "_" + disconn["yq"]

        m_sm = smf.ols("y ~ x1 + x2 + C(yq) + C(ind)", data=disconn).fit(cov_type="HC1")
        m_fe = fit_ols_fe(disconn, "y", ["x1", "x2"], ["yq", "ind"], cov_type="HC1")
        self.assertEqual(m_fe.k_fe, 4 + 4 - 2)
        self.assertAlmostEqual(m_sm.params["x1"], m_fe.params["x1"], places=10)
        self.assertAlmostEqual(m_sm.bse["x1"], m_fe.bse["x1"], places=10)
        self.assertAlmostEqual(m_sm.rsquared_adj, m_fe.rsquared_adj, places=10)

    def test_03_multiway_6fe_ols_table9_structure_exact(self):
        """6-way FE + status clustering (Table 9 architecture) matches dummy-variable statsmodels."""
        m_sm = smf.ols(
            "y ~ x1 + x2 + x3 + C(yq) + C(status) + C(ind) + C(ref) + C(sec) + C(rate)", data=self.df
        ).fit(cov_type="cluster", cov_kwds={"groups": self.df["status"]})
        m_fe = fit_ols_fe(
            self.df,
            "y",
            ["x1", "x2", "x3"],
            ["yq", "status", "ind", "ref", "sec", "rate"],
            cluster_var="status",
            cov_type="cluster",
        )
        for v in ["x1", "x2", "x3"]:
            self.assertAlmostEqual(m_sm.params[v], m_fe.params[v], places=9)
            self.assertAlmostEqual(m_sm.bse[v], m_fe.bse[v], places=9)
        self.assertAlmostEqual(m_sm.rsquared_adj, m_fe.rsquared_adj, places=9)

    def test_04_collinear_annual_regressor_absorbed_cleanly(self):
        """An annual main effect collinear with Quarter-Year FE (Table 6 design) is cleanly dropped."""
        d_col = self.df.copy()
        d_col["year_only_var"] = np.where(d_col["yq"].str.startswith("2019"), 10.0, 20.0)
        d_col["x1_inter"] = d_col["x1"] * d_col["year_only_var"]
        m_fe = fit_ols_fe(d_col, "y", ["x1", "x1_inter", "year_only_var", "x2"], ["yq", "ind"], cov_type="HC1")
        self.assertNotIn("year_only_var", m_fe.params.index)
        m_ref = fit_ols_fe(d_col, "y", ["x1", "x1_inter", "x2"], ["yq", "ind"], cov_type="HC1")
        self.assertAlmostEqual(m_fe.params["x1_inter"], m_ref.params["x1_inter"], places=10)

    def test_05_no_fe_ols_with_intercept_exact(self):
        m_sm = smf.ols("y ~ x1 + x2", data=self.df).fit(cov_type="HC1")
        m_fe = fit_ols_fe(self.df, "y", ["x1", "x2"], fe_vars=[], cov_type="HC1")
        self.assertAlmostEqual(m_sm.params["Intercept"], m_fe.params["Intercept"], places=10)
        self.assertAlmostEqual(m_sm.params["x1"], m_fe.params["x1"], places=10)
        self.assertAlmostEqual(m_sm.bse["x1"], m_fe.bse["x1"], places=10)

    def test_06_2sls_fe_cluster_and_hc1_exact(self):
        fs_sm = smf.ols("x1 ~ z + x2 + x3 + C(yq) + C(ind)", data=self.df).fit(
            cov_type="cluster", cov_kwds={"groups": self.df["cid"]}
        )
        d_copy = self.df.copy()
        d_copy["x1_hat"] = fs_sm.predict(d_copy)
        ss_sm = smf.ols("y ~ x1_hat + x2 + x3 + C(yq) + C(ind)", data=d_copy).fit(
            cov_type="cluster", cov_kwds={"groups": d_copy["cid"]}
        )
        se_corr = corrected_2sls_cluster_se(ss_sm, d_copy, "x1_hat", "x1", d_copy["cid"])

        fs_fe, ss_fe = fit_iv_2sls_fe(
            self.df, "y", "x1", ["z"], ["x2", "x3"], ["yq", "ind"], cluster_var="cid", cov_type="cluster"
        )
        self.assertAlmostEqual(fs_sm.params["z"], fs_fe.params["z"], places=10)
        self.assertAlmostEqual(ss_sm.params["x1_hat"], ss_fe.params["x1"], places=10)
        self.assertAlmostEqual(se_corr, ss_fe.bse["x1"], places=10)
        # Single-instrument first-stage Wald F equals t^2
        self.assertAlmostEqual(fs_fe.first_stage_f, float(fs_fe.tvalues["z"] ** 2), places=8)

    def test_07_wald_f_test_joint_restrictions(self):
        m_sm = smf.ols("y ~ x1 + x2 + x3", data=self.df).fit(cov_type="HC1")
        m_fe = fit_ols_fe(self.df, "y", ["x1", "x2", "x3"], fe_vars=[], cov_type="HC1")
        R = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
        f_sm = m_sm.f_test(R)
        f_fe = m_fe.f_test(R)
        sm_val = float(np.asarray(f_sm.fvalue).squeeze())
        self.assertAlmostEqual(sm_val, f_fe.fvalue, places=9)
        self.assertAlmostEqual(float(f_sm.pvalue), f_fe.pvalue, places=9)

    def test_08_binary_probit_fe_matches_statsmodels_and_ame(self):
        mp_sm = smf.probit("yb ~ x1 + x2 + x3 + C(yq) + C(ind)", data=self.df).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": self.df["cid"]}
        )
        mp_fe = fit_binary_probit_fe(self.df, "yb", ["x1", "x2", "x3"], ["yq", "ind"], cluster_var="cid")
        for v in ["x1", "x2", "x3"]:
            self.assertAlmostEqual(mp_sm.params[v], mp_fe.params[v], places=5)
            self.assertAlmostEqual(mp_sm.bse[v], mp_fe.bse[v], places=4)
        # Verify Average Marginal Effect (AME) is stored and matches statsmodels get_margeff()
        margeff_sm = mp_sm.get_margeff(at="overall", method="dydx")
        sm_ame_series = pd.Series(margeff_sm.margeff, index=margeff_sm.summary_frame().index)
        for v in ["x1", "x2"]:
            self.assertAlmostEqual(float(sm_ame_series[v]), float(mp_fe.ame[v]), places=4)

    def test_09_mprobit_analytic_gradient_and_hessian_exact(self):
        rng = np.random.default_rng(99)
        V = rng.normal(0.0, 0.75, size=(150, 3))
        y = rng.integers(0, 4, size=150)
        gx, gw = np.polynomial.hermite.hermgauss(15)
        z, w = np.sqrt(2.0) * gx, gw / np.sqrt(np.pi)
        ll0, gv, hv = _mprobit_loglik_and_grad_v(V, y, z, w, compute_hess=True)

        eps = 1e-6
        # Check finite-difference gradient on first 10 rows and finite-difference Hessian across all rows
        for i in range(10):
            for m in range(3):
                Vp = V.copy(); Vp[i, m] += eps
                Vm = V.copy(); Vm[i, m] -= eps
                llp, _ = _mprobit_loglik_and_grad_v(Vp, y, z, w, compute_hess=False)
                llm, _ = _mprobit_loglik_and_grad_v(Vm, y, z, w, compute_hess=False)
                fd_g = (llp - llm) / (2.0 * eps)
                self.assertAlmostEqual(gv[i, m], fd_g, places=6)

        hv_fd = np.zeros_like(hv)
        for m in range(3):
            Vp = V.copy(); Vp[:, m] += eps
            Vm = V.copy(); Vm[:, m] -= eps
            _, gp = _mprobit_loglik_and_grad_v(Vp, y, z, w, compute_hess=False)
            _, gm = _mprobit_loglik_and_grad_v(Vm, y, z, w, compute_hess=False)
            hv_fd[:, m, :] = -(gp - gm) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(hv - hv_fd))), 1e-8)

    def test_10_mprobit_j2_reduces_to_binary_probit(self):
        """For J=2, mprobit has latent difference variance 2, so mprobit / sqrt(2) == binary probit."""
        mp_bin = fit_binary_probit_fe(self.df, "yb", ["x1", "x2"], ["yq", "ind"], cluster_var="cid")
        mnp_j2 = fit_multinomial_probit_fe(
            self.df,
            outcome_col="yb",
            rhs_vars=["x1", "x2"],
            fe_vars=["yq", "ind"],
            cluster_var="cid",
            base_outcome=0,
            nonbase_outcomes=(1,),
            n_quad=21,
            drop_separated_fe=True,
        )
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        for v in ["x1", "x2"]:
            self.assertAlmostEqual(mp_bin.params[v], mnp_j2["params"].iloc[:, 0][v] * inv_sqrt2, places=3)
            self.assertAlmostEqual(mp_bin.bse[v], mnp_j2["bse"].iloc[:, 0][v] * inv_sqrt2, places=3)

    def test_11_mprobit_known_dgp_parameter_recovery(self):
        """Simulate true 3-choice independent-normal latent utility DGP and verify MLE recovery."""
        rng = np.random.default_rng(1234)
        n_sim = 4000
        x = rng.normal(size=n_sim)
        true_b1, true_b2 = -0.45, 0.30
        u1 = -0.5 + true_b1 * x + rng.normal(size=n_sim)
        u2 = -0.3 + true_b2 * x + rng.normal(size=n_sim)
        u3 = 0.0 + rng.normal(size=n_sim)  # base = 3
        y_choice = np.argmax(np.column_stack([u1, u2, u3]), axis=1) + 1
        sim_df = pd.DataFrame({"choice": y_choice, "x": x, "cl": rng.integers(0, 80, size=n_sim)})

        res = fit_multinomial_probit_fe(
            sim_df, "choice", ["x"], fe_vars=[], cluster_var="cl", base_outcome=3, nonbase_outcomes=(1, 2)
        )
        self.assertTrue(res["converged"])
        est_b1 = float(res["params"].loc["x", "Outcome_1"])
        est_b2 = float(res["params"].loc["x", "Outcome_2"])
        self.assertAlmostEqual(est_b1, true_b1, delta=0.10)
        self.assertAlmostEqual(est_b2, true_b2, delta=0.10)

    def test_12_missing_data_listwise_deletion_exact(self):
        d_nan = self.df.copy()
        d_nan.loc[[0, 15, 30], "x1"] = np.nan
        d_nan.loc[[5, 25], "y"] = np.nan
        d_nan.loc[[10], "ind"] = None
        m_sm = smf.ols("y ~ x1 + x2 + C(yq) + C(ind)", data=d_nan).fit(cov_type="HC1")
        m_fe = fit_ols_fe(d_nan, "y", ["x1", "x2"], ["yq", "ind"], cov_type="HC1")
        self.assertEqual(int(m_sm.nobs), int(m_fe.nobs))
        self.assertAlmostEqual(m_sm.params["x1"], m_fe.params["x1"], places=10)


if __name__ == "__main__":
    unittest.main()
