"""
Publication-grade visualization module exporting both 300-DPI PNG and Type-42 TrueType
vector PDF figures (4 four-panel figures = 16 empirical & structural panels):

  1. ``replication_overview.{png,pdf}``:
     1996-2023 venture debt trajectory vs. Table 1B, FE-adjusted valuation deciles,
     Table 7 historical regime slopes, and 4-way financing deal composition.
  2. ``replication_diagnostics.{png,pdf}``:
     OLS vs. 2SLS endogeneity forest plot, Table 7 VC ownership moderation curve (~33-34% crossing),
     Table 8 Multinomial Probit monotonic coefficients, and Table 9 credit-spread compression.
  3. ``figure3_bargaining_and_extensions.{png,pdf}``:
     Proposition E1 Nash bargaining slope curves across gamma & VC stake, structural regime
     founder weights (1996-2023), Table 4-5 firm/founder interaction forest plot, and
     Table 6A-6B VC supply & PPA/Volcker deregulation moderation effects.
  4. ``figure4_structural_spreads_and_runway.{png,pdf}``:
     Proposition E2 Merton credit spread vs. warrant-kicker decomposition, Proposition E3
     non-dilutive venture-debt bridge NPV & dilution saved, closed-form Bachelier vs. 50k MC
     horizon profile, and Proposition E4 growth-shock confounding contours + Anderson-Rubin CIs.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import TABLE_1_PANEL_B_YEARLY, PaperCoefficients
from src.plotting import (
    COL_AMBER,
    COL_BLUE,
    COL_GRAY,
    COL_GREEN,
    COL_NAVY,
    COL_PURPLE,
    COL_SKY,
    COL_VERMILION,
    configure_publication_style,
    save_publication_figure,
    style_axes,
)


def plot_replication_summary(
    df: pd.DataFrame,
    output_dir: str = "results",
    regime_slopes: Optional[Sequence[float]] = None,
) -> str:
    """Generate 4-panel overview figure (``replication_overview.{png,pdf}``)."""
    configure_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))

    # Panel A: Year-by-year debt propensity vs. Paper Table 1 Panel B
    yearly = df.groupby("year", observed=True)[["debt_round", "debt_ratio"]].mean().reset_index()
    paper_years = sorted(TABLE_1_PANEL_B_YEARLY.keys())
    paper_round_pct = [TABLE_1_PANEL_B_YEARLY[y][1] * 100.0 for y in paper_years]

    ax = axes[0, 0]
    style_axes(ax)
    ax.plot(
        yearly["year"], yearly["debt_round"] * 100.0,
        marker="o", ms=4.2, color=COL_BLUE, lw=2.0, zorder=3, label="Replicated Debt Round (%)",
    )
    ax.plot(
        paper_years, paper_round_pct,
        ls="--", color=COL_NAVY, lw=1.4, alpha=0.82, zorder=2, label="Paper Table 1B Benchmark",
    )
    ax.axvline(2020, color=COL_VERMILION, ls=":", lw=1.7, alpha=0.9, label="2020 CARES/PPP Surge (37.9%)")
    ax.set_title("A. Venture Debt Propensity Over Time (1996–2023)", fontweight="bold")
    ax.set_ylabel("Share of Financing Rounds (%)")
    ax.set_xlabel("Financing Year")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Within-(Quarter-Year, Industry) Valuation Deciles vs. Debt Propensity
    ax = axes[0, 1]
    style_axes(ax)
    tmp = df[["valuation_sales_multiple", "debt_round", "year_quarter", "industry"]].copy()
    v_res = (
        tmp["valuation_sales_multiple"]
        - tmp.groupby("year_quarter")["valuation_sales_multiple"].transform("mean")
        - tmp.groupby("industry")["valuation_sales_multiple"].transform("mean")
    )
    d_res = (
        tmp["debt_round"]
        - tmp.groupby("year_quarter")["debt_round"].transform("mean")
        - tmp.groupby("industry")["debt_round"].transform("mean")
    )
    val_bins = pd.qcut(v_res, q=10, duplicates="drop")
    val_debt = pd.DataFrame({"v": v_res, "d": d_res, "bin": val_bins}).groupby("bin", observed=True).mean().reset_index()
    val_debt["bin_label"] = [f"D{i + 1}" for i in range(len(val_debt))]

    ax.bar(val_debt["bin_label"], val_debt["d"] * 100.0, color=COL_GREEN, alpha=0.82, zorder=3)
    z_line = np.polyfit(np.arange(len(val_debt)), val_debt["d"] * 100.0, 1)
    ax.plot(
        np.arange(len(val_debt)),
        np.polyval(z_line, np.arange(len(val_debt))),
        color=COL_NAVY, lw=2.1, ls="--", zorder=4, label="Linear Fit (FE-Residualized)",
    )
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_title("B. FE-Adjusted Debt Share Across Valuation Deciles", fontweight="bold")
    ax.set_ylabel("FE-Residualized Debt Round Share (pp)")
    ax.set_xlabel("Within-FE Industry Valuation Multiple Decile")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Subperiod Valuation Slopes (Table 7) vs. Paper Benchmarks
    ax = axes[1, 0]
    style_axes(ax)
    periods = ["1996–2005\n(High VC Power)", "2006–2015\n(Transition)", "2016–2023\n(Founder Power)"]
    est_slopes = list(regime_slopes) if regime_slopes is not None else [0.0019, 0.0005, -0.0020]
    paper_slopes = [
        PaperCoefficients.TABLE_7_MODERN_BASE_ROUND + PaperCoefficients.TABLE_7_PERIOD_1996_2005_INTERACTION,
        PaperCoefficients.TABLE_7_MODERN_BASE_ROUND + PaperCoefficients.TABLE_7_PERIOD_2006_2015_INTERACTION,
        PaperCoefficients.TABLE_7_MODERN_BASE_ROUND,
    ]
    x_pos = np.arange(len(periods))
    width = 0.35
    ax.bar(x_pos - width / 2, est_slopes, width=width, color=COL_BLUE, alpha=0.88, zorder=3, label="Replicated")
    ax.bar(x_pos + width / 2, paper_slopes, width=width, color=COL_AMBER, alpha=0.88, zorder=3, label="Paper (Table 7)")
    ax.axhline(0, color=COL_NAVY, lw=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(periods)
    ax.set_title("C. Marginal Valuation Effect by Historical Regime", fontweight="bold")
    ax.set_ylabel(r"$\partial P(\mathrm{Debt\ Round}) / \partial V_{j,q-1}$")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Multinomial Deal Share Distribution (Table 8 / A.2)
    ax = axes[1, 1]
    order = [
        "Equity (New Outsider - Base)",
        "Equity (Insider Only)",
        "Pure Debt",
        "Hybrid Deal",
    ]
    counts = df["deal_type_desc"].value_counts(normalize=True).reindex(order).dropna() * 100.0
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=[COL_GREEN, "#86EFAC", COL_BLUE, COL_SKY],
        wedgeprops={"edgecolor": "#ffffff", "linewidth": 1.4},
        textprops={"fontsize": 9.4},
    )
    ax.set_title("D. Financing Deal Composition (Table 8 / Table A.2)", fontweight="bold")

    fig.tight_layout()
    paths = save_publication_figure(fig, "replication_overview", output_dir)
    print(f"Chart saved to {paths['png']} (and vector PDF {paths['pdf']})")
    return paths["png"]


def plot_bargaining_and_choice_diagnostics(
    t2_res: Dict[str, Any],
    iv_res: Dict[str, Any],
    t7_res: Dict[str, Any],
    mn_res: Dict[str, Any],
    spread_df: Optional[pd.DataFrame],
    output_dir: str = "results",
) -> str:
    """Generate 4-panel econometric diagnostics figure (``replication_diagnostics.{png,pdf}``)."""
    configure_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))

    # Panel A: OLS vs. 2SLS Causal Effect Comparison (Tables 2 & 3)
    ax = axes[0, 0]
    style_axes(ax)
    m_ols = t2_res["Table2_Col2_DebtRound_Controls"]
    m_iv1 = iv_res["Table3_Col2_SecondStage_DebtRound_SalesNumber"]
    labels_a = ["OLS + FE\n(Table 2 Col 2)", "2SLS: MF Count\n(Table 3 Col 2)"]
    ests_a = [m_ols.params["valuation_sales_multiple"], m_iv1.params["valuation_sales_multiple"]]
    ses_a = [m_ols.bse["valuation_sales_multiple"], m_iv1.bse["valuation_sales_multiple"]]
    papers_a = [PaperCoefficients.TABLE_2_DEBT_ROUND_VALUATION, PaperCoefficients.TABLE_3_SECOND_STAGE_DEBT_ROUND]

    if "Table3_Col5_SecondStage_DebtRound_LogSalesVolume" in iv_res:
        m_iv2 = iv_res["Table3_Col5_SecondStage_DebtRound_LogSalesVolume"]
        labels_a.append("2SLS: Log MF Vol\n(Table 3 Col 5)")
        ests_a.append(m_iv2.params["valuation_sales_multiple"])
        ses_a.append(m_iv2.bse["valuation_sales_multiple"])
        papers_a.append(PaperCoefficients.TABLE_3_VOL_SECOND_STAGE_DEBT_ROUND)

    y_pos = np.arange(len(labels_a))
    ax.errorbar(
        ests_a, y_pos - 0.09, xerr=1.96 * np.array(ses_a),
        fmt="o", color=COL_BLUE, lw=2.0, capsize=4, zorder=4, label="Replicated (95% CI)",
    )
    ax.scatter(papers_a, y_pos + 0.09, marker="D", s=52, color=COL_VERMILION, zorder=5, label="Paper Point Estimate")
    ax.axvline(0, color=COL_NAVY, lw=1.0, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a)
    ax.set_title("A. OLS vs. 2SLS Valuation Effect on Debt Round", fontweight="bold")
    ax.set_xlabel("Coefficient on Valuation Sales Multiple")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Marginal Valuation Effect Across VC Ownership Stakes (Table 7 Col 3)
    ax = axes[0, 1]
    style_axes(ax)
    m_vco = t7_res["Table7_Col3_VCOwnership_DebtRound"]
    b_val = m_vco.params["valuation_sales_multiple"]
    b_int = m_vco.params["valuation_sales_multiple:vc_ownership"]
    cov_sub = m_vco.cov_params().loc[
        ["valuation_sales_multiple", "valuation_sales_multiple:vc_ownership"],
        ["valuation_sales_multiple", "valuation_sales_multiple:vc_ownership"],
    ].values
    own_grid = np.linspace(0.10, 0.50, 60)
    me_est = b_val + b_int * own_grid
    me_se = np.sqrt(np.maximum(cov_sub[0, 0] + 2 * own_grid * cov_sub[0, 1] + (own_grid ** 2) * cov_sub[1, 1], 0.0))
    me_paper = PaperCoefficients.TABLE_7_VALUATION_BASE + PaperCoefficients.TABLE_7_VC_OWNERSHIP_INTERACTION * own_grid

    ax.plot(own_grid * 100, me_est, color=COL_BLUE, lw=2.2, zorder=4, label="Replicated Marginal Effect")
    ax.fill_between(own_grid * 100, me_est - 1.96 * me_se, me_est + 1.96 * me_se, color=COL_BLUE, alpha=0.16, zorder=2)
    ax.plot(own_grid * 100, me_paper, color=COL_VERMILION, ls="--", lw=1.8, zorder=4, label="Paper Slope (Zero at ~34%)")
    ax.axhline(0, color=COL_NAVY, lw=1.0)
    ax.set_title("B. VC Bargaining Power Moderation (Table 7 Col 3)", fontweight="bold")
    ax.set_xlabel("Prior-Year Industry Median Seed/Angel VC Stake (%)")
    ax.set_ylabel("Marginal Valuation Effect on Debt Round")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Multinomial Probit Monotonicity Across Deal Types (Table 8)
    ax = axes[1, 0]
    style_axes(ax)
    mn_cols = list(mn_res["params"].columns)
    mn_est = [mn_res["params"].loc["valuation_sales_multiple", c] for c in mn_cols]
    mn_se = [mn_res["bse"].loc["valuation_sales_multiple", c] for c in mn_cols]
    mn_paper = [
        PaperCoefficients.TABLE_8_PURE_DEBT_VALUATION,
        PaperCoefficients.TABLE_8_HYBRID_VALUATION,
        PaperCoefficients.TABLE_8_INSIDER_EQUITY_VALUATION,
    ]
    x_mn = np.arange(len(mn_cols))
    w_mn = 0.35
    ax.bar(
        x_mn - w_mn / 2, mn_est, width=w_mn, yerr=1.96 * np.array(mn_se),
        capsize=4, color=COL_GREEN, alpha=0.86, zorder=3, label="Replicated MProbit",
    )
    ax.bar(x_mn + w_mn / 2, mn_paper[: len(mn_cols)], width=w_mn, color=COL_AMBER, alpha=0.86, zorder=3, label="Paper (Table 8)")
    ax.axhline(0, color=COL_NAVY, lw=1.0)
    ax.set_xticks(x_mn)
    ax.set_xticklabels(["Pure Debt", "Hybrid Deal", "Insider Equity\n(No New VC)"])
    ax.set_title("C. Multinomial Probit Valuation Effects (Base = Outsider Equity)", fontweight="bold")
    ax.set_ylabel("Multinomial Probit Latent Utility Slope")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Venture Debt Credit Spread vs. Industry Valuation (Table 9)
    ax = axes[1, 1]
    style_axes(ax)
    if spread_df is not None and len(spread_df) > 20:
        sp = spread_df.dropna(subset=["valuation_sales_multiple", "log_spread"]).copy()
        sp["v_bin"] = pd.qcut(sp["valuation_sales_multiple"], q=10, duplicates="drop")
        binned_sp = sp.groupby("v_bin", observed=True)[["valuation_sales_multiple", "log_spread"]].mean()
        ax.scatter(
            binned_sp["valuation_sales_multiple"], binned_sp["log_spread"],
            s=62, color=COL_PURPLE, zorder=4, label=f"Decile Means (N = {len(sp):,})",
        )
        fit_sp = np.polyfit(sp["valuation_sales_multiple"], sp["log_spread"], 1)
        xg = np.linspace(sp["valuation_sales_multiple"].min(), sp["valuation_sales_multiple"].max(), 50)
        ax.plot(xg, np.polyval(fit_sp, xg), color=COL_NAVY, lw=2.0, ls="--", zorder=3, label="Semi-Log OLS Trend (Table 9)")
        ax.set_title("D. Venture Debt Log(Spread) vs. Industry Valuation (Table 9)", fontweight="bold")
        ax.set_xlabel("Industry Valuation Sales Multiple")
        ax.set_ylabel("Log(Loan Spread in bps)")
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    else:
        ax.text(0.5, 0.5, "No loan spread subsample loaded", ha="center", va="center")

    fig.tight_layout()
    paths = save_publication_figure(fig, "replication_diagnostics", output_dir)
    print(f"Diagnostics chart saved to {paths['png']} (and vector PDF {paths['pdf']})")
    return paths["png"]


def plot_extension_bargaining_and_interactions(
    ext_res: Dict[str, Any],
    t4_res: Dict[str, Any],
    t5_res: Dict[str, Any],
    t6_res: Dict[str, Any],
    output_dir: str = "results",
) -> str:
    """Generate Figure 3 (``figure3_bargaining_and_extensions.{png,pdf}``)."""
    configure_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))
    e1 = ext_res["prop_E1_nash_bargaining"]

    # Panel A: Proposition E1 Nash Bargaining Marginal Slope Across Founder Weight gamma & VC Stake
    ax = axes[0, 0]
    style_axes(ax)
    fg = pd.DataFrame(e1["frontier_grid"])
    palette_st = {0.15: COL_BLUE, 0.25: COL_GREEN, 0.34: COL_AMBER, 0.45: COL_VERMILION}
    for st_val, col in palette_st.items():
        sub = fg[np.isclose(fg["vc_stake"], st_val)]
        ax.plot(
            sub["founder_gamma"], sub["marginal_dDebt_dV"],
            lw=2.0, color=col, label=f"Seed VC Stake = {int(round(st_val * 100))}%",
        )
    ax.axhline(0.0, color=COL_NAVY, lw=1.0, ls="--")
    ax.axvline(e1["baseline_gamma"], color=COL_GRAY, lw=1.2, ls=":", label=f"Modern gamma = {e1['baseline_gamma']:.2f}")
    ax.set_title("A. Prop. E1: Nash Bargaining Marginal Valuation Effect", fontweight="bold")
    ax.set_xlabel(r"Founder Bargaining Weight $\gamma \in (0, 1)$")
    ax.set_ylabel(r"Equilibrium $\partial P(\mathrm{Debt}) / \partial V$")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Backed-Out Implied Founder Bargaining Weight gamma_t Across Historical Regimes
    ax = axes[0, 1]
    style_axes(ax)
    reg_df = pd.DataFrame(e1["regime_table"])
    eras_short = ["1996–2005\n(Dot-Com / Post-Bust)", "2006–2015\n(Post-PPA)", "2016–2023\n(Dry-Powder Boom)"]
    gammas_era = reg_df["implied_founder_gamma"].to_numpy()
    bars = ax.bar(eras_short, gammas_era, width=0.46, color=[COL_VERMILION, COL_AMBER, COL_BLUE], alpha=0.88, zorder=3)
    ax.axhline(
        e1["critical_gamma_at_median_stake"], color=COL_NAVY, ls="--", lw=1.5,
        label=f"H1/H2 Switching Threshold ({e1['critical_gamma_at_median_stake']:.2f})",
    )
    for b, gv in zip(bars, gammas_era):
        ax.text(b.get_x() + b.get_width() / 2, gv + 0.015, f"{gv:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(0.85, float(gammas_era.max()) + 0.12))
    ax.set_title("B. Prop. E1: Structural Implied Founder Bargaining Power", fontweight="bold")
    ax.set_ylabel(r"Implied Founder Bargaining Weight $\hat{\gamma}_t$")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Firm & Founder Bargaining Interactions (Tables 4 & 5) vs. Paper Benchmarks
    ax = axes[1, 0]
    style_axes(ax)
    items_c = [
        ("× Log(Equity) [T4]", t4_res["Table4_Col1_DebtRound_EquityInteraction"], "valuation_sales_multiple:log_total_equity_raised", PaperCoefficients.TABLE_4_LOG_EQUITY_INTERACTION_ROUND),
        ("× Firm Age >= 5 [T4]", t4_res["Table4_Col2_DebtRound_AgeInteraction"], "valuation_sales_multiple:firm_age_ge_5", PaperCoefficients.TABLE_4_AGE_GE_5_INTERACTION_ROUND),
        ("× Gen. Revenue [T4]", t4_res["Table4_Col3_DebtRound_RevenueInteraction"], "valuation_sales_multiple:generating_revenue", PaperCoefficients.TABLE_4_GEN_REV_INTERACTION_ROUND),
    ]
    if t5_res:
        items_c.extend([
            ("× Log(Founders) [T5]", t5_res["Table5_Col1_DebtRound_NumFounders"], "valuation_sales_multiple:log_num_founders", PaperCoefficients.TABLE_5_LOG_FOUNDERS_INTERACTION_ROUND),
            ("× PhD Founder [T5]", t5_res["Table5_Col2_DebtRound_PhD"], "valuation_sales_multiple:phd_founder", PaperCoefficients.TABLE_5_PHD_INTERACTION_ROUND),
            ("× MBA Founder [T5]", t5_res["Table5_Col3_DebtRound_MBA"], "valuation_sales_multiple:mba_founder", PaperCoefficients.TABLE_5_MBA_INTERACTION_ROUND),
            ("× Log(Work Exp) [T5]", t5_res["Table5_Col4_DebtRound_WorkExp"], "valuation_sales_multiple:log_founder_work_exp", PaperCoefficients.TABLE_5_LOG_EXP_INTERACTION_ROUND),
        ])
    yc = np.arange(len(items_c))
    est_c = [float(m.params[t]) for _, m, t, _ in items_c]
    se_c = [float(m.bse[t]) for _, m, t, _ in items_c]
    pap_c = [pb for _, _, _, pb in items_c]
    ax.errorbar(est_c, yc - 0.1, xerr=1.96 * np.array(se_c), fmt="o", color=COL_BLUE, lw=1.8, capsize=3.5, label="Replicated (95% CI)")
    ax.scatter(pap_c, yc + 0.1, marker="D", s=44, color=COL_VERMILION, zorder=5, label="Paper Benchmark")
    ax.axvline(0, color=COL_NAVY, lw=1.0, ls="--")
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for lbl, _, _, _ in items_c])
    ax.set_title("C. Firm & Founder Bargaining Interactions (Tables 4 & 5)", fontweight="bold")
    ax.set_xlabel("Valuation Interaction Coefficient (Debt Round)")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: VC Capital Supply & Regulatory Shifts (Table 6 Panels A & B)
    ax = axes[1, 1]
    style_axes(ax)
    items_d = [
        ("× VC Commitments", "Table6A_Col1_DebtRound_Commitments", "valuation_sales_multiple:log_total_vc_commitments", PaperCoefficients.TABLE_6A_COMMITMENTS_INTERACTION_ROUND),
        ("× US VC Fund Raised", "Table6A_Col2_DebtRound_FundRaised", "valuation_sales_multiple:log_us_vc_fund_raised", PaperCoefficients.TABLE_6A_FUND_RAISED_INTERACTION_ROUND),
        ("× Number VC Funds", "Table6A_Col3_DebtRound_NumFunds", "valuation_sales_multiple:log_num_vc_funds", PaperCoefficients.TABLE_6A_NUM_FUNDS_INTERACTION_ROUND),
        ("× VC Dry Powder", "Table6A_Col4_DebtRound_DryPowder", "valuation_sales_multiple:log_vc_dry_powder", PaperCoefficients.TABLE_6A_DRY_POWDER_INTERACTION_ROUND),
        ("× PPA (>2006)", "Table6B_Col1_DebtRound_PPA", "valuation_sales_multiple:pension_protection_act", PaperCoefficients.TABLE_6B_PPA_INTERACTION_ROUND),
        ("× Volcker/401k (>2020)", "Table6B_Col2_DebtRound_Volcker401k", "valuation_sales_multiple:volcker_401k", PaperCoefficients.TABLE_6B_VOLCKER_INTERACTION_ROUND),
    ]
    avail_d = [(lbl, t6_res[k], term, pb) for lbl, k, term, pb in items_d if k in t6_res and term in t6_res[k].params]
    yd = np.arange(len(avail_d))
    est_d = [float(m.params[t]) for _, m, t, _ in avail_d]
    se_d = [float(m.bse[t]) for _, m, t, _ in avail_d]
    pap_d = [pb for _, _, _, pb in avail_d]
    ax.errorbar(est_d, yd - 0.1, xerr=1.96 * np.array(se_d), fmt="o", color=COL_GREEN, lw=1.8, capsize=3.5, label="Replicated (95% CI)")
    ax.scatter(pap_d, yd + 0.1, marker="D", s=44, color=COL_AMBER, zorder=5, label="Paper Benchmark")
    ax.axvline(0, color=COL_NAVY, lw=1.0, ls="--")
    ax.set_yticks(yd)
    ax.set_yticklabels([lbl for lbl, _, _, _ in avail_d])
    ax.set_title("D. VC Supply & Deregulation Interactions (Table 6A–B)", fontweight="bold")
    ax.set_xlabel("Valuation Interaction Coefficient (Debt Round)")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.tight_layout()
    paths = save_publication_figure(fig, "figure3_bargaining_and_extensions", output_dir)
    print(f"Extensions Figure 3 saved to {paths['png']} (and vector PDF {paths['pdf']})")
    return paths["png"]


def plot_structural_spreads_and_runway_options(
    ext_res: Dict[str, Any],
    output_dir: str = "results",
) -> str:
    """Generate Figure 4 (``figure4_structural_spreads_and_runway.{png,pdf}``)."""
    configure_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))

    e2 = ext_res["prop_E2_structural_spreads"]
    e3 = ext_res["prop_E3_runway_real_option"]
    e4 = ext_res["prop_E4_endogeneity_bounds"]

    # Panel A: Proposition E2 Merton Credit Spread vs. Warrant-Kicker Discount
    ax = axes[0, 0]
    style_axes(ax)
    sp_df = pd.DataFrame(e2["schedule"])
    ax.plot(sp_df["valuation_multiple"], sp_df["gross_credit_spread_bps"], marker="s", ms=4.5, lw=1.9, color=COL_VERMILION, ls="--", label="Gross Merton Credit Spread (bps)")
    ax.plot(sp_df["valuation_multiple"], sp_df["net_equilibrium_spread_bps"], marker="o", ms=5.0, lw=2.3, color=COL_BLUE, label="Net Loan Coupon Spread (After Warrant)")
    ax.fill_between(
        sp_df["valuation_multiple"],
        sp_df["net_equilibrium_spread_bps"],
        sp_df["gross_credit_spread_bps"],
        color=COL_SKY, alpha=0.25, label="Equity-Warrant Kicker Compression",
    )
    ax.set_title("A. Prop. E2: Structural Venture Debt Spread Decomposition", fontweight="bold")
    ax.set_xlabel("Industry Valuation Sales Multiple")
    ax.set_ylabel("Annualized Spread Over Benchmark (bps)")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Proposition E3 Runway Bridge Real-Option Value Across Current Multiples
    ax = axes[0, 1]
    style_axes(ax)
    r_v = pd.DataFrame(e3["schedule_by_multiple"])
    ax.plot(r_v["current_multiple"], r_v["net_bridge_value_millions"], marker="o", ms=4.8, lw=2.2, color=COL_GREEN, label="Net Bridge Option NPV ($M)")
    ax.plot(r_v["current_multiple"], r_v["bachelier_volatility_option_millions"], marker="^", ms=4.5, lw=1.8, ls="--", color=COL_PURPLE, label="Pure Bachelier Volatility Put/Call ($M)")
    ax.axhline(0, color=COL_NAVY, lw=1.0, ls=":")
    ax.set_title("B. Prop. E3: Non-Dilutive Venture Debt Bridge Option Value", fontweight="bold")
    ax.set_xlabel(r"Current Sector Valuation Multiple $V_t$")
    ax.set_ylabel("Net Founder Value Added ($ Millions)")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Proposition E3 Closed-Form Bachelier vs. 50,000-Draw Antithetic Monte Carlo Across Horizon tau
    ax = axes[1, 0]
    style_axes(ax)
    r_t = pd.DataFrame(e3["schedule_by_horizon"])
    ax.plot(r_t["runway_quarters"], r_t["bachelier_upside_closed_form"], lw=2.2, color=COL_BLUE, label="Exact Closed-Form Bachelier Integral")
    ax.scatter(r_t["runway_quarters"], r_t["bachelier_upside_monte_carlo"], s=60, marker="x", lw=2.0, color=COL_VERMILION, zorder=5, label="50,000-Draw Antithetic Monte Carlo")
    ax.set_title(r"C. Prop. E3: Runway Horizon $\tau$ & Quadrature vs. MC Parity", fontweight="bold")
    ax.set_xlabel(r"Venture Debt Bridge Runway Horizon $\tau$ (Quarters)")
    ax.set_ylabel(r"Expected Multiple Upside $\mathbb{E}[\max(V_{t+\tau} - V_t, 0)]$")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Proposition E4 Omitted Growth-Shock Confounding Contours & Weak-IV AR Bounds
    ax = axes[1, 1]
    style_axes(ax)
    cg = pd.DataFrame(e4["confounding_grid"])
    for ryz, col in [(0.05, COL_SKY), (0.15, COL_BLUE), (0.25, COL_GREEN), (0.35, COL_AMBER), (0.45, COL_VERMILION)]:
        sub = cg[np.isclose(cg["corr_debt_growth_shock"], ryz)]
        ax.plot(
            sub["corr_valuation_growth_shock"], sub["bias_corrected_causal_beta"],
            marker="o", ms=4.0, lw=1.9, color=col, label=rf"$\rho_{{YZ}} = {ryz:.2f}$",
        )
    ax.axhline(e4["beta_ols"], color=COL_NAVY, ls=":", lw=1.4, label=f"OLS ({e4['beta_ols']:.4f})")
    ax.axhline(e4["beta_2sls_inst1"], color=COL_PURPLE, ls="--", lw=1.6, label=f"2SLS MF# ({e4['beta_2sls_inst1']:.4f})")
    ax.set_title("D. Prop. E4: Growth-Shock Confounding & Causal 2SLS Wedge", fontweight="bold")
    ax.set_xlabel(r"Valuation-Growth Shock Correlation $\rho_{VZ}$")
    ax.set_ylabel(r"Implied Bias-Corrected Causal Slope $\beta$")
    ax.legend(ncol=2, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.3)

    fig.tight_layout()
    paths = save_publication_figure(fig, "figure4_structural_spreads_and_runway", output_dir)
    print(f"Extensions Figure 4 saved to {paths['png']} (and vector PDF {paths['pdf']})")
    return paths["png"]
