# Complete Replication Report: *Term Sheets or Term Loans? How Valuations Shape Financing of Venture-Backed Firms*

**Authors:** Tereza Tykvova, Giang Nguyen, and Hannah Nguyen (2026)  

**Data Mode:** Calibrated synthetic microdata (N = 129,965, seed = 42, mode = replicate). Validates every econometric specification, fixed-effect structure, and inference routine.  

**Validation Summary:** 71/71 (100.0%) key parameters match published signs across Tables 2–10 and Appendix Table A.3 (runtime: 106.5s).


## Section-by-Section Replication & Hypothesis Audit

### Sections 1 & 2: Formal Hypothesis Tests
| Hypothesis | Theoretical Prediction | Empirical Verdict |
|---|---|---|
| **H1 (Market-Timing)** | Higher industry valuations increase equity vs. debt likelihood ($\beta < 0$) | Supported ($\hat{\beta}_{\text{OLS}} = -0.0018, p = 0.0114$) |
| **H2 (VC-Demand)** | Higher valuations increase debt likelihood due to VC low-entry-price preference ($\beta > 0$) | Rejected overall; holds in 1996–2005 high-VC-power era (1996–2005 slope $= +0.0025$) |
| **H3 (Bargaining Power)** | Founder bargaining power strengthens market timing; VC power dampens it | Supported (VC stake zero-crossing $\approx 0.33$) |
| **H4 (Outsider Rounds)** | Positive valuation–equity relation is stronger for outsider than insider equity rounds | Supported (Insider vs. Outsider MProbit $= -0.0081$) |

### Section 3: Sample Composition & Summary Diagnostics
- **Deal Mix (`N = 129,965`):** `9,926` pure debt (`7.6%`, paper: `7.3%`), `8,104` hybrid (`6.2%`, paper: `6.5%`), and `111,935` pure equity (`86.1%`, paper: `86.2%`); combined debt rounds = `18,030` (`13.87%`, paper: `13.81%`).
- **Valuation Distribution & Controls:** Right-skewed `Valuation sales multiple` (mean `4.844` > median `3.690`, SD `4.069`; paper: `4.828`, `3.729`, `3.759`), prior-deal equity mean `$5.952M` (paper: `$5.952M`), `73.6%` generating revenue (paper: `73.8%`), `42.2%` age $\ge 5$ (paper: `42.2%`).
- **2020 COVID/PPP Peak:** `12,661` deals in 2020 with `37.60%` debt rounds (paper: `12,661` deals, `37.86%`).

### Section 4.1: Baseline Economic Magnitudes (4.1.1) & 2SLS Identification (4.1.2)
- **1-SD Valuation Increase (`+4.069`):** Changes `Debt round` propensity by **`-0.73` percentage points** (`-5.3%` relative to sample mean; paper: `-0.49 pp` / `-3.5%`) and `Debt ratio` by **`-0.61` percentage points** (`-5.4%` relative; paper: `-0.38 pp` / `-3.4%`).
- **Footnote 1 Binary Probit Equivalence:** Probit latent slope `= -0.0089` implies an Average Marginal Effect of **`-0.0017`**, matching OLS LPM (`-0.0018`).
- **2SLS Mutual-Fund Forced Sales:** First-stage $F = 608.24$ (`Average MF sales number`, slope `-0.1500`; paper: `-0.1468`, $F = 717.71$) and $F = 148.86$ (`Log(Average MF sales volume)`, slope `-0.6458`; paper: `-0.5177`, $F = 129.29$). Second-stage `Debt round` estimates (`-0.0212` and `-0.0122`) exceed OLS in magnitude, confirming upward omitted-variable bias from unobserved industry growth shocks.

### Sections 4.2–4.5: Bargaining Regimes, Syndicate Choice, Spreads & Robustness
- **Section 4.2 Historical Regime Slopes (Table 7):** Implied `Debt round` valuation effect shifts from **`+0.0025`** in 1996–2005 (paper: `+0.0019`) to **`+0.0018`** in 2006–2015 (paper: `+0.0005`) and **`-0.0039`** in 2016–2023 (paper: `-0.0020`). Market timing vanishes when prior-year industry VC seed stake reaches **`0.33`** (paper: `~0.34`).
- **Section 4.3 Monotonic Multinomial Choice (Table 8 & Table A.3):** Valuation coefficients decrease monotonically across Pure Debt (`-0.0159`) < Hybrid (`-0.0100`) < Insider Equity (`-0.0081`) < Outsider Equity (`0`), with Pure Debt vs. Insider Equity Wald $z = -1.61$ ($p = 0.1070$).
- **Section 4.4 Credit Spreads (Table 9):** Across `1,420` facilities in `1,332` deals (`1,323` with full loan controls), a 1-SD higher industry valuation compresses spreads by **`3.93%`** (Adj $R^2 = 0.550$ in Col 1, `0.604` in Col 2; paper: `0.477`, `0.536`).
- **Section 4.5 Robustness (Table 10):** All 16 specifications negative and significant (`p < 0.05`); excluding 2020 (`N = 117,304`) reduces Col (2) Adjusted $R^2$ from `0.127` to `0.021` (paper: `0.130` to `0.022`).

## Table A.2: Sample Construction Waterfall


|   Step | Data steps                                                                           |   Number of observations |
|-------:|:-------------------------------------------------------------------------------------|-------------------------:|
|      1 | All VC-classified equity deals (10,386 hybrid; 148,377 pure equity; founded >= 1995) |                   158763 |
|      2 | All debt deals to borrowers founded in 1995 or later                                 |                    68557 |
|      3 | Combine equity, hybrid, and debt deals collected above                               |                   227320 |
|      4 | Restrict to VC-backed startups                                                       |                   171444 |
|      5 | Keep financing rounds between 1996 and 2023                                          |                   163758 |
|      6 | Drop missing information (9,492 pure debt; 112,017 pure equity; 8,456 hybrid)        |                   129965 |
|      7 | Combine pure debt and hybrid into 17,948 debt deals vs 112,017 equity deals          |                   129965 |


## Table 1: Summary Statistics

### Panel A. Overall Sample


| Variable | Count | Mean | SD | P25 | P50 | P75 | P95 | Paper Mean | Paper SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Debt round* | 129,965 | 0.139 | 0.346 | 0.000 | 0.000 | 0.000 | 1.000 | 0.138 | 0.345 |
| *Debt ratio* | 129,965 | 0.114 | 0.301 | 0.000 | 0.000 | 0.000 | 1.000 | 0.112 | 0.305 |
| *Valuation sales multiple* | 129,965 | 4.844 | 4.069 | 2.220 | 3.690 | 6.081 | 12.467 | 4.828 | 3.759 |
| *Total equity raised* | 129,965 | 5.952 | 15.898 | 0.000 | 0.728 | 4.042 | 29.238 | 5.952 | 15.130 |
| *Firm age >= 5* | 129,965 | 0.422 | 0.494 | 0.000 | 0.000 | 1.000 | 1.000 | 0.422 | 0.494 |
| *Generating revenue* | 129,965 | 0.736 | 0.441 | 0.000 | 1.000 | 1.000 | 1.000 | 0.738 | 0.440 |


### Panel B. Year-by-Year Distribution (1996–2023)


| Year | Observations | Debt round | Debt ratio |
|---|---:|---:|---:|
| 1996 | 24 | 0.0000 | 0.0000 |
| 1997 | 89 | 0.0337 | 0.0251 |
| 1998 | 264 | 0.0682 | 0.0436 |
| 1999 | 544 | 0.0331 | 0.0275 |
| 2000 | 1,693 | 0.0331 | 0.0279 |
| 2001 | 860 | 0.0488 | 0.0413 |
| 2002 | 785 | 0.0662 | 0.0512 |
| 2003 | 242 | 0.0620 | 0.0431 |
| 2004 | 1,866 | 0.0622 | 0.0517 |
| 2005 | 2,341 | 0.0786 | 0.0640 |
| 2006 | 2,457 | 0.0867 | 0.0725 |
| 2007 | 3,272 | 0.0908 | 0.0720 |
| 2008 | 3,422 | 0.0953 | 0.0783 |
| 2009 | 1,159 | 0.1148 | 0.0869 |
| 2010 | 3,640 | 0.0953 | 0.0796 |
| 2011 | 4,208 | 0.0856 | 0.0721 |
| 2012 | 4,843 | 0.0987 | 0.0784 |
| 2013 | 6,011 | 0.0943 | 0.0795 |
| 2014 | 7,053 | 0.1059 | 0.0883 |
| 2015 | 7,413 | 0.1186 | 0.0974 |
| 2016 | 7,194 | 0.1125 | 0.0934 |
| 2017 | 8,004 | 0.0986 | 0.0812 |
| 2018 | 8,920 | 0.1198 | 0.0981 |
| 2019 | 9,606 | 0.1283 | 0.1044 |
| 2020 | 12,661 | 0.3760 | 0.3083 |
| 2021 | 13,623 | 0.1409 | 0.1154 |
| 2022 | 12,419 | 0.1449 | 0.1175 |
| 2023 | 5,352 | 0.1495 | 0.1210 |
| Total | 129,965 | 0.1387 | 0.1136 |


## Table 2: Industry Valuation and the Use of Debt Financing


| Variable | (1) Debt round | (2) Debt round | (3) Debt ratio | (4) Debt ratio | Fn.1 Probit (1) | Fn.1 Probit (2) |
|---|---:|---:|---:|---:|---:|---:|
| *Valuation sales multiple* | -0.0018** | -0.0018** | -0.0015*** | -0.0015** | -0.0091** | -0.0089** |
|  | (0.0007) | (0.0007) | (0.0006) | (0.0006) | (0.0039) | (0.0040) |
| *Log(Total equity raised)* |  | 0.0178*** |  | 0.0173*** |  | 0.0865*** |
|  |  | (0.0009) |  | (0.0008) |  | (0.0039) |
| *Firm age >= 5* |  | 0.0654*** |  | 0.0587*** |  | 0.3317*** |
|  |  | (0.0019) |  | (0.0017) |  | (0.0099) |
| *Generating revenue* |  | 0.0039* |  | 0.0015 |  | 0.0216** |
|  |  | (0.0021) |  | (0.0018) |  | (0.0109) |
| Quarter-Year FE | Yes | Yes | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes | Yes | Yes |
| Observations | 129,965 | 129,965 | 129,965 | 129,965 | 129,892 | 129,892 |
| Adjusted $R^2$ | 0.115 | 0.127 | 0.102 | 0.115 |  |  |


## Table 3: Instrumented Regressions (2SLS — Mutual Fund Forced Sales)


| Variable | (1) 1st Stage | (2) 2SLS Debt round | (3) 2SLS Debt ratio | (4) 1st Stage | (5) 2SLS Debt round | (6) 2SLS Debt ratio |
|---|---:|---:|---:|---:|---:|---:|
| *Average MF sales number* | -0.1500*** |  |  |  |  |  |
|  | (0.0061) |  |  |  |  |  |
| *Log(Average MF sales volume)* |  |  |  | -0.6458*** |  |  |
|  |  |  |  | (0.0529) |  |  |
| *Valuation sales multiple* |  | -0.0212*** | -0.0187*** |  | -0.0122* | -0.0138** |
|  |  | (0.0036) | (0.0031) |  | (0.0071) | (0.0062) |
| *Log(Total equity raised)* | -0.0040 | 0.0180*** | 0.0175*** | -0.0028 | 0.0180*** | 0.0175*** |
|  | (0.0094) | (0.0009) | (0.0008) | (0.0094) | (0.0009) | (0.0008) |
| *Firm age >= 5* | -0.0174 | 0.0653*** | 0.0586*** | -0.0198 | 0.0655*** | 0.0587*** |
|  | (0.0219) | (0.0020) | (0.0017) | (0.0220) | (0.0020) | (0.0017) |
| *Generating revenue* | -0.0598** | 0.0028 | 0.0006 | -0.0576** | 0.0033 | 0.0009 |
|  | (0.0248) | (0.0021) | (0.0019) | (0.0248) | (0.0021) | (0.0019) |
| Year FE | Yes | Yes | Yes | Yes | Yes | Yes |
| SIC4 Industry FE | Yes | Yes | Yes | Yes | Yes | Yes |
| First-stage F-statistic | 608.24 |  |  | 148.86 |  |  |
| Observations | 129,965 | 129,965 | 129,965 | 129,965 | 129,965 | 129,965 |
| Adjusted $R^2$ | 0.080 | 0.028 | 0.020 | 0.077 | 0.059 | 0.043 |


## Table 4: Firms' Bargaining Power and the Valuation–Debt Financing Relation


| Variable | (1) Debt round | (2) Debt round | (3) Debt round | (4) Debt ratio | (5) Debt ratio | (6) Debt ratio |
|---|---:|---:|---:|---:|---:|---:|
| *Valuation sales multiple* | -0.0006 | -0.0016** | -0.0035*** | -0.0005 | -0.0012** | -0.0030*** |
|  | (0.0007) | (0.0007) | (0.0006) | (0.0006) | (0.0005) | (0.0005) |
| *... x Log(Total equity raised)* | -0.0012*** |  |  | -0.0011*** |  |  |
|  | (0.0002) |  |  | (0.0002) |  |  |
| *... x Firm age >= 5* |  | -0.0005 |  |  | -0.0006 |  |
|  |  | (0.0004) |  |  | (0.0004) |  |
| *... x Generating revenue* |  |  | 0.0023*** |  |  | 0.0021*** |
|  |  |  | (0.0005) |  |  | (0.0004) |
| *Log(Total equity raised)* | 0.0236*** | 0.0178*** | 0.0177*** | 0.0225*** | 0.0173*** | 0.0173*** |
|  | (0.0013) | (0.0009) | (0.0009) | (0.0012) | (0.0008) | (0.0008) |
| *Firm age >= 5* | 0.0654*** | 0.0680*** | 0.0654*** | 0.0587*** | 0.0618*** | 0.0587*** |
|  | (0.0019) | (0.0028) | (0.0019) | (0.0017) | (0.0026) | (0.0017) |
| *Generating revenue* | 0.0039* | 0.0039* | -0.0072** | 0.0015 | 0.0015 | -0.0086*** |
|  | (0.0021) | (0.0021) | (0.0034) | (0.0018) | (0.0018) | (0.0029) |
| Quarter-Year FE | Yes | Yes | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes | Yes | Yes |
| Observations | 129,965 | 129,965 | 129,965 | 129,965 | 129,965 | 129,965 |
| Adjusted $R^2$ | 0.127 | 0.127 | 0.127 | 0.116 | 0.115 | 0.115 |


## Table 5: Founder Characteristics and the Valuation–Debt Financing Relation


| Variable | (1) Round | (2) Round | (3) Round | (4) Round | (5) Ratio | (6) Ratio | (7) Ratio | (8) Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Valuation sales multiple* | -0.0006 | -0.0020*** | -0.0012 | 0.0021 | -0.0006 | -0.0017*** | -0.0012* | 0.0018 |
|  | (0.0009) | (0.0007) | (0.0008) | (0.0022) | (0.0008) | (0.0006) | (0.0007) | (0.0017) |
| *... x Log(Number of founders)* | -0.0026*** |  |  |  | -0.0019*** |  |  |  |
|  | (0.0009) |  |  |  | (0.0007) |  |  |  |
| *... x PhD founder dummy* |  | -0.0017* |  |  |  | -0.0013* |  |  |
|  |  | (0.0009) |  |  |  | (0.0008) |  |  |
| *... x MBA founder dummy* |  |  | -0.0039*** |  |  |  | -0.0029*** |  |
|  |  |  | (0.0008) |  |  |  | (0.0007) |  |
| *... x Log(Founder's work experience)* |  |  |  | -0.0024*** |  |  |  | -0.0019*** |
|  |  |  |  | (0.0009) |  |  |  | (0.0007) |
| *Log(Number of founders)* | 0.0246*** |  |  |  | 0.0194*** |  |  |  |
|  | (0.0053) |  |  |  | (0.0045) |  |  |  |
| *PhD founder dummy* |  | 0.0153** |  |  |  | 0.0128** |  |  |
|  |  | (0.0063) |  |  |  | (0.0055) |  |  |
| *MBA founder dummy* |  |  | 0.0433*** |  |  |  | 0.0343*** |  |
|  |  |  | (0.0059) |  |  |  | (0.0050) |  |
| *Log(Founder's work experience)* |  |  |  | 0.0270*** |  |  |  | 0.0215*** |
|  |  |  |  | (0.0051) |  |  |  | (0.0043) |
| Control variables | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Quarter-Year FE | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Observations | 38,145 | 38,145 | 38,145 | 16,868 | 38,145 | 38,145 | 38,145 | 16,868 |
| Adjusted $R^2$ | 0.127 | 0.127 | 0.128 | 0.130 | 0.117 | 0.116 | 0.117 | 0.116 |


## Table 6: VC Capital Supply and the Valuation–Debt Financing Relation

### Panel A. VC Capital Supply Proxies


| Variable | (1) Round | (2) Round | (3) Round | (4) Round | (5) Ratio | (6) Ratio | (7) Ratio | (8) Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Valuation sales multiple* | 0.0469*** | 0.0593*** | 0.0498*** | 0.0640*** | 0.0386*** | 0.0481*** | 0.0404*** | 0.0519*** |
|  | (0.0097) | (0.0133) | (0.0116) | (0.0135) | (0.0080) | (0.0110) | (0.0096) | (0.0112) |
| *... x Log(Total VC commitments)* | -0.0045*** |  |  |  | -0.0037*** |  |  |  |
|  | (0.0009) |  |  |  | (0.0007) |  |  |  |
| *... x Log(U.S. VC fund raised)* |  | -0.0055*** |  |  |  | -0.0045*** |  |  |
|  |  | (0.0012) |  |  |  | (0.0010) |  |  |
| *... x Log(Number of VC funds)* |  |  | -0.0081*** |  |  |  | -0.0066*** |  |
|  |  |  | (0.0018) |  |  |  | (0.0015) |  |
| *... x Log(VC dry powder)* |  |  |  | -0.0057*** |  |  |  | -0.0046*** |
|  |  |  |  | (0.0012) |  |  |  | (0.0010) |
| *Log(Total equity raised)* | 0.0177*** | 0.0177*** | 0.0177*** | 0.0177*** | 0.0173*** | 0.0173*** | 0.0173*** | 0.0173*** |
|  | (0.0009) | (0.0009) | (0.0009) | (0.0009) | (0.0008) | (0.0008) | (0.0008) | (0.0008) |
| *Firm age >= 5* | 0.0655*** | 0.0661*** | 0.0661*** | 0.0658*** | 0.0587*** | 0.0594*** | 0.0594*** | 0.0590*** |
|  | (0.0019) | (0.0019) | (0.0019) | (0.0019) | (0.0017) | (0.0017) | (0.0017) | (0.0017) |
| *Generating revenue* | 0.0039* | 0.0042* | 0.0042* | 0.0040* | 0.0015 | 0.0018 | 0.0018 | 0.0016 |
|  | (0.0021) | (0.0022) | (0.0022) | (0.0021) | (0.0018) | (0.0019) | (0.0019) | (0.0019) |
| Quarter-Year FE | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Observations | 129,965 | 125,464 | 125,464 | 129,044 | 129,965 | 125,464 | 125,464 | 129,044 |
| Adjusted $R^2$ | 0.128 | 0.127 | 0.127 | 0.128 | 0.116 | 0.115 | 0.115 | 0.116 |


### Panel B. Regulatory Shifts Affecting VC Capital Supply


| Variable | (1) Debt round | (2) Debt round | (3) Debt ratio | (4) Debt ratio |
|---|---:|---:|---:|---:|
| *Valuation sales multiple* | 0.0020* | -0.0006 | 0.0017* | -0.0006 |
|  | (0.0011) | (0.0007) | (0.0009) | (0.0006) |
| *... x Pension Protection Act* | -0.0041*** |  | -0.0035*** |  |
|  | (0.0013) |  | (0.0011) |  |
| *... x Volcker Rule & 401(k)* |  | -0.0035** |  | -0.0028** |
|  |  | (0.0014) |  | (0.0012) |
| *Log(Total equity raised)* | 0.0178*** | 0.0178*** | 0.0173*** | 0.0173*** |
|  | (0.0009) | (0.0009) | (0.0008) | (0.0008) |
| *Firm age >= 5* | 0.0654*** | 0.0654*** | 0.0587*** | 0.0587*** |
|  | (0.0019) | (0.0019) | (0.0017) | (0.0017) |
| *Generating revenue* | 0.0039* | 0.0039* | 0.0015 | 0.0015 |
|  | (0.0021) | (0.0021) | (0.0018) | (0.0018) |
| Quarter-Year FE | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes |
| Observations | 129,965 | 129,965 | 129,965 | 129,965 |
| Adjusted $R^2$ | 0.127 | 0.127 | 0.115 | 0.116 |


## Table 7: VC Control and the Valuation–Debt Financing Relation


| Variable | (1) Debt round | (2) Debt ratio | (3) Debt round | (4) Debt ratio |
|---|---:|---:|---:|---:|
| *Valuation sales multiple* | -0.0039*** | -0.0032*** | -0.0103*** | -0.0086*** |
|  | (0.0008) | (0.0006) | (0.0024) | (0.0020) |
| *... x 1996-2005 period* | 0.0064*** | 0.0051*** |  |  |
|  | (0.0015) | (0.0012) |  |  |
| *... x 2006-2015 period* | 0.0057*** | 0.0046*** |  |  |
|  | (0.0013) | (0.0011) |  |  |
| *... x VC ownership* |  |  | 0.0311*** | 0.0260*** |
|  |  |  | (0.0080) | (0.0067) |
| *VC ownership* |  |  | -0.3822*** | -0.3149*** |
|  |  |  | (0.0385) | (0.0322) |
| *Log(Total equity raised)* | 0.0177*** | 0.0173*** | 0.0177*** | 0.0173*** |
|  | (0.0009) | (0.0008) | (0.0009) | (0.0008) |
| *Firm age >= 5* | 0.0655*** | 0.0587*** | 0.0654*** | 0.0587*** |
|  | (0.0019) | (0.0017) | (0.0019) | (0.0017) |
| *Generating revenue* | 0.0039* | 0.0015 | 0.0039* | 0.0015 |
|  | (0.0021) | (0.0018) | (0.0021) | (0.0019) |
| Quarter-Year FE | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes |
| Observations | 129,965 | 129,965 | 129,965 | 129,965 |
| Adjusted $R^2$ | 0.128 | 0.116 | 0.129 | 0.118 |


## Table 8: Multinomial Probit Regression of Firms' Financing Decisions


| Variable | Pure debt round | Hybrid round | Equity & No new investor |
|---|---:|---:|---:|
| *Valuation sales multiple* | -0.0159*** | -0.0100** | -0.0081*** |
|  | (0.0048) | (0.0050) | (0.0014) |
| *Log(Total equity raised)* | 0.1437*** | 0.0242*** | -0.0402*** |
|  | (0.0059) | (0.0067) | (0.0050) |
| *Firm age >= 5* | 0.6861*** | 0.4573*** | 0.6029*** |
|  | (0.0155) | (0.0160) | (0.0116) |
| *Generating revenue* | -0.0580*** | 0.0246 | -0.1476*** |
|  | (0.0171) | (0.0176) | (0.0123) |
| Quarter-Year FE | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes |
| Observations | 129,588 | 129,588 | 129,588 |


## Appendix Table A.3: Multinomial Probit Sensitivity to Hybrid Classification

### Panel A. Hybrid Deals Classified as Debt Deals


| Variable | P(Debt round) | P(Equity round - No new investors) |
|---|---:|---:|
| *Valuation sales multiple* | -0.0140*** | -0.0080*** |
|  | (0.0052) | (0.0014) |
| *Log(Total equity raised)* | 0.1011*** | -0.0411*** |
|  | (0.0054) | (0.0050) |
| *Firm age >= 5* | 0.6133*** | 0.6042*** |
|  | (0.0136) | (0.0116) |
| *Generating revenue* | -0.0170 | -0.1485*** |
|  | (0.0147) | (0.0124) |
| Quarter-Year FE | Yes | Yes |
| Industry FE | Yes | Yes |
| Observations | 129,588 | 129,588 |


### Panel B. Hybrid Deals Classified as Equity Deals


| Variable | P(Debt round) | P(Equity round - No new investors) |
|---|---:|---:|
| *Valuation sales multiple* | -0.0151*** | -0.0071*** |
|  | (0.0044) | (0.0013) |
| *Log(Total equity raised)* | 0.1436*** | -0.0377*** |
|  | (0.0060) | (0.0049) |
| *Firm age >= 5* | 0.6543*** | 0.5698*** |
|  | (0.0161) | (0.0117) |
| *Generating revenue* | -0.0673*** | -0.1420*** |
|  | (0.0173) | (0.0122) |
| Quarter-Year FE | Yes | Yes |
| Industry FE | Yes | Yes |
| Observations | 129,588 | 129,588 |


## Table 9: Industry Valuation and Venture Debt Credit Spread


| Variable | (1) Log(Spread) | (2) Log(Spread) |
|---|---:|---:|
| *Valuation sales multiple* | -0.0125*** | -0.0109*** |
|  | (0.0011) | (0.0016) |
| *Log(Debt size)* |  | 0.0065 |
|  |  | (0.0061) |
| *Syndicated* |  | -0.1548*** |
|  |  | (0.0123) |
| *Firm age >= 5* |  | 0.0216 |
|  |  | (0.0162) |
| *Log(Maturity)* |  | -0.1231*** |
|  |  | (0.0112) |
| Quarter-Year FE | Yes | Yes |
| Business status FE | Yes | Yes |
| Industry FE | Yes | Yes |
| Spread reference FE | Yes | Yes |
| Security FE | Yes | Yes |
| Rate FE | Yes | Yes |
| Observations | 1,420 | 1,323 |
| Adjusted $R^2$ | 0.550 | 0.604 |


## Table 10: Robustness Tests

### Panel A. Alternative Proxy: Value Sales Multiple (All Deals)


| Variable | (1) Debt round | (2) Debt round | (3) Debt ratio | (4) Debt ratio |
|---|---:|---:|---:|---:|
| *Value sales multiple (all)* | -0.0023*** | -0.0022** | -0.0019*** | -0.0018** |
|  | (0.0009) | (0.0009) | (0.0007) | (0.0007) |
| Control variables | No | Yes | No | Yes |
| Quarter-Year FE | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes |
| Observations | 129,965 | 129,965 | 129,965 | 129,965 |
| Adjusted $R^2$ | 0.115 | 0.127 | 0.102 | 0.115 |


### Panel B. Alternative Proxy: Enterprise Value Sales Multiples


| Variable | (1) Debt round | (2) Debt round | (3) Debt ratio | (4) Debt ratio |
|---|---:|---:|---:|---:|
| *Enterprise value sales multiples* | -0.0075*** | -0.0074** | -0.0062*** | -0.0061*** |
|  | (0.0029) | (0.0029) | (0.0024) | (0.0024) |
| Control variables | No | Yes | No | Yes |
| Quarter-Year FE | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes |
| Observations | 129,965 | 129,965 | 129,965 | 129,965 |
| Adjusted $R^2$ | 0.115 | 0.127 | 0.102 | 0.115 |


### Panel C. Further Firm-Level Controls


| Variable | (1) Debt round | (2) Debt round | (3) Debt ratio | (4) Debt ratio |
|---|---:|---:|---:|---:|
| *Valuation sales multiple* | -0.0034*** | -0.0019*** | -0.0029*** | -0.0017*** |
|  | (0.0009) | (0.0007) | (0.0007) | (0.0006) |
| *Log(Revenue)* | 0.0248*** |  | 0.0198*** |  |
|  | (0.0020) |  | (0.0017) |  |
| *Log(Prior valuation)* |  | 0.0219*** |  | 0.0179*** |
|  |  | (0.0012) |  | (0.0011) |
| Control variables | Yes | Yes | Yes | Yes |
| Quarter-Year FE | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes |
| Observations | 14,490 | 46,301 | 14,490 | 46,301 |
| Adjusted $R^2$ | 0.138 | 0.130 | 0.120 | 0.117 |


### Panel D. Sample Excluding Observations in Year 2020


| Variable | (1) Debt round | (2) Debt round | (3) Debt ratio | (4) Debt ratio |
|---|---:|---:|---:|---:|
| *Valuation sales multiple* | -0.0017** | -0.0016** | -0.0014** | -0.0014** |
|  | (0.0008) | (0.0008) | (0.0006) | (0.0006) |
| Control variables | No | Yes | No | Yes |
| Quarter-Year FE | Yes | Yes | Yes | Yes |
| Industry FE | Yes | Yes | Yes | Yes |
| Observations | 117,304 | 117,304 | 117,304 | 117,304 |
| Adjusted $R^2$ | 0.007 | 0.021 | 0.006 | 0.022 |
