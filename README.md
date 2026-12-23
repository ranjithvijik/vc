# Term Sheets or Term Loans? Venture Valuation & Debt Financing — Replication & Extensions Suite

Complete symbolic (`SymPy`), multi-way fixed-effects (`FWL`), instrumental-variables (`2SLS`), analytic Gauss–Hermite Multinomial Probit (`mprobit`), structural corporate-finance extensions (`Propositions E1–E4`), native BibTeX-to-PDF, and standalone interactive HTML5/SVG simulator suite for:

> **Tereza Tykvova, Giang Nguyen, and Hannah Nguyen (November 26, 2026)**, *"Term Sheets or Term Loans? How Valuations Shape Financing of Venture-Backed Firms"* (`Sections 1–5`, `Tables 1–10`, `Appendix Tables A.1–A.3`).

---

## Table of Contents

1. [Overview, Economic Mechanism & Core Hypotheses (H1–H4)](#1-overview-economic-mechanism--core-hypotheses-h1h4)
2. [Single-Command Quick Start & CLI Reference (`main.py` / `run_all.py`)](#2-single-command-quick-start--cli-reference-mainpy--run_allpy)
3. [End-to-End 12-Stage Execution & Verification Pipeline](#3-end-to-end-12-stage-execution--verification-pipeline)
4. [Three-Tier Codebase Architecture & Package Dependencies](#4-three-tier-codebase-architecture--package-dependencies)
5. [Shared JSON State Bus, SHA-256 Provenance & Code-to-PDF Sequence](#5-shared-json-state-bus-sha-256-provenance--code-to-pdf-sequence)
6. [File-by-File Interaction & Dataflow Reference](#6-file-by-file-interaction--dataflow-reference)
7. [Paper-to-Code Econometric Mapping, Structural Extensions & Results (`N = 129,965`)](#7-paper-to-code-econometric-mapping-structural-extensions--results-n--129965)
8. [Interactive HTML Simulator Guide, 57-Test Suite & Real-Data ETL](#8-interactive-html-simulator-guide-57-test-suite--real-data-etl)
9. [Complete Repository Layout & Output Catalog](#9-complete-repository-layout--output-catalog)

---

## 1. Overview, Economic Mechanism & Core Hypotheses (H1–H4)

When public IPO and M&A exit valuations in a startup's industry rise, do venture-backed firms **time the equity market**—issuing equity to minimize founder ownership dilution when valuations are favorable and turning to venture debt when valuations are depressed (**Hypothesis 1: Market-Timing**)—or do **venture capitalists' entry-price preferences** push high-valuation deals toward debt because equity investors resist paying elevated multiples (**Hypothesis 2: VC-Demand**)? How do **relative startup-vs-VC bargaining power** (**Hypothesis 3**) and **insider vs. outsider syndicate structure** (**Hypothesis 4**) govern security choice and loan pricing?

Across $N = 129,965$ North American venture financing rounds (`1996–2023`, comprising `9,492` pure debt deals, `8,456` hybrid debt-plus-equity deals, and `112,017` pure equity deals), the baseline specification (`Section 4.1.1`, `Table 2`) regresses debt usage $Y _ {i,j,q} \in \lbrace \text{Debt round} _ {i,j,q}, \text{Debt ratio} _ {i,j,q} \rbrace$ for deal $i$ in PitchBook sector $j$ and calendar quarter $q$ on the **lagged sector median IPO/M&A valuation-to-sales multiple** $V_{j,q-1}$ (requiring $\ge 10$ exit observations in quarter $q - 1$):

$$
Y_{i,j,q} = \beta V_{j,q-1} + \gamma^{\top} \mathbf{X}_{i,j,q} + \alpha_q + \mu_j + \varepsilon_{i,j,q}
$$

where $\mathbf{X} _ {i,j,q} = [\ln(1 + \text{Prior Equity} _ {i}), \mathbf{1}(\text{Age} _ {i,q} \ge 5), \mathbf{1}(\text{Generating Revenue} _ {i,q})]^{\top}$, $\alpha_q$ and $\mu_j$ denote Quarter-Year and Industry fixed effects, and standard errors are clustered by $\text{Industry} \times \text{Year-Quarter}$.

Because unobserved sector-level growth shocks $Z_{j,q}$ simultaneously raise exit multiples ($\mathrm{Cov}(Z _ {j,q}, V _ {j,q-1}) > 0$) and expand venture lenders' willingness to extend credit ($\mathrm{Cov}(Z _ {j,q}, Y _ {i,j,q}) > 0$), OLS is **biased upward toward zero**. To isolate exogenous valuation variation (`Section 4.1.2`, `Table 3`), $V_{j,t-1}$ is instrumented at the `4-digit SIC × Year` level using **mutual-fund fire sales** (`MFFlow`) induced by investor redemptions exceeding 5% of total net assets, following Edmans, Goldstein, and Jiang (2012) and Liu and Tian (2022):

$$
\begin{aligned}
\text{First Stage:} \quad V_{i,s,t-1} &= \pi \text{MFFlow}_{s,t-1} + \delta^{\top} \mathbf{X}_{i,s,t} + \tau_t + \eta_s + u_{i,s,t} \\
\text{Second Stage:} \quad Y_{i,s,t} &= \beta_{\mathrm{2SLS}} \widehat{V}_{i,s,t-1} + \gamma^{\top} \mathbf{X}_{i,s,t} + \tau_t + \eta_s + \varepsilon_{i,s,t}
\end{aligned}
$$

using both **forced-sales frequency** (`Average MF sales number`, Cols 1–3) and **forced-sales dollar intensity** (`Log(Average MF sales volume)`, Cols 4–6). Moderation models (`Section 4.2`, `Tables 4–7`) augment the baseline model with $\theta (V _ {j,q-1} \times B _ {i,j,q})$ across firm traits, Crunchbase founder human capital, aggregate VC capital supply, pension/banking deregulation (`PPA > 2006`, `Volcker/401k > 2020`), historical bargaining regimes (`1996–2005`, `2006–2015`, `2016–2023`), and prior-year industry seed/angel `VC ownership`. Syndicate choice (`Section 4.3`, `Table 8` & `Table A.3`) estimates a 4-outcome independent-normal **Multinomial Probit** over $m \in \lbrace 1: \text{Pure Debt}, 2: \text{Hybrid}, 3: \text{Insider Equity} \rbrace$ relative to $m = 4$ (`Outsider Equity` with a new investor):

$$
U_{i,m} = \beta_m V_{j,q-1} + \gamma_m^{\top} \mathbf{X}_{i,j,q} + \alpha_{q,m} + \mu_{j,m} + \eta_{i,m}, \qquad \eta_{i,m} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1), \quad U_{i,4} \equiv 0
$$

Finally, on the intensive pricing margin (`Section 4.4`, `Table 9`), facility-level venture debt spreads (`1,420` facilities across `1,332` deals) satisfy a **six-way fixed-effects** specification clustered by borrower `Business status`:

$$
\ln(\text{Spread}_{f,i,j,q}) = \beta_s V_{j,q-1} + \lambda^{\top} \mathbf{L}_{f,i} + \alpha_q + \mu_j + \phi_{\mathrm{status}} + \psi_{\mathrm{ref}} + \xi_{\mathrm{sec}} + \omega_{\mathrm{rate}} + \nu_{f,i,j,q}
$$

![Economic Mechanism, Identification & Hypotheses H1–H4](results/diagrams/theoretical_identification_mechanism.svg)

<details>
<summary><strong>View editable multicolor Mermaid diagram source</strong></summary>

```mermaid
flowchart LR
    IV["Table 3 Exogenous 2SLS IV<br/>WRDS Mutual-Fund Forced Sales<br/>Avg MF # (F = 608.2) & Log Vol (F = 148.9)"]
    CONF["Omitted Growth Shock Z_{j,q}<br/>Raises Multiples (+) & Debt Capacity (+)<br/>Biases OLS upward toward 0"]
    MOD["H3 Bargaining Moderators (Tables 4-7)<br/>Firm & Founder Power (-)<br/>VC Supply & PPA/Volcker (-)<br/>1996-2005 Regime (+) & VC Stake (~33-34%)"]

    VAL["Key Regressor (Lagged q - 1)<br/>Valuation Sales Multiple V_{j,q-1}<br/>Median IPO/M&A Multiple (>=10 exits)"]
    TRADEOFF["Equilibrium Financing Trade-Off<br/>H1 Market-Timing (Startup): beta < 0<br/>H2 VC-Demand (Investor): beta > 0"]
    FES["Multi-Way Fixed Effects & Clustering<br/>Quarter-Year FE + Industry FE<br/>6-Way FEs in Table 9"]

    OUT1["H1 Supported (Tables 2, 3 & 10)<br/>Debt Round (-0.0018**) & Ratio (-0.0015**)<br/>2SLS Causal: -0.0212*** & -0.0122*"]
    OUT2["H4 Supported (Table 8 & Table A.3)<br/>4-Choice Syndicate MProbit (N = 129,588)<br/>Pure Debt < Hybrid < Insider < Outsider"]
    OUT3["Intensive Margin (Table 9)<br/>Facility Log(Spread) (N = 1,420 / 1,323)<br/>-0.0125*** (Col 1) & -0.0109*** (Col 2)"]

    IV -->|"Exogenous price pressure (-)"| VAL
    CONF -.->|"Positive correlation (+)"| VAL
    CONF -.->|"Upward OLS bias (+)"| OUT1
    VAL --> TRADEOFF
    MOD -->|"Interaction V x B"| TRADEOFF
    FES -.->|"FWL projection"| TRADEOFF
    TRADEOFF --> OUT1
    TRADEOFF --> OUT2
    TRADEOFF --> OUT3

    classDef iv fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:2px;
    classDef conf fill:#fff1f2,stroke:#be123c,color:#881337,stroke-width:2px;
    classDef mod fill:#fffbeb,stroke:#d97706,color:#78350f,stroke-width:2px;
    classDef core fill:#f0f9ff,stroke:#0072B2,color:#0c4a6e,stroke-width:2px;
    classDef trade fill:#eef2ff,stroke:#4338ca,color:#1e1b4b,stroke-width:2px;
    classDef fe fill:#f0fdfa,stroke:#0d9488,color:#134e4a,stroke-width:2px;
    classDef out1 fill:#f5f3ff,stroke:#7c3aed,color:#3b0764,stroke-width:2px;
    classDef out2 fill:#faf5ff,stroke:#9333ea,color:#3b0764,stroke-width:2px;
    classDef out3 fill:#fff7ed,stroke:#D55E00,color:#7c2d12,stroke-width:2px;

    class IV iv;
    class CONF conf;
    class MOD mod;
    class VAL core;
    class TRADEOFF trade;
    class FES fe;
    class OUT1 out1;
    class OUT2 out2;
    class OUT3 out3;
```

</details>

### Five Pillars of This Package

1. **Exact Symbolic (`SymPy`) & Multi-Way FE Econometric Replication (`Sections 1–5`, `Tables 1–10`, `Tables A.1–A.3`):**
   - `SymPy` computer-algebra derivations of **8 equilibrium & econometric theorems** to zero algebraic residual ([src/symbolic_proofs.py](src/symbolic_proofs.py)), including the exact rational Table 7 zero-crossing VC stake ($s^{\ast} = 26/77 \approx 0.3377$), FWL partitioned matrix equivalence, omitted growth-shock bias, 2SLS consistency, $J=2$ Multinomial-to-Binary Probit $\sqrt{2}$ scaling, and Bachelier real-option vega positivity.
   - High-dimensional Irons–Tuck accelerated FWL OLS (`fit_ols_fe`), dual-instrument mutual-fund forced-sales 2SLS (`fit_iv_2sls_fe`), closed-form sparse Newton Binary Probit (`fit_binary_probit_fe`), and single-pass analytic Gauss–Hermite Hessian Multinomial Probit (`fit_multinomial_probit_fe`) in [src/econometrics.py](src/econometrics.py)—executing **55+ regressions** and matching `statsmodels` to `< 1e-10`.
2. **Formalized Structural Corporate-Finance Extensions (`Propositions E1–E4`, `Figures 3–4`, [src/extensions.py](src/extensions.py)):**
   - **Nash Bargaining Frontier & Regime Calibration (`Proposition E1`):** Backs out structural implied founder bargaining weights $\hat{\gamma}_t$ climbing from `0.50` (`1996–2005`, H2 VC-Demand regime) to `0.52` (`2006–2015`) and `0.66` (`2016–2023`, H1 Market-Timing regime, crossing $\gamma^{\ast} = 0.56$).
   - **Merton Default + Black–Scholes Warrant-Kicker Loan Pricing (`Proposition E2`):** Decomposes `Table 9` venture debt spreads into collateral recovery risk minus equity-warrant kicker compression across industry multiples.
   - **Non-Dilutive Runway Bridge Real Options (`Proposition E3`):** Closed-form Bachelier option valuation of using a $\tau$-quarter venture debt loan to bridge to a higher valuation multiple (cross-checked against 50,000 antithetic Monte Carlo draws within `0.0024`).
   - **Growth-Shock Confounding Contours & Weak-IV Anderson–Rubin Sets (`Proposition E4`):** Maps bias-corrected causal slopes across $(\rho_{VZ}, \rho_{YZ})$ contours alongside bounded negative 95% Anderson–Rubin confidence intervals (`[-0.0287, -0.0137]`).
3. **Zero-Lookahead Real-Data PitchBook/WRDS ETL & Full-Scale (`N = 129,965`) Calibrated Validator ([src/data_sources/](src/data_sources/), [src/data_generator.py](src/data_generator.py)):**
   - Enforces strict `q - 1` exit-multiple lagging across year boundaries (`2020Q4 -> 2021Q1`) with $\ge 10$ exits, Table A.2 Step 4 VC-backed company filtering, preserved `Enterprise Value` multiples for Table 10 Panel B (with explicit unavailability flagging if omitted), prior-deal `Total equity raised`, `y - 1` `VC ownership` shifting, unified CRSP/Thomson S12 quarterly outflow (>5% TNA) `MFFlow` aggregation with preserved sector-fund exclusions, canonical 4-digit SIC normalization, deduplicated facility-to-deal loan spread matching, and independent strictly lagged `y - 1` / `q - 1` 2SLS robustness checks.
4. **Automated Native BibTeX Code-to-PDF Pipeline & Self-Verifying SHA-256 Provenance ([src/pdf_report.py](src/pdf_report.py), [src/provenance.py](src/provenance.py)):**
   - Compiles the 11-page journal-formatted [results/VC_Valuation_Financing_Replication_Report.pdf](results/VC_Valuation_Financing_Replication_Report.pdf) dynamically from strict RFC-8259 [results/replication_results.json](results/replication_results.json) + 32-entry [results/latex/references.bib](results/latex/references.bib) via 4-pass `pdflatex + bibtex` (with automatic `None`-safe pure-Python Matplotlib `PdfPages` fallback), stamping identical `source_tree_sha256` and Git provenance across JSON, HTML, and PDF `/Info` `/Keywords`.
5. **Standalone Interactive HTML5/SVG Simulator & 57-Test Verification Harness ([results/vc_financing_simulator.html](results/vc_financing_simulator.html), [tests/](tests/)):**
   - Exports a zero-server `#ffffff` academic browser explorer synchronized automatically with active Python `--mode scenario` overrides, featuring **8 calibrated scenarios**, **7 real-time sliders**, **6 live KPI cards**, **6 accessible `hidden="until-found"` tabs**, **10 interactive SVG charts**, and a **searchable 71-benchmark audit table**, verified by **57 unit, property-based (500 draws), empirical ETL anti-leakage, `PyMuPDF`, Node/DOM simulator, AST zero-assert (`python3 -O`), and README/SVG parity tests**.

> **Important Note on Data Scope.** The underlying manuscript analyzes proprietary **PitchBook**, **WRDS (CRSP Mutual Funds & Thomson Reuters S12)**, **Crunchbase**, **NVCA**, and **Preqin** microdata that cannot be redistributed. Out of the box, `python3 main.py` runs on a **full-scale (`N = 129,965`) calibrated synthetic sample** engineered to match the paper's summary statistics, 28-year annual deal counts, exact subsample sizes, and structural identification design. Matching 71/71 directional signs on synthetic data demonstrates computational reproducibility and estimator correctness rather than numerical equivalence with unavailable licensed microdata; pass licensed raw exports via CLI flags (see [Section 8](#8-interactive-html-simulator-guide-57-test-suite--real-data-etl) and [DATA_SOURCES.md](DATA_SOURCES.md)) to execute the identical pipeline on empirical microdata.

---

## 2. Single-Command Quick Start & CLI Reference (`main.py` / `run_all.py`)

Both **`main.py`** (primary master entry-point) and **`run_all.py`** (backward-compatible CLI alias) execute the **entire 12-stage pipeline** end-to-end—running `SymPy` symbolic proofs, 55+ regressions across Tables 1–10 and A.2–A.3, Propositions E1–E4, four Type-42 vector PDF + 300-DPI PNG figures, four multicolor vector SVGs, native 4-pass `pdflatex + bibtex` PDF compilation, standalone HTML5/SVG simulator export, and cross-artifact SHA-256 provenance verification—in a single command (`~105s` at full `N = 129,965`; `~22s` at `N_OBS=20000`).

### Prerequisites

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- **Python & Scientific Stack:** Python `3.10–3.12` with `numpy>=1.24`, `pandas>=2.0`, `scipy>=1.10`, `statsmodels>=0.14`, `matplotlib>=3.7`, `seaborn>=0.12`, `sympy>=1.12`, `PyMuPDF>=1.23`, and `tabulate>=0.9` ([requirements.txt](requirements.txt)).
- **LaTeX (Auto-Detected Dual Build Contract):** When **both** `pdflatex` and `bibtex` pass `probe_functional_latex_toolchain()`, `src/pdf_report.py` compiles the native journal PDF (`pdf_build_mode = "latex"`). If either binary is absent—or `--force-pdf-fallback` is passed—it records `pdf_build_mode = "fallback"` and renders a pure-Python multi-page Matplotlib PDF carrying identical SHA-256 provenance metadata.

### Run Everything with One Command

```bash
# 1. Immutable paper replication mode (default: N = 129,965, seed = 42, enforces baseline parameters)
python3 main.py

# Equivalent python -O safe alias (zero bare assert statements across the entire codebase)
python3 -O run_all.py

# 2. Custom counterfactual scenario mode (propagates CLI overrides across DGP, extensions, PDF & simulator)
python3 main.py --mode scenario --founder-gamma 0.72 --warrant-coverage 0.18 --runway-quarters 6.0

# 3. Open the standalone interactive HTML5/SVG simulator directly in your browser (no server needed)
open results/vc_financing_simulator.html      # macOS (xdg-open on Linux, start on Windows)

# 4. Run the complete 57-test verification suite (including under python3 -O)
python3 -O -m unittest discover -v -s tests
```

### Replication vs. Scenario & Real-Data CLI Options

`main.py` separates **immutable paper replication** (`--mode replicate`, default—which rejects non-baseline structural parameter overrides with `ValidationError` before touching `results/`) from **custom counterfactual exploration** (`--mode scenario`):

| CLI Flag | Default | Mathematical Symbol / Econometric Role |
| :--- | :---: | :--- |
| `--mode` | `replicate` | `replicate` enforces immutable paper baseline; `scenario` unlocks custom structural parameters |
| `--n-obs` (or `N_OBS`) | `129965` | Synthetic financing-round sample size matching `Table 1` & `Table A.2` (`N = 129,965`) |
| `--seed` | `42` | Deterministic 63-bit NumPy RNG seed across synthetic rounds and loan-spread facilities |
| `--causal-beta` | `-0.0175` | Structural causal valuation slope $\beta < 0$ in DGP & `Proposition E4` (`--mode scenario`) |
| `--target-ols-slope` | `-0.00285` | Pre-clip OLS slope governing omitted growth-shock covariance (`--mode scenario`) |
| `--ppp-2020-q2-rate` | `0.676` | 2020 Q2 CARES Act PPP debt surge propensity $\in [0.05, 0.95]$ (`--mode scenario`) |
| `--founder-gamma` | `0.62` | Modern-regime founder Nash bargaining weight $\gamma \in (0, 1)$ in `Proposition E1` |
| `--vc-entry-sensitivity` | `0.0231` | Seed VC stake moderation slope $\beta_{V \times s} > 0$ (`Table 7 Col 3` & `Prop. E1`) |
| `--warrant-coverage` | `0.12` | Venture debt equity-warrant coverage ratio $w_D \in [0, 0.50]$ (`Props. E2–E3`) |
| `--asset-volatility` | `0.55` | Merton borrower enterprise volatility $\sigma_A > 0$ (`Proposition E2`) |
| `--runway-quarters` | `4.0` | Non-dilutive venture-debt bridge horizon $\tau \in [0.25, 16]$ quarters (`Proposition E3`) |
| `--multiple-volatility` | `2.40` | Bachelier sector valuation-multiple volatility $\sigma_V > 0$ (`Proposition E3`) |
| `--risk-free-rate` | `0.042` | Annualized risk-free benchmark rate $r_f \in [0, 0.25]$ (`Propositions E2–E3`) |
| `--force-pdf-fallback` | `False` | Force pure-Python Matplotlib `PdfPages` build (`pdf_build_mode = "fallback"`) |
| `--skip-pdf` | `False` | Omit PDF compilation during rapid exploratory sweeps |
| `--output-dir` | `results/` | Target directory for all generated reports, JSON, CSVs, PDFs, PNGs, SVGs & HTML |
| `--deals` / `--exits` | `None` | Paths to licensed PitchBook financing deals & IPO/M&A exits CSV/XLSX (activates real-data ETL) |
| `--companies` / `--founders` | `None` | Optional PitchBook company master & Crunchbase founder CSV/XLSX (`Table 5`) |
| `--vc-supply` | `None` | Optional annual aggregate VC supply CSV (`PitchBook`, `NVCA`, `Preqin` for `Table 6A`) |
| `--mfflow` / `--sic-xwalk` | `None` | Optional WRDS `4-digit SIC × Year` mutual-fund fire-sales CSV & SIC crosswalk (`Table 3`) |
| `--iv-timing` | `annual` | Empirical `MFFlow` timing (`annual` paper baseline, `lag1y` prior-year, `lag1q` strictly lagged quarter, `quarterly`) |
| `--loans` | `None` | Optional PitchBook facility-level venture debt loan terms CSV/XLSX (`Table 9`) |

---

## 3. End-to-End 12-Stage Execution & Verification Pipeline

![End-to-End 12-Stage Replication, SymPy, PDF & Simulator Pipeline](results/diagrams/pipeline_process_flow.svg)

<details>
<summary><strong>View editable multicolor Mermaid diagram source</strong></summary>

```mermaid
flowchart TD
    CLI["python3 main.py (or run_all.py)<br/>--mode replicate | --mode scenario"] --> S0["Stage 0: src/symbolic_proofs.py<br/>8/8 SymPy Theorems (0 Residual)"]
    S0 --> DATA["Stage 1: Dual Data Ingestion<br/>data_generator (N=129,965) or pitchbook_loader + wrds"]

    DATA --> S1["Stage 1C: Table A.2 & Table 1 (Panels A-B)<br/>Summary Stats & 1996-2023 Annual Series"]
    S1 --> S2["Stage 2: Table 2 (Cols 1-4) & Footnote 1<br/>Irons-Tuck FWL OLS + Sparse Newton Probit"]
    S2 --> S3["Stage 3: Table 3 (Cols 1-6) Causal 2SLS<br/>MF Sales Count (F=608.2) & Log Vol (F=148.9)"]
    S3 --> S45["Stages 4-5: Tables 4 (6 Cols) & 5 (8 Cols)<br/>Firm & Crunchbase Founder Bargaining"]
    S45 --> S67["Stages 6-7: Tables 6 (12 Cols) & 7 (4 Cols)<br/>VC Supply, PPA/Volcker, Regimes & ~33% VC Stake"]
    S67 --> S8["Stage 8: Table 8 & Table A.3 (N = 129,588)<br/>Single-Pass Gauss-Hermite MProbit Hessian"]
    S8 --> S911["Stages 9-11: Tables 9-10 & Props E1-E4<br/>6-Way FE Spreads, 16-Col Robust & Vector Figs 1-4"]

    S911 --> BUS[("Shared RFC-8259 JSON Bus<br/>results/replication_results.json + SHA-256")]
    BUS --> PDF["Stage 12A: src/pdf_report.py<br/>11-Page BibTeX + pdflatex Journal PDF"]
    BUS --> HTML["Stage 12B: src/simulator_export.py<br/>results/vc_financing_simulator.html"]

    PDF --> TEST["57-Test Verification Suite (tests/)<br/>AST 0-Asserts, 500 Property Draws, ETL Anti-Leakage, PyMuPDF & SHA-256 Parity"]
    HTML --> TEST
    BUS --> TEST

    classDef cli fill:#0f172a,stroke:#0f172a,color:#ffffff,stroke-width:2px;
    classDef sym fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:2px;
    classDef etl fill:#f0fdfa,stroke:#0d9488,color:#134e4a,stroke-width:2px;
    classDef ols fill:#f0f9ff,stroke:#0072B2,color:#0c4a6e,stroke-width:2px;
    classDef mnp fill:#faf5ff,stroke:#9333ea,color:#3b0764,stroke-width:2px;
    classDef ext fill:#fff7ed,stroke:#D55E00,color:#7c2d12,stroke-width:2px;
    classDef bus fill:#fffbeb,stroke:#d97706,color:#78350f,stroke-width:2.5px;
    classDef out fill:#fff1f2,stroke:#be123c,color:#881337,stroke-width:2px;
    classDef tst fill:#ecfdf5,stroke:#008B65,color:#064e3b,stroke-width:2.2px;

    class CLI cli;
    class S0 sym;
    class DATA etl;
    class S1,S2,S3,S45 ols;
    class S67,S8 mnp;
    class S911 ext;
    class BUS bus;
    class PDF,HTML out;
    class TEST tst;
```

</details>

### Exact Subsample Reconciliation Decoded from Table 1 Panel B

Every subsample observation count across `Tables 1–10` and `Appendix Tables A.2–A.3` reconciles to the exact deal from the 28-year `Table 1 Panel B` distribution:

- **`N = 129,965` (`Tables 1, 2, 3, 4, 6A Cols 1 & 5, 6B, 7, 10A, 10B`):** Full 1996–2023 VC-backed financing sample (`9,492` pure debt + `8,456` hybrid = `17,948` debt rounds [`13.81%`] vs. `112,017` pure equity [`86.19%`]).
- **`N = 129,892` (`Table 2 Footnote 1 Binary Probit`):** Drops `73` observations in zero-variance fixed-effect cells (`perfect separation` in binary Probit MLE).
- **`N = 129,588` (`Table 8` & `Table A.3`):** Excludes `377` rounds lacking prior-investor syndicate classification (`129,965 - 377 = 129,588`).
- **`N = 129,044` (`Table 6A Cols 4 & 8 — Preqin VC Dry Powder`):** Starts in `2000`, dropping `24 + 89 + 264 + 544 = 921` rounds from `1996–1999`.
- **`N = 125,464` (`Table 6A Cols 2, 3, 6, 7 — NVCA Fundraising & Fund Counts`):** Starts in `2004`, dropping `4,501` rounds from `1996–2003`.
- **`N = 38,145` & `N = 16,868` (`Table 5`):** Subsamples matched to Crunchbase founder education/headcount (`38,145`) and prior work experience (`16,868`).
- **`N = 14,490` & `N = 46,301` (`Table 10 Panel C`):** Deals reporting strictly positive `Revenue` (`14,490`) and `Prior valuation` (`46,301`).
- **`N = 117,304` (`Table 10 Panel D — Excluding 2020`):** Drops the `12,661` rounds in `2020` (`37.86%` debt share driven by Q2 CARES Act PPP loans), explaining why Quarter-Year FE Adjusted $R^2$ shifts from `~0.13` (`Table 2`) to `~0.02` (`Table 10D`).
- **`N = 1,420` & `N = 1,323` (`Table 9 Cols 1 & 2`):** Venture debt facilities with disclosed credit spreads across `1,332` deals (`1,323` with complete deal size, syndication, and maturity terms).

---

## 4. Three-Tier Codebase Architecture & Package Dependencies

![Three-Tier Modular Codebase Architecture](results/diagrams/architecture_tiers.svg)

<details>
<summary><strong>View editable multicolor Mermaid diagram source</strong></summary>

```mermaid
flowchart LR
    subgraph Tier1["Tier 1: CLI Orchestrators & 57-Test Verification"]
        MAIN["main.py"]
        RUNALL["run_all.py"]
        T1["tests/test_econometrics_engine.py"]
        T2["tests/test_real_data_loader.py"]
        T3["tests/test_replication.py"]
        T4["tests/test_extensions_and_artifacts.py"]
        RUNALL --> MAIN
    end

    subgraph Tier2["Tier 2: Estimators, Symbolic Proofs, Extensions, PDF & Simulator"]
        SYM["src/symbolic_proofs.py"]
        MOLS["src/models_ols_fe.py"]
        MIV["src/models_iv_2sls.py"]
        MMNP["src/models_multinomial.py"]
        MCS["src/models_credit_spread.py"]
        MROB["src/robustness.py"]
        SDIAG["src/section_diagnostics.py"]
        EXT["src/extensions.py"]
        VIS["src/visualizations.py"]
        RDIAG["src/readme_diagrams.py"]
        PDFR["src/pdf_report.py"]
        SIMX["src/simulator_export.py"]
    end

    subgraph Tier3["Tier 3: Core Solvers, JSON Provenance Bus, BibTeX & ETL"]
        CFG["src/config.py"]
        PROV["src/provenance.py"]
        ECON["src/econometrics.py"]
        PLOT["src/plotting.py"]
        BIB["src/bibtex_db.py"]
        DGEN["src/data_generator.py"]
        PBL["src/data_sources/pitchbook_loader.py"]
        WRDS["src/data_sources/wrds_instrument.py"]
        SIMT["src/simulator_template.html"]
    end

    MAIN --> SYM & MOLS & MIV & MMNP & MCS & MROB & SDIAG & EXT & VIS & RDIAG & PDFR & SIMX
    MOLS & MIV & MMNP & MCS & MROB & DGEN --> ECON
    VIS --> PLOT & CFG
    PDFR --> BIB & PROV
    SIMX --> PROV & SIMT
    SYM & EXT & SDIAG --> CFG

    style Tier1 fill:#eef2ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    style Tier2 fill:#f0f9ff,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    style Tier3 fill:#ecfdf5,stroke:#059669,stroke-width:2px,color:#064e3b
```

</details>

### Internal Bottom-Up Dependency Hierarchy (`src/`)

```text
Level 0 (Zero internal imports):
  ├── src/config.py                         -> VCReplicationConfig, ValidationError, require(), paper benchmarks
  ├── src/econometrics.py                   -> Irons-Tuck FWL, bipartite DOF, OLS, 2SLS, Binary Probit & GH MProbit
  ├── src/plotting.py                       -> STIX serif math, Okabe-Ito palette & Type-42 vector PDF saver
  ├── src/bibtex_db.py                      -> 32 standards-compliant BibTeX entries -> results/latex/references.bib
  ├── src/readme_diagrams.py                -> 4 XML-validated GitHub-safe multicolor vector SVG builders
  ├── src/data_sources/pitchbook_loader.py  -> Table A.2 waterfall, lagged q-1 multiples, y-1 VC stake & loan loader
  ├── src/data_sources/wrds_instrument.py   -> CRSP/S12 quarterly flows (>5% TNA), sector exclusion & SIC4 MFFlow
  └── src/data_sources/fetch_public_data.py -> Public SEC EDGAR Form D, FRED & Damodaran data fetchers

Level 1 (Depends only on Level 0):
  ├── src/provenance.py                     -> Lock-safe RFC-8259 JSON bus, HTML-safe escaping, SHA-256 & Git state
  ├── src/symbolic_proofs.py                -> SymPy computer-algebra proofs of Theorems 1-8 (0 symbolic residual)
  ├── src/extensions.py                     -> Formalized structural Propositions E1-E4 + 50k MC & AR bounds
  ├── src/data_generator.py                 -> Calibrated N = 129,965 2-way FWL DGP + 1,420 loan-spread facilities
  ├── src/models_ols_fe.py                  -> Tables 1, 2 (+Fn.1 Probit), 4, 5, 6 (Panels A-B), 7 & Table A.2
  ├── src/models_iv_2sls.py                 -> Table 3 (Cols 1-6: MF count & log-volume forced-sales 2SLS)
  ├── src/models_multinomial.py             -> Table 8 & Appendix Table A.3 (Panels A-B Multinomial Probit)
  ├── src/models_credit_spread.py           -> Table 9 (6-way FE venture debt credit spreads)
  ├── src/robustness.py                     -> Table 10 (all 16 specifications across Panels A, B, C & D)
  ├── src/section_diagnostics.py            -> Sections 1-5 quantitative prose & H1-H4 hypothesis verifier
  └── src/visualizations.py                 -> Four 4-panel publication figures (vector .pdf + 300-DPI .png)

Level 2 (Report & Simulator Compilers + Top-Level CLI):
  ├── src/pdf_report.py                     -> 4-pass pdflatex + bibtex (or fallback) PDF builder + /Keywords stamp
  ├── src/simulator_export.py               -> Injects live JSON manifest into results/vc_financing_simulator.html
  └── main.py / run_all.py / tests/*        -> Master 12-stage orchestrators & 57-test verification suite
```

---

## 5. Shared JSON State Bus, SHA-256 Provenance & Code-to-PDF Sequence

A core architectural invariant of this package is **zero hardcoded computed outputs in the compiled PDF report or HTML simulator**. Every regression parameter, standard error, first-stage $F$-statistic, regime slope, `SymPy` proof certificate, structural extension schedule, and SHA-256 source digest flows atomically through strict RFC-8259 [results/replication_results.json](results/replication_results.json) (`allow_nan=False`, protected by `advisory_file_lock` + `tempfile.mkstemp` + `os.fsync` + `os.replace`):

![Shared JSON Bus, 4-Pass BibTeX/LaTeX PDF & Interactive Simulator Sequence](results/diagrams/data_to_report_sequence.svg)

<details>
<summary><strong>View editable multicolor Mermaid diagram source</strong></summary>

```mermaid
sequenceDiagram
    autonumber
    participant Main as main.py / run_all.py
    participant SymETL as SymPy + Zero-Leakage ETL
    participant Solvers as FWL/MProbit & Props E1-E4
    participant Bus as results/replication_results.json
    participant PDFGen as src/pdf_report + simulator_export
    participant Out as Journal PDF & HTML Simulator

    rect rgb(236, 253, 245)
        Note over Main,SymETL: Phase 1 - SymPy Symbolic Proofs (8/8) & Zero-Lookahead Panel Construction
        Main->>SymETL: Verify 8 SymPy theorems to 0 residual & build N = 129,965 + 1,420 loan panels
        SymETL->>SymETL: Enforce lagged q-1 exit multiples (>=10 exits), y-1 VC stake & SIC4 MFFlow
        SymETL-->>Main: Return symbolic proof certificates + estimation DataFrames
    end

    rect rgb(239, 246, 255)
        Note over Main,Bus: Phase 2 - FWL OLS/2SLS, Gauss-Hermite MProbit, Props E1-E4 & Vector Figures
        Main->>Solvers: Run 55+ regressions (Tables 1-10, A.2-A.3) + Propositions E1-E4 & 50k MC checks
        Solvers->>Solvers: Export Type-42 vector PDF + 300-DPI PNG Figures 1-4 & 4 multicolor README SVGs
        Solvers->>Bus: save_results_manifest() [flock + atomic os.replace + source_tree_sha256 + Git state]
    end

    rect rgb(255, 251, 235)
        Note over Main,Out: Phase 3 - 4-Pass Native BibTeX/pdflatex Report, HTML Simulator & SHA-256 Audit
        Main->>PDFGen: Emit generated_macros.tex, 5 booktabs table_*.tex & 32-entry references.bib
        PDFGen->>Out: Run 4-pass pdflatex + bibtex -> 11-page PDF & inject JSON -> vc_financing_simulator.html
        Out-->>Main: verify_cross_artifact_provenance() matches SHA-256 across JSON, HTML & PDF /Keywords
    end
```

</details>

---

## 6. File-by-File Interaction & Dataflow Reference

### Root Orchestrators & Automated Verification Suites

| File | Primary Responsibility | Internal Imports & Inputs | Generated Deliverables / Scope |
| :--- | :--- | :--- | :--- |
| [main.py](main.py) | Master 12-stage CLI orchestrator (`main`, `run_pipeline`, `build_arg_parser`, `parse_args`, `TeeLogger`): validates `VCReplicationConfig`, runs `SymPy` proofs, 55+ regressions, `Propositions E1–E4`, vector PDF+PNG figures, JSON manifest, BibTeX PDF report, HTML simulator, and SHA-256 provenance verification | `src.*` | Populates all deliverables under `results/` including `VC_Valuation_Financing_Replication_Report.pdf` & `vc_financing_simulator.html` |
| [run_all.py](run_all.py) | Backward-compatible CLI alias forwarding directly to `main.main()` (`python3 -O` safe) | `main.main` | Identical to `python3 main.py` |
| [tests/test_econometrics_engine.py](tests/test_econometrics_engine.py) | Machine-precision (`< 1e-10`) equivalence vs. dummy-variable `statsmodels` OLS, 2SLS, Binary Probit AME & MProbit MLE recovery | `src.econometrics`, `statsmodels` | 12 unit tests covering 2-way/6-way FE, disconnected bipartite DOF, collinear absorption, Wald $F$-tests & MProbit |
| [tests/test_real_data_loader.py](tests/test_real_data_loader.py) | Real-data PitchBook/WRDS ETL & zero-lookahead anti-leakage tests (`q - 1` exit lag, `y - 1` VC stake, EV preservation/flagging, sector-fund exclusion, unified `MFFlow`, lagged IV invariance, SIC4 normalization, loan deduplication, fallback PDF) | `src.data_sources.*`, `main.run_pipeline` | 18 unit & end-to-end integration tests on mock raw CSV exports |
| [tests/test_replication.py](tests/test_replication.py) | Section-by-section paper replication (`Sections 1–5`, `Tables 1–10`, `A.2–A.3`), `H1–H4` verdicts, and programmatic `README.md` + GitHub MathJax + SVG parity guards | `src.*`, `main` | 17 integration & live `importlib`/CLI/link/anchor/SVG tests |
| [tests/test_extensions_and_artifacts.py](tests/test_extensions_and_artifacts.py) | AST zero-assert check, `--mode` separation, `SymPy` 8/8 audit, 500-draw property grid, dual-mode `PyMuPDF` PDF check, Node/DOM scenario slider sync, and SHA-256 tamper rejection | `src.*`, `main`, `fitz` | 10 unit, property-based & cross-artifact provenance suites (passes under `python3 -O`) |

### Modular `src/` Domain Package & `src/data_sources/` ETL Subpackage

| Module / Template | Key Public Classes & Functions | Consumed By |
| :--- | :--- | :--- |
| [src/config.py](src/config.py) | `VCReplicationConfig`, `ValidationError`, `require()`, `PaperSummaryStats`, `PaperCoefficients` | All `src/*` modules, `main.py`, `tests/` |
| [src/provenance.py](src/provenance.py) | `advisory_file_lock()`, `normalize_for_strict_json()`, `load_results_manifest()`, `save_results_manifest()`, `html_safe_json_dumps()`, `get_git_provenance()`, `compute_repository_provenance()`, `verify_cross_artifact_provenance()` | `main.py`, `pdf_report.py`, `simulator_export.py`, `tests/` |
| [src/symbolic_proofs.py](src/symbolic_proofs.py) | `verify_all_symbolic_proofs()` (8 `SymPy` theorems proved to `0.0` residual) | `main.py`, `tests/test_extensions_and_artifacts.py` |
| [src/econometrics.py](src/econometrics.py) | `FERegressionResult`, `WaldTestResult`, `compute_fe_dof()`, `demean_multiway()`, `fit_ols_fe()`, `fit_iv_2sls_fe()`, `fit_binary_probit_fe()`, `fit_multinomial_probit_fe()` | `models_*.py`, `robustness.py`, `data_generator.py`, `tests/` |
| [src/extensions.py](src/extensions.py) | `nash_marginal_valuation_slope()`, `critical_vc_stake_zero_crossing()`, `solve_nash_bargaining_frontier()`, `decompose_venture_debt_spread()`, `evaluate_spread_schedule()`, `evaluate_runway_extension_real_option()`, `evaluate_runway_option_grid()`, `analyze_endogeneity_and_confounding_bounds()`, `run_all_theoretical_extensions()` | `main.py`, `visualizations.py`, `tests/test_extensions_and_artifacts.py` |
| [src/models_ols_fe.py](src/models_ols_fe.py) | `OLSFixedEffectsEstimator`, `compute_summary_stats_table1()`, `format_regression_table()`, `format_multicolumn_markdown()` | `main.py`, `tests/test_replication.py` |
| [src/models_iv_2sls.py](src/models_iv_2sls.py) | `IV2SLSEstimator` (`run_iv_table3`, `run_lagged_iv_robustness`: annual Table 3 + strictly lagged `y - 1` & `q - 1` 2SLS) | `main.py`, `tests/test_replication.py` |
| [src/models_multinomial.py](src/models_multinomial.py) | `MultinomialDealChoiceEstimator` (`run_multinomial_table8`, `run_multinomial_robustness_table_a3`) | `main.py`, `tests/test_replication.py` |
| [src/models_credit_spread.py](src/models_credit_spread.py) | `CreditSpreadEstimator` (`run_spread_table9`: 6-way FE `Log(Spread)` with `business_status` clustering) | `main.py`, `tests/test_replication.py` |
| [src/robustness.py](src/robustness.py) | `RobustnessSuite` (`run_all_robustness_table10`: all 16 specifications across Panels A–D) | `main.py`, `tests/test_replication.py` |
| [src/section_diagnostics.py](src/section_diagnostics.py) | `compute_section_diagnostics()`, `format_section_diagnostics_markdown()` | `main.py`, `tests/test_replication.py` |
| [src/plotting.py](src/plotting.py) | `configure_publication_style()`, `style_axes()`, `save_publication_figure()` | `visualizations.py` |
| [src/visualizations.py](src/visualizations.py) | `plot_replication_summary()`, `plot_bargaining_and_choice_diagnostics()`, `plot_extension_bargaining_and_interactions()`, `plot_structural_spreads_and_runway_options()` | `main.py` -> 4 `.png` + 4 vector `.pdf` figures |
| [src/readme_diagrams.py](src/readme_diagrams.py) | `build_theoretical_mechanism_svg()`, `build_pipeline_process_flow_svg()`, `build_architecture_tiers_svg()`, `build_data_to_report_sequence_svg()`, `export_all_readme_diagrams()` | `main.py`, `tests/test_replication.py` -> `results/diagrams/*.svg` |
| [src/bibtex_db.py](src/bibtex_db.py) | `BIBTEX_ENTRIES`, `get_all_bib_keys()`, `build_references_bib()` (32 entries) | `pdf_report.py`, `tests/test_extensions_and_artifacts.py` |
| [src/pdf_report.py](src/pdf_report.py) | `find_tex_binary()`, `probe_functional_latex_toolchain()`, `build_pdf_replication_report()` | `main.py` -> `results/VC_Valuation_Financing_Replication_Report.pdf` |
| [src/simulator_export.py](src/simulator_export.py) | `build_simulator_html()` | `main.py` -> `results/vc_financing_simulator.html` |
| [src/simulator_template.html](src/simulator_template.html) | Offline white-theme HTML5/CSS/SVG/JS interactive explorer (8 scenarios, 7 sliders, 6 tabs, 10 SVG charts) | Consumed by `simulator_export.py` |
| [src/data_generator.py](src/data_generator.py) | `generate_pitchbook_sample()` (`N = 129,965` rounds + `1,420` loan facilities) | `main.py`, `tests/test_replication.py` |
| [src/data_sources/pitchbook_loader.py](src/data_sources/pitchbook_loader.py) | `industry_valuation_multiple()`, `build_sample()`, `attach_instrument()`, `build_loan_spread_sample()` | `main.py`, `tests/test_real_data_loader.py` |
| [src/data_sources/wrds_instrument.py](src/data_sources/wrds_instrument.py) | `normalize_sic4()`, `normalize_sic2()`, `pull_from_wrds()`, `compute_quarterly_fund_flows()`, `compute_mfflow()`, `aggregate_mfflow_panel()`, `aggregate_mfflow_sic4_annual()`, `aggregate_mfflow_sic4_prior_year()`, `aggregate_mfflow_sic4_quarterly_lagged()` | `pitchbook_loader.py`, `tests/test_real_data_loader.py` & WRDS ETL |
| [src/data_sources/fetch_public_data.py](src/data_sources/fetch_public_data.py) | `fetch_fred()`, `fetch_damodaran()`, `fetch_form_d()` | Auxiliary public macro/valuation fetcher |

---

## 7. Paper-to-Code Econometric Mapping, Structural Extensions & Results (`N = 129,965`)

### Complete Paper & Extension Mapping (`71 / 71` Directional Benchmark Matches — `100.0%`)

| Paper Section / Extension | Specification / Theorem | Paper Benchmark | Replicated (`N = 129,965`) | Verified Diagnostic / Headline Output |
| :--- | :--- | :---: | :---: | :--- |
| **SymPy Proofs 1–8** | Equilibrium `H1–H4`, FWL, 2SLS, MProbit $\sqrt{2}$, Bachelier | Exact algebraic `0` | `8 / 8` (`residual = 0.0`) | Exact rational Table 7 zero-crossing VC stake $s^{\ast} = 26/77 \approx 0.3377$ |
| **Sec. 3 · Table A.2** | 7-step sample construction waterfall | `227,320 -> 129,965` | `227,320 -> 129,965` | `9,926` pure debt (`7.6%`), `8,104` hybrid (`6.2%`), `111,935` equity (`86.1%`) |
| **Sec. 3 · Table 1A–B** | `Debt round` / `Debt ratio` / `Valuation` / `2020` PPP | `0.138` / `0.112` / `4.828` / `37.9%` | `0.139` / `0.114` / `4.844` / `37.6%` | Exact `$5.952M` prior equity, `0.422` age $\ge 5$, `12,661` rounds in 2020 |
| **Sec. 4.1.1 · Table 2** | Cols (2) & (4) `Debt round` / `Debt ratio` (OLS + FE) | `-0.0013***` / `-0.0010**` | `-0.0018**` / `-0.0015**` | Adj $R^2 = 0.127, 0.115$; 1-SD effect $= -0.73\text{ pp}$ (Round), $-0.61\text{ pp}$ (Ratio) |
| **Sec. 4.1.1 · Fn. 1** | Sparse Newton Binary Probit + FE (Col 2) | Negative, $\text{AME} \approx \text{OLS}$ | `-0.0089**` ($\text{AME} = -0.0017$) | `N = 129,892`; Probit AME (`-0.0017`) matches linear OLS (`-0.0018`) |
| **Sec. 4.1.2 · Table 3** | Cols (1)–(3) 2SLS `Average MF sales number` | FS `-0.1468***` ($F = 717.7$); SS `-0.0111***` | FS `-0.1500***` ($F = 608.2$); SS `-0.0212***` | `Year + SIC4 FE`, `HC1` SEs; $\lvert \hat{\beta} _ {\mathrm{2SLS}} \rvert \gg \lvert \hat{\beta} _ {\mathrm{OLS}} \rvert$ (`11.8x`) |
| **Sec. 4.1.2 · Table 3** | Cols (4)–(6) 2SLS `Log(Average MF sales volume)` | FS `-0.5177***` ($F = 129.3$); SS `-0.0228**` | FS `-0.6458***` ($F = 148.9$); SS `-0.0122*` | Col (6) `Debt ratio` $= -0.0138^{\ast\ast}$ (Paper: `-0.0192**`) |
| **Sec. 4.2 · Table 4** | Firm interactions (`× Log Equity`, `× Age>=5`, `× GenRev`) | `-0.0011**`, `-0.0006`, `+0.0020***` | `-0.0012***`, `-0.0005`, `+0.0023***` | All 6 columns (`Debt round` & `Debt ratio`) match signs & significance |
| **Sec. 4.2 · Table 5** | Crunchbase founder interactions (Cols 1–8) | `-0.0028**`, `-0.0020`, `-0.0037*`, `-0.0031*` | `-0.0026***`, `-0.0017*`, `-0.0039***`, `-0.0024***` | Exact `N = 38,145` (Team, PhD, MBA) and `N = 16,868` (Work exp) |
| **Sec. 4.2 · Table 6A–B** | VC capital supply (8 cols) & PPA / Volcker (4 cols) | All 12 negative, sig. | All 12 negative (`**` / `***`) | Exact `N = 129,965`, `125,464` (NVCA), `129,044` (Preqin) |
| **Sec. 4.2 · Table 7** | Regimes (`96–05`, `06–15`, `16–23`) & `× VC ownership` | `+0.0019`, `+0.0005`, `-0.0020`; zero at `~0.34` | `+0.0025`, `+0.0018`, `-0.0039`; zero at `0.33` | Sign flip from early H2 era to modern H1 era; VC stake crossing `0.33` |
| **Sec. 4.3 · Table 8 & A.3** | 4-Choice MProbit & Hybrid Reclassification Panels A–B | `-0.0163***`, `-0.0086***`, `-0.0071**` | `-0.0159***`, `-0.0100**`, `-0.0081***` | `N = 129,588`; strict monotonicity & exact `-0.0071***` in Table A.3B |
| **Sec. 4.4 · Table 9** | Six-Way FE Facility `Log(Spread)` (Cols 1–2) | `-0.0086***` / `-0.0059**` | `-0.0125***` / `-0.0109***` | Exact `N = 1,420` & `1,323`; Adj $R^2 = 0.550, 0.604$ |
| **Sec. 4.5 · Table 10A–D** | All 16 robustness regressions across Panels A–D | All 16 negative, sig. | All 16 negative (`**` / `***`) | Exact `N = 14,490`, `46,301`, `117,304`; Panel D Adj $R^2: 0.127 \to 0.021$ |
| **Extension Prop. E1** | Structural Nash bargaining regime calibration | Secular rise in founder power | $\hat{\gamma} _ t: 0.50 \to 0.52 \to 0.66$ | Crosses H1/H2 switching threshold ($\gamma^{\ast} = 0.56$) in 2016–2023 |
| **Extension Prop. E2** | Merton default + Black–Scholes warrant spread model | Negative semi-log spread slope | $\hat{\beta}_s = -0.1079$ (`-33.3%` / 1-SD) | Decomposes gross default spread vs. equity-warrant kicker discount |
| **Extension Prop. E3** | Bachelier non-dilutive venture-debt bridge real option | Closed-form vs. 50,000-draw MC | Cutoff $V_{\mathrm{bridge}}^{\ast} \approx 3.20\times$ | Max closed-form vs. 50,000-draw antithetic MC discrepancy $= 0.00244$ |
| **Extension Prop. E4** | Growth-shock confounding contours & weak-IV AR CIs | Negative bounded 95% AR CI | AR 95% CI `[-0.0287, -0.0137]` | Confirms positive growth-shock confounding attenuates OLS upward |

### Publication Figure Suite (Vector `.pdf` + 300-DPI `.png`)

1. **Figure 1 — Longitudinal Trajectory, FE Deciles, Regimes & Deal Mix ([results/replication_overview.png](results/replication_overview.png)):**

![Figure 1: Replication Overview](results/replication_overview.png)

2. **Figure 2 — OLS vs. 2SLS Endogeneity, VC Stake Moderation, MProbit & Credit Spreads ([results/replication_diagnostics.png](results/replication_diagnostics.png)):**

![Figure 2: Econometric Diagnostics](results/replication_diagnostics.png)

3. **Figure 3 — Proposition E1 Nash Bargaining Calibration & Tables 4–6 Moderation Forest Plots ([results/figure3_bargaining_and_extensions.png](results/figure3_bargaining_and_extensions.png)):**

![Figure 3: Bargaining & Extensions](results/figure3_bargaining_and_extensions.png)

4. **Figure 4 — Propositions E2–E4 Structural Spreads, Runway Bridge Real Options & Confounding Contours ([results/figure4_structural_spreads_and_runway.png](results/figure4_structural_spreads_and_runway.png)):**

![Figure 4: Structural Spreads & Runway Real Options](results/figure4_structural_spreads_and_runway.png)

---

## 8. Interactive HTML Simulator Guide, 57-Test Suite & Real-Data ETL

### Interactive Venture Financing Explorer ([results/vc_financing_simulator.html](results/vc_financing_simulator.html))

`results/vc_financing_simulator.html` is a self-contained, zero-server HTML5/CSS/SVG application in a crisp `#ffffff` academic theme that opens directly via `file://` in any modern browser:

1. **8 One-Click Calibrated Economic Scenarios:** Snap all 7 parameter sliders to *Paper Baseline (1996–2023)*, *1996–2005 High VC Power*, *2016–2023 Dry-Powder Boom*, *2020 Q2 CARES/PPP Shock*, *Mutual-Fund Fire Sale (2SLS)*, *High Seed VC Stake (>34%)*, *Serial MBA/PhD Team*, or *Non-Dilutive Bridge Option*.
2. **7 Real-Time Parameter Sliders & 6 Live KPI Cards:** Scrub *Industry Multiple* $V_{j,q-1}$, *Seed VC Stake* $s_{\mathrm{VC}}$, *Founder Bargaining Weight* $\gamma$, *Prior Equity Raised*, *Warrant Coverage* $w_D$, *Bridge Runway* $\tau$, and *Multiple Volatility* $\sigma_V$ (or click directly on any $V$-axis SVG chart!) to recompute debt propensity, marginal slope $\partial P/\partial V$, zero-crossing stake $s^{\ast}(\gamma)$, 4-way syndicate mix, Merton+warrant loan spread, and Bachelier runway option NPV instantaneously.
3. **6 Accessible `hidden="until-found"` Section Tabs + Full-Page Mode + Live Benchmark Filter:** Navigate with click, `ArrowLeft`/`ArrowRight`/`Home`/`End`, or native browser `Cmd/Ctrl+F` find-in-page (powered by `beforematch`), toggle **"Expand All 6 Sections"**, and filter all 71 audited econometric benchmarks live.

### Automated 57-Test Verification Suite (`tests/`)

```bash
python3 -m unittest discover -v -s tests
python3 -O -m unittest discover -v -s tests
```

- **[tests/test_econometrics_engine.py](tests/test_econometrics_engine.py) (`12 tests`):** `< 1e-10` numerical equivalence against explicit dummy-variable `statsmodels` across 2-way FE, disconnected bipartite FE DOF, 6-way FE with status clustering, collinear absorption, Wald $F$-tests, 2SLS, Binary Probit AME, and MProbit analytic Hessian + Monte Carlo parameter recovery.
- **[tests/test_real_data_loader.py](tests/test_real_data_loader.py) (`18 tests`):** Cross-year `q - 1` exit-multiple lagging (`2020Q4 -> 2021Q1`), `>= 10` exit threshold, Table A.2 VC-backed filtering & `.attrs` preservation across merges, `Enterprise Value` preservation & unavailability flagging, prior-deal equity, `y - 1` `VC ownership` anti-leakage, sector-fund exclusion across quarterly aggregation, unified `MFFlow` parity (`2.00 == 2.00`), strictly lagged `q - 1` / `y - 1` IV zero-lookahead invariance, canonical SIC4 normalization, facility-to-deal deduplication, missing optional column safety, valid Form D ZIP archival, and fallback PDF + zero-`+nan` end-to-end empirical CLI execution.
- **[tests/test_replication.py](tests/test_replication.py) (`17 tests`):** Every empirical section and table (`Tables 1–10`, `Tables A.2–A.3`), `H1–H4` verdicts, artifact freshness, and programmatic `README.md` link, `#anchor`, CLI flag, `importlib` symbol, GitHub MathJax compatibility, and byte-exact SVG verification.
- **[tests/test_extensions_and_artifacts.py](tests/test_extensions_and_artifacts.py) (`10 tests`):** AST scan enforcing **zero `ast.Assert` statements**, `--mode replicate` vs. `--mode scenario` bounds, `SymPy` 8/8 zero-residual proof audit, **500-draw randomized property-based parameter grid**, `Propositions E1–E4` quadrature-vs-MC parity, lock-safe RFC-8259 JSON & XSS escaping, disposable Git provenance state isolation, 32-entry BibTeX citation coverage, dual-mode `PyMuPDF` (`fitz`) `??`-free PDF inspection, live Node.js DOM verification of simulator custom scenario slider initialization, and cross-artifact SHA-256 tamper rejection.

### Running on Licensed Real Data (PitchBook, WRDS, Crunchbase, NVCA, Preqin)

See **[DATA_SOURCES.md](DATA_SOURCES.md)** for step-by-step extraction queries and column schemas, then run:

```bash
python3 main.py \
  --deals data/raw/pitchbook/deals.csv \
  --exits data/raw/pitchbook/exits.csv \
  --companies data/raw/pitchbook/companies.csv \
  --founders data/raw/crunchbase/founders.csv \
  --vc-supply data/raw/vc_supply.csv \
  --mfflow data/raw/wrds/mfflow.csv \
  --loans data/raw/pitchbook/loans.csv
```

---

## 9. Complete Repository Layout & Output Catalog

```text
vc/
├── Valuation_and_borrowing_of_VC_backed_firms.pdf            # Reference manuscript (read-only)
├── main.py                                                   # Primary 12-stage master CLI orchestrator
├── run_all.py                                                # Backward-compatible CLI alias forwarding to main.py
├── README.md                                                 # Architecture, equations, multicolor SVGs & results
├── DATA_SOURCES.md                                           # PitchBook, WRDS, Crunchbase, NVCA & Preqin ETL guide
├── requirements.txt                                          # Scientific, symbolic & PDF inspection dependencies
├── src/                                                      # Modular econometric, symbolic, extension & report package
│   ├── __init__.py
│   ├── config.py                                             # VCReplicationConfig, require() & paper benchmarks
│   ├── provenance.py                                         # Lock-safe RFC-8259 JSON bus & SHA-256/Git provenance
│   ├── symbolic_proofs.py                                    # SymPy computer-algebra proofs (Theorems 1-8, 0 residual)
│   ├── econometrics.py                                       # Irons-Tuck FWL FE OLS/2SLS, Binary Probit & GH MProbit
│   ├── extensions.py                                         # Formalized structural Propositions E1-E4 + 50k MC checks
│   ├── data_generator.py                                     # Calibrated N = 129,965 structural DGP + 1,420 facilities
│   ├── models_ols_fe.py                                      # Tables 1 (A-B), 2 (+Fn.1 Probit), 4, 5, 6 (A-B), 7, A.2
│   ├── models_iv_2sls.py                                     # Table 3 (Cols 1-6: MF count & log-volume forced-sales IV)
│   ├── models_multinomial.py                                 # Table 8 & Table A.3 (Panels A-B Multinomial Probit)
│   ├── models_credit_spread.py                               # Table 9 (6-way FE venture debt credit spreads)
│   ├── robustness.py                                         # Table 10 (all 16 regressions across Panels A-D)
│   ├── section_diagnostics.py                                # Sections 1-5 quantitative prose & H1-H4 verifier
│   ├── plotting.py                                           # STIX serif math, Okabe-Ito palette & Type-42 PDF saver
│   ├── visualizations.py                                     # 4 four-panel figures (vector .pdf + 300-DPI .png)
│   ├── readme_diagrams.py                                    # 4 XML-validated GitHub-safe multicolor vector SVGs
│   ├── bibtex_db.py                                          # 32-entry native BibTeX bibliography builder
│   ├── pdf_report.py                                         # 4-pass pdflatex+bibtex (or fallback) PDF report compiler
│   ├── simulator_export.py                                   # Standalone HTML5/SVG simulator JSON injector
│   ├── simulator_template.html                               # Offline white-theme HTML5/SVG interactive explorer
│   └── data_sources/
│       ├── __init__.py
│       ├── pitchbook_loader.py                               # Table A.2 waterfall, lagged q-1 multiples & loan loader
│       ├── wrds_instrument.py                                # CRSP/S12 quarterly outflows (>5% TNA) & SIC4 MFFlow
│       └── fetch_public_data.py                              # Public SEC EDGAR Form D, FRED & Damodaran utilities
├── tests/                                                    # 57-test automated verification harness (python -O safe)
│   ├── __init__.py
│   ├── test_econometrics_engine.py                           # 12 tests: <1e-10 statsmodels parity & MProbit recovery
│   ├── test_real_data_loader.py                              # 18 tests: EV, sector funds, lagged IV, SIC4, loans & E2E
│   ├── test_replication.py                                   # 17 tests: Tables 1-10, A.2-A.3, H1-H4 & README/SVG guards
│   └── test_extensions_and_artifacts.py                      # 10 tests: AST 0-assert, SymPy, 500 draws, DOM JS & SHA-256
└── results/
    ├── VC_Valuation_Financing_Replication_Report.pdf         # Compiled 11-page journal-formatted PDF report
    ├── vc_financing_simulator.html                           # Standalone zero-server interactive HTML5/SVG simulator
    ├── replication_results.json                              # Strict RFC-8259 computational, symbolic & SHA-256 manifest
    ├── replication_report.md                                 # Section-by-section audit + formatted Tables 1-10 & A.2-A.3
    ├── benchmark_comparison.csv                              # 71-parameter side-by-side audit (71/71 sign match)
    ├── console_log.txt                                       # Complete 12-stage execution transcript
    ├── replication_overview.{pdf,png}                        # Fig 1: 1996-2023 trajectory, FE deciles, regimes, deal mix
    ├── replication_diagnostics.{pdf,png}                     # Fig 2: OLS vs 2SLS, VC stake moderation, MProbit, spreads
    ├── figure3_bargaining_and_extensions.{pdf,png}           # Fig 3: Prop. E1 Nash bargaining & Tables 4-6 forest plots
    ├── figure4_structural_spreads_and_runway.{pdf,png}       # Fig 4: Props. E2-E4 spreads, runway options & confounding
    ├── table_E1_nash_bargaining_regimes.csv                  # Prop. E1 implied founder bargaining weights by regime
    ├── table_E2_structural_spread_decomposition.csv          # Prop. E2 Merton credit spread vs. warrant kicker schedule
    ├── table_E3_runway_real_options.csv                      # Prop. E3 Bachelier bridge option NPV & 50k MC parity
    ├── table_E4_endogeneity_and_ar_bounds.csv                # Prop. E4 growth-shock confounding contour grid
    ├── diagrams/                                             # Multicolor GitHub-safe vector SVG diagrams
    │   ├── theoretical_identification_mechanism.svg          # Economic mechanism, endogeneity, 2SLS IV & H1-H4
    │   ├── pipeline_process_flow.svg                         # End-to-end 12-stage execution & 46-test verification flow
    │   ├── architecture_tiers.svg                            # Three-tier modular codebase dependency graph
    │   └── data_to_report_sequence.svg                       # Shared JSON bus, BibTeX PDF & HTML simulator sequence
    └── latex/
        ├── VC_Valuation_Financing_Replication_Report.tex     # Master LaTeX manuscript source
        ├── VC_Valuation_Financing_Replication_Report.bbl     # Compiled BibTeX bibliography
        ├── references.bib                                    # 32-entry BibTeX database
        ├── generated_macros.tex                              # Auto-populated \newcommand numerical macros
        └── table_*.tex                                       # 5 auto-generated booktabs LaTeX table fragments
```
