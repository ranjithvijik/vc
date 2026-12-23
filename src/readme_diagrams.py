"""
Generates publication-grade, multicolor, GitHub-safe vector SVG architecture,
identification-mechanism, and process-flow diagrams for README.md (results/diagrams/*.svg).

Design constraints for 100% reliable rendering inside GitHub's <img> CSP sandbox:
  - Pure native SVG 1.1 primitives (<rect>, <path>, <line>, <circle>, <polygon>, <text>).
  - Explicit <polygon> arrowheads (no SVG 2 orient="auto-start-reverse" marker quirks).
  - Zero <script>, zero <foreignObject>, and zero external @import / webfont URLs.
  - Explicit solid #ffffff background canvas so diagrams render crisply in both
    GitHub Light Mode and GitHub Dark Mode without contrast loss.
  - Validated via xml.etree.ElementTree.fromstring() on every build.
"""

import math
import os
from typing import List, Optional, Tuple
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_SERIF = "'STIX Two Text', 'Palatino Linotype', Palatino, Georgia, serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', Menlo, Monaco, Consolas, monospace"


def _card(
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
    fill: str,
    badge: str,
    title: str,
    lines: List[str],
    title_mono: bool = False,
    title_size: Optional[float] = None,
    line_size: float = 10.3,
    line_step: float = 14.2,
) -> str:
    """Renders a rounded card with subtle drop shadow, left color accent, pill badge, and text lines."""
    parts = [
        f'<rect x="{x + 2}" y="{y + 3}" width="{w}" height="{h}" rx="10" fill="#0f172a" fill-opacity="0.055"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{accent}" stroke-width="1.6"/>',
        f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{accent}"/>',
    ]
    cur_y = y + 21
    if badge:
        bw = min(w - 22, max(58.0, len(badge) * 6.55 + 18.0))
        parts.append(
            f'<rect x="{x + 14}" y="{y + 9}" width="{bw:.1f}" height="17" rx="8.5" fill="{accent}" fill-opacity="0.14"/>'
        )
        parts.append(
            f'<text x="{x + 23}" y="{y + 21}" '
            f'font-family="{FONT_SANS}" font-size="9.4" font-weight="700" fill="{accent}">{xml_escape(badge)}</text>'
        )
        cur_y = y + 41

    t_font = FONT_MONO if title_mono else FONT_SANS
    if title_size is None:
        t_size = 10.9 if (title_mono and len(title) >= 30) else (11.5 if title_mono else 12.2)
    else:
        t_size = title_size
    parts.append(
        f'<text x="{x + 14}" y="{cur_y}" font-family="{t_font}" font-size="{t_size}" '
        f'font-weight="700" fill="#0f172a">{xml_escape(title)}</text>'
    )
    line_y = cur_y + 15.5
    for ln in lines:
        parts.append(
            f'<text x="{x + 14}" y="{line_y:.1f}" font-family="{FONT_SANS}" font-size="{line_size}" '
            f'fill="#334155">{xml_escape(ln)}</text>'
        )
        line_y += line_step
    return "\n  ".join(parts)


def _poly_arrow(
    pts: List[Tuple[float, float]],
    color: str,
    dashed: bool = False,
    width: float = 1.85,
) -> str:
    """Draws a multi-segment polyline ending with a crisp filled triangle arrowhead at pts[-1]."""
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    head_len = 8.2
    head_half = 4.2
    sx2 = x2 - 2.5 * math.cos(ang)
    sy2 = y2 - 2.5 * math.sin(ang)
    adj_pts = list(pts[:-1]) + [(sx2, sy2)]
    d = " ".join(f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(adj_pts))
    dash_attr = ' stroke-dasharray="5,3"' if dashed else ""

    bx = x2 - head_len * math.cos(ang)
    by = y2 - head_len * math.sin(ang)
    lx = bx - head_half * math.sin(ang)
    ly = by + head_half * math.cos(ang)
    rx = bx + head_half * math.sin(ang)
    ry = by - head_half * math.cos(ang)

    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>\n  '
        f'<polygon points="{x2:.1f},{y2:.1f} {lx:.1f},{ly:.1f} {rx:.1f},{ry:.1f}" fill="{color}"/>'
    )


def _legend_pills(w: int, items: List[Tuple[str, str]], y: float = 14.0) -> List[str]:
    out: List[str] = []
    lx = float(w - 24)
    for lbl, col in reversed(items):
        pw = len(lbl) * 5.9 + 22.0
        lx -= pw
        out.append(
            f'<rect x="{lx:.1f}" y="{y:.1f}" width="{pw:.1f}" height="20" rx="10" '
            f'fill="{col}" fill-opacity="0.12" stroke="{col}" stroke-width="1"/>'
        )
        out.append(f'<circle cx="{lx + 9:.1f}" cy="{y + 10:.1f}" r="3.5" fill="{col}"/>')
        out.append(
            f'<text x="{lx + 17:.1f}" y="{y + 13.5:.1f}" font-family="{FONT_SANS}" '
            f'font-size="9.6" font-weight="600" fill="#0f172a">{xml_escape(lbl)}</text>'
        )
        lx -= 6.0
    return out


def build_theoretical_mechanism_svg() -> str:
    """Diagram 1: Economic Mechanism, Endogeneity & Four Hypotheses (H1-H4)."""
    W, H = 1100, 622
    colors = {
        "emerald": "#059669",
        "crimson": "#be123c",
        "amber": "#d97706",
        "blue": "#0072B2",
        "indigo": "#4338ca",
        "teal": "#0d9488",
        "violet": "#7c3aed",
        "purple": "#9333ea",
        "vermilion": "#D55E00",
    }

    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Economic Mechanism, Endogeneity and Hypotheses H1 to H4">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<rect x="2" y="2" width="{W - 4}" height="78" rx="13" fill="#f8fafc"/>',
        f'<line x1="1" y1="80" x2="{W - 1}" y2="80" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'<text x="26" y="30" font-family="{FONT_SERIF}" font-size="17.2" font-weight="700" fill="#0f172a">'
        'Economic Mechanism, Identification &amp; Hypotheses H1–H4</text>',
        f'<text x="26" y="53" font-family="{FONT_SANS}" font-size="11.3" fill="#475569">'
        'How lagged industry exit multiples, mutual-fund forced sales (2SLS), and startup-vs-VC bargaining power govern financing &amp; loan pricing</text>',
    ]
    p.extend(_legend_pills(W, [
        ("Exogenous IV", "#059669"),
        ("Confounder", "#be123c"),
        ("Core Regressor", "#0072B2"),
        ("Bargaining (H3)", "#d97706"),
        ("Outcomes (H1/H4)", "#7c3aed"),
    ]))

    # Column 1 (x = 32, w = 314)
    p.append(_card(
        32, 100, 314, 110, "#059669", "#ecfdf5",
        "TABLE 3 · EXOGENOUS 2SLS INSTRUMENT", "WRDS Mutual-Fund Forced Sales",
        [
            "Edmans et al. (2012) & Liu-Tian (2022) fire sales",
            "Inst 1: Avg MF sales #  (FS = -0.1500***, F = 608.2)",
            "Inst 2: Log MF sales vol (FS = -0.6458***, F = 148.9)",
        ],
    ))
    p.append(_card(
        32, 240, 314, 110, "#be123c", "#fff1f2",
        "ENDOGENEITY · OMITTED GROWTH SHOCK", "Unobserved Sector Growth Shock",
        [
            "Latent investment opportunities Z_{j,q} in sector j",
            "Inflates exit multiples (+) AND debt capacity (+)",
            "Biases OLS upward toward 0 (|2SLS| >> |OLS|)",
        ],
    ))
    p.append(_card(
        32, 380, 314, 214, "#d97706", "#fffbeb",
        "H3 · BARGAINING POWER MODERATORS", "Tables 4–7 Moderation Channels",
        [
            "Table 4 Firm: +Prior Equity (-), Gen Revenue (+)",
            "Table 5 Founders: +Founders, PhD, MBA, Work Exp (-)",
            "Table 6A VC Supply: Commitments, Funds, Dry Powder (-)",
            "Table 6B Deregulation: PPA (>2006) & Volcker/401k (-)",
            "Table 7 Regimes: +0.0025 (96-05) -> -0.0039 (16-23)",
            "Table 7 VC Stake: Market timing vanishes at ~33-34%",
        ],
        line_step=14.6,
    ))

    # Column 2 (x = 394, w = 312)
    p.append(_card(
        394, 172, 312, 114, "#0072B2", "#f0f9ff",
        "KEY REGRESSOR · LAGGED QUARTER t-1", "Valuation Sales Multiple (V_{j,q-1})",
        [
            "Median IPO/M&A valuation-to-sales in quarter q - 1",
            "Requires >= 10 sector exit deals (Mean 4.84, P50 3.69)",
            "Table 10A/B: All-Deals Value/Sales & EV/Sales",
        ],
    ))
    p.append(_card(
        394, 326, 312, 134, "#4338ca", "#eef2ff",
        "COMPETING HYPOTHESES · H1 vs. H2", "Equilibrium Security-Choice Trade-Off",
        [
            "H1 Market-Timing (Startup): High V -> Issue equity",
            "   at lower dilution, avoid debt  (beta < 0)",
            "H2 VC-Demand (Investor): High V -> VCs resist high",
            "   entry price, favor debt (beta > 0 in 1996-2005)",
        ],
    ))
    p.append(_card(
        394, 494, 312, 100, "#0d9488", "#f0fdfa",
        "MULTI-WAY FIXED EFFECTS & CLUSTERING", "Absorbed Macro & Industry Shocks",
        [
            "Quarter-Year FE + Industry FE (Year + SIC4 in 2SLS)",
            "6-Way FEs in Table 9 (Status, Ref, Security, Rate)",
            "Clustered SEs: Industry x Quarter (Status in T9)",
        ],
    ))

    # Column 3 (x = 754, w = 314)
    p.append(_card(
        754, 100, 314, 134, "#7c3aed", "#f5f3ff",
        "H1 SUPPORTED · TABLES 2, 3 & 10", "Debt Round & Debt Ratio Propensity",
        [
            "N = 129,965 deals (13.9% Debt round, 11.4% Ratio)",
            "Table 2 OLS: -0.0018** (Round) | -0.0015** (Ratio)",
            "Fn.1 Binary Probit AME = -0.0017 (matches OLS)",
            "Table 3 2SLS: -0.0212*** & -0.0122* (Causal H1)",
        ],
    ))
    p.append(_card(
        754, 266, 314, 152, "#9333ea", "#faf5ff",
        "H4 SUPPORTED · TABLE 8 & TABLE A.3", "4-Choice Syndicate MProbit (N=129,588)",
        [
            "Base outcome: Outsider Equity (New VC, 66.9%)",
            "1. Pure Debt Round:     -0.0159*** (Paper -0.0163***)",
            "2. Hybrid Debt+Equity:  -0.0100**  (Paper -0.0086***)",
            "3. Insider-Only Equity: -0.0081*** (Paper -0.0071**)",
            "Strict monotonic dilution ordering across choices",
        ],
    ))
    p.append(_card(
        754, 450, 314, 144, "#D55E00", "#fff7ed",
        "LOAN PRICING · TABLE 9 (6-WAY FE)", "Venture Debt Credit Spreads",
        [
            "N = 1,420 facilities across 1,332 deals (1,323 Col 2)",
            "Col 1 Log(Spread): -0.0125*** (Paper -0.0086***)",
            "Col 2 + Loan Terms: -0.0109*** (Paper -0.0059**)",
            "1-SD higher valuation compresses spreads by 3.9%",
        ],
    ))

    # Non-crossing routed arrows
    arrows = [
        # WRDS IV -> Valuation Sales Multiple
        ([(346, 156), (372, 156), (372, 210), (393, 210)], "emerald", False),
        # Confounder -> Valuation Sales Multiple
        ([(346, 292), (372, 292), (372, 248), (393, 248)], "crimson", True),
        # Confounder -> Debt Round Outcome (clean corridor above Col 2 at y = 136!)
        ([(346, 266), (360, 266), (360, 136), (753, 136)], "crimson", True),
        # Valuation Sales Multiple -> Trade-Off
        ([(550, 286), (550, 325)], "blue", False),
        # Bargaining Moderators -> Trade-Off
        ([(346, 428), (372, 428), (372, 393), (393, 393)], "amber", False),
        # Multi-Way FE -> Trade-Off
        ([(550, 494), (550, 461)], "teal", True),
        # Trade-Off -> 3 Empirical Outcomes
        ([(706, 368), (730, 368), (730, 186), (753, 186)], "violet", False),
        ([(706, 393), (730, 393), (730, 342), (753, 342)], "purple", False),
        ([(706, 418), (730, 418), (730, 522), (753, 522)], "vermilion", False),
    ]
    for pts, ck, dashed in arrows:
        p.append(_poly_arrow(pts, colors[ck], dashed=dashed))

    p.append("</svg>\n")
    svg = "\n  ".join(p)
    ET.fromstring(svg)
    return svg


def build_pipeline_process_flow_svg() -> str:
    """Diagram 2: End-to-End 10-Stage Econometric Execution & Audit Pipeline."""
    W, H = 1100, 756
    colors = {
        "navy": "#0f172a",
        "emerald": "#059669",
        "teal": "#0d9488",
        "indigo": "#4338ca",
        "blue": "#0072B2",
        "sky": "#0284c7",
        "violet": "#7c3aed",
        "purple": "#9333ea",
        "vermilion": "#D55E00",
        "amber": "#d97706",
        "crimson": "#be123c",
        "verify": "#008B65",
    }

    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="End-to-End 10-Stage Econometric Replication Pipeline">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<rect x="2" y="2" width="{W - 4}" height="78" rx="13" fill="#f8fafc"/>',
        f'<line x1="1" y1="80" x2="{W - 1}" y2="80" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'<text x="26" y="30" font-family="{FONT_SERIF}" font-size="17.2" font-weight="700" fill="#0f172a">'
        'End-to-End 12-Stage Replication, SymPy, PDF &amp; Simulator Pipeline</text>',
        f'<text x="26" y="53" font-family="{FONT_SANS}" font-size="11.3" fill="#475569">'
        'Single-command build (main.py / run_all.py) from SymPy proofs &amp; N = 129,965 panel to BibTeX PDF, HTML simulator &amp; 46 tests</text>',
    ]
    p.extend(_legend_pills(W, [
        ("SymPy & ETL", "#059669"),
        ("OLS & 2SLS", "#0072B2"),
        ("MProbit & Ext", "#9333ea"),
        ("JSON State Bus", "#d97706"),
        ("PDF & HTML", "#be123c"),
        ("46-Test Audit", "#008B65"),
    ]))

    # Row 1 (y = 98, h = 84)
    p.append(_card(
        34, 98, 318, 84, "#0f172a", "#f8fafc",
        "CLI ENTRY POINT", "main.py  /  run_all.py",
        [
            "Modes: --mode replicate | --mode scenario",
            "Validates bounds & stamps SHA-256 + Git state",
        ],
        title_mono=True,
    ))
    p.append(_card(
        391, 98, 318, 84, "#059669", "#ecfdf5",
        "STAGE 0 · SYMPY CAS PROOFS", "src/symbolic_proofs.py",
        [
            "Proves Theorems 1-8 to 0 symbolic residual",
            "H1-H4, FWL, 2SLS, MProbit sqrt(2) & Bachelier",
        ],
        title_mono=True,
    ))
    p.append(_card(
        748, 98, 318, 84, "#0d9488", "#f0fdfa",
        "STAGE 1 · DUAL DATA INGESTION", "data_generator  |  pitchbook+wrds",
        [
            "Calibrated N = 129,965 + 1,420 loan facilities",
            "Or real Table A.2 ETL + lagged q-1 exit multiples",
        ],
        title_mono=True,
    ))

    # Row 2 (y = 214, h = 94)
    p.append(_card(
        34, 214, 318, 94, "#4338ca", "#eef2ff",
        "STAGE 1C · DESCRIPTIVES", "Table A.2 & Table 1 (Panels A–B)",
        [
            "Panel A: Mean, SD, P25, P50, P75, P95 vs. paper",
            "Panel B: 1996-2023 annual series (2020 PPP = 37.6%)",
        ],
    ))
    p.append(_card(
        391, 214, 318, 94, "#0072B2", "#f0f9ff",
        "STAGE 2 · BASELINE + PROBIT", "Table 2 (Cols 1–4) & Footnote 1",
        [
            "Irons-Tuck FWL 2-way FE OLS + Ind x Qtr cluster SEs",
            "Sparse Newton Binary Probit + AME (-0.0017 vs -0.0018)",
        ],
    ))
    p.append(_card(
        748, 214, 318, 94, "#0284c7", "#f0f9ff",
        "STAGE 3 · CAUSAL 2SLS IV", "Table 3 (Cols 1–6, Year + SIC4 FE)",
        [
            "Inst 1: Avg MF sales # (F = 608.2, 2SLS = -0.0212***)",
            "Inst 2: Log MF sales vol (F = 148.9, 2SLS = -0.0122*)",
        ],
    ))

    # Row 3 (y = 340, h = 94)
    p.append(_card(
        34, 340, 318, 94, "#0369a1", "#e0f2fe",
        "STAGES 4–5 · FIRM & FOUNDERS", "Table 4 (6 Cols) & Table 5 (8 Cols)",
        [
            "Firm: Prior equity (-), Age >= 5, Gen revenue (+)",
            "Founders: Team/PhD/MBA (N=38,145) & Exp (N=16,868)",
        ],
    ))
    p.append(_card(
        391, 340, 318, 94, "#7c3aed", "#f5f3ff",
        "STAGES 6–7 · VC SUPPLY & REGIMES", "Table 6 (12 Cols) & Table 7 (4 Cols)",
        [
            "VC Commitments, NVCA (125,464), Preqin (129,044), PPA",
            "1996-2023 regime flip & ~33% VC stake zero-crossing",
        ],
    ))
    p.append(_card(
        748, 340, 318, 94, "#9333ea", "#faf5ff",
        "STAGE 8 · MULTINOMIAL PROBIT", "Table 8 & Table A.3 (N = 129,588)",
        [
            "Analytic Gauss-Hermite MProbit gradient & Hessian",
            "Pure Debt (-0.0159) < Hybrid (-0.0100) < Insider (-0.0081)",
        ],
    ))

    # Row 4 (y = 468, h = 96)
    p.append(_card(
        34, 468, 318, 96, "#D55E00", "#fff7ed",
        "STAGES 9–11 · SPREADS & PROPS E1–E4", "Tables 9–10  +  src/extensions.py",
        [
            "6-way FE Spreads, 16-col Table 10 & Props E1-E4",
            "Exports vector PDF + 300-DPI PNG Figures 1-4",
        ],
    ))
    p.append(_card(
        391, 468, 318, 96, "#d97706", "#fffbeb",
        "SHARED JSON BUS & PROVENANCE", "results/replication_results.json",
        [
            "Lock-safe RFC-8259 JSON + 71/71 benchmark audit",
            "Stamps source_tree_sha256 & verified Git state",
        ],
        title_mono=True,
    ))
    p.append(_card(
        748, 468, 318, 96, "#be123c", "#fff1f2",
        "STAGE 12 · BIBTEX PDF & SIMULATOR", "Journal PDF + vc_financing_simulator",
        [
            "4-pass pdflatex+bibtex (or fallback) journal PDF",
            "Zero-server interactive HTML5/SVG explorer",
        ],
    ))

    # Row 5 (y = 602, h = 128)
    p.append(_card(
        82, 602, 936, 128, "#008B65", "#ecfdf5",
        "AUTOMATED VERIFICATION SUITE · 46 UNIT, PROPERTY, PROVENANCE & INTEGRATION TESTS",
        "python3 -m unittest discover -v -s tests",
        [
            "1. test_econometrics_engine.py (12) & test_real_data_loader.py (8): <1e-10 statsmodels parity, MProbit & zero-lookahead ETL",
            "2. test_replication.py (17): Tables 1-10 & A.2-A.3, H1-H4 verdicts, artifacts & programmatic README/CLI/symbol/SVG guards",
            "3. test_extensions_and_artifacts.py (9): AST 0-asserts, SymPy 8/8, 500 property draws, dual-mode PyMuPDF & SHA-256 parity",
        ],
        title_mono=True,
        line_step=15.0,
    ))

    arrows = [
        # Row 1: CLI -> Synthetic DGP, and dashed branch to Real Data Loader
        ([(352, 140), (390, 140)], "emerald", False),
        ([(193, 98), (193, 86), (907, 86), (907, 97)], "teal", True),
        # Synthetic & Real Data -> Stage 1C
        ([(550, 182), (550, 197), (193, 197), (193, 213)], "indigo", False),
        ([(907, 182), (907, 197), (550, 197)], "teal", True),
        # Row 2 flow: 1C -> 2 -> 3
        ([(352, 261), (390, 261)], "blue", False),
        ([(709, 261), (747, 261)], "sky", False),
        # Row 2 end -> Row 3 start
        ([(907, 308), (907, 324), (193, 324), (193, 339)], "blue", False),
        # Row 3 flow: 4-5 -> 6-7 -> 8
        ([(352, 387), (390, 387)], "violet", False),
        ([(709, 387), (747, 387)], "purple", False),
        # Row 3 end -> Row 4 start
        ([(907, 434), (907, 451), (193, 451), (193, 467)], "vermilion", False),
        # Row 4 flow: 9-10 -> Auditor -> Deliverables
        ([(352, 516), (390, 516)], "amber", False),
        ([(709, 516), (747, 516)], "crimson", False),
        # Row 4 -> Row 5 Test Verification Bar
        ([(193, 564), (193, 601)], "verify", False),
        ([(550, 564), (550, 601)], "verify", False),
        ([(907, 564), (907, 601)], "verify", False),
    ]
    for pts, ck, dashed in arrows:
        p.append(_poly_arrow(pts, colors[ck], dashed=dashed))

    p.append("</svg>\n")
    svg = "\n  ".join(p)
    ET.fromstring(svg)
    return svg


def build_architecture_tiers_svg() -> str:
    """Diagram 3: Three-Tier Modular Codebase Architecture & Package Dependency Graph."""
    W, H = 1100, 616
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Three-Tier Modular Codebase Architecture and Dependency Graph">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<rect x="2" y="2" width="{W - 4}" height="56" rx="13" fill="#f8fafc"/>',
        f'<line x1="1" y1="58" x2="{W - 1}" y2="58" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'<text x="26" y="27" font-family="{FONT_SERIF}" font-size="17.2" font-weight="700" fill="#0f172a">'
        'Three-Tier Modular Codebase Architecture &amp; Package Dependency Graph</text>',
        f'<text x="26" y="46" font-family="{FONT_SANS}" font-size="11.3" fill="#475569">'
        'Strict top-down decoupling: CLI &amp; 46-Test Suite (Tier 1)  →  Estimators, Extensions, PDF &amp; Simulator (Tier 2)  →  Core &amp; Bus (Tier 3)</text>',
    ]

    # TIER 1 CONTAINER (y = 72, h = 110)
    p.append(f'<rect x="24" y="72" width="{W - 48}" height="110" rx="12" fill="#eef2ff" fill-opacity="0.65" stroke="#6366f1" stroke-width="1.5"/>')
    p.append(f'<text x="40" y="91" font-family="{FONT_SANS}" font-size="10.8" font-weight="700" fill="#3730a3">TIER 1 — CLI ORCHESTRATORS (main.py / run_all.py) &amp; 46-TEST AUTOMATED VERIFICATION SUITE</text>')

    t1_cards = [
        ("main.py / run_all.py", ["12-stage runner, replicate vs", "scenario CLI & SHA-256 audit"], "#4338ca"),
        ("test_econometrics + loader", ["20 tests: <1e-10 statsmodels", "parity & zero-lookahead ETL"], "#008B65"),
        ("test_replication.py", ["17 tests: Tables 1-10, A.2-A.3,", "H1-H4 & README/SVG guards"], "#059669"),
        ("test_extensions_artifacts", ["9 tests: AST 0-assert, SymPy,", "500 draws, PyMuPDF & HTML"], "#0d9488"),
    ]
    for i, (nm, desc, col) in enumerate(t1_cards):
        cx = 38 + i * 260
        p.append(_card(cx, 100, 244, 72, col, "#ffffff", "", nm, desc, title_mono=True, title_size=11.2, line_step=13.5))

    # Inter-tier connectors 1 -> 2
    for i in range(4):
        ax = 38 + i * 260 + 122
        p.append(_poly_arrow([(ax, 182), (ax, 213)], "#4338ca" if i == 0 else "#059669", dashed=(i > 0)))
    p.append('<rect x="340" y="188" width="420" height="19" rx="9.5" fill="#eef2ff" stroke="#c7d2fe" stroke-width="1"/>')
    p.append(f'<text x="366" y="201" font-family="{FONT_SANS}" font-size="9.9" font-weight="600" fill="#3730a3">Orchestrates all 10 empirical stages &amp; validates every specification</text>')

    # TIER 2 CONTAINER (y = 214, h = 198)
    p.append(f'<rect x="24" y="214" width="{W - 48}" height="198" rx="12" fill="#f0f9ff" fill-opacity="0.75" stroke="#0284c7" stroke-width="1.5"/>')
    p.append(f'<text x="40" y="233" font-family="{FONT_SANS}" font-size="10.8" font-weight="700" fill="#075985">TIER 2 — PAPER-SECTION ECONOMETRIC ESTIMATORS, HYPOTHESIS DIAGNOSTICS &amp; FIGURE / SVG ENGINES</text>')

    t2_row_a = [
        ("src/models_ols_fe.py", ["Tables 1, 2 (+Fn.1 Probit),", "4, 5, 6A-B, 7 & Table A.2"], "#0072B2"),
        ("src/models_iv_2sls.py", ["Table 3 Cols 1-6: MF Count", "& Log-Volume Forced-Sales IV"], "#0284c7"),
        ("src/models_multinomial.py", ["Table 8 & Table A.3 MProbit", "4-Choice & Hybrid Sensitivity"], "#9333ea"),
        ("src/models_credit_spread.py", ["Table 9: 6-Way FE Venture", "Debt Log(Spread) Regressions"], "#D55E00"),
    ]
    t2_row_b = [
        ("robustness + diagnostics", ["Table 10 (16 cols) + Sections", "1-5 H1-H4 & Wald z auditor"], "#7c3aed"),
        ("symbolic_proofs + extensions", ["SymPy Theorems 1-8 & Props", "E1-E4 (Nash, Merton, Option)"], "#d97706"),
        ("pdf_report + bibtex_db", ["32-ref BibTeX + 4-pass pdflatex", "& fallback PDF compiler"], "#be123c"),
        ("simulator + visualizations", ["HTML5/SVG simulator, 4 PDF+PNG", "figures & 4 README SVGs"], "#0d9488"),
    ]
    for i, (nm, desc, col) in enumerate(t2_row_a):
        cx = 38 + i * 260
        p.append(_card(cx, 242, 244, 74, col, "#ffffff", "", nm, desc, title_mono=True, title_size=10.9, line_step=13.5))
    for i, (nm, desc, col) in enumerate(t2_row_b):
        cx = 38 + i * 260
        p.append(_card(cx, 326, 244, 74, col, "#ffffff", "", nm, desc, title_mono=True, title_size=10.9, line_step=13.5))

    # Inter-tier connectors 2 -> 3
    for i in range(6):
        ax = 38 + i * 173 + 81
        p.append(_poly_arrow([(ax, 412), (ax, 443)], "#0284c7"))
    p.append('<rect x="346" y="419" width="408" height="19" rx="9.5" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>')
    p.append(f'<text x="372" y="432" font-family="{FONT_SANS}" font-size="9.9" font-weight="600" fill="#065f46">Pure bottom-up calls into core linear/MLE solvers, benchmarks &amp; ETL</text>')

    # TIER 3 CONTAINER (y = 444, h = 152)
    p.append(f'<rect x="24" y="444" width="{W - 48}" height="152" rx="12" fill="#ecfdf5" fill-opacity="0.55" stroke="#059669" stroke-width="1.5"/>')
    p.append(f'<text x="40" y="463" font-family="{FONT_SANS}" font-size="10.8" font-weight="700" fill="#065f46">TIER 3 — CORE ECONOMETRIC PRIMITIVES, PUBLISHED BENCHMARKS &amp; DATA INGESTION (src/ &amp; src/data_sources/)</text>')

    t3_cards = [
        ("src/econometrics.py", ["Irons-Tuck FWL FE OLS/2SLS,", "Sparse Probit & GH MProbit", "Clustered & HC1 covariances"], "#0072B2"),
        ("config + provenance.py", ["VCReplicationConfig, lock-safe", "RFC-8259 JSON bus & SHA-256", "cross-artifact provenance"], "#475569"),
        ("src/data_generator.py", ["Full-scale N = 129,965 DGP", "2-way FWL structural calibration", "& 1,420 loan-spread facilities"], "#059669"),
        ("pitchbook_loader.py", ["Table A.2 7-step waterfall,", "strict t-1 sector exit lag,", "y-1 VC stake & loan loader"], "#0d9488"),
        ("wrds_instrument.py", ["CRSP/S12 quarterly outflows,", "sector-fund exclusion &", "annual SIC4 MFFlow builder"], "#0369a1"),
        ("simulator_template.html", ["Pure-white offline HTML5/SVG", "8 scenarios, 7 live sliders &", "6 accessible search tabs"], "#D55E00"),
    ]
    for i, (nm, desc, col) in enumerate(t3_cards):
        cx = 38 + i * 173
        p.append(_card(cx, 474, 163, 108, col, "#ffffff", "", nm, desc, title_mono=True, title_size=10.4, line_size=9.6, line_step=13.2))

    p.append("</svg>\n")
    svg = "\n  ".join(p)
    ET.fromstring(svg)
    return svg


def build_data_to_report_sequence_svg() -> str:
    """Diagram 4: Zero-Leakage ETL, Multi-Way FE Estimation & Benchmark Audit Sequence."""
    W, H = 1100, 646
    colors = {
        "navy": "#0f172a",
        "emerald": "#059669",
        "blue": "#0072B2",
        "violet": "#7c3aed",
        "amber": "#d97706",
        "crimson": "#be123c",
    }
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Zero-Leakage ETL, Multi-Way FE Estimation and Benchmark Audit Sequence">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<rect x="2" y="2" width="{W - 4}" height="56" rx="13" fill="#f8fafc"/>',
        f'<line x1="1" y1="58" x2="{W - 1}" y2="58" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'<text x="26" y="27" font-family="{FONT_SERIF}" font-size="17.2" font-weight="700" fill="#0f172a">'
        'Shared JSON Bus, 4-Pass BibTeX/LaTeX PDF &amp; Interactive Simulator Sequence</text>',
        f'<text x="26" y="46" font-family="{FONT_SANS}" font-size="11.3" fill="#475569">'
        'Zero-hardcoding pipeline from SymPy proofs, zero-leakage ETL &amp; FWL/MProbit solvers through replication_results.json to PDF &amp; HTML</text>',
    ]

    actors = [
        ("main.py", "CLI Orchestrator", 104, "#0f172a", "#f8fafc"),
        ("SymPy + ETL", "Proofs & Panel Data", 282, "#059669", "#ecfdf5"),
        ("Solvers + Ext", "Tables 1-10 & E1-E4", 460, "#0072B2", "#f0f9ff"),
        ("results.json", "RFC-8259 State Bus", 638, "#d97706", "#fffbeb"),
        ("pdf_report.py", "BibTeX & Simulator", 816, "#7c3aed", "#f5f3ff"),
        ("PDF + HTML", "SHA-256 Deliverables", 994, "#be123c", "#fff1f2"),
    ]

    phases = [
        (128, 138, "#ecfdf5", "#a7f3d0", "#065f46", "PHASE 1 — SYMPY SYMBOLIC PROOFS (8/8) & ZERO-LOOKAHEAD PANEL CONSTRUCTION"),
        (278, 180, "#eff6ff", "#bfdbfe", "#1e40af", "PHASE 2 — FWL OLS/2SLS, GAUSS-HERMITE MPROBIT, PROPS E1-E4 & VECTOR PDF FIGURES"),
        (470, 154, "#fffbeb", "#fde68a", "#92400e", "PHASE 3 — 4-PASS NATIVE BIBTEX/PDFLATEX REPORT, HTML SIMULATOR & SHA-256 AUDIT"),
    ]
    for py, ph, bg, brd, tcol, lbl in phases:
        p.append(f'<rect x="24" y="{py}" width="{W - 48}" height="{ph}" rx="10" fill="{bg}" fill-opacity="0.6" stroke="{brd}" stroke-width="1.2"/>')
        p.append(f'<text x="38" y="{py + 19}" font-family="{FONT_SANS}" font-size="10.1" font-weight="700" fill="{tcol}">{xml_escape(lbl)}</text>')

    for name, sub, cx, col, bg in actors:
        p.append(f'<line x1="{cx}" y1="116" x2="{cx}" y2="626" stroke="{col}" stroke-width="1.3" stroke-dasharray="4,4" stroke-opacity="0.45"/>')
        p.append(f'<rect x="{cx - 76}" y="70" width="152" height="46" rx="8" fill="{bg}" stroke="{col}" stroke-width="1.7"/>')
        nx = cx - len(name) * 3.35
        sx = cx - len(sub) * 2.65
        p.append(f'<text x="{nx:.1f}" y="90" font-family="{FONT_MONO}" font-size="11.0" font-weight="700" fill="#0f172a">{xml_escape(name)}</text>')
        p.append(f'<text x="{sx:.1f}" y="106" font-family="{FONT_SANS}" font-size="9.8" font-weight="600" fill="{col}">{xml_escape(sub)}</text>')

    msgs = [
        (1, 104, 282, 172, "emerald", "Verify 8 SymPy theorems to 0 residual & build N = 129,965 + 1,420 facility panels", False),
        (2, 282, 282, 208, "emerald", "Enforce lagged q-1 exit multiples (>=10 exits), y-1 VC stake & SIC4 annual MFFlow", False),
        (3, 282, 104, 246, "emerald", "Return symbolic proof certificates + zero-leakage estimation DataFrames", True),

        (4, 104, 460, 322, "blue", "Run 55+ regressions (Tables 1-10, A.2-A.3) + Propositions E1-E4 & 50k MC checks", False),
        (5, 460, 460, 358, "blue", "Export Type-42 vector PDF + 300-DPI PNG Figures 1-4 & 4 multicolor README SVGs", False),
        (6, 460, 638, 394, "amber", "save_results_manifest() [flock + atomic os.replace + source_tree_sha256 + Git state]", False),
        (7, 638, 104, 434, "amber", "Confirm 71/71 audited benchmarks & strict RFC-8259 replication_results.json", True),

        (8, 104, 816, 514, "violet", "Emit generated_macros.tex, 5 booktabs table_*.tex & 32-entry references.bib", False),
        (9, 816, 994, 550, "crimson", "Run 4-pass pdflatex + bibtex -> Journal PDF & inject JSON -> vc_financing_simulator.html", False),
        (10, 994, 104, 592, "crimson", "verify_cross_artifact_provenance() matches SHA-256 across JSON, HTML & PDF /Keywords", True),
    ]

    for num, x1, x2, y, col_key, lbl, dashed in msgs:
        col = colors[col_key]
        bw = len(lbl) * 5.55 + 34.0
        if x1 == x2:
            p.append(_poly_arrow([(x1, y - 5), (x1 + 38, y - 5), (x1 + 38, y + 11), (x1 + 2, y + 11)], col, dashed=dashed))
            bx = min(W - 38.0 - bw, max(38.0, x1 + 44.0))
        else:
            p.append(_poly_arrow([(x1, y), (x2, y)], col, dashed=dashed))
            mid = (x1 + x2) / 2.0
            bx = min(W - 38.0 - bw, max(38.0, mid - bw / 2.0))

        p.append(f'<rect x="{bx:.1f}" y="{y - 19}" width="{bw:.1f}" height="16" rx="4" fill="#ffffff" fill-opacity="0.94"/>')
        p.append(f'<circle cx="{bx + 10:.1f}" cy="{y - 11}" r="7.5" fill="{col}"/>')
        num_dx = 4.6 if num < 10 else 1.8
        p.append(f'<text x="{bx + 2.5 + num_dx:.1f}" y="{y - 7.8}" font-family="{FONT_MONO}" font-size="8.8" font-weight="700" fill="#ffffff">{num}</text>')
        p.append(f'<text x="{bx + 23:.1f}" y="{y - 7}" font-family="{FONT_SANS}" font-size="10.2" font-weight="600" fill="#0f172a">{xml_escape(lbl)}</text>')

    p.append("</svg>\n")
    svg = "\n  ".join(p)
    ET.fromstring(svg)
    return svg


def export_all_readme_diagrams(diagrams_dir: str) -> List[str]:
    """Writes all 4 multicolor SVG diagrams to diagrams_dir and returns their paths."""
    os.makedirs(diagrams_dir, exist_ok=True)
    mapping = {
        "theoretical_identification_mechanism.svg": build_theoretical_mechanism_svg(),
        "pipeline_process_flow.svg": build_pipeline_process_flow_svg(),
        "architecture_tiers.svg": build_architecture_tiers_svg(),
        "data_to_report_sequence.svg": build_data_to_report_sequence_svg(),
    }
    written: List[str] = []
    for fname, content in mapping.items():
        out_path = os.path.join(diagrams_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)
        written.append(out_path)
    return written


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = export_all_readme_diagrams(os.path.join(base, "results", "diagrams"))
    for pth in out:
        print("Generated SVG diagram:", pth)
