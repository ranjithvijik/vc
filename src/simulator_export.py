"""
Standalone Zero-Server HTML5/SVG Simulator Exporter.
Injects live RFC-8259 HTML-safe JSON from ``results/replication_results.json``
into ``src/simulator_template.html`` and writes ``results/vc_financing_simulator.html``.
"""

from __future__ import annotations

import os
from typing import Dict

from src.config import require
from src.provenance import html_safe_json_dumps, load_results_manifest

SIMULATOR_FILENAME = "vc_financing_simulator.html"
TEMPLATE_PLACEHOLDER = "/*__VC_MANIFEST_JSON__*/"


def build_simulator_html(manifest_path: str, output_dir: str, template_path: str | None = None) -> str:
    """Export ``vc_financing_simulator.html`` populated with live JSON manifest data."""
    manifest = load_results_manifest(manifest_path)
    require("section_diagnostics" in manifest, "Manifest missing section_diagnostics for simulator export.")
    require("provenance" in manifest, "Manifest missing provenance for simulator export.")

    if template_path is None:
        template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulator_template.html")
    require(os.path.isfile(template_path), f"Simulator template missing at {template_path}.")

    with open(template_path, "r", encoding="utf-8") as f:
        tpl = f.read()
    require(TEMPLATE_PLACEHOLDER in tpl, "Simulator template missing JSON placeholder.")

    safe_json = html_safe_json_dumps(manifest)
    rendered = tpl.replace(TEMPLATE_PLACEHOLDER, safe_json, 1)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, SIMULATOR_FILENAME)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(rendered)
    return out_path
