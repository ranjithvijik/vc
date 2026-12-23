"""
Lock-safe RFC-8259 JSON State Bus, HTML-safe JSON serialization, SHA-256 source-tree
and Git provenance tracking, and cross-artifact provenance verification across:
  1. results/replication_results.json
  2. results/vc_financing_simulator.html
  3. results/VC_Valuation_Financing_Replication_Report.pdf
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from src.config import ValidationError, require

BUILD_LOCK_FILENAME = ".vc_replication_build.lock"
MANIFEST_FILENAME = "replication_results.json"

CANONICAL_TRACKED_FILES: Tuple[str, ...] = (
    "main.py",
    "run_all.py",
    "requirements.txt",
    "DATA_SOURCES.md",
    "src/__init__.py",
    "src/config.py",
    "src/econometrics.py",
    "src/provenance.py",
    "src/symbolic_proofs.py",
    "src/extensions.py",
    "src/bibtex_db.py",
    "src/plotting.py",
    "src/data_generator.py",
    "src/models_ols_fe.py",
    "src/models_iv_2sls.py",
    "src/models_multinomial.py",
    "src/models_credit_spread.py",
    "src/robustness.py",
    "src/section_diagnostics.py",
    "src/visualizations.py",
    "src/readme_diagrams.py",
    "src/pdf_report.py",
    "src/simulator_export.py",
    "src/simulator_template.html",
    "src/data_sources/__init__.py",
    "src/data_sources/pitchbook_loader.py",
    "src/data_sources/wrds_instrument.py",
    "src/data_sources/fetch_public_data.py",
)


@contextmanager
def advisory_file_lock(lock_path: str) -> Iterator[None]:
    """Cross-platform advisory file lock (fcntl on POSIX, msvcrt on Windows)."""
    parent = os.path.dirname(os.path.abspath(lock_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def normalize_for_strict_json(obj: Any) -> Any:
    """Recursively normalize Python/NumPy objects to strict RFC-8259 JSON (NaN/Inf -> None)."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [normalize_for_strict_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): normalize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize_for_strict_json(v) for v in obj]
    return str(obj)


def load_results_manifest(manifest_path: str) -> Dict[str, Any]:
    """Load strict JSON manifest; raises ValidationError if file exists and is corrupt."""
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = f.read()
        data = json.loads(raw)
    except Exception as exc:
        raise ValidationError(f"Corrupt JSON manifest at {manifest_path}: {exc}") from exc
    require(isinstance(data, dict), f"JSON manifest root must be an object at {manifest_path}.")
    return data


def save_results_manifest(manifest_path: str, partial_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Atomically merge ``partial_dict`` into ``manifest_path`` under advisory lock
    using ``tempfile.mkstemp`` + ``os.fsync`` + ``os.replace`` and ``allow_nan=False``.
    """
    require(isinstance(partial_dict, dict), "partial_dict must be a dictionary.")
    abs_path = os.path.abspath(manifest_path)
    out_dir = os.path.dirname(abs_path)
    os.makedirs(out_dir, exist_ok=True)
    lock_path = os.path.join(out_dir, BUILD_LOCK_FILENAME + ".manifest")

    with advisory_file_lock(lock_path):
        current = load_results_manifest(abs_path) if os.path.exists(abs_path) else {}
        normalized_patch = normalize_for_strict_json(partial_dict)
        current.update(normalized_patch)
        payload = json.dumps(current, indent=2, sort_keys=True, allow_nan=False) + "\n"

        fd, tmp_path = tempfile.mkstemp(prefix=".manifest_", suffix=".json", dir=out_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                tmp_f.write(payload)
                tmp_f.flush()
                os.fsync(tmp_f.fileno())
            os.replace(tmp_path, abs_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise
        return current


def html_safe_json_dumps(obj: Any) -> str:
    """
    Serialize object to compact RFC-8259 JSON safe for inline HTML ``<script>`` embedding,
    escaping ``</``, ``<!--``, ``<script``, U+2028, and U+2029.
    """
    clean = normalize_for_strict_json(obj)
    raw = json.dumps(clean, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_git_provenance(root_dir: str) -> Dict[str, Any]:
    """
    Inspect Git repository state strictly when ``--show-toplevel`` matches ``root_dir``
    (preventing unrelated parent Git repositories or `.git`-less archives from spoofing clean HEAD).
    """
    real_root = os.path.realpath(root_dir)
    dot_git = os.path.join(real_root, ".git")
    if not os.path.exists(dot_git):
        return {
            "git_available": False,
            "git_commit": None,
            "source_git_dirty": None,
            "git_status_state": "archive_no_git",
        }

    try:
        top = subprocess.run(
            ["git", "-C", real_root, "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if top.returncode != 0 or os.path.realpath(top.stdout.strip()) != real_root:
            return {
                "git_available": False,
                "git_commit": None,
                "source_git_dirty": None,
                "git_status_state": "unrelated_parent_git",
            }
        head = subprocess.run(
            ["git", "-C", real_root, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if head.returncode != 0:
            return {
                "git_available": False,
                "git_commit": None,
                "source_git_dirty": None,
                "git_status_state": "unborn_head",
            }
        commit_sha = head.stdout.strip()
        st = subprocess.run(
            ["git", "-C", real_root, "status", "--porcelain"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        dirty_lines = [
            ln for ln in st.stdout.splitlines()
            if ln.strip() and not ln[3:].strip().startswith(("results/", "results"))
        ]
        dirty = len(dirty_lines) > 0
        return {
            "git_available": True,
            "git_commit": commit_sha,
            "source_git_dirty": dirty,
            "git_status_state": "dirty_checkout" if dirty else "clean_checkout",
        }
    except Exception:
        return {
            "git_available": False,
            "git_commit": None,
            "source_git_dirty": None,
            "git_status_state": "git_unavailable",
        }


def compute_repository_provenance(root_dir: str, extra_files: Optional[List[str]] = None) -> Dict[str, Any]:
    """Compute deterministic SHA-256 digests of source tree, simulator template, and Git state."""
    file_hashes: Dict[str, str] = {}
    candidates = list(CANONICAL_TRACKED_FILES) + list(extra_files or [])
    for rel in sorted(set(candidates)):
        full = os.path.join(root_dir, rel)
        if os.path.isfile(full):
            file_hashes[rel] = sha256_file(full)

    composite = hashlib.sha256()
    for rel in sorted(file_hashes.keys()):
        composite.update(f"{rel}:{file_hashes[rel]}\n".encode("utf-8"))
    tree_sha = composite.hexdigest()

    sim_rel = "src/simulator_template.html"
    sim_sha = file_hashes.get(sim_rel)
    git_info = get_git_provenance(root_dir)

    return {
        "source_tree_sha256": tree_sha,
        "simulator_template_code_sha256": sim_sha,
        "tracked_file_count": len(file_hashes),
        "source_file_sha256": file_hashes,
        **git_info,
    }


def extract_pdf_provenance_keywords(pdf_path: str) -> str:
    """Extract PDF ``/Info`` ``/Keywords`` metadata via PyMuPDF (`fitz`) or `pypdf`."""
    require(os.path.isfile(pdf_path), f"PDF file missing at {pdf_path}.")
    try:
        import fitz
        with fitz.open(pdf_path) as doc:
            return str((doc.metadata or {}).get("keywords", "") or "")
    except ImportError:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        meta = reader.metadata or {}
        return str(meta.get("/Keywords", "") or "")


def verify_cross_artifact_provenance(
    manifest_path: str,
    html_path: Optional[str] = None,
    pdf_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify that ``source_tree_sha256`` and ``git_status_state`` match identically across
    ``replication_results.json``, ``vc_financing_simulator.html``, and the compiled PDF ``/Keywords``.
    """
    manifest = load_results_manifest(manifest_path)
    prov = manifest.get("provenance", {})
    tree_sha = prov.get("source_tree_sha256")
    git_state = prov.get("git_status_state")
    require(bool(tree_sha) and len(str(tree_sha)) == 64, "Missing 64-char source_tree_sha256 in JSON manifest.")
    require(bool(git_state), "Missing git_status_state in JSON manifest.")

    if html_path is not None:
        require(os.path.isfile(html_path), f"Simulator HTML missing at {html_path}.")
        with open(html_path, "r", encoding="utf-8") as f:
            html_src = f.read()
        require(
            f'"source_tree_sha256":"{tree_sha}"' in html_src,
            f"HTML simulator provenance mismatch for source_tree_sha256 ({tree_sha}).",
        )
        require(
            f'"git_status_state":"{git_state}"' in html_src,
            f"HTML simulator provenance mismatch for git_status_state ({git_state}).",
        )

    if pdf_path is not None:
        kw = extract_pdf_provenance_keywords(pdf_path)
        m_sha = re.search(r"source_tree_sha256=([0-9a-f]{64})", kw)
        m_git = re.search(r"git_status_state=([a-zA-Z0-9_]+)", kw)
        require(m_sha is not None and m_sha.group(1) == tree_sha, f"PDF /Keywords SHA-256 mismatch: {kw!r}")
        require(m_git is not None and m_git.group(1) == git_state, f"PDF /Keywords git_status_state mismatch: {kw!r}")

    return {
        "verified": True,
        "source_tree_sha256": tree_sha,
        "git_status_state": git_state,
        "checked_html": html_path is not None,
        "checked_pdf": pdf_path is not None,
    }
