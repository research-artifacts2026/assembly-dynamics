#!/usr/bin/env python3
"""Fail-closed anonymity, dependency, size, and integrity audit for this release."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "RELEASE_MANIFEST.json"
MAX_FILE_BYTES = 5 * 1024 * 1024
TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".txt", ".yaml", ".yml", ".toml", ".cfg"}
FORBIDDEN_SUFFIXES = {
    ".7z",
    ".arrow",
    ".avi",
    ".bin",
    ".ckpt",
    ".feather",
    ".gif",
    ".gz",
    ".h5",
    ".hdf5",
    ".joblib",
    ".jpeg",
    ".jpg",
    ".mkv",
    ".mov",
    ".mp4",
    ".npy",
    ".npz",
    ".onnx",
    ".parquet",
    ".pkl",
    ".png",
    ".pt",
    ".pth",
    ".safetensors",
    ".tar",
    ".tgz",
    ".zip",
}
FORBIDDEN_PATH_PARTS = {
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "cache",
    "checkpoints",
    "data",
    "datasets",
    "features",
    "frames",
    "model_cache",
    "weights",
    "work",
}
FORBIDDEN_FILENAMES = {".netrc", "credentials", "secrets", "tokens"}
PAPER_FIGURE_ALLOWLIST = {
    "paper_figures/fig_backbone_ladder.png",
    "paper_figures/fig_d1_stability.png",
    "paper_figures/fig_method_background.png",
    "paper_figures/fig_part_correspondence_method.png",
    "paper_figures/fig_tmlr_efficiency_backbone.png",
}
FORBIDDEN = {
    "author name/account": re.compile(r"(?:fang[ _.-]*xinyue|xinyue[ _.-]*fang|fangxinyue05)", re.IGNORECASE),
    "email address": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    "personal GitHub URL": re.compile(r"github\.com/(?:fangxinyue|fangxinyue05)(?:/|\b)", re.IGNORECASE),
    "Unix home path": re.compile(r"/home/", re.IGNORECASE),
    "server data path": re.compile(r"/disk\d*/", re.IGNORECASE),
    "Linux mount path": re.compile(r"/mnt/", re.IGNORECASE),
    "macOS user path": re.compile(r"/Users/", re.IGNORECASE),
    "Windows user path": re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    "Overleaf token": re.compile(r"\bolp_[A-Za-z0-9]+"),
    "GitHub token": re.compile(r"\b(?:ghp|github_pat)_[A-Za-z0-9_]+"),
    "private key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "credential assignment": re.compile(
        r"(?i)\b(?:password|passwd|api[_-]?key|client[_-]?secret)\s*[:=]\s*['\"][^'\"]+['\"]"
    ),
}


def files() -> list[Path]:
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
        and path != MANIFEST
    )


def audit_text(path: Path) -> list[str]:
    if path.resolve() == Path(__file__).resolve():
        return []
    if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"LICENSE", ".gitignore"}:
        return []
    text = path.read_text(encoding="utf-8")
    return [label for label, pattern in FORBIDDEN.items() if pattern.search(text)]


def audit_local_imports() -> list[str]:
    available = {path.stem for path in (ROOT / "scripts").glob("*.py")}
    missing = set()
    for path in (ROOT / "scripts").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "." not in node.module:
                module = node.module.split(".")[0]
                if module.startswith(("run_", "audit_", "compute_", "extract_")) and module not in available:
                    missing.add(f"{path.name}: {module}")
    return sorted(missing)


def main() -> None:
    failures = []
    entries = []
    for path in files():
        relative = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            failures.append(f"oversized file: {relative} ({size} bytes)")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES and relative not in PAPER_FIGURE_ALLOWLIST:
            failures.append(f"excluded artifact type: {relative}")
        if path.name.lower().startswith(".env") or path.name.lower() in FORBIDDEN_FILENAMES:
            failures.append(f"credential file: {relative}")
        if any(part.lower() in FORBIDDEN_PATH_PARTS for part in path.relative_to(ROOT).parts[:-1]):
            failures.append(f"excluded cache/data directory: {relative}")
        for label in audit_text(path):
            failures.append(f"{label}: {relative}")
        entries.append(
            {
                "path": relative,
                "bytes": size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    failures.extend(f"missing local import: {item}" for item in audit_local_imports())
    if failures:
        raise SystemExit("Release audit failed:\n- " + "\n- ".join(failures))
    payload = {
        "schema_version": "anonymous-release-manifest-v1",
        "file_count": len(entries),
        "files": entries,
    }
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Release audit passed for {len(entries)} files; wrote {MANIFEST.name}.")


if __name__ == "__main__":
    main()
