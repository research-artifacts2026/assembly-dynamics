#!/usr/bin/env python3
"""Create a compact, hash-indexed artifact package without feature caches or videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--scripts", type=Path, nargs="+", required=True)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--notes", type=Path, nargs="*", default=[])
    parser.add_argument("--logs", type=Path, nargs="*", default=[])
    args = parser.parse_args()

    groups = {
        "protocol": [args.protocol],
        "scripts": args.scripts,
        "manifests": args.manifests,
        "results": args.results,
        "notes": args.notes,
        "logs": args.logs,
    }
    records = []
    for group, sources in groups.items():
        destination = args.output / group
        destination.mkdir(parents=True, exist_ok=True)
        for source in sources:
            if not source.is_file():
                raise FileNotFoundError(source)
            target = destination / source.name
            shutil.copy2(source, target)
            records.append(
                {
                    "group": group,
                    "path": str(target.relative_to(args.output)).replace("\\", "/"),
                    "bytes": target.stat().st_size,
                    "sha256": sha256(target),
                }
            )
    index = {
        "schema_version": "assembly-audit-confirmatory-artifact-v1",
        "excludes": ["source videos", "extracted frames", "feature caches", "model weights"],
        "files": sorted(records, key=lambda row: row["path"]),
    }
    (args.output / "artifact_index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(index, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
