#!/usr/bin/env python3
"""Download only the videos referenced by a fixed Assembly101 manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    completed = []
    for index, row in enumerate(manifest["videos"], start=1):
        path = hf_hub_download(
            repo_id=manifest["dataset"],
            repo_type="dataset",
            filename=row["path"],
            local_dir=args.data_root,
            token=True,
        )
        completed.append({"path": row["path"], "local_path": str(Path(path).resolve()), "bytes": row["bytes"]})
        print(f"[assembly101-download] {index}/{len(manifest['videos'])} {row['path']}", flush=True)
    report = {"dataset": manifest["dataset"], "files": completed, "total_bytes": sum(row["bytes"] for row in completed)}
    (args.data_root / "download_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
