#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def load_manifest_rows(manifest_path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def resolve_image_name(row: dict) -> str | None:
    return (
        row.get("metadata", {}).get("image_path")
        or row.get("ground_truth", {}).get("source_image")
        or row.get("ground_truth", {}).get("image_path")
        or Path(row["path"]).name
    )


def resolve_markdown_path(doc: dict) -> Path | None:
    artifact_paths = doc.get("artifact_paths") or {}
    for name, path in artifact_paths.items():
        if name.endswith(".md"):
            return Path(path)

    output_paths = doc.get("output_paths") or {}
    markdown_path = output_paths.get("markdown")
    if markdown_path:
        return Path(markdown_path)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export benchmark markdown predictions to the flat directory expected by the OmniDocBench official evaluator."
    )
    parser.add_argument("--summary", required=True, help="Path to benchmark summary.json.")
    parser.add_argument("--manifest", required=True, help="Official OmniDocBench manifest used for the run.")
    parser.add_argument("--output-dir", required=True, help="Flat markdown directory for official evaluator.")
    args = parser.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    manifest_rows = load_manifest_rows(Path(args.manifest))
    image_by_sample_id = {row["id"]: resolve_image_name(row) for row in manifest_rows}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    missing: list[str] = []

    for doc in summary.get("documents", []):
        sample_id = doc.get("sample_id")
        if not doc.get("success"):
            missing.append(f"{sample_id}: run failed")
            continue
        if not sample_id:
            missing.append("document without sample_id")
            continue

        image_name = image_by_sample_id.get(sample_id)
        if not image_name:
            missing.append(f"{sample_id}: no image name in manifest")
            continue

        markdown_path = resolve_markdown_path(doc)
        if not markdown_path or not markdown_path.exists():
            missing.append(f"{sample_id}: no markdown artifact")
            continue

        destination = output_dir / f"{Path(image_name).stem}.md"
        shutil.copy2(markdown_path, destination)
        exported += 1

    print(f"Exported {exported} markdown files to {output_dir}")
    if missing:
        print("Missing:")
        for item in missing:
            print(f"- {item}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
