#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


TEXT_CATEGORIES = {
    "text_block",
    "title",
    "list_group",
    "code_txt",
    "figure_caption",
    "table_caption",
    "table_footnote",
    "header",
    "footer",
    "page_number",
}


def poly_to_bbox(poly: list[float]) -> list[float] | None:
    if not isinstance(poly, list) or len(poly) < 8:
        return None
    xs = [float(poly[i]) for i in range(0, len(poly), 2)]
    ys = [float(poly[i]) for i in range(1, len(poly), 2)]
    return [min(xs), min(ys), max(xs), max(ys)]


def map_category(category: str) -> str:
    if category == "table":
        return "table"
    if category in {"equation_isolated", "equation_inline", "equation_semantic"}:
        return "formula"
    if category in {"figure", "chart"}:
        return "image"
    return "text"


def build_ground_truth(sample: dict[str, Any]) -> dict[str, Any]:
    page_info = sample["page_info"]
    ordered = sorted(
        [det for det in sample.get("layout_dets", []) if not det.get("ignore")],
        key=lambda det: (det.get("order") is None, det.get("order", 10**9)),
    )
    text_parts: list[str] = []
    tables_html: list[str] = []
    formulas_latex: list[str] = []
    reading_order: list[str] = []
    layout_boxes: list[dict[str, Any]] = []

    for det in ordered:
        category = str(det.get("category_type") or "")
        mapped = map_category(category)
        reading_order.append(mapped)

        bbox = poly_to_bbox(det.get("poly") or [])
        if bbox:
            layout_boxes.append({"label": mapped, "bbox": bbox, "category_type": category})

        if category == "table" and det.get("html"):
            tables_html.append(str(det["html"]))
        if category in {"equation_isolated", "equation_inline"} and det.get("latex"):
            formulas_latex.append(str(det["latex"]))
        if category in TEXT_CATEGORIES and det.get("text"):
            text_parts.append(str(det["text"]))

    return {
        "dataset": "OmniDocBench",
        "source_image": page_info["image_path"],
        "image_size": [int(page_info["width"]), int(page_info["height"])],
        "page_attribute": page_info.get("page_attribute") or {},
        "text": "\n".join(text_parts),
        "tables_html": tables_html,
        "formulas_latex": formulas_latex,
        "reading_order": reading_order,
        "layout_boxes": layout_boxes,
    }


def select_samples(samples: list[dict[str, Any]], limit: int, strategy: str) -> list[dict[str, Any]]:
    if strategy == "first":
        return samples[:limit]

    selected: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for sample in samples:
        attrs = sample.get("page_info", {}).get("page_attribute", {})
        source = str(attrs.get("data_source") or "unknown")
        categories = {det.get("category_type") for det in sample.get("layout_dets", [])}
        useful = "table" in categories or "equation_isolated" in categories or source not in seen_sources
        if useful:
            selected.append(sample)
            seen_sources.add(source)
        if len(selected) >= limit:
            return selected

    return selected + samples[: max(0, limit - len(selected))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare an official OmniDocBench benchmark subset.")
    parser.add_argument("--output-dir", default="datasets/omnidocbench_official_20")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--strategy", choices=["first", "diverse"], default="first")
    parser.add_argument("--repo-id", default="opendatalab/OmniDocBench")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    annotation_path = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename="OmniDocBench.json",
            local_dir=str(output_dir),
        )
    )
    samples = json.loads(annotation_path.read_text(encoding="utf-8"))
    selected = select_samples(samples, args.limit, args.strategy)

    subset_json_path = output_dir / f"OmniDocBench_{len(selected)}.json"
    manifest_path = output_dir / "manifest_20.jsonl"

    manifest_entries = []
    for index, sample in enumerate(selected, 1):
        image_name = sample["page_info"]["image_path"]
        image_src = Path(
            hf_hub_download(
                repo_id=args.repo_id,
                repo_type="dataset",
                filename=f"images/{image_name}",
                local_dir=str(output_dir / "_hf_cache"),
            )
        )
        image_dst = images_dir / image_name
        image_dst.parent.mkdir(parents=True, exist_ok=True)
        if image_src.resolve() != image_dst.resolve():
            shutil.copy2(image_src, image_dst)

        sample_id = Path(image_name).stem
        manifest_entries.append(
            {
                "id": sample_id,
                "source_dataset": "OmniDocBench",
                "path": str(image_dst.relative_to(output_dir)),
                "page_count": 1,
                "ground_truth": build_ground_truth(sample),
                "metadata": {
                    "original_index": samples.index(sample),
                    "image_path": image_name,
                    **(sample.get("page_info", {}).get("page_attribute") or {}),
                },
            }
        )

    subset_json_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    with manifest_path.open("w", encoding="utf-8") as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Wrote {len(selected)} official OmniDocBench samples to {output_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Official GT subset: {subset_json_path}")
    print(f"Images: {images_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
