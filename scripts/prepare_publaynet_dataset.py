#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


CATEGORY_MAP = {
    1: "text",
    2: "title",
    3: "list",
    4: "table",
    5: "figure",
}


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + w, y + h]


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a 20-sample PubLayNet benchmark subset.")
    parser.add_argument("--repo", default="Rokhit/publaynet")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-dir", default="benchmarks/datasets/publaynet_20")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"

    dataset = load_dataset(args.repo, split=args.split, streaming=True)
    count = 0
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for row in dataset:
            count += 1
            sample_id = f"publaynet_{count:04d}"
            image = row["image"].convert("RGB")
            image_path = images_dir / f"{sample_id}.jpg"
            image.save(image_path, quality=95)

            boxes = []
            for ann in row.get("annotations") or []:
                label = CATEGORY_MAP.get(int(ann.get("category_id") or 0), "unknown")
                if label == "unknown":
                    continue
                boxes.append(
                    {
                        "label": label,
                        "bbox": xywh_to_xyxy(ann["bbox"]),
                        "area": float(ann.get("area") or 0),
                    }
                )

            boxes.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
            record = {
                "id": sample_id,
                "path": str(image_path.relative_to(output_dir)),
                "page_count": 1,
                "ground_truth": {
                    "dataset": "PubLayNet",
                    "source_id": row.get("id"),
                    "image_size": list(image.size),
                    "layout_boxes": boxes,
                    "reading_order": [box["label"] for box in boxes],
                },
            }
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            if count >= args.limit:
                break

    print(f"Wrote {count} samples to {output_dir}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
