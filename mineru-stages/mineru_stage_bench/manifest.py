from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BenchSample:
    path: Path
    sample_id: str
    page_count: int
    ground_truth: dict[str, Any] | None = None


def count_input_pages(path: Path) -> int:
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        return 1
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            return len(pdf)
        finally:
            pdf.close()
    except Exception:
        return 1


def load_manifest(path: Path) -> list[BenchSample]:
    samples: list[BenchSample] = []
    manifest = path.resolve()
    with manifest.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_path = Path(row["path"])
            if not sample_path.is_absolute():
                sample_path = (manifest.parent / sample_path).resolve()
            pc = row.get("page_count")
            samples.append(
                BenchSample(
                    path=sample_path,
                    sample_id=str(row.get("id") or sample_path.stem),
                    page_count=int(pc) if pc is not None else count_input_pages(sample_path),
                    ground_truth=row.get("ground_truth"),
                )
            )
    return samples
