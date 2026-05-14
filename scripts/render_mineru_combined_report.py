#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(BENCHMARKS_DIR))

from glm_ocr_backend_benchmark import fmt, map_layout_type  # noqa: E402
from glm_ocr_pipeline_benchmark import bbox_iou, coerce_xyxy, layout_detection_metrics  # noqa: E402


LOAD_RENDER_STAGES = ("read_input", "pdf_render", "pdf_classify")
LAYOUT_STAGES = ("layout_detect",)
MODEL_STAGES = (
    "vlm_extract",
    "ocr_text_detection",
    "formula_recognition",
    "hybrid_ocr_formula_sidecar",
    "ocr_text_recognition",
)
POSTPROCESS_STAGES = ("middle_json_append", "middle_json_finalize")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["id"]] = row
    return rows


def mean_metric(quality: dict[str, Any], key: str) -> float | None:
    values = [v.get(key) for v in quality.values() if isinstance(v.get(key), (int, float))]
    return statistics.fmean(values) if values else None


def read_markdown_path(document: dict[str, Any]) -> Path | None:
    output_paths = document.get("output_paths") or {}
    path = output_paths.get("markdown")
    return Path(path) if path else None


def read_content_list_path(document: dict[str, Any]) -> Path | None:
    output_paths = document.get("output_paths") or {}
    path = output_paths.get("content_list")
    return Path(path) if path else None


def read_middle_json_path(document: dict[str, Any]) -> Path | None:
    output_paths = document.get("output_paths") or {}
    path = output_paths.get("middle_json")
    return Path(path) if path else None


def scale_bbox_to_image(bbox: list[float], source_size: list[Any] | None, target_size: list[Any] | None) -> list[float]:
    if not source_size or not target_size or len(source_size) < 2 or len(target_size) < 2:
        return bbox
    try:
        sw, sh = float(source_size[0]), float(source_size[1])
        tw, th = float(target_size[0]), float(target_size[1])
    except Exception:
        return bbox
    if sw <= 0 or sh <= 0 or tw <= 0 or th <= 0:
        return bbox
    return [
        bbox[0] * tw / sw,
        bbox[1] * th / sh,
        bbox[2] * tw / sw,
        bbox[3] * th / sh,
    ]


def extract_pred_layout_boxes(middle_json_path: Path, gt_image_size: list[Any] | None) -> tuple[list[dict[str, Any]], list[str]]:
    payload = load_json(middle_json_path)
    pages = payload.get("pdf_info") or []
    if not pages:
        return [], []
    page = pages[0]
    source_size = page.get("page_size")
    blocks = page.get("preproc_blocks") or page.get("para_blocks") or []
    pred_boxes: list[dict[str, Any]] = []
    pred_order: list[str] = []
    for block in blocks:
        mapped_type = map_layout_type(block.get("type") or block.get("label") or "")
        bbox = coerce_xyxy(block.get("bbox"))
        if mapped_type:
            pred_order.append(mapped_type)
        if mapped_type and bbox:
            bbox = scale_bbox_to_image(bbox, source_size, gt_image_size)
            pred_boxes.append({"label": mapped_type, "bbox": bbox})
    return pred_boxes, pred_order


def lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        curr = [0]
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def compute_layout_metrics(summary: dict[str, Any], manifest_rows: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    orders: list[float] = []

    for document in summary.get("documents", []):
        if not document.get("success"):
            continue
        sample_id = document.get("sample_id")
        row = manifest_rows.get(sample_id)
        if not row:
            continue
        ground_truth = row.get("ground_truth") or {}
        gt_layout_boxes = ground_truth.get("layout_boxes") or []
        gt_order_raw = ground_truth.get("reading_order") or []
        middle_json_path = read_middle_json_path(document)
        if not middle_json_path or not middle_json_path.exists():
            continue

        pred_boxes, pred_order = extract_pred_layout_boxes(middle_json_path, ground_truth.get("image_size"))
        if gt_layout_boxes:
            metrics = layout_detection_metrics(pred_boxes, gt_layout_boxes)
            for target, bucket in (
                ("layout_precision", precisions),
                ("layout_recall", recalls),
                ("layout_f1", f1s),
            ):
                value = metrics.get(target)
                if isinstance(value, (int, float)):
                    bucket.append(float(value))
        if gt_order_raw:
            gt_order = [map_layout_type(v) or str(v) for v in gt_order_raw if v]
            if gt_order:
                orders.append(lcs_length(pred_order, gt_order) / max(len(gt_order), 1))

    def avg(values: list[float]) -> float | None:
        return statistics.fmean(values) if values else None

    return {
        "layout_precision": avg(precisions),
        "layout_recall": avg(recalls),
        "layout_f1": avg(f1s),
        "reading_order_accuracy": avg(orders),
    }


def stage_avg_per_page(stage_summary: dict[str, Any], stage_names: tuple[str, ...]) -> float:
    total = 0.0
    for stage_name in stage_names:
        stats = stage_summary.get(stage_name) or {}
        value = stats.get("avg_latency_per_page_s")
        if isinstance(value, (int, float)):
            total += float(value)
    return total


def build_row(label: str, run_dir: Path, manifest_path: Path) -> dict[str, Any]:
    summary = load_json(run_dir / "summary.json")
    documents = summary["documents"]
    successful = [doc for doc in documents if doc.get("success")]
    total_pages = sum(int(doc.get("page_count") or 1) for doc in successful)
    total_duration = sum(float(doc.get("duration_seconds") or 0.0) for doc in successful)
    page_latencies = [
        float(doc.get("duration_seconds") or 0.0) / max(int(doc.get("page_count") or 1), 1)
        for doc in successful
    ]
    quality = summary.get("quality") or {}
    stage_summary = summary.get("stage_summary") or {}
    resource_summary = summary.get("resource_summary") or {}

    row = {
        "label": label,
        "run": str(run_dir),
        "samples": f"{len(successful)}/{len(documents)}",
        "pages": total_pages,
        "avg_doc": statistics.fmean(float(doc.get("duration_seconds") or 0.0) for doc in successful) if successful else None,
        "avg_page": statistics.fmean(page_latencies) if page_latencies else None,
        "p95_page": percentile(page_latencies, 0.95),
        "throughput": (total_pages / total_duration) if total_duration > 0 else None,
        "load_render": stage_avg_per_page(stage_summary, LOAD_RENDER_STAGES),
        "layout": stage_avg_per_page(stage_summary, LAYOUT_STAGES),
        "model_infer": stage_avg_per_page(stage_summary, MODEL_STAGES),
        "post": stage_avg_per_page(stage_summary, POSTPROCESS_STAGES),
        "ram": gib_pair(resource_summary.get("ram_avg_mib"), resource_summary.get("ram_peak_mib")),
        "vram": gib_pair(resource_summary.get("vram_avg_mib"), resource_summary.get("vram_peak_mib")),
        "cpu": pair(resource_summary.get("cpu_util_avg_percent"), resource_summary.get("cpu_util_peak_percent")),
        "gpu": pair(resource_summary.get("gpu_util_avg_percent"), resource_summary.get("gpu_util_peak_percent")),
        "cer": mean_metric(quality, "cer"),
        "wer": mean_metric(quality, "wer"),
        "table": mean_metric(quality, "table_accuracy"),
        "formula": mean_metric(quality, "formula_accuracy"),
        "order": mean_metric(quality, "reading_order_accuracy"),
        "layout_precision": None,
        "layout_recall": None,
        "layout_f1": None,
    }

    manifest_rows = load_manifest_rows(manifest_path)
    if any((row_data.get("ground_truth") or {}).get("layout_boxes") for row_data in manifest_rows.values()):
        row.update(compute_layout_metrics(summary, manifest_rows))
        if row["order"] is None and row.get("reading_order_accuracy") is not None:
            row["order"] = row["reading_order_accuracy"]
    return row


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def pair(avg: Any, peak: Any) -> str:
    if not isinstance(avg, (int, float)) or not isinstance(peak, (int, float)):
        return "n/a"
    return f"{avg:.3f}/{peak:.3f}"


def gib_pair(avg_mib: Any, peak_mib: Any) -> str:
    if not isinstance(avg_mib, (int, float)) or not isinstance(peak_mib, (int, float)):
        return "n/a"
    return f"{avg_mib / 1024.0:.3f}/{peak_mib / 1024.0:.3f}"


def load_official_metrics(path: Path | None) -> dict[str, float] | None:
    if path is None or not path.exists():
        return None
    metrics = load_json(path)
    return {
        "text_edit": metrics["text_block"]["all"]["Edit_dist"]["ALL_page_avg"],
        "formula_edit": metrics["display_formula"]["all"]["Edit_dist"]["ALL_page_avg"],
        "cdm": metrics["display_formula"]["page"]["CDM"]["ALL"] * 100.0,
        "table_teds": metrics["table"]["page"]["TEDS"]["ALL"] * 100.0,
        "table_teds_structure_only": metrics["table"]["page"]["TEDS_structure_only"]["ALL"] * 100.0,
        "reading_order_edit": metrics["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"],
    }


def render_report(
    output_path: Path,
    rows: list[dict[str, Any]],
    *,
    omni_official: dict[str, float] | None,
) -> None:
    lines = [
        "# MinerU Pipeline Benchmark - 4 datasets",
        "",
        "- Runner: direct MinerU pipeline",
        "- Backend: `hybrid-auto-engine`",
        "- Method: `auto`",
        "- Language: `en`",
        "- Warmup: 1 sample per dataset excluded from latency/resource measurements",
        "",
        "## Latency / Resource",
        "",
        "| Dataset | Samples | Pages | Avg doc | Avg page | P95 page | Throughput | RAM avg/peak | VRAM avg/peak | CPU avg/peak | GPU avg/peak |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['samples']} | {row['pages']} | {fmt(row['avg_doc'])}s | "
            f"{fmt(row['avg_page'])}s | {fmt(row['p95_page'])}s | {fmt(row['throughput'])} pages/s | "
            f"{row['ram']} GiB | {row['vram']} GiB | {row['cpu']}% | {row['gpu']}% |"
        )

    lines.extend(
        [
            "",
            "## Stage Breakdown",
            "",
            "| Dataset | Load/render avg | Layout avg | VLM/OCR avg | Postprocess avg |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['label']} | {fmt(row['load_render'])}s | {fmt(row['layout'])}s | "
            f"{fmt(row['model_infer'])}s | {fmt(row['post'])}s |"
        )

    lines.extend(
        [
            "",
            "## Accuracy Summary",
            "",
            "| Dataset | GT scope | CER ↓ | WER ↓ | Layout P ↑ | Layout R ↑ | Layout F1 ↑ | Reading order ↑ |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    gt_scopes = {
        "DocLayNet PDF GT": "Text + table + formula + order",
        "Vietnamese Legal GT": "Text only",
        "PubLayNet Layout GT": "Layout boxes + order",
        "OmniDocBench Official GT": "Text + layout + table + formula + order",
    }
    for row in rows:
        lines.append(
            f"| {row['label']} | {gt_scopes.get(row['label'], 'Manifest GT')} | "
            f"{fmt(row['cer'])} | {fmt(row['wer'])} | {fmt(row['layout_precision'])} | "
            f"{fmt(row['layout_recall'])} | {fmt(row['layout_f1'])} | {fmt(row['order'])} |"
        )

    if omni_official:
        lines.extend(
            [
                "",
                "## OmniDocBench Official Metrics",
                "",
                "| Group | Metric | Direction | Value |",
                "|---|---|---:|---:|",
                f"| Text | Edit distance | lower better | {fmt(omni_official['text_edit'])} |",
                f"| Formula | Edit distance | lower better | {fmt(omni_official['formula_edit'])} |",
                f"| Formula | CDM | higher better | {fmt(omni_official['cdm'])} |",
                f"| Table | TEDS | higher better | {fmt(omni_official['table_teds'])} |",
                f"| Table | TEDS structure-only | higher better | {fmt(omni_official['table_teds_structure_only'])} |",
                f"| Reading order | Edit distance | lower better | {fmt(omni_official['reading_order_edit'])} |",
            ]
        )

    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- `↓` means lower is better; `↑` means higher is better.",
            "- Layout metrics are recomputed from saved MinerU `middle_json` block artifacts at IoU 0.5 for datasets that provide `layout_boxes` in the manifest.",
            "- The MinerU stage table uses `Load/render`, `Layout`, `VLM/OCR`, and `Postprocess` buckets because MinerU does not expose a single external OCR-request stage like GLM-OCR.",
            "- OmniDocBench official metrics come from the official `end2end_eval` / `quick_match` evaluator when provided.",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a combined MinerU report across multiple dataset runs.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--doclaynet-run", required=True)
    parser.add_argument("--doclaynet-manifest", required=True)
    parser.add_argument("--legal-run", required=True)
    parser.add_argument("--legal-manifest", required=True)
    parser.add_argument("--publaynet-run", required=True)
    parser.add_argument("--publaynet-manifest", required=True)
    parser.add_argument("--omni-run", required=True)
    parser.add_argument("--omni-manifest", required=True)
    parser.add_argument("--omni-official-metrics", default=None)
    args = parser.parse_args()

    rows = [
        build_row("DocLayNet PDF GT", Path(args.doclaynet_run), Path(args.doclaynet_manifest)),
        build_row("Vietnamese Legal GT", Path(args.legal_run), Path(args.legal_manifest)),
        build_row("PubLayNet Layout GT", Path(args.publaynet_run), Path(args.publaynet_manifest)),
        build_row("OmniDocBench Official GT", Path(args.omni_run), Path(args.omni_manifest)),
    ]

    omni_official = load_official_metrics(Path(args.omni_official_metrics)) if args.omni_official_metrics else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    render_report(output_dir / "report.md", rows, omni_official=omni_official)
    print(f"Report written to: {output_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
