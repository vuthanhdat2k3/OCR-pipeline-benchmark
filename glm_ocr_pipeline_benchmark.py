#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WORKSPACE_DIR = Path(__file__).resolve().parents[1]
GLM_DIR = WORKSPACE_DIR / "GLM-OCR"
BENCHMARK_DIR = WORKSPACE_DIR / "benchmarks"
DEFAULT_CONFIG = GLM_DIR / "glmocr" / "config.yaml"
DEFAULT_LAYOUT_MODEL = WORKSPACE_DIR / "models" / "Layout" / "PP-DocLayoutV3"

sys.path.insert(0, str(GLM_DIR))
sys.path.insert(0, str(BENCHMARK_DIR))

from glm_ocr_backend_benchmark import (  # noqa: E402
    ResourceSampler,
    count_input_pages,
    extract_formula_text,
    fmt,
    levenshtein_distance,
    load_manifest,
    map_layout_type,
    normalize_markup,
    normalize_text,
    percentile,
    ratio_from_distance,
    extract_display_formula_text,
    summarize_latencies,
)


class PipelineResourceSampler(ResourceSampler):
    @staticmethod
    def _is_target_process(cmdline: list[str]) -> bool:
        cmd = " ".join(cmdline)
        return (
            "glm_ocr_pipeline_benchmark.py" in cmd
            or "vllm serve" in cmd and "glm-ocr" in cmd.lower()
            or "vllm serve" in cmd and "GLM-OCR" in cmd
            or "python -m glmocr.server" in cmd
        )


@dataclass
class PipelineSample:
    path: Path
    sample_id: str
    page_count: int = 1
    ground_truth: dict[str, Any] | None = None


class StageRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.current_sample_key: str | None = None
        self.events: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def sample(self, sample_key: str):
        previous = self.current_sample_key
        self.current_sample_key = sample_key
        try:
            yield
        finally:
            self.current_sample_key = previous

    @contextlib.contextmanager
    def span(self, stage: str, **meta: Any):
        start_perf = time.perf_counter()
        start_wall = time.time()
        sample_key = self.current_sample_key
        ok = True
        error = None
        try:
            yield
        except Exception as exc:
            ok = False
            error = repr(exc)
            raise
        finally:
            event = {
                "sample_key": sample_key,
                "stage": stage,
                "start_ts": start_wall,
                "duration_seconds": time.perf_counter() - start_perf,
                "success": ok,
                **meta,
            }
            if error:
                event["error"] = error
            with self._lock:
                self.events.append(event)

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for event in self.events:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def summarize(self) -> dict[str, Any]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for event in self.events:
            if event.get("success"):
                grouped[str(event["stage"])].append(float(event["duration_seconds"]))
        return {stage: summarize_latencies(values) for stage, values in grouped.items()}


def install_stage_hooks(recorder: StageRecorder) -> None:
    from glmocr.dataloader.page_loader import PageLoader
    from glmocr.layout.layout_detector import PPDocLayoutDetector
    from glmocr.ocr_client import OCRClient
    from glmocr.postprocess.result_formatter import ResultFormatter

    original_iter_pages = PageLoader.iter_pages_with_unit_indices
    original_layout_process = PPDocLayoutDetector.process
    original_ocr_process = OCRClient.process
    original_formatter_process = ResultFormatter.process

    def traced_iter_pages(self, sources):
        with recorder.span("page_load_render"):
            yield from original_iter_pages(self, sources)

    def traced_layout_process(self, images, *args, **kwargs):
        with recorder.span("layout_detect", pages=len(images or [])):
            return original_layout_process(self, images, *args, **kwargs)

    def traced_ocr_process(self, request_data):
        with recorder.span("ocr_recognition_http"):
            return original_ocr_process(self, request_data)

    def traced_formatter_process(self, grouped_results, *args, **kwargs):
        page_count = len(grouped_results or [])
        region_count = sum(len(page or []) for page in (grouped_results or []))
        with recorder.span("postprocess_export", pages=page_count, regions=region_count):
            return original_formatter_process(self, grouped_results, *args, **kwargs)

    PageLoader.iter_pages_with_unit_indices = traced_iter_pages
    PPDocLayoutDetector.process = traced_layout_process
    OCRClient.process = traced_ocr_process
    ResultFormatter.process = traced_formatter_process


def now() -> float:
    return time.perf_counter()


def load_samples(args: argparse.Namespace) -> list[PipelineSample]:
    if args.manifest:
        backend_samples = load_manifest(Path(args.manifest).resolve())
        return [
            PipelineSample(
                path=s.path,
                sample_id=s.sample_id,
                page_count=s.page_count,
                ground_truth=s.ground_truth,
            )
            for s in backend_samples
        ]

    paths = [Path(p).resolve() for p in (args.dataset or [])]
    if args.limit:
        paths = paths[: args.limit]
    return [
        PipelineSample(path=p, sample_id=p.stem, page_count=count_input_pages(p), ground_truth=None)
        for p in paths
    ]


def flatten_json_result(json_result: Any) -> list[dict[str, Any]]:
    if isinstance(json_result, str):
        with contextlib.suppress(Exception):
            json_result = json.loads(json_result)
    blocks: list[dict[str, Any]] = []
    if isinstance(json_result, list):
        for page in json_result:
            if isinstance(page, list):
                blocks.extend([b for b in page if isinstance(b, dict)])
            elif isinstance(page, dict):
                blocks.append(page)
    elif isinstance(json_result, dict):
        for page in json_result.get("pages", []) or []:
            blocks.extend((page.get("layout") or {}).get("blocks", []) or [])
    return blocks


def coerce_xyxy(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in value]
    except Exception:
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def scale_normalized_bbox_to_image(bbox: list[float], image_size: Any) -> list[float]:
    if not isinstance(image_size, (list, tuple)) or len(image_size) < 2:
        return bbox
    try:
        width, height = float(image_size[0]), float(image_size[1])
    except Exception:
        return bbox
    if width <= 0 or height <= 0:
        return bbox
    max_x = max(bbox[0], bbox[2])
    max_y = max(bbox[1], bbox[3])
    if max_x <= 1000 and max_y <= 1000:
        return [
            bbox[0] * width / 1000.0,
            bbox[1] * height / 1000.0,
            bbox[2] * width / 1000.0,
            bbox[3] * height / 1000.0,
        ]
    if max_x <= width and max_y <= height:
        return bbox
    return bbox


def layout_detection_metrics(
    pred_boxes: list[dict[str, Any]],
    gt_boxes: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    unmatched_gt = set(range(len(gt_boxes)))
    matches = 0
    per_class_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for pred in pred_boxes:
        pred_label = map_layout_type(pred.get("label") or "")
        pred_bbox = coerce_xyxy(pred.get("bbox"))
        if not pred_label or not pred_bbox:
            continue
        best_iou = 0.0
        best_gt_index = None
        for gt_index in list(unmatched_gt):
            gt = gt_boxes[gt_index]
            gt_label = map_layout_type(gt.get("label") or "")
            gt_bbox = coerce_xyxy(gt.get("bbox"))
            if pred_label != gt_label or not gt_bbox:
                continue
            score = bbox_iou(pred_bbox, gt_bbox)
            if score > best_iou:
                best_iou = score
                best_gt_index = gt_index
        if best_gt_index is not None and best_iou >= iou_threshold:
            matches += 1
            unmatched_gt.remove(best_gt_index)
            per_class_counts[pred_label]["tp"] += 1
        else:
            per_class_counts[pred_label]["fp"] += 1

    for gt_index in unmatched_gt:
        gt_label = map_layout_type(gt_boxes[gt_index].get("label") or "")
        if gt_label:
            per_class_counts[gt_label]["fn"] += 1

    pred_count = len(pred_boxes)
    gt_count = len(gt_boxes)
    precision = matches / pred_count if pred_count else None
    recall = matches / gt_count if gt_count else None
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)

    per_class_f1 = {}
    for label, counts in sorted(per_class_counts.items()):
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        per_class_f1[label] = 2 * p * r / (p + r) if p is not None and r is not None and p + r > 0 else 0.0

    return {
        "layout_precision": precision,
        "layout_recall": recall,
        "layout_f1": f1,
        "layout_matches": matches,
        "layout_pred_boxes": pred_count,
        "layout_gt_boxes": gt_count,
        "layout_class_f1": per_class_f1,
    }


def pipeline_quality_metrics(markdown: str, json_result: Any, ground_truth: dict[str, Any] | None) -> dict[str, Any]:
    markdown_text = normalize_text(markdown)
    blocks = flatten_json_result(json_result)
    labels = [str(b.get("label") or b.get("layout_type") or "") for b in blocks]
    mapped = [map_layout_type(v) for v in labels]
    counts = Counter(v for v in mapped if v)
    result: dict[str, Any] = {
        "recognized_text_chars": len(markdown_text),
        "recognized_text_words": len(markdown_text.split()),
        "content_blocks": len(blocks),
        "table_count": counts.get("table", 0),
        "formula_count": counts.get("formula", 0),
        "image_count": counts.get("image", 0),
        "cer": None,
        "wer": None,
        "table_accuracy": None,
        "formula_accuracy": None,
        "reading_order_accuracy": None,
        "layout_precision": None,
        "layout_recall": None,
        "layout_f1": None,
        "layout_matches": None,
        "layout_pred_boxes": None,
        "layout_gt_boxes": None,
        "layout_class_f1": {},
        "quality_note": "No manifest ground truth.",
    }
    if not ground_truth:
        return result

    truth_text = normalize_text(ground_truth.get("text", ""))
    if truth_text:
        result["cer"] = levenshtein_distance(markdown_text, truth_text) / max(len(truth_text), 1)
        result["wer"] = levenshtein_distance(markdown_text.split(), truth_text.split()) / max(len(truth_text.split()), 1)

    pred_tables: list[str] = []
    pred_formulas: list[str] = []
    pred_order: list[str] = []
    pred_layout_boxes: list[dict[str, Any]] = []
    for block in blocks:
        mapped_type = map_layout_type(block.get("label") or block.get("layout_type") or "")
        if mapped_type:
            pred_order.append(mapped_type)
        bbox = coerce_xyxy(block.get("bbox_2d") or block.get("bbox"))
        if mapped_type and bbox:
            bbox = scale_normalized_bbox_to_image(bbox, ground_truth.get("image_size"))
            pred_layout_boxes.append({"label": mapped_type, "bbox": bbox})
        if mapped_type == "table":
            pred_tables.append(normalize_markup(block.get("content", "")))
        elif mapped_type == "formula":
            pred_formulas.append(normalize_text(block.get("content", "")))
    if not pred_formulas:
        pred_formulas = extract_display_formula_text(markdown)

    gt_tables = [normalize_markup(v) for v in ground_truth.get("tables_html", []) if v]
    if gt_tables:
        result["table_accuracy"] = ratio_from_distance("\n".join(pred_tables), "\n".join(gt_tables))
    gt_formulas = [normalize_text(v) for v in ground_truth.get("formulas_latex", []) if v]
    if gt_formulas:
        result["formula_accuracy"] = ratio_from_distance("\n".join(pred_formulas), "\n".join(gt_formulas))
    gt_order = [str(v) for v in ground_truth.get("reading_order", []) if v]
    if gt_order:
        mapped_gt_order = [map_layout_type(v) or str(v) for v in gt_order]
        result["reading_order_accuracy"] = lcs_length(pred_order, mapped_gt_order) / max(len(mapped_gt_order), 1)
    gt_layout_boxes = ground_truth.get("layout_boxes") or []
    if gt_layout_boxes:
        result.update(layout_detection_metrics(pred_layout_boxes, gt_layout_boxes))
    result["quality_note"] = "Compared with manifest ground truth. Missing GT fields are reported as n/a."
    return result


def lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for item_a in a:
        cur = [0]
        for j, item_b in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if item_a == item_b else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def mean_metric(quality: dict[str, Any], key: str) -> float | None:
    values = [v.get(key) for v in quality.values() if v.get(key) is not None]
    return statistics.fmean(values) if values else None


def render_report(path: Path, summary: dict[str, Any]) -> None:
    docs = summary["documents"]
    ok_docs = [d for d in docs if d.get("success")]
    total_pages = sum(int(d.get("page_count") or 1) for d in ok_docs)
    total_duration = sum(float(d.get("duration_seconds") or 0) for d in ok_docs)
    latencies = [float(d.get("duration_seconds") or 0) / max(int(d.get("page_count") or 1), 1) for d in ok_docs]
    quality = summary.get("quality", {})
    res = summary.get("resource_summary", {})
    stage = summary.get("stage_summary", {})

    lines = [
        "# GLM-OCR Pipeline Benchmark",
        "",
        f"- Dataset: `{summary['config'].get('dataset_label')}`",
        f"- Runner: direct `GlmOcr.parse()` self-hosted pipeline",
        f"- Samples: `{len(ok_docs)}/{len(docs)}` successful",
        f"- Total pages: `{total_pages}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Avg latency/doc | {fmt(statistics.fmean([d.get('duration_seconds') for d in ok_docs]) if ok_docs else None)}s |",
        f"| Avg latency/page | {fmt(statistics.fmean(latencies) if latencies else None)}s |",
        f"| P95 latency/page | {fmt(percentile(latencies, 0.95) if latencies else None)}s |",
        f"| P99 latency/page | {fmt(percentile(latencies, 0.99) if latencies else None)}s |",
        f"| Throughput | {fmt(total_pages / total_duration if total_duration else None)} pages/s |",
        f"| Page load/render avg | {fmt(stage.get('page_load_render', {}).get('avg_latency_s'))}s |",
        f"| Layout detect avg | {fmt(stage.get('layout_detect', {}).get('avg_latency_s'))}s |",
        f"| OCR HTTP avg/request | {fmt(stage.get('ocr_recognition_http', {}).get('avg_latency_s'))}s |",
        f"| Postprocess avg | {fmt(stage.get('postprocess_export', {}).get('avg_latency_s'))}s |",
        f"| Target RAM avg/peak | {fmt((res.get('target_ram_avg_mib') or 0) / 1024 if res.get('target_ram_avg_mib') is not None else None)} / {fmt((res.get('target_ram_peak_mib') or 0) / 1024 if res.get('target_ram_peak_mib') is not None else None)} GiB |",
        f"| VRAM avg/peak | {fmt((res.get('vram_avg_mib') or 0) / 1024 if res.get('vram_avg_mib') is not None else None)} / {fmt((res.get('vram_peak_mib') or 0) / 1024 if res.get('vram_peak_mib') is not None else None)} GiB |",
        f"| CPU avg/peak | {fmt(res.get('target_cpu_avg_percent'))}% / {fmt(res.get('target_cpu_peak_percent'))}% |",
        f"| GPU avg/peak | {fmt(res.get('gpu_util_avg_percent'))}% / {fmt(res.get('gpu_util_peak_percent'))}% |",
        "",
        "## Accuracy",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| CER | {fmt(mean_metric(quality, 'cer'))} |",
        f"| WER | {fmt(mean_metric(quality, 'wer'))} |",
        f"| Layout precision @IoU0.5 | {fmt(mean_metric(quality, 'layout_precision'))} |",
        f"| Layout recall @IoU0.5 | {fmt(mean_metric(quality, 'layout_recall'))} |",
        f"| Layout F1 @IoU0.5 | {fmt(mean_metric(quality, 'layout_f1'))} |",
        f"| Table accuracy | {fmt(mean_metric(quality, 'table_accuracy'))} |",
        f"| Formula accuracy | {fmt(mean_metric(quality, 'formula_accuracy'))} |",
        f"| Reading-order accuracy | {fmt(mean_metric(quality, 'reading_order_accuracy'))} |",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark GLM-OCR direct self-hosted pipeline.")
    parser.add_argument("--dataset", nargs="*", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset-label", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG))
    parser.add_argument("--layout-model-dir", default=str(DEFAULT_LAYOUT_MODEL))
    parser.add_argument("--ocr-api-host", default="127.0.0.1")
    parser.add_argument("--ocr-api-port", type=int, default=8080)
    parser.add_argument("--model", default="glm-ocr")
    parser.add_argument("--layout-device", default="cuda:0")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--warmup-count", type=int, default=0)
    parser.add_argument("--sample-interval", type=float, default=0.25)
    return parser.parse_args()


def save_result_artifacts(result: Any, artifact_root: Path, sample: PipelineSample) -> dict[str, str]:
    artifact_root.mkdir(parents=True, exist_ok=True)
    result.save(output_dir=artifact_root, save_layout_visualization=False)
    result_dict_path = artifact_root / "result_dict.json"
    result_dict_path.write_text(result.to_json(), encoding="utf-8")
    paths = {"result_dict.json": str(result_dict_path)}
    saved_dir = artifact_root / Path(result.original_images[0]).stem if result.original_images else artifact_root / sample.sample_id
    for candidate in saved_dir.glob("*"):
        if candidate.is_file():
            paths[candidate.name] = str(candidate)
    return paths


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args)
    if args.limit and args.manifest:
        samples = samples[: args.limit]
    if not samples:
        raise RuntimeError("No benchmark samples provided.")
    missing = [str(s.path) for s in samples if not s.path.exists()]
    if missing:
        raise FileNotFoundError(missing)

    recorder = StageRecorder()
    install_stage_hooks(recorder)

    from glmocr import GlmOcr

    dotted = {
        "pipeline.layout.model_dir": str(Path(args.layout_model_dir).resolve()),
        "pipeline.maas.enabled": False,
    }
    if args.max_workers is not None:
        dotted["pipeline.max_workers"] = int(args.max_workers)

    parser = GlmOcr(
        config_path=str(Path(args.config_path).resolve()),
        mode="selfhosted",
        model=args.model,
        ocr_api_host=args.ocr_api_host,
        ocr_api_port=args.ocr_api_port,
        layout_device=args.layout_device,
        log_level="WARNING",
        _dotted=dotted,
    )

    try:
        warmup_count = max(0, min(args.warmup_count, len(samples)))
        for index, sample in enumerate(samples[:warmup_count], 1):
            start = now()
            try:
                with recorder.sample(f"warmup/{sample.sample_id}"):
                    parser.parse(sample.path, save_layout_visualization=False)
                print(f"warmup {index}/{warmup_count} {sample.path.name}: ok {now() - start:.3f}s", flush=True)
            except Exception as exc:
                print(f"warmup {index}/{warmup_count} {sample.path.name}: failed {now() - start:.3f}s {exc}", flush=True)

        sampler = PipelineResourceSampler(output_dir / "resource_samples.jsonl", args.sample_interval)
        documents: list[dict[str, Any]] = []
        quality: dict[str, Any] = {}
        sampler.start()
        try:
            for sample in samples:
                sample_key = sample.sample_id
                artifact_root = output_dir / "artifacts" / sample.sample_id
                doc: dict[str, Any] = {
                    "document": str(sample.path),
                    "sample_id": sample.sample_id,
                    "sample_key": sample_key,
                    "page_count": sample.page_count,
                    "success": False,
                }
                start = now()
                try:
                    with recorder.sample(sample_key), recorder.span("parse_total"):
                        result = parser.parse(sample.path, save_layout_visualization=False)
                    duration = now() - start
                    artifact_paths = save_result_artifacts(result, artifact_root, sample)
                    markdown = result.markdown_result or ""
                    q = pipeline_quality_metrics(markdown, result.json_result, sample.ground_truth)
                    quality[sample_key] = q
                    doc.update(
                        {
                            "success": True,
                            "duration_seconds": duration,
                            "artifact_paths": artifact_paths,
                        }
                    )
                except Exception as exc:
                    doc.update({"duration_seconds": now() - start, "error": str(exc)})
                documents.append(doc)
                print(
                    f"{sample.path.name}: {'ok' if doc.get('success') else 'failed'} "
                    f"{doc.get('duration_seconds', 0):.3f}s",
                    flush=True,
                )
        finally:
            sampler.stop()
    finally:
        with contextlib.suppress(Exception):
            parser.close()

    recorder.write_jsonl(output_dir / "stage_trace.jsonl")
    summary = {
        "config": vars(args),
        "documents": documents,
        "stage_summary": recorder.summarize(),
        "resource_summary": sampler.summarize(),
        "quality": quality,
    }
    summary_path = output_dir / "summary.json"
    report_path = output_dir / "report.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    render_report(report_path, summary)
    print(f"Report written to: {report_path}", flush=True)
    return 0 if all(d.get("success") for d in documents) else 1


if __name__ == "__main__":
    raise SystemExit(main())
