#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import contextvars
import csv
import json
import math
import os
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from bs4 import BeautifulSoup


WORKSPACE_DIR = Path(__file__).resolve().parents[1]
MINERU_DIR = WORKSPACE_DIR / "MinerU"
DEFAULT_DATASET = [
    MINERU_DIR / "tests/unittest/pdfs/test.pdf",
    MINERU_DIR / "demo/pdfs/small_ocr.pdf",
    MINERU_DIR / "demo/pdfs/demo1.pdf",
    MINERU_DIR / "demo/pdfs/demo2.pdf",
    MINERU_DIR / "demo/pdfs/demo3.pdf",
]

sys.path.insert(0, str(MINERU_DIR))

_CURRENT_DOC = contextvars.ContextVar("current_doc", default="")


@dataclass
class BenchmarkSample:
    path: Path
    sample_id: str
    page_count: int = 1
    ground_truth: dict[str, Any] | None = None


def now() -> float:
    return time.perf_counter()


def wall_now() -> float:
    return time.time()


@dataclass
class TraceEvent:
    stage: str
    document: str
    start_time: float
    end_time: float
    duration_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


class TraceRecorder:
    def __init__(self) -> None:
        self._events: list[TraceEvent] = []
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def span(self, stage: str, **metadata: Any):
        start = now()
        try:
            yield
        finally:
            end = now()
            event = TraceEvent(
                stage=stage,
                document=_CURRENT_DOC.get() or metadata.pop("document", ""),
                start_time=start,
                end_time=end,
                duration_seconds=end - start,
                metadata={k: v for k, v in metadata.items() if v is not None},
            )
            with self._lock:
                self._events.append(event)

    def to_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "stage": e.stage,
                    "document": e.document,
                    "start_time": e.start_time,
                    "end_time": e.end_time,
                    "duration_seconds": e.duration_seconds,
                    "metadata": e.metadata,
                }
                for e in self._events
            ]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def summarize_by_stage(self, pages_by_document: dict[str, int] | None = None) -> dict[str, dict[str, Any]]:
        grouped: dict[str, list[float]] = defaultdict(list)
        stage_documents: dict[str, set[str]] = defaultdict(set)
        for event in self.to_list():
            grouped[event["stage"]].append(float(event["duration_seconds"]))
            if event.get("document"):
                stage_documents[event["stage"]].add(event["document"])
        result = {}
        pages_by_document = pages_by_document or {}
        for stage, values in sorted(grouped.items()):
            stats = summarize_latencies(values)
            total_latency = sum(values)
            docs = stage_documents.get(stage, set())
            page_count = sum(pages_by_document.get(doc, 1) for doc in docs) or 0
            stats["total_latency_s"] = total_latency
            stats["document_count"] = len(docs)
            stats["page_count"] = page_count
            stats["avg_latency_per_page_s"] = total_latency / page_count if page_count else None
            stats["pages_per_second"] = page_count / total_latency if total_latency > 0 and page_count else None
            stats["docs_per_second"] = len(docs) / total_latency if total_latency > 0 and docs else None
            result[stage] = stats
        return result


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize_latencies(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "avg_latency_s": 0.0,
            "p50_latency_s": 0.0,
            "p95_latency_s": 0.0,
            "p99_latency_s": 0.0,
            "max_latency_s": 0.0,
        }
    return {
        "count": len(values),
        "avg_latency_s": statistics.fmean(values),
        "p50_latency_s": percentile(values, 0.50),
        "p95_latency_s": percentile(values, 0.95),
        "p99_latency_s": percentile(values, 0.99),
        "max_latency_s": max(values),
    }


class ResourceSampler:
    def __init__(self, output_path: Path, interval_seconds: float = 0.25) -> None:
        self.output_path = output_path
        self.interval_seconds = interval_seconds
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = None
        self._pynvml = None
        self._gpu_handles = []

    def start(self) -> None:
        try:
            import psutil

            self._process = psutil.Process(os.getpid())
            self._process.cpu_percent(None)
        except Exception:
            self._process = None

        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._gpu_handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i)
                for i in range(pynvml.nvmlDeviceGetCount())
            ]
        except Exception:
            self._pynvml = None
            self._gpu_handles = []

        self._thread = threading.Thread(target=self._run, name="resource-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            for sample in self.samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._sample())
            self._stop.wait(self.interval_seconds)

    def _sample(self) -> dict[str, Any]:
        sample: dict[str, Any] = {"timestamp": wall_now()}
        if self._process is not None:
            try:
                mem = self._process.memory_info()
                cpu_times = self._process.cpu_times()
                sample.update(
                    {
                        "cpu_percent": self._process.cpu_percent(None),
                        "cpu_time_seconds": float(cpu_times.user + cpu_times.system),
                        "rss_mib": mem.rss / 1024 / 1024,
                        "vms_mib": mem.vms / 1024 / 1024,
                        "num_threads": self._process.num_threads(),
                    }
                )
            except Exception as exc:
                sample["process_error"] = str(exc)
        if self._pynvml is not None:
            gpus = []
            for index, handle in enumerate(self._gpu_handles):
                try:
                    util = self._pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(handle)
                    gpus.append(
                        {
                            "index": index,
                            "gpu_util_percent": float(util.gpu),
                            "memory_util_percent": float(util.memory),
                            "vram_used_mib": mem.used / 1024 / 1024,
                            "vram_total_mib": mem.total / 1024 / 1024,
                        }
                    )
                except Exception as exc:
                    gpus.append({"index": index, "error": str(exc)})
            sample["gpus"] = gpus
        return sample

    def summarize(self, doc_count: int) -> dict[str, Any]:
        cpu_values = [s.get("cpu_percent") for s in self.samples if "cpu_percent" in s]
        rss_values = [s.get("rss_mib") for s in self.samples if "rss_mib" in s]
        thread_values = [s.get("num_threads") for s in self.samples if "num_threads" in s]
        gpu_util_values: list[float] = []
        gpu_mem_util_values: list[float] = []
        vram_values: list[float] = []
        for sample in self.samples:
            for gpu in sample.get("gpus", []) or []:
                if "gpu_util_percent" in gpu:
                    gpu_util_values.append(gpu["gpu_util_percent"])
                if "memory_util_percent" in gpu:
                    gpu_mem_util_values.append(gpu["memory_util_percent"])
                if "vram_used_mib" in gpu:
                    vram_values.append(gpu["vram_used_mib"])

        return {
            "sample_count": len(self.samples),
            "cpu_util_avg_percent": statistics.fmean(cpu_values) if cpu_values else None,
            "cpu_util_peak_percent": max(cpu_values) if cpu_values else None,
            "cpu_time_seconds_end": self.samples[-1].get("cpu_time_seconds") if self.samples else None,
            "threads_peak": max(thread_values) if thread_values else None,
            "threads_avg": statistics.fmean(thread_values) if thread_values else None,
            "ram_peak_mib": max(rss_values) if rss_values else None,
            "ram_avg_mib": statistics.fmean(rss_values) if rss_values else None,
            "ram_per_document_mib": (max(rss_values) / doc_count) if rss_values and doc_count else None,
            "memory_growth_mib": (rss_values[-1] - rss_values[0]) if len(rss_values) >= 2 else None,
            "vram_peak_mib": max(vram_values) if vram_values else None,
            "vram_avg_mib": statistics.fmean(vram_values) if vram_values else None,
            "gpu_util_avg_percent": statistics.fmean(gpu_util_values) if gpu_util_values else None,
            "gpu_util_peak_percent": max(gpu_util_values) if gpu_util_values else None,
            "gpu_memory_bandwidth_proxy_avg_percent": statistics.fmean(gpu_mem_util_values) if gpu_mem_util_values else None,
            "sm_utilization": "not_available_from_nvml",
            "tensor_core_utilization": "not_available_from_nvml",
            "batch_utilization": "derived_from_stage_batch_metadata",
        }


def patch_mineru_tracing(recorder: TraceRecorder) -> None:
    from mineru.backend.pipeline import batch_analyze as batch_module
    from mineru.backend.hybrid import hybrid_analyze as hybrid_module
    from mineru.backend.hybrid import hybrid_model_output_to_middle_json as hybrid_middle_module
    from mineru.backend.pipeline import pipeline_analyze as pipeline_module
    from mineru.backend.pipeline.model_list import AtomicModel
    from mineru.backend.vlm import vlm_analyze as vlm_module

    def wrap_method(obj: Any, attr: str, stage: str, classifier: Callable[..., str] | None = None) -> None:
        flag = f"__bench_wrapped_{attr}"
        if getattr(obj, flag, False) or not hasattr(obj, attr):
            return
        original = getattr(obj, attr)

        def wrapped(*args, **kwargs):
            effective_stage = classifier(args, kwargs) if classifier else stage
            with recorder.span(effective_stage):
                return original(*args, **kwargs)

        setattr(obj, attr, wrapped)
        setattr(obj, flag, True)

    original_load_images = pipeline_module.load_images_from_pdf_doc

    def traced_load_images_from_pdf_doc(*args, **kwargs):
        start_page = kwargs.get("start_page_id")
        end_page = kwargs.get("end_page_id")
        with recorder.span("pdf_render", start_page=start_page, end_page=end_page):
            return original_load_images(*args, **kwargs)

    pipeline_module.load_images_from_pdf_doc = traced_load_images_from_pdf_doc
    hybrid_module.load_images_from_pdf_doc = traced_load_images_from_pdf_doc

    original_classify = pipeline_module.classify

    def traced_classify(*args, **kwargs):
        with recorder.span("pdf_classify"):
            return original_classify(*args, **kwargs)

    pipeline_module.classify = traced_classify
    hybrid_module.classify = traced_classify

    original_append = pipeline_module.append_batch_results_to_middle_json

    def traced_append(*args, **kwargs):
        with recorder.span("middle_json_append"):
            return original_append(*args, **kwargs)

    pipeline_module.append_batch_results_to_middle_json = traced_append

    original_hybrid_append = hybrid_module.append_page_model_list_to_middle_json

    def traced_hybrid_append(*args, **kwargs):
        with recorder.span("middle_json_append"):
            return original_hybrid_append(*args, **kwargs)

    hybrid_module.append_page_model_list_to_middle_json = traced_hybrid_append

    original_finalize = pipeline_module.finalize_middle_json

    def traced_finalize(*args, **kwargs):
        with recorder.span("middle_json_finalize"):
            return original_finalize(*args, **kwargs)

    pipeline_module.finalize_middle_json = traced_finalize

    original_hybrid_finalize = hybrid_module.finalize_middle_json

    def traced_hybrid_finalize(*args, **kwargs):
        with recorder.span("middle_json_finalize"):
            return original_hybrid_finalize(*args, **kwargs)

    hybrid_module.finalize_middle_json = traced_hybrid_finalize
    hybrid_middle_module.finalize_middle_json = traced_hybrid_finalize

    original_model_init = pipeline_module.custom_model_init

    def traced_model_init(*args, **kwargs):
        with recorder.span("model_init"):
            return original_model_init(*args, **kwargs)

    pipeline_module.custom_model_init = traced_model_init

    original_hybrid_get_model = hybrid_module.HybridModelSingleton.get_model

    def traced_hybrid_get_model(self, *args, **kwargs):
        key_exists = (kwargs.get("lang"), kwargs.get("formula_enable")) in self._models
        if key_exists:
            return original_hybrid_get_model(self, *args, **kwargs)
        with recorder.span("hybrid_model_init"):
            return original_hybrid_get_model(self, *args, **kwargs)

    hybrid_module.HybridModelSingleton.get_model = traced_hybrid_get_model

    original_vlm_get_model = hybrid_module.ModelSingleton.get_model

    def traced_vlm_get_model(self, *args, **kwargs):
        predictor = original_vlm_get_model(self, *args, **kwargs)
        wrap_method(predictor, "batch_two_step_extract", "vlm_extract")
        wrap_method(predictor, "aio_batch_two_step_extract", "vlm_extract")
        return predictor

    hybrid_module.ModelSingleton.get_model = traced_vlm_get_model
    vlm_module.ModelSingleton.get_model = traced_vlm_get_model

    original_hybrid_ocr_classify = hybrid_module.ocr_classify

    def traced_hybrid_ocr_classify(*args, **kwargs):
        with recorder.span("pdf_classify"):
            return original_hybrid_ocr_classify(*args, **kwargs)

    hybrid_module.ocr_classify = traced_hybrid_ocr_classify

    original_process_ocr_formulas = hybrid_module._process_ocr_and_formulas

    def traced_process_ocr_formulas(*args, **kwargs):
        with recorder.span("hybrid_ocr_formula_sidecar"):
            return original_process_ocr_formulas(*args, **kwargs)

    hybrid_module._process_ocr_and_formulas = traced_process_ocr_formulas

    original_hybrid_ocr_det = hybrid_module.ocr_det

    def traced_hybrid_ocr_det(*args, **kwargs):
        with recorder.span("ocr_text_detection"):
            return original_hybrid_ocr_det(*args, **kwargs)

    hybrid_module.ocr_det = traced_hybrid_ocr_det

    original_batch_call = batch_module.BatchAnalyze.__call__

    def traced_batch_call(self, images_with_extra_info):
        with recorder.span("batch_image_analyze", page_count=len(images_with_extra_info)):
            return original_batch_call(self, images_with_extra_info)

    batch_module.BatchAnalyze.__call__ = traced_batch_call

    original_get_atom_model = batch_module.AtomModelSingleton.get_atom_model

    def traced_get_atom_model(self, atom_model_name: str, **kwargs):
        model = original_get_atom_model(self, atom_model_name, **kwargs)
        name = atom_model_name.value if hasattr(atom_model_name, "value") else str(atom_model_name)

        if atom_model_name == AtomicModel.Layout or name == "layout":
            wrap_method(model, "batch_predict", "layout_detect")
        elif atom_model_name == AtomicModel.MFR or name == "mfr":
            wrap_method(model, "batch_predict", "formula_recognition")
        elif atom_model_name == AtomicModel.OCR or name == "ocr":
            def ocr_stage(args, kwargs):
                det = kwargs.get("det")
                rec = kwargs.get("rec")
                if det is False:
                    return "ocr_text_recognition"
                if rec is False:
                    return "ocr_text_detection"
                if det is True and rec is True:
                    return "ocr_detection_recognition"
                return "ocr"

            wrap_method(model, "ocr", "ocr", ocr_stage)
            if hasattr(model, "text_detector"):
                wrap_method(model.text_detector, "batch_predict", "ocr_text_detection_batch")
        elif atom_model_name == AtomicModel.TableCls or name == "table_cls":
            wrap_method(model, "batch_predict", "table_classification")
        elif atom_model_name == AtomicModel.ImgOrientationCls or name == "img_orientation_cls":
            wrap_method(model, "batch_predict", "orientation_classification")
            wrap_method(model, "predict", "orientation_classification")
        elif atom_model_name == AtomicModel.WirelessTable or name == "wireless_table":
            wrap_method(model, "batch_predict", "table_wireless_recognition")
        elif atom_model_name == AtomicModel.WiredTable or name == "wired_table":
            wrap_method(model, "predict", "table_wired_recognition")

        return model

    batch_module.AtomModelSingleton.get_atom_model = traced_get_atom_model


def levenshtein_distance(a: list[str] | str, b: list[str] | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (ca != cb)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def read_content_text(content_list: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for item in content_list:
        for key in ("text", "table_caption", "image_caption", "table_body"):
            value = item.get(key)
            if isinstance(value, str):
                chunks.append(value)
            elif isinstance(value, list):
                chunks.extend(str(v) for v in value if v)
    return "\n".join(chunks)


def normalize_text(value: str) -> str:
    return " ".join(str(value or "").split())


def normalize_html(value: str) -> str:
    if not value:
        return ""
    try:
        soup = BeautifulSoup(value, "html.parser")
        return " ".join(soup.get_text(" ").split())
    except Exception:
        return normalize_text(value)


def ratio_from_distance(predicted: list[str] | str, truth: list[str] | str) -> float | None:
    if not truth:
        return None
    return 1.0 - (levenshtein_distance(predicted, truth) / max(len(truth), 1))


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


def predicted_order_sequence(content_list: list[dict[str, Any]]) -> list[str]:
    seq = []
    for item in content_list:
        item_type = str(item.get("type", "unknown"))
        if item_type == "equation":
            item_type = "formula"
        seq.append(item_type)
    return seq


def quality_metrics(
    content_list_path: Path,
    ground_truth_dir: Path | None,
    manifest_ground_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with content_list_path.open("r", encoding="utf-8") as f:
        content_list = json.load(f)

    type_counts = Counter(item.get("type", "unknown") for item in content_list if isinstance(item, dict))
    text = read_content_text(content_list)
    pred_tables = [
        normalize_html(item.get("table_body", ""))
        for item in content_list
        if isinstance(item, dict) and item.get("type") == "table"
    ]
    pred_formulas = [
        normalize_text(item.get("text", "") or item.get("latex", ""))
        for item in content_list
        if isinstance(item, dict) and item.get("type") in {"equation", "formula"}
    ]
    result: dict[str, Any] = {
        "content_blocks": len(content_list),
        "type_counts": dict(type_counts),
        "recognized_text_chars": len(text),
        "recognized_text_words": len(text.split()),
        "table_count": type_counts.get("table", 0),
        "formula_count": type_counts.get("equation", 0) + type_counts.get("formula", 0),
        "image_count": type_counts.get("image", 0),
        "cer": None,
        "wer": None,
        "table_accuracy": None,
        "formula_accuracy": None,
        "reading_order_accuracy": None,
        "quality_note": "CER/WER require ground-truth .txt files with the same stem.",
    }
    if manifest_ground_truth:
        truth_text = normalize_text(manifest_ground_truth.get("text", ""))
        pred_text = normalize_text(text)
        if truth_text:
            result["cer"] = levenshtein_distance(pred_text, truth_text) / max(len(truth_text), 1)
            result["wer"] = levenshtein_distance(pred_text.split(), truth_text.split()) / max(len(truth_text.split()), 1)
        gt_tables = [normalize_html(v) for v in manifest_ground_truth.get("tables_html", []) if v]
        if gt_tables:
            result["table_accuracy"] = ratio_from_distance("\n".join(pred_tables), "\n".join(gt_tables))
        gt_formulas = [normalize_text(v) for v in manifest_ground_truth.get("formulas_latex", []) if v]
        if gt_formulas:
            result["formula_accuracy"] = ratio_from_distance("\n".join(pred_formulas), "\n".join(gt_formulas))
        gt_order = [str(v) for v in manifest_ground_truth.get("reading_order", []) if v]
        if gt_order:
            pred_order = predicted_order_sequence(content_list)
            result["reading_order_accuracy"] = lcs_length(pred_order, gt_order) / max(len(gt_order), 1)
        result["quality_note"] = "Compared with manifest ground truth."
        return result
    if ground_truth_dir is not None:
        truth_path = ground_truth_dir / f"{content_list_path.name.removesuffix('_content_list.json')}.txt"
        if truth_path.exists():
            truth = truth_path.read_text(encoding="utf-8")
            result["cer"] = levenshtein_distance(text, truth) / max(len(truth), 1)
            result["wer"] = levenshtein_distance(text.split(), truth.split()) / max(len(truth.split()), 1)
            result["quality_note"] = f"Compared with {truth_path}"
    return result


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


def load_manifest(path: Path) -> list[BenchmarkSample]:
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_path = Path(row["path"])
            if not sample_path.is_absolute():
                sample_path = (path.parent / sample_path).resolve()
            samples.append(
                BenchmarkSample(
                    path=sample_path,
                    sample_id=str(row.get("id") or sample_path.stem),
                    page_count=int(row.get("page_count") or count_input_pages(sample_path)),
                    ground_truth=row.get("ground_truth") or {},
                )
            )
    return samples


def run_one_document(
    pdf_path: Path,
    output_dir: Path,
    parse_method: str,
    lang: str,
    formula: bool,
    table: bool,
    recorder: TraceRecorder,
) -> dict[str, Any]:
    from mineru.backend.pipeline.pipeline_analyze import doc_analyze_streaming
    from mineru.backend.pipeline.pipeline_middle_json_mkcontent import union_make
    from mineru.cli.common import convert_pdf_bytes_to_bytes, prepare_env, read_fn
    from mineru.data.data_reader_writer import FileBasedDataWriter
    from mineru.utils.enum_class import MakeMode

    doc_name = pdf_path.stem
    token = _CURRENT_DOC.set(pdf_path.name)
    result: dict[str, Any] = {
        "document": str(pdf_path),
        "parse_method": parse_method,
        "page_count": count_input_pages(pdf_path),
        "success": False,
    }
    start = now()
    try:
        with recorder.span("read_input"):
            pdf_bytes = read_fn(pdf_path)
        with recorder.span("pdf_rewrite"):
            pdf_bytes = convert_pdf_bytes_to_bytes(pdf_bytes)
        with recorder.span("prepare_output_dirs"):
            local_image_dir, local_md_dir = prepare_env(str(output_dir), doc_name, parse_method)
            image_writer = FileBasedDataWriter(local_image_dir)

        output_paths: dict[str, str] = {}

        def on_doc_ready(doc_index, model_list, middle_json, ocr_enable):
            del doc_index, ocr_enable
            md_writer = FileBasedDataWriter(local_md_dir)
            pdf_info = middle_json["pdf_info"]
            image_dir = Path(local_image_dir).name
            with recorder.span("export_markdown"):
                md_content = union_make(pdf_info, MakeMode.MM_MD, image_dir)
                md_writer.write_string(f"{doc_name}.md", md_content)
            with recorder.span("export_content_list"):
                content_list = union_make(pdf_info, MakeMode.CONTENT_LIST, image_dir)
                md_writer.write_string(
                    f"{doc_name}_content_list.json",
                    json.dumps(content_list, ensure_ascii=False, indent=4),
                )
            with recorder.span("export_middle_json"):
                md_writer.write_string(
                    f"{doc_name}_middle.json",
                    json.dumps(middle_json, ensure_ascii=False, indent=4),
                )
            with recorder.span("export_model_output"):
                md_writer.write_string(
                    f"{doc_name}_model.json",
                    json.dumps(model_list, ensure_ascii=False, indent=4),
                )
            output_paths.update(
                {
                    "markdown": str(Path(local_md_dir) / f"{doc_name}.md"),
                    "content_list": str(Path(local_md_dir) / f"{doc_name}_content_list.json"),
                    "middle_json": str(Path(local_md_dir) / f"{doc_name}_middle.json"),
                    "model_output": str(Path(local_md_dir) / f"{doc_name}_model.json"),
                }
            )

        with recorder.span("doc_analyze_streaming"):
            doc_analyze_streaming(
                [pdf_bytes],
                [image_writer],
                [lang],
                on_doc_ready,
                parse_method=parse_method,
                formula_enable=formula,
                table_enable=table,
            )

        result.update(
            {
                "success": True,
                "duration_seconds": now() - start,
                "output_paths": output_paths,
            }
        )
        return result
    except Exception as exc:
        result.update({"duration_seconds": now() - start, "error": str(exc)})
        return result
    finally:
        _CURRENT_DOC.reset(token)


def run_one_document_via_mineru_common(
    pdf_path: Path,
    output_dir: Path,
    backend: str,
    parse_method: str,
    lang: str,
    formula: bool,
    table: bool,
    image_analysis: bool,
    server_url: str | None,
    recorder: TraceRecorder,
) -> dict[str, Any]:
    from mineru.cli.common import do_parse, read_fn

    doc_name = pdf_path.stem
    token = _CURRENT_DOC.set(pdf_path.name)
    result: dict[str, Any] = {
        "document": str(pdf_path),
        "backend": backend,
        "parse_method": parse_method,
        "page_count": count_input_pages(pdf_path),
        "success": False,
    }
    start = now()
    try:
        with recorder.span("read_input"):
            pdf_bytes = read_fn(pdf_path)
        with recorder.span("do_parse"):
            do_parse(
                str(output_dir),
                [doc_name],
                [pdf_bytes],
                [lang],
                backend=backend,
                parse_method=parse_method,
                formula_enable=formula,
                table_enable=table,
                server_url=server_url,
                image_analysis=image_analysis,
                f_draw_layout_bbox=False,
                f_draw_span_bbox=False,
                f_dump_md=True,
                f_dump_middle_json=True,
                f_dump_model_output=True,
                f_dump_orig_pdf=False,
                f_dump_content_list=True,
            )

        if backend.startswith("hybrid-"):
            content_dir_name = f"hybrid_{parse_method}"
        elif backend.startswith("vlm-"):
            content_dir_name = "vlm"
        else:
            content_dir_name = parse_method
        local_md_dir = output_dir / doc_name / content_dir_name
        result.update(
            {
                "success": True,
                "duration_seconds": now() - start,
                "output_paths": {
                    "markdown": str(local_md_dir / f"{doc_name}.md"),
                    "content_list": str(local_md_dir / f"{doc_name}_content_list.json"),
                    "middle_json": str(local_md_dir / f"{doc_name}_middle.json"),
                    "model_output": str(local_md_dir / f"{doc_name}_model.json"),
                },
            }
        )
        return result
    except Exception as exc:
        result.update({"duration_seconds": now() - start, "error": str(exc)})
        return result
    finally:
        _CURRENT_DOC.reset(token)


def render_markdown_report(
    report_path: Path,
    *,
    args: argparse.Namespace,
    documents: list[dict[str, Any]],
    stage_summary: dict[str, dict[str, Any]],
    resource_summary: dict[str, Any],
    quality: dict[str, Any],
    raw_trace_path: Path,
    summary_path: Path,
    samples_path: Path,
) -> None:
    total_duration = sum(float(d.get("duration_seconds", 0.0)) for d in documents)
    successful = [d for d in documents if d.get("success")]
    total_pages = sum(int(d.get("page_count") or 1) for d in successful)
    throughput = len(successful) / total_duration if total_duration > 0 else 0.0
    page_throughput = total_pages / total_duration if total_duration > 0 else 0.0

    def fmt(value: Any, digits: int = 3) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    backend_label = getattr(args, "backend", "pipeline")
    lines = [
        f"# MinerU {backend_label} Benchmark Report",
        "",
        "## Run Configuration",
        "",
        f"- Parser: MinerU `{getattr(args, 'backend', 'pipeline')}` backend",
        f"- Parse method: `{args.method}`",
        f"- Language: `{args.lang}`",
        f"- Formula enabled: `{args.formula}`",
        f"- Table enabled: `{args.table}`",
        f"- Repeat: `{args.repeat}`",
        f"- Warmup count: `{args.warmup_count}`",
        f"- Dataset size: `{len(documents)}` runs, `{len(successful)}` successful",
        f"- Total pages: `{total_pages}`",
        f"- Total measured document time: `{fmt(total_duration)}` seconds",
        f"- Throughput: `{fmt(throughput)}` docs/sec",
        f"- Page throughput: `{fmt(page_throughput)}` pages/sec",
        f"- Raw trace: `{raw_trace_path}`",
        f"- Summary JSON: `{summary_path}`",
        f"- Resource samples: `{samples_path}`",
        "",
        "## Dataset",
        "",
        "| Document | Pages | Success | Duration (s) | Latency/page (s) | Pages/s | Error |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for doc in documents:
        page_count = int(doc.get("page_count") or 1)
        duration = float(doc.get("duration_seconds") or 0.0)
        lines.append(
            f"| `{Path(doc['document']).name}` | {page_count} | {doc.get('success')} | "
            f"{fmt(duration)} | {fmt(duration / page_count if page_count else None)} | "
            f"{fmt(page_count / duration if duration > 0 else None)} | {doc.get('error', '')} |"
        )

    lines.extend(
        [
            "",
            "## Stage Latency",
            "",
            "| Stage | Count | Docs | Pages | Total (s) | Avg (s) | P50 (s) | P95 (s) | P99 (s) | Max (s) | Avg/page (s) | Pages/s | Docs/s | Events/s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage, stats in stage_summary.items():
        stage_total = stats.get("total_latency_s", stats["avg_latency_s"] * stats["count"])
        stage_throughput = stats["count"] / stage_total if stage_total > 0 else 0.0
        lines.append(
            f"| `{stage}` | {stats['count']} | {stats.get('document_count', 'n/a')} | "
            f"{stats.get('page_count', 'n/a')} | {fmt(stage_total)} | "
            f"{fmt(stats['avg_latency_s'])} | "
            f"{fmt(stats['p50_latency_s'])} | {fmt(stats['p95_latency_s'])} | "
            f"{fmt(stats['p99_latency_s'])} | {fmt(stats['max_latency_s'])} | "
            f"{fmt(stats.get('avg_latency_per_page_s'))} | "
            f"{fmt(stats.get('pages_per_second'))} | {fmt(stats.get('docs_per_second'))} | "
            f"{fmt(stage_throughput)} |"
        )

    lines.extend(
        [
            "",
            "## Resource Usage",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
    )
    for key, value in resource_summary.items():
        lines.append(f"| `{key}` | {fmt(value)} |")

    lines.extend(
        [
            "",
            "## Quality Signals",
            "",
            "| Document | Blocks | Text chars | Words | Tables | Formulas | CER | WER | Table acc | Formula acc | RO acc | Note |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for doc_name, metrics in quality.items():
        lines.append(
            f"| `{doc_name}` | {metrics.get('content_blocks')} | "
            f"{metrics.get('recognized_text_chars')} | {metrics.get('recognized_text_words')} | "
            f"{metrics.get('table_count')} | {metrics.get('formula_count')} | "
            f"{fmt(metrics.get('cer'))} | {fmt(metrics.get('wer'))} | "
            f"{fmt(metrics.get('table_accuracy'))} | {fmt(metrics.get('formula_accuracy'))} | "
            f"{fmt(metrics.get('reading_order_accuracy'))} | "
            f"{metrics.get('quality_note', '')} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- MinerU stages are traced by wrapping backend/model calls at runtime; available rows depend on the selected backend.",
            "- `queue wait time` is not applicable in this sequential baseline run. Add concurrent request mode before using it as a batch serving benchmark.",
            "- `tokens/sec` is not applicable to this parser-only MinerU pipeline run because no embedding/LLM generation stage is executed.",
            "- NVML does not expose tensor core utilization directly; the report records it as unavailable unless a Nsight/DCGM path is added.",
            "- CER/WER/table/formula/reading-order metrics are computed from `--manifest` ground truth when available; `.txt` ground truth is still supported as a fallback.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_stage_csv(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["document", "stage", "start_time", "end_time", "duration_seconds", "metadata"],
        )
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    "document": event["document"],
                    "stage": event["stage"],
                    "start_time": event["start_time"],
                    "end_time": event["end_time"],
                    "duration_seconds": event["duration_seconds"],
                    "metadata": json.dumps(event.get("metadata", {}), ensure_ascii=False),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark MinerU pipeline parser stages.")
    parser.add_argument(
        "--dataset",
        nargs="*",
        default=[str(p) for p in DEFAULT_DATASET],
        help="PDF files to benchmark. Defaults to MinerU local demo/unit PDFs.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="JSONL manifest with path, page_count, and ground_truth fields. Overrides --dataset.",
    )
    parser.add_argument("--output-dir", default="benchmarks/output/mineru_pipeline")
    parser.add_argument(
        "--backend",
        default="hybrid-auto-engine",
        help="MinerU backend. Default matches MinerU CLI: hybrid-auto-engine.",
    )
    parser.add_argument("--method", choices=["auto", "txt", "ocr"], default="ocr")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--formula", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--table", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sample-interval", type=float, default=0.25)
    parser.add_argument("--ground-truth-dir", default=None)
    parser.add_argument("--server-url", default=None)
    parser.add_argument("--image-analysis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--warmup-count",
        type=int,
        default=0,
        help="Run this many samples before measurement to warm MinerU/model caches. Warmup traces/resources are excluded.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    recorder = TraceRecorder()
    patch_mineru_tracing(recorder)
    sampler = ResourceSampler(output_dir / "resource_samples.jsonl", args.sample_interval)

    if args.manifest:
        samples = load_manifest(Path(args.manifest).resolve())
    else:
        samples = [
            BenchmarkSample(
                path=Path(p).resolve(),
                sample_id=Path(p).stem,
                page_count=count_input_pages(Path(p).resolve()),
                ground_truth=None,
            )
            for p in args.dataset
        ]
    dataset = [sample.path for sample in samples]
    missing = [str(p) for p in dataset if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing dataset files: {missing}")

    documents: list[dict[str, Any]] = []
    quality: dict[str, Any] = {}
    ground_truth_dir = Path(args.ground_truth_dir).resolve() if args.ground_truth_dir else None

    warmup_count = max(0, min(args.warmup_count, len(samples)))
    if warmup_count:
        warmup_output_dir = output_dir / "warmup_artifacts"
        for index, sample in enumerate(samples[:warmup_count], 1):
            if args.backend == "pipeline":
                warmup_result = run_one_document(
                    pdf_path=sample.path,
                    output_dir=warmup_output_dir,
                    parse_method=args.method,
                    lang=args.lang,
                    formula=args.formula,
                    table=args.table,
                    recorder=recorder,
                )
            else:
                warmup_result = run_one_document_via_mineru_common(
                    pdf_path=sample.path,
                    output_dir=warmup_output_dir,
                    backend=args.backend,
                    parse_method=args.method,
                    lang=args.lang,
                    formula=args.formula,
                    table=args.table,
                    image_analysis=args.image_analysis,
                    server_url=args.server_url,
                    recorder=recorder,
                )
            print(
                f"warmup {index}/{warmup_count} {sample.path.name}: "
                f"{'ok' if warmup_result.get('success') else 'failed'} "
                f"{warmup_result.get('duration_seconds', 0.0):.3f}s",
                flush=True,
            )
        recorder.clear()

    sampler.start()
    try:
        for repeat_index in range(args.repeat):
            for sample in samples:
                pdf_path = sample.path
                run_output_dir = output_dir / "artifacts" / f"repeat_{repeat_index + 1}"
                if args.backend == "pipeline":
                    result = run_one_document(
                        pdf_path=pdf_path,
                        output_dir=run_output_dir,
                        parse_method=args.method,
                        lang=args.lang,
                        formula=args.formula,
                        table=args.table,
                        recorder=recorder,
                    )
                else:
                    result = run_one_document_via_mineru_common(
                        pdf_path=pdf_path,
                        output_dir=run_output_dir,
                        backend=args.backend,
                        parse_method=args.method,
                        lang=args.lang,
                        formula=args.formula,
                        table=args.table,
                        image_analysis=args.image_analysis,
                        server_url=args.server_url,
                        recorder=recorder,
                    )
                result["repeat"] = repeat_index + 1
                result["sample_id"] = sample.sample_id
                result["page_count"] = sample.page_count
                documents.append(result)
                content_list = result.get("output_paths", {}).get("content_list")
                if result.get("success") and content_list:
                    key = f"repeat_{repeat_index + 1}/{sample.sample_id}"
                    quality[key] = quality_metrics(
                        Path(content_list),
                        ground_truth_dir,
                        sample.ground_truth,
                    )
                print(
                    f"{pdf_path.name}: {'ok' if result.get('success') else 'failed'} "
                    f"{result.get('duration_seconds', 0.0):.3f}s",
                    flush=True,
                )
    finally:
        sampler.stop()

    raw_trace_path = output_dir / "raw_trace.json"
    stage_csv_path = output_dir / "raw_trace.csv"
    summary_path = output_dir / "summary.json"
    report_path = output_dir / "report.md"

    events = recorder.to_list()
    pages_by_document = {
        Path(doc["document"]).name: int(doc.get("page_count") or 1)
        for doc in documents
        if doc.get("success")
    }
    stage_summary = recorder.summarize_by_stage(pages_by_document)
    resource_summary = sampler.summarize(len([d for d in documents if d.get("success")]))
    summary = {
        "config": vars(args),
        "documents": documents,
        "stage_summary": stage_summary,
        "resource_summary": resource_summary,
        "quality": quality,
        "pages_by_document": pages_by_document,
    }

    raw_trace_path.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    write_stage_csv(stage_csv_path, events)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    render_markdown_report(
        report_path,
        args=args,
        documents=documents,
        stage_summary=stage_summary,
        resource_summary=resource_summary,
        quality=quality,
        raw_trace_path=raw_trace_path,
        summary_path=summary_path,
        samples_path=sampler.output_path,
    )
    print(f"Report written to: {report_path}")
    return 0 if all(d.get("success") for d in documents) else 1


if __name__ == "__main__":
    raise SystemExit(main())
