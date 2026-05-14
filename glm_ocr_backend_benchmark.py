#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import json
import math
import re
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BenchmarkSample:
    path: Path
    sample_id: str
    page_count: int = 1
    ground_truth: dict[str, Any] | None = None


def wall_now() -> float:
    return time.time()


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
            "avg_latency_s": None,
            "p50_latency_s": None,
            "p95_latency_s": None,
            "p99_latency_s": None,
            "max_latency_s": None,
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
        self._psutil = None
        self._pynvml = None
        self._gpu_handles = []

    def start(self) -> None:
        try:
            import psutil

            self._psutil = psutil
            for proc in psutil.process_iter(["pid"]):
                with contextlib.suppress(Exception):
                    proc.cpu_percent(None)
        except Exception:
            self._psutil = None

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

        self._thread = threading.Thread(target=self._run, name="glm-resource-sampler", daemon=True)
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
            with contextlib.suppress(Exception):
                self._pynvml.nvmlShutdown()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self._sample())
            self._stop.wait(self.interval_seconds)

    @staticmethod
    def _is_target_process(cmdline: list[str]) -> bool:
        cmd = " ".join(cmdline)
        return (
            "uvicorn app.main:app" in cmd
            or "python -m glmocr.server" in cmd
            or "vllm serve" in cmd and "glm-ocr" in cmd.lower()
            or "vllm serve" in cmd and "GLM-OCR" in cmd
        )

    def _sample(self) -> dict[str, Any]:
        sample: dict[str, Any] = {"timestamp": wall_now()}
        if self._psutil is not None:
            processes = []
            total_rss = 0.0
            total_cpu = 0.0
            total_threads = 0
            for proc in self._psutil.process_iter(["pid", "name", "cmdline"]):
                try:
                    cmdline = proc.info.get("cmdline") or []
                    if not self._is_target_process(cmdline):
                        continue
                    mem = proc.memory_info()
                    cpu = proc.cpu_percent(None)
                    threads = proc.num_threads()
                    rss_mib = mem.rss / 1024 / 1024
                    total_rss += rss_mib
                    total_cpu += cpu
                    total_threads += threads
                    processes.append(
                        {
                            "pid": proc.pid,
                            "name": proc.info.get("name"),
                            "rss_mib": rss_mib,
                            "cpu_percent": cpu,
                            "num_threads": threads,
                            "cmdline": cmdline,
                        }
                    )
                except Exception:
                    continue
            sample["processes"] = processes
            sample["target_rss_mib"] = total_rss
            sample["target_cpu_percent"] = total_cpu
            sample["target_threads"] = total_threads

        if self._pynvml is not None:
            gpus = []
            for index, handle in enumerate(self._gpu_handles):
                try:
                    util = self._pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(handle)
                    apps = []
                    with contextlib.suppress(Exception):
                        for proc in self._pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                            apps.append(
                                {
                                    "pid": int(proc.pid),
                                    "used_memory_mib": float(proc.usedGpuMemory) / 1024 / 1024,
                                }
                            )
                    gpus.append(
                        {
                            "index": index,
                            "gpu_util_percent": float(util.gpu),
                            "memory_util_percent": float(util.memory),
                            "vram_used_mib": mem.used / 1024 / 1024,
                            "vram_total_mib": mem.total / 1024 / 1024,
                            "compute_apps": apps,
                        }
                    )
                except Exception as exc:
                    gpus.append({"index": index, "error": str(exc)})
            sample["gpus"] = gpus
        return sample

    def summarize(self) -> dict[str, Any]:
        rss_values = [s.get("target_rss_mib") for s in self.samples if s.get("target_rss_mib") is not None]
        cpu_values = [s.get("target_cpu_percent") for s in self.samples if s.get("target_cpu_percent") is not None]
        thread_values = [s.get("target_threads") for s in self.samples if s.get("target_threads") is not None]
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
            "target_ram_avg_mib": statistics.fmean(rss_values) if rss_values else None,
            "target_ram_peak_mib": max(rss_values) if rss_values else None,
            "target_cpu_avg_percent": statistics.fmean(cpu_values) if cpu_values else None,
            "target_cpu_peak_percent": max(cpu_values) if cpu_values else None,
            "target_threads_avg": statistics.fmean(thread_values) if thread_values else None,
            "target_threads_peak": max(thread_values) if thread_values else None,
            "vram_avg_mib": statistics.fmean(vram_values) if vram_values else None,
            "vram_peak_mib": max(vram_values) if vram_values else None,
            "gpu_util_avg_percent": statistics.fmean(gpu_util_values) if gpu_util_values else None,
            "gpu_util_peak_percent": max(gpu_util_values) if gpu_util_values else None,
            "gpu_memory_bandwidth_proxy_avg_percent": (
                statistics.fmean(gpu_mem_util_values) if gpu_mem_util_values else None
            ),
        }


def load_manifest(path: Path) -> list[BenchmarkSample]:
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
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
                    page_count=int(row.get("page_count") or 1),
                    ground_truth=row.get("ground_truth") or {},
                )
            )
    return samples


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


def normalize_text(value: str) -> str:
    return " ".join(str(value or "").split())


def normalize_markup(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", str(value or ""))
    value = value.replace("|", " ")
    return normalize_text(value)


def levenshtein_distance(a: list[str] | str, b: list[str] | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (0 if ca == cb else 1)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


def ratio_from_distance(predicted: str, truth: str) -> float | None:
    if not truth:
        return None
    score = 1.0 - (levenshtein_distance(predicted, truth) / max(len(truth), 1))
    return max(0.0, min(1.0, score))


def map_layout_type(value: str) -> str | None:
    value = str(value or "").lower()
    if "table" in value:
        return "table"
    if "formula" in value or "equation" in value:
        return "formula"
    if value in {"image", "chart", "figure"}:
        return "image"
    if value:
        return "text"
    return None


def extract_formula_text(markdown: str) -> list[str]:
    formulas = re.findall(r"\$\$(.*?)\$\$", markdown, flags=re.DOTALL)
    formulas.extend(re.findall(r"(?<!\$)\$(?!\$)(.*?)(?<!\$)\$(?!\$)", markdown, flags=re.DOTALL))
    return [normalize_text(v) for v in formulas if normalize_text(v)]


def extract_display_formula_text(markdown: str) -> list[str]:
    formulas = re.findall(r"\$\$(.*?)\$\$", markdown, flags=re.DOTALL)
    return [normalize_text(v) for v in formulas if normalize_text(v)]


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)
