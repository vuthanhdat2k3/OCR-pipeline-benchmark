from __future__ import annotations

import contextlib
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

_NVML_WARNING_EMITTED = False


class ResourceSampler:
    """Background CPU/RAM/GPU sampling (Requirement 3)."""

    def __init__(self, output_path: Path, interval_seconds: float = 0.25) -> None:
        if interval_seconds < 0.05:
            raise ValueError("sample-interval must be >= 0.05")
        self.output_path = output_path
        self.interval_seconds = float(interval_seconds)
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = None
        self._pynvml = None
        self._gpu_handles: list[Any] = []
        self._last_mono: float | None = None
        self._join_failed = False
        self._orig_sigint: Any = None

    def start(self) -> None:
        global _NVML_WARNING_EMITTED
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
            if not _NVML_WARNING_EMITTED:
                import logging

                logging.getLogger(__name__).warning(
                    "NVML/pynvml unavailable; GPU samples will be omitted from resource_samples.jsonl"
                )
                _NVML_WARNING_EMITTED = True

        self._thread = threading.Thread(target=self._run, name="mineru-resource-sampler", daemon=True)
        self._thread.start()

        def _sigint(_signum: int, frame: Any) -> None:
            self._flush_best_effort()
            if self._orig_sigint:
                self._orig_sigint(_signum, frame)
            else:
                raise KeyboardInterrupt

        self._orig_sigint = signal.signal(signal.SIGINT, _sigint)

    def _flush_best_effort(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            for sample in self.samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    def stop(self) -> bool:
        self._stop.set()
        ok = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                self._join_failed = True
                ok = False
            self._thread = None
        self._flush_best_effort()
        if self._pynvml is not None:
            with contextlib.suppress(Exception):
                self._pynvml.nvmlShutdown()
        if self._orig_sigint is not None:
            with contextlib.suppress(Exception):
                signal.signal(signal.SIGINT, self._orig_sigint)
        return ok

    def _run(self) -> None:
        while not self._stop.is_set():
            sample = self._sample()
            self.samples.append(sample)
            mono = float(sample["monotonic"])
            if self._last_mono is not None and mono <= self._last_mono:
                mono = self._last_mono + 1e-9
                sample["monotonic"] = mono
            self._last_mono = mono
            self._stop.wait(self.interval_seconds)

    def _sample(self) -> dict[str, Any]:
        wall = time.time()
        mono = time.perf_counter()
        sample: dict[str, Any] = {
            "wall_time": wall,
            "monotonic": mono,
            "pid": os.getpid(),
        }
        if self._process is not None:
            try:
                mem = self._process.memory_info()
                cpu_times = self._process.cpu_times()
                fds: int | None
                try:
                    fds = int(self._process.num_fds())
                except Exception:
                    fds = None
                sample.update(
                    {
                        "cpu_percent": self._process.cpu_percent(None),
                        "cpu_time_seconds": float(cpu_times.user + cpu_times.system),
                        "rss_mib": mem.rss / 1024 / 1024,
                        "vms_mib": mem.vms / 1024 / 1024,
                        "num_threads": self._process.num_threads(),
                        "num_open_fds": fds,
                    }
                )
            except Exception as exc:
                sample["process_error"] = str(exc)
        gpus_out: list[dict[str, Any]] = []
        if self._pynvml is not None:
            for index, handle in enumerate(self._gpu_handles):
                entry: dict[str, Any] = {
                    "index": index,
                    "gpu_util_percent": None,
                    "memory_util_percent": None,
                    "vram_used_mib": None,
                    "vram_total_mib": None,
                    "temperature_celsius": None,
                    "power_watts": None,
                }
                try:
                    util = self._pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(handle)
                    entry["gpu_util_percent"] = float(util.gpu)
                    entry["memory_util_percent"] = float(util.memory)
                    entry["vram_used_mib"] = mem.used / 1024 / 1024
                    entry["vram_total_mib"] = mem.total / 1024 / 1024
                except Exception as exc:
                    entry["error"] = str(exc)
                try:
                    temp = self._pynvml.nvmlDeviceGetTemperature(handle, self._pynvml.NVML_TEMPERATURE_GPU)
                    entry["temperature_celsius"] = float(temp)
                except Exception:
                    pass
                try:
                    mw = self._pynvml.nvmlDeviceGetPowerUsage(handle)
                    entry["power_watts"] = float(mw) / 1000.0
                except Exception:
                    pass
                gpus_out.append(entry)
        sample["gpus"] = gpus_out
        return sample
