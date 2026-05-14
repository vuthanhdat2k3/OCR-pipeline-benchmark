from __future__ import annotations

import contextlib
import contextvars
import csv
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, TextIO

TRACE_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "mineru_stage_bench_trace_ctx", default=None
)


def _new_span_id() -> str:
    return uuid.uuid4().hex


@dataclass
class TracerPaths:
    jsonl: Path
    csv: Path
    chrome: Path | None = None


class StageTracer:
    """Nested spans with incremental JSONL persistence (Requirement 2)."""

    def __init__(
        self,
        *,
        run_id: str,
        backend: str,
        dataset_label: str,
        paths: TracerPaths,
        chrome_trace: bool = False,
    ) -> None:
        self.run_id = run_id
        self.backend = backend
        self.dataset_label = dataset_label
        self.paths = paths
        self.chrome_trace = chrome_trace
        self._lock = threading.Lock()
        self._stacks: dict[int, list[str]] = {}
        self._jsonl: TextIO | None = None
        self._csv_writer: csv.DictWriter | None = None
        self._csv_file: TextIO | None = None
        self._chrome_events: list[dict[str, Any]] = []
        self._pid = os.getpid()
        paths.jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._jsonl = open(paths.jsonl, "a", encoding="utf-8")
        self._csv_file = open(paths.csv, "a", encoding="utf-8", newline="")
        self._csv_writer = csv.DictWriter(
            self._csv_file,
            fieldnames=[
                "span_id",
                "parent_span_id",
                "stage",
                "backend",
                "document_id",
                "window_index",
                "page_start",
                "page_end",
                "batch_size",
                "start_wall",
                "duration_seconds",
                "success",
                "error_type",
            ],
        )
        if paths.csv.stat().st_size == 0:
            self._csv_writer.writeheader()

    def close(self) -> None:
        with self._lock:
            if self._jsonl:
                self._jsonl.flush()
                self._jsonl.close()
                self._jsonl = None
            if self._csv_file:
                self._csv_file.flush()
                self._csv_file.close()
                self._csv_file = None
            self._csv_writer = None
        if self.chrome_trace and self.paths.chrome:
            self.paths.chrome.parent.mkdir(parents=True, exist_ok=True)
            with self.paths.chrome.open("w", encoding="utf-8") as f:
                json.dump({"traceEvents": self._chrome_events}, f)

    def update_context(self, **kwargs: Any) -> None:
        base = dict(TRACE_CTX.get() or {})
        for k, v in kwargs.items():
            if v is not None:
                base[k] = v
        TRACE_CTX.set(base)

    @contextlib.contextmanager
    def doc_context(
        self,
        *,
        document_id: str,
        document_path: str,
        page_count: int,
        repeat_index: int,
    ) -> Iterator[None]:
        TRACE_CTX.set(
            {
                "run_id": self.run_id,
                "backend": self.backend,
                "dataset_label": self.dataset_label,
                "document_id": document_id,
                "document_path": document_path,
                "page_count": page_count,
                "repeat_index": repeat_index,
                "window_index": None,
                "page_start": None,
                "page_end": None,
                "batch_size": None,
            }
        )
        try:
            yield
        finally:
            TRACE_CTX.set(None)

    @contextlib.contextmanager
    def span(self, stage: str, **metadata: Any) -> Iterator[None]:
        ctx = dict(TRACE_CTX.get() or {})
        span_id = _new_span_id()
        tid = threading.get_ident()
        with self._lock:
            stack = self._stacks.setdefault(tid, [])
            parent_span_id = stack[-1] if stack else None
            stack.append(span_id)

        start_mono = time.perf_counter()
        start_wall = time.time()
        ok = True
        err_type: str | None = None
        err_msg: str | None = None
        if self.chrome_trace:
            with self._lock:
                self._chrome_events.append(
                    {
                        "name": stage,
                        "cat": "mineru_stage",
                        "ph": "B",
                        "ts": int(start_wall * 1_000_000),
                        "pid": self._pid,
                        "tid": tid,
                        "args": {"span_id": span_id},
                    }
                )

        try:
            yield
        except BaseException as exc:
            ok = False
            err_type = type(exc).__name__
            err_msg = str(exc)
            raise
        finally:
            end_mono = time.perf_counter()
            end_wall = time.time()
            duration = end_mono - start_mono
            with self._lock:
                st = self._stacks.get(tid, [])
                if st and st[-1] == span_id:
                    st.pop()
                if self.chrome_trace:
                    self._chrome_events.append(
                        {
                            "name": stage,
                            "cat": "mineru_stage",
                            "ph": "E",
                            "ts": int(end_wall * 1_000_000),
                            "pid": self._pid,
                            "tid": tid,
                            "args": {"span_id": span_id},
                        }
                    )

            row = {
                "span_id": span_id,
                "parent_span_id": parent_span_id,
                "stage": stage,
                "backend": self.backend,
                "run_id": self.run_id,
                "dataset_label": self.dataset_label,
                "document_id": str(ctx.get("document_id", "")),
                "document_path": str(ctx.get("document_path", "")),
                "repeat_index": ctx.get("repeat_index", 0),
                "window_index": ctx.get("window_index"),
                "page_start": ctx.get("page_start"),
                "page_end": ctx.get("page_end"),
                "page_count": ctx.get("page_count"),
                "batch_size": ctx.get("batch_size"),
                "start_monotonic": start_mono,
                "end_monotonic": end_mono,
                "start_wall": start_wall,
                "end_wall": end_wall,
                "duration_seconds": duration,
                "pid": self._pid,
                "thread_id": tid,
                "success": ok,
                "error_type": err_type,
                "error_message": err_msg,
                "metadata": {k: v for k, v in metadata.items() if v is not None},
            }
            line = json.dumps(row, ensure_ascii=False, default=str)
            with self._lock:
                if self._jsonl:
                    self._jsonl.write(line + "\n")
                    self._jsonl.flush()
                if self._csv_writer and self._csv_file:
                    self._csv_writer.writerow(
                        {
                            "span_id": span_id,
                            "parent_span_id": parent_span_id or "",
                            "stage": stage,
                            "backend": self.backend,
                            "document_id": str(ctx.get("document_id", "")),
                            "window_index": ctx.get("window_index", "") or "",
                            "page_start": ctx.get("page_start", "") or "",
                            "page_end": ctx.get("page_end", "") or "",
                            "batch_size": ctx.get("batch_size", "") or "",
                            "start_wall": f"{start_wall:.6f}",
                            "duration_seconds": f"{duration:.9f}",
                            "success": str(ok),
                            "error_type": err_type or "",
                        }
                    )
                    self._csv_file.flush()
