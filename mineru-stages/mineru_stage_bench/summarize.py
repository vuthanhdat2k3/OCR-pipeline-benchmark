from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from mineru_stage_bench.stages import stage_description_vi, stage_report_sort_key


def _fmt2(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, (int, float)):
        return f"{float(x):.2f}"
    return str(x)


def _md_cell(s: str) -> str:
    return s.replace("|", "·")


def _fmt_per_gpu_means(values: list[float | None] | None) -> str:
    """Format list of per-GPU floats (NVML); one GPU → single number, else GPUidx:value."""
    if not values:
        return "n/a"
    pairs = [(i, v) for i, v in enumerate(values) if v is not None]
    if not pairs:
        return "n/a"
    if len(pairs) == 1:
        return _fmt2(pairs[0][1])
    return "; ".join(f"{i}:{_fmt2(val)}" for i, val in pairs)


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


def load_spans(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_resource_samples(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _samples_in_window(
    samples: list[dict[str, Any]], start_m: float, end_m: float
) -> list[dict[str, Any]]:
    return [s for s in samples if start_m <= float(s.get("monotonic", 0)) <= end_m]


def _per_gpu_stats(
    subset: list[dict[str, Any]], field: str
) -> tuple[list[float | None], list[float | None]]:
    if not subset:
        return [], []
    max_idx = -1
    for s in subset:
        for g in s.get("gpus") or []:
            if isinstance(g, dict) and "index" in g:
                max_idx = max(max_idx, int(g["index"]))
    if max_idx < 0:
        return [], []
    means: list[float | None] = []
    peaks: list[float | None] = []
    for i in range(max_idx + 1):
        vals: list[float] = []
        for s in subset:
            for g in s.get("gpus") or []:
                if int(g.get("index", -1)) != i:
                    continue
                v = g.get(field)
                if v is not None:
                    try:
                        vals.append(float(v))
                    except (TypeError, ValueError):
                        pass
        if vals:
            means.append(statistics.fmean(vals))
            peaks.append(max(vals))
        else:
            means.append(None)
            peaks.append(None)
    return means, peaks


def _resource_block_new_empty() -> dict[str, Any]:
    return {
        "low_confidence": False,
        "cpu_percent_mean": None,
        "cpu_percent_peak": None,
        "rss_mib_mean": None,
        "rss_mib_peak": None,
        "gpu_util_percent_mean_per_gpu": [],
        "gpu_util_percent_peak_per_gpu": [],
        "vram_mib_mean_per_gpu": [],
        "vram_mib_peak_per_gpu": [],
    }


def _span_union_bounds(spans: list[dict[str, Any]]) -> tuple[float, float] | None:
    monos: list[tuple[float, float]] = []
    for sp in spans:
        try:
            sm = float(sp["start_monotonic"])
            em = float(sp["end_monotonic"])
        except (KeyError, TypeError, ValueError):
            continue
        monos.append((sm, em))
    if not monos:
        return None
    return min(a for a, _ in monos), max(b for _, b in monos)


def _trace_pages_total(spans: list[dict[str, Any]]) -> int:
    doc_pages: dict[tuple[Any, Any], int] = {}
    for sp in spans:
        key = (sp.get("document_id"), sp.get("repeat_index"))
        try:
            pc = int(sp.get("page_count") or 0)
        except (TypeError, ValueError):
            pc = 0
        doc_pages[key] = max(doc_pages.get(key, 0), pc)
    return int(sum(doc_pages.values()))


def _resource_block_union(
    resource_samples: list[dict[str, Any]],
    u0: float,
    u1: float,
    sample_interval: float,
) -> dict[str, Any]:
    res_block = _resource_block_new_empty()
    res_block["low_confidence"] = (u1 - u0) < 2 * sample_interval
    sub = _samples_in_window(resource_samples, u0, u1)
    cpu_vals: list[float] = []
    rss_vals: list[float] = []
    for s in sub:
        if s.get("cpu_percent") is not None:
            cpu_vals.append(float(s["cpu_percent"]))
        if s.get("rss_mib") is not None:
            rss_vals.append(float(s["rss_mib"]))
    if cpu_vals:
        res_block["cpu_percent_mean"] = statistics.fmean(cpu_vals)
        res_block["cpu_percent_peak"] = max(cpu_vals)
    if rss_vals:
        res_block["rss_mib_mean"] = statistics.fmean(rss_vals)
        res_block["rss_mib_peak"] = max(rss_vals)
    gmean, gpeak = _per_gpu_stats(sub, "gpu_util_percent")
    res_block["gpu_util_percent_mean_per_gpu"] = gmean
    res_block["gpu_util_percent_peak_per_gpu"] = gpeak
    vmean, vpeak = _per_gpu_stats(sub, "vram_used_mib")
    res_block["vram_mib_mean_per_gpu"] = vmean
    res_block["vram_mib_peak_per_gpu"] = vpeak
    return res_block


def summarize_document_wall_stats(documents: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(documents)
    ok_docs = [d for d in documents if d.get("success")]
    n_ok = len(ok_docs)
    walls: list[float] = []
    pages_sum_ok = 0
    for d in ok_docs:
        w = d.get("wall_seconds")
        if w is not None:
            try:
                walls.append(float(w))
            except (TypeError, ValueError):
                pass
        try:
            pages_sum_ok += int(d.get("page_count") or 0)
        except (TypeError, ValueError):
            pass
    wall_sum = sum(walls) if walls else None
    wall_mean = statistics.fmean(walls) if walls else None
    wall_p95 = percentile(walls, 0.95) if walls else None
    spp = (wall_sum / pages_sum_ok) if wall_sum is not None and pages_sum_ok > 0 else None
    pps = (
        (pages_sum_ok / wall_sum)
        if wall_sum is not None and wall_sum > 0 and pages_sum_ok > 0
        else None
    )
    return {
        "documents_total": n_total,
        "documents_ok": n_ok,
        "documents_failed": n_total - n_ok,
        "wall_seconds_sum_ok": wall_sum,
        "wall_seconds_mean_ok": wall_mean,
        "wall_seconds_p95_ok": wall_p95,
        "pages_sum_ok": pages_sum_ok,
        "seconds_per_page_ok": spp,
        "pages_per_second_ok": pps,
    }


def build_stage_summary(
    *,
    spans: list[dict[str, Any]],
    resource_samples: list[dict[str, Any]],
    backend: str,
    sample_interval: float,
    applicability: frozenset[str],
) -> dict[str, Any]:
    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sp in spans:
        by_stage[str(sp["stage"])].append(sp)

    unexpected = sorted({s for s in by_stage if s not in applicability})

    summary: dict[str, Any] = {
        "backend": backend,
        "unexpected_stages": unexpected,
        "stages": {},
    }

    for stage, items in sorted(by_stage.items()):
        durations = [float(x["duration_seconds"]) for x in items if x.get("success")]
        doc_pages: dict[tuple[Any, Any], int] = {}
        for x in items:
            key = (x.get("document_id"), x.get("repeat_index"))
            try:
                pc = int(x.get("page_count") or 0)
            except (TypeError, ValueError):
                pc = 0
            doc_pages[key] = max(doc_pages.get(key, 0), pc)
        pages_total = sum(doc_pages.values())
        total = sum(durations)
        doc_keys = {(x.get("document_id"), x.get("repeat_index")) for x in items}
        doc_n = len(doc_keys)

        low_confidence = bool(durations) and min(durations) < 2 * sample_interval

        res_block: dict[str, Any] = {
            "low_confidence": low_confidence,
            "cpu_percent_mean": None,
            "cpu_percent_peak": None,
            "rss_mib_mean": None,
            "rss_mib_peak": None,
            "gpu_util_percent_mean_per_gpu": [],
            "gpu_util_percent_peak_per_gpu": [],
            "vram_mib_mean_per_gpu": [],
            "vram_mib_peak_per_gpu": [],
        }

        if resource_samples and items:
            cpu_vals: list[float] = []
            rss_vals: list[float] = []
            monos: list[tuple[float, float]] = []
            for x in items:
                try:
                    sm = float(x["start_monotonic"])
                    em = float(x["end_monotonic"])
                except (KeyError, TypeError, ValueError):
                    continue
                monos.append((sm, em))
                sub = _samples_in_window(resource_samples, sm, em)
                for s in sub:
                    if s.get("cpu_percent") is not None:
                        cpu_vals.append(float(s["cpu_percent"]))
                    if s.get("rss_mib") is not None:
                        rss_vals.append(float(s["rss_mib"]))
            if monos:
                u0 = min(a for a, _ in monos)
                u1 = max(b for _, b in monos)
                sub_union = _samples_in_window(resource_samples, u0, u1)
                gmean, gpeak = _per_gpu_stats(sub_union, "gpu_util_percent")
                res_block["gpu_util_percent_mean_per_gpu"] = gmean
                res_block["gpu_util_percent_peak_per_gpu"] = gpeak
                vmean, vpeak = _per_gpu_stats(sub_union, "vram_used_mib")
                res_block["vram_mib_mean_per_gpu"] = vmean
                res_block["vram_mib_peak_per_gpu"] = vpeak
            if cpu_vals:
                res_block["cpu_percent_mean"] = statistics.fmean(cpu_vals)
                res_block["cpu_percent_peak"] = max(cpu_vals)
            if rss_vals:
                res_block["rss_mib_mean"] = statistics.fmean(rss_vals)
                res_block["rss_mib_peak"] = max(rss_vals)

        pps = (pages_total / total) if total > 0 and pages_total else None
        spp = (total / pages_total) if pages_total > 0 else None
        summary["stages"][stage] = {
            "count": len(items),
            "total_seconds": total,
            "mean_seconds": statistics.fmean(durations) if durations else 0.0,
            "p50_seconds": percentile(durations, 0.50) if durations else 0.0,
            "p95_seconds": percentile(durations, 0.95) if durations else 0.0,
            "p99_seconds": percentile(durations, 0.99) if durations else 0.0,
            "max_seconds": max(durations) if durations else 0.0,
            "pages_total": pages_total,
            "seconds_per_page": spp,
            "pages_per_second": pps,
            "documents_total": doc_n,
            **res_block,
        }

    overview: dict[str, Any] = {
        "trace_pages_total": _trace_pages_total(spans),
        "union_monotonic_seconds": None,
    }
    bounds = _span_union_bounds(spans)
    if bounds and resource_samples:
        u0, u1 = bounds
        overview["union_monotonic_seconds"] = u1 - u0
        overview.update(_resource_block_union(resource_samples, u0, u1, sample_interval))
    elif bounds:
        u0, u1 = bounds
        overview["union_monotonic_seconds"] = u1 - u0
        overview.update(_resource_block_new_empty())
        overview["low_confidence"] = (u1 - u0) < 2 * sample_interval
    else:
        overview.update(_resource_block_new_empty())
        overview["low_confidence"] = True

    summary["pipeline_overview"] = overview
    return summary


def write_report_md(
    path: Path,
    *,
    run_config: dict[str, Any],
    stage_summary: dict[str, Any],
    sample_rows: int,
    documents: list[dict[str, Any]] | None = None,
) -> None:
    lines: list[str] = [
        "# MinerU stage benchmark report",
        "",
        "## Configuration",
        "",
        "| Key | Value |",
        "|---|---|",
    ]
    rc = run_config.get("cli_args", {})
    for k, v in sorted(rc.items(), key=lambda x: x[0]):
        lines.append(f"| {k} | `{v}` |")
    lines.extend(
        [
            "",
            "## Environment snapshot",
            "",
            f"- Runner: `{run_config.get('runner_version')}`",
            f"- MinerU revision: `{run_config.get('mineru_git_revision')}`",
            f"- Python: `{run_config.get('python_version')}`",
            f"- torch: `{run_config.get('torch_version')}`",
            f"- Resource samples: {sample_rows}",
            "",
            "## Per-stage latency",
            "",
            "| Stage | Mô tả | Count | Total s | Mean s | P95 s | s/page | Pages/s |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    stages = stage_summary.get("stages", {})
    ordered = sorted(stages.items(), key=lambda kv: stage_report_sort_key(kv[0]))
    doc_wall = summarize_document_wall_stats(documents or [])
    po = stage_summary.get("pipeline_overview") or {}
    for name, st in ordered:
        pps = st.get("pages_per_second")
        spp = st.get("seconds_per_page")
        desc = _md_cell(stage_description_vi(name))
        lines.append(
            f"| `{name}` | {desc} | {st['count']} | {_fmt2(st['total_seconds'])} | "
            f"{_fmt2(st['mean_seconds'])} | {_fmt2(st['p95_seconds'])} | {_fmt2(spp)} | {_fmt2(pps)} |"
        )
    pd_total = int(doc_wall.get("documents_total") or 0)
    pd_ok = int(doc_wall.get("documents_ok") or 0)
    count_cell = _md_cell(f"{pd_ok}/{pd_total} tài liệu OK")
    pipe_latency_desc = _md_cell(
        "Wall-clock từ lúc gọi parse đến xong từng tài liệu (chỉ bản thành công). "
        "Không cộng các stage (span lồng nhau)."
    )
    lines.append(
        f"| **Toàn pipeline** | {pipe_latency_desc} | {count_cell} | "
        f"{_fmt2(doc_wall.get('wall_seconds_sum_ok'))} | {_fmt2(doc_wall.get('wall_seconds_mean_ok'))} | "
        f"{_fmt2(doc_wall.get('wall_seconds_p95_ok'))} | {_fmt2(doc_wall.get('seconds_per_page_ok'))} | "
        f"{_fmt2(doc_wall.get('pages_per_second_ok'))} |"
    )
    un = stage_summary.get("unexpected_stages") or []
    lines.extend(["", "## Unexpected stages", "", ", ".join(f"`{x}`" for x in un) or "_None_", ""])
    lines.extend(
        [
            "## Per-stage resources",
            "",
            "| Stage | Mô tả | CPU mean% | RSS mean MiB | VRAM mean MiB | GPU util mean% | Low confidence |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for name, st in ordered:
        lc = "yes" if st.get("low_confidence") else "no"
        desc = _md_cell(stage_description_vi(name))
        vram_cell = _md_cell(_fmt_per_gpu_means(st.get("vram_mib_mean_per_gpu")))
        util_cell = _md_cell(_fmt_per_gpu_means(st.get("gpu_util_percent_mean_per_gpu")))
        lines.append(
            f"| `{name}` | {desc} | {_fmt2(st.get('cpu_percent_mean'))} | "
            f"{_fmt2(st.get('rss_mib_mean'))} | {vram_cell} | {util_cell} | {lc} |"
        )
    pipe_res_desc = _md_cell(
        "Tài nguyên trên khoảng thời gian toàn trace (min start → max end mọi span)."
    )
    lc_all = "yes" if po.get("low_confidence") else "no"
    vram_all = _md_cell(_fmt_per_gpu_means(po.get("vram_mib_mean_per_gpu")))
    util_all = _md_cell(_fmt_per_gpu_means(po.get("gpu_util_percent_mean_per_gpu")))
    lines.append(
        f"| **Toàn pipeline** | {pipe_res_desc} | {_fmt2(po.get('cpu_percent_mean'))} | "
        f"{_fmt2(po.get('rss_mib_mean'))} | {vram_all} | {util_all} | {lc_all} |"
    )
    lines.extend(
        [
            "",
            "## Notes & caveats",
            "",
            "- **Toàn pipeline** (latency): wall-clock theo `document_summary` (tổng/mean/P95 trên tài liệu OK); **s/page** = tổng wall ÷ tổng `page_count` các tài liệu OK.",
            "- **Toàn pipeline** (resources): trung bình mẫu trong khoảng union mọi span (`pipeline_overview` trong JSON).",
            "- Spans nest; child durations are included inside parent wall intervals.",
            "- **s/page** = `total_seconds ÷ pages_total` cho stage (tổng số trang gắn span stage, có thể trùng giữa các stage khác nhau).",
            "- **VRAM** / **GPU util** lấy qua NVML (`pynvml`): trung bình trên các mẫu trong **hợp** của mọi khoảng thời gian span của stage đó; nhiều GPU thì hiển thị `0:…; 1:…`.",
            "- Nếu không có GPU / NVML: các cột VRAM và GPU util là `n/a` (xem log cảnh báo khi chạy).",
            "- Compare `--no-trace` vs traced for overhead (README).",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
