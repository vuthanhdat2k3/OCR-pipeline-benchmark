#!/usr/bin/env python3
"""Đọc các thư mục bench_* và sinh COMPARISON_ALL_DATASETS.md + COMPARISON_ALL_DATASETS.html."""
from __future__ import annotations

import html
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# Script lives in mineru-stages/scripts → package root is parent
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from mineru_stage_bench.stages import STAGE_DESCRIPTION_VI, STAGE_DISPLAY_ORDER

DIR_RE = re.compile(
    r"^bench_(pipeline|hybrid-auto-engine|vlm-auto-engine)_(.+)_(\d{8}_\d{6})$"
)

DATASET_TITLES = {
    "doclaynet20": "DocLayNet (`doclaynet_pdf/manifest_20.jsonl`)",
    "omnidocbench20": "OmniDocBench (`omnidocbench_official_20/manifest_20.jsonl`), 20 mẫu",
    "publaynet20": "PubLayNet (`publaynet_20/manifest.jsonl`), 20 mẫu",
    "vi_legal_pdf20": "Văn bản pháp lý VN (`vietnamese_legal_documents/manifest_pdf_20.jsonl`), 20 file / nhiều trang",
}

DATASET_ORDER = ("doclaynet20", "omnidocbench20", "publaynet20", "vi_legal_pdf20")
BACKEND_ORDER = ("pipeline", "hybrid-auto-engine", "vlm-auto-engine")
BACKEND_SHORT = {
    "pipeline": "pipeline",
    "hybrid-auto-engine": "hybrid-auto",
    "vlm-auto-engine": "vlm-auto",
}


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().split("|") if c.strip()]


def parse_report_md(p: Path) -> dict:
    text = p.read_text(encoding="utf-8")
    lat = res = None
    for line in text.splitlines():
        if line.startswith("| **Toàn pipeline** |"):
            if "Wall-clock" in line or "parse đến xong" in line:
                lat = line
            elif "Tài nguyên" in line or "min start" in line:
                res = line
    out: dict = {}
    if lat:
        c = _cells(lat)
        out["latency"] = {
            "docs": c[2].replace("`", ""),
            "total_s": c[3].replace("`", ""),
            "mean_s": c[4].replace("`", ""),
            "p95_s": c[5].replace("`", ""),
            "s_per_page": c[6].replace("`", ""),
            "pages_per_s": c[7].replace("`", ""),
        }
    if res:
        c = _cells(res)
        out["resources"] = {
            "cpu_pct": c[2].replace("`", ""),
            "rss_mib": c[3].replace("`", ""),
            "vram_mib": c[4].replace("`", ""),
            "gpu_util_pct": c[5].replace("`", ""),
        }
    if (p.parent / "run_config.json").is_file():
        rc = json.loads((p.parent / "run_config.json").read_text(encoding="utf-8"))
        cli = rc.get("cli_args") or {}
        out["manifest"] = str(cli.get("manifest") or "")
        out["dataset_label"] = str(cli.get("dataset_label") or "")
    return out


def sum_pages_ok(run_dir: Path) -> int | None:
    dp = run_dir / "document_summary.json"
    if not dp.is_file():
        return None
    docs = json.loads(dp.read_text(encoding="utf-8")).get("documents", [])
    return sum(int(x.get("page_count") or 0) for x in docs if x.get("success"))


def f2(x: object) -> str:
    if x is None:
        return "—"
    try:
        return f"{float(x):.2f}"
    except (TypeError, ValueError):
        return str(x)


def _vram_cell(st: dict) -> str:
    arr = st.get("vram_mib_mean_per_gpu") or []
    vals = [float(x) for x in arr if x is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f2(vals[0])
    return "; ".join(f"{i}:{f2(v)}" for i, v in enumerate(vals))


def _gpu_util_cell(st: dict) -> str:
    arr = st.get("gpu_util_percent_mean_per_gpu") or []
    vals = [float(x) for x in arr if x is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f2(vals[0])
    return "; ".join(f"{i}:{f2(v)}" for i, v in enumerate(vals))


def _stage_cell_md_throughput_res(st: dict) -> str:
    spp = st.get("seconds_per_page")
    spp_s = f2(spp) if spp is not None else "—"
    cpu, rss = st.get("cpu_percent_mean"), st.get("rss_mib_mean")
    cpu_s = f2(cpu) if cpu is not None else "—"
    rss_s = f2(rss) if rss is not None else "—"
    gu = _gpu_util_cell(st)
    gpu_md = f"{gu}%" if gu != "—" else "—"
    return (
        f"s/pg **{spp_s}** · CPU {cpu_s}% · RSS {rss_s} MiB · "
        f"VRAM {_vram_cell(st)} · GPU {gpu_md}"
    )


def collect_runs(output_root: Path) -> list[dict]:
    rows: list[dict] = []
    for report in sorted(output_root.glob("bench_*/report.md")):
        dname = report.parent.name
        m = DIR_RE.match(dname)
        if not m:
            continue
        be, ds, stamp = m.group(1), m.group(2), m.group(3)
        info = parse_report_md(report)
        docs = json.loads((report.parent / "document_summary.json").read_text(encoding="utf-8")).get(
            "documents", []
        )
        ok = sum(1 for x in docs if x.get("success"))
        ss_path = report.parent / "stage_summary.json"
        stage_summary = None
        if ss_path.is_file():
            stage_summary = json.loads(ss_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "backend": be,
                "dataset": ds,
                "stamp": stamp,
                "run_dir": report.parent,
                "report_rel": report.relative_to(output_root).as_posix(),
                **info,
                "n_docs": len(docs),
                "n_ok": ok,
                "pages_ok": sum_pages_ok(report.parent),
                "stage_summary": stage_summary,
            }
        )
    return rows


def build_stage_grid(runs: list[dict]) -> dict[str, dict[str, dict[str, dict]]]:
    """stage -> dataset -> backend -> stage block from JSON."""
    grid: dict[str, dict[str, dict[str, dict]]] = {}
    for r in runs:
        ss = r.get("stage_summary") or {}
        stages = ss.get("stages") or {}
        ds, be = r["dataset"], r["backend"]
        for st_name, st_data in stages.items():
            if st_name not in grid:
                grid[st_name] = {}
            if ds not in grid[st_name]:
                grid[st_name][ds] = {}
            grid[st_name][ds][be] = st_data
    return grid


# Gợi ý đánh giá định tính (luôn đưa vào sau block tự động).
STAGE_EVAL_HINTS: dict[str, str] = {
    "S1_pdf_rewrite": "Đây là bước chuẩn bị/ phân loại đầu vào; chi phí nhỏ so với S5/S6 nhưng **Count** khác backend nên dùng **Tổng s** khi so sánh.",
    "S3_pipeline_model_init": "Chi phí **một lần** khi khởi tạo pipeline cổ điển; chỉ xuất hiện trên backend `pipeline` trong matrix này.",
    "S3_hybrid_model_init": "Khởi tạo mô hình hybrid (pipeline phụ + VLM); có thể vắng trong `stage_summary` nếu singleton đã có model trước khi span đầu được ghi (kiểm tra `stage_trace.jsonl` nếu cần).",
    "S4_pdf_rasterize": "Chi phí render ảnh từ PDF; **vlm-auto** thường không có span S4 trong thiết lập hook hiện tại (rasterize có thể nằm ngoài symbol đã patch).",
    "S5_batch_image_analyze": "Trên **pipeline**, bọc toàn bộ batch layout/OCR; **hybrid** không dùng cùng vỏ span — so giá trị với hybrid cần xét tổng các S5.x + sidecar.",
    "S6_vlm_extract": "Điểm nóng VLM: so **Tổng s** giữa `hybrid-auto` và `vlm-auto` cho cùng dataset cho biết phần infer chính; không đồng nghĩa với chất lượng output.",
    "S7_hybrid_pipeline_sidecar": "Chi phí pipeline phụ chạy song song/kèm VLM; chỉ **hybrid** có stage này.",
    "S8_finalize": "Hậu xử lý middle JSON; thời gian thường nhỏ so với inference.",
    "S9_export_md": "I/O xuất artifact; khác nhau nhẹ giữa backend chủ yếu do kích thước output.",
}


def evaluate_stage(stage: str, grid: dict[str, dict[str, dict[str, dict]]]) -> list[str]:
    """Đánh giá ngắn theo từng dataset (tiếng Việt)."""
    per_ds = grid.get(stage) or {}
    lines: list[str] = []
    if not per_ds:
        return ["", "_Không có dữ liệu stage này trong các run._", ""]

    if stage == "S1_pdf_rewrite":
        lines.append(
            "- **S1:** `Count` = số **span**, không phải số file: hybrid thường 3×/doc, "
            "pipeline ~2×/doc, vlm-auto ~1×/doc — **không so trực tiếp Mean một span** giữa backend khi "
            "ý nghĩa Count khác; ưu tiên **Total s** (tổng CPU-time span) khi cùng dataset."
        )

    for ds in DATASET_ORDER:
        triple = per_ds.get(ds) or {}
        if not triple:
            continue
        parts: list[tuple[str, float]] = []
        for be in BACKEND_ORDER:
            st = triple.get(be)
            if not st:
                continue
            parts.append((be, float(st.get("total_seconds") or 0)))
        if len(parts) < 1:
            continue
        parts.sort(key=lambda x: x[1])
        fast = parts[0]
        slow = parts[-1]
        title = DATASET_TITLES.get(ds, ds)
        if len(parts) == 1:
            lines.append(
                f"- **{title}:** chỉ có dữ liệu `{parts[0][0]}` "
                f"(Σ span ≈ {f2(parts[0][1])}s)."
            )
        else:
            lines.append(
                f"- **{title}:** tích lũy span **nhỏ nhất** `{fast[0]}` ({f2(fast[1])}s), "
                f"**lớn nhất** `{slow[0]}` ({f2(slow[1])}s)."
            )
        # nổi bật hybrid sidecar + VLM
        if stage == "S6_vlm_extract" and len(parts) > 1:
            vlm_t = next((v for be, v in parts if be == "vlm-auto-engine"), None)
            hyb_t = next((v for be, v in parts if be == "hybrid-auto-engine"), None)
            if vlm_t is not None and hyb_t is not None and hyb_t > 0:
                pct = (vlm_t - hyb_t) / hyb_t * 100
                lines.append(
                    f"  - So VLM-only vs hybrid (cùng dataset): Σ S6 "
                    f"`vlm-auto` {f2(vlm_t)}s vs `hybrid` {f2(hyb_t)}s "
                    f"({'+' if pct > 0 else ''}{f2(pct)}% so với hybrid)."
                )

    if STAGE_EVAL_HINTS.get(stage):
        lines.append(f"- *Ý nghĩa:* {STAGE_EVAL_HINTS[stage]}")

    return lines if lines else ["", "_Không đủ cột backend để so sánh._", ""]


def _stage_phase(stage_id: str) -> str:
    m = re.match(r"^(S\d+)_", stage_id)
    return m.group(1) if m else "S?"


PHASE_LABELS_VI: dict[str, str] = {
    "S0": "Ingest & chuẩn hóa đầu vào",
    "S1": "PDF rewrite / auto txt vs OCR",
    "S2": "Office (docx, pptx, xlsx)",
    "S3": "Khởi tạo model",
    "S4": "Rasterize PDF → ảnh",
    "S5": "Pipeline: layout, OCR, bảng, batch",
    "S6": "VLM inference",
    "S7": "Hybrid: sidecar & OCR chi tiết",
    "S8": "Finalize middle JSON",
    "S9": "Export artifacts",
    "S10": "Dọn bộ nhớ / VRAM",
}


def _md_inline_to_html(s: str) -> str:
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", s)
    out: list[str] = []
    for p in parts:
        if p.startswith("**") and p.endswith("**") and len(p) >= 4:
            out.append("<strong>" + html.escape(p[2:-2]) + "</strong>")
        elif len(p) >= 2 and p.startswith("`") and p.endswith("`"):
            out.append("<code>" + html.escape(p[1:-1]) + "</code>")
        else:
            out.append(html.escape(p))
    return "".join(out)


def _eval_lines_to_html(lines: list[str]) -> str:
    items: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("- "):
            inner = line[2:].strip()
            if inner.startswith("*") and inner.endswith("*") and " " not in inner[:3]:
                # italic hint line like *Ý nghĩa:*
                items.append(f"<li class='eval-hint'>{_md_inline_to_html(inner)}</li>")
            else:
                items.append(f"<li>{_md_inline_to_html(inner)}</li>")
        elif line.startswith("_") and line.endswith("_") and len(line) > 2:
            items.append(f"<li class='muted'>{html.escape(line[1:-1])}</li>")
        else:
            items.append(f"<li>{_md_inline_to_html(line)}</li>")
    if not items:
        return "<p class='muted'>Không có đánh giá tự động.</p>"
    return "<ul class='eval-list'>" + "".join(items) + "</ul>"


def _metric_cell_html(st: dict | None) -> str:
    if not st:
        return "<td class='empty'>—</td>"
    spp = st.get("seconds_per_page")
    spp_s = f2(spp) if spp is not None else "—"
    cpu, rss = st.get("cpu_percent_mean"), st.get("rss_mib_mean")
    cpu_s = html.escape(f2(cpu) if cpu is not None else "—")
    rss_s = html.escape(f2(rss) if rss is not None else "—")
    vr = html.escape(_vram_cell(st))
    gu_raw = _gpu_util_cell(st)
    gu_disp = html.escape(f"{gu_raw}%") if gu_raw != "—" else "—"
    inner = (
        f"<div class='metric-compact'>"
        f"<div class='thr' title='Tổng thời gian span ÷ pages_total gắn stage'>"
        f"<strong>{html.escape(spp_s)}</strong> <span class='unit'>s/page</span>"
        f"</div>"
        f"<div class='res-line' title='Trung bình trong cửa sổ span (resource samples)'>"
        f"<span>CPU {cpu_s}%</span> · <span>RSS {rss_s} MiB</span> · "
        f"<span>VRAM {vr}</span> · <span>GPU {gu_disp}</span>"
        f"</div></div>"
    )
    return f"<td>{inner}</td>"


def _dataset_bars_html(ds: str, triple: dict[str, dict]) -> str:
    """Thanh so sánh s/page theo backend — cùng dataset (cao hơn = chậm hơn)."""
    vals: list[tuple[str, float, str]] = []
    for be in BACKEND_ORDER:
        st = triple.get(be)
        if not st:
            continue
        spp = st.get("seconds_per_page")
        if spp is None:
            continue
        vals.append((be, float(spp), BACKEND_SHORT.get(be, be)))
    if len(vals) < 2:
        return ""
    mx = max(v[1] for v in vals) or 1e-9
    bars = []
    for be, t, short in vals:
        pct = min(100.0, (t / mx) * 100.0)
        cls = (
            "bar-pipeline"
            if be == "pipeline"
            else ("bar-hybrid" if be == "hybrid-auto-engine" else "bar-vlm")
        )
        bars.append(
            f"<div class='bar-row'><span class='bar-label'>{html.escape(short)}</span>"
            f"<div class='bar-track'><div class='bar-fill {cls}' style='width:{pct:.1f}%'></div></div>"
            f"<span class='bar-val'>{html.escape(f2(t))} s/pg</span></div>"
        )
    title = DATASET_TITLES.get(ds, ds).split("(")[0].strip()
    return (
        f"<div class='bars-wrap'><div class='bars-title'>{html.escape(title)} — so s/page</div>"
        + "".join(bars)
        + "</div>"
    )


def render_html(
    runs: list[dict],
    grid: dict[str, dict[str, dict[str, dict]]],
    output_path: Path,
) -> None:
    by_ds: dict[str, list[dict]] = {}
    for r in runs:
        by_ds.setdefault(r["dataset"], []).append(r)

    seen_any = {s for s in grid}
    stages_in_order = [s for s in STAGE_DISPLAY_ORDER if s in seen_any]

    phases_present: list[str] = []
    cur = None
    for s in stages_in_order:
        ph = _stage_phase(s)
        if ph != cur:
            phases_present.append(ph)
            cur = ph
    phase_links = []
    for ph in phases_present:
        label = PHASE_LABELS_VI.get(ph, ph)
        phase_links.append(
            f'<a class="phase-pill" href="#phase-{html.escape(ph, quote=True)}">{html.escape(ph)}'
            f'<span class="phase-pill-sub">{html.escape(label)}</span></a>'
        )

    # Run stamps
    stamp_rows = []
    for ds in DATASET_ORDER:
        if ds not in by_ds:
            continue
        stamps = sorted({r["stamp"] for r in by_ds[ds]})
        stamp_rows.append(
            f"<tr><td><code>{html.escape(ds)}</code></td>"
            f"<td><code>{html.escape('`, `'.join(stamps))}</code></td></tr>"
        )

    # E2E table
    e2e_rows: list[str] = []
    for ds in DATASET_ORDER:
        if ds not in by_ds:
            continue
        title = DATASET_TITLES.get(ds, ds)
        for r in sorted(by_ds[ds], key=lambda x: x["backend"]):
            lat = r.get("latency") or {}
            e2e_rows.append(
                "<tr>"
                f"<td>{html.escape(title)}</td>"
                f"<td><code>{html.escape(r['backend'])}</code></td>"
                f"<td class='num'>{r['n_ok']}/{r['n_docs']}</td>"
                f"<td class='num'>{html.escape(str(r.get('pages_ok') or 'n/a'))}</td>"
                f"<td class='num'>{html.escape(str(lat.get('total_s', 'n/a')))}</td>"
                f"<td class='num'>{html.escape(str(lat.get('mean_s', 'n/a')))}</td>"
                f"<td class='num'>{html.escape(str(lat.get('s_per_page', 'n/a')))}</td>"
                f"<td><a href={html.escape(r['report_rel'], quote=True)}>report.md</a></td>"
                "</tr>"
            )

    res_rows: list[str] = []
    for ds in DATASET_ORDER:
        if ds not in by_ds:
            continue
        title = DATASET_TITLES.get(ds, ds)
        for r in sorted(by_ds[ds], key=lambda x: x["backend"]):
            res = r.get("resources") or {}
            res_rows.append(
                "<tr>"
                f"<td>{html.escape(title)}</td>"
                f"<td><code>{html.escape(r['backend'])}</code></td>"
                f"<td class='num'>{html.escape(str(res.get('cpu_pct', 'n/a')))}</td>"
                f"<td class='num'>{html.escape(str(res.get('rss_mib', 'n/a')))}</td>"
                f"<td class='num'>{html.escape(str(res.get('vram_mib', 'n/a')))}</td>"
                f"<td class='num'>{html.escape(str(res.get('gpu_util_pct', 'n/a')))}</td>"
                "</tr>"
            )

    stage_blocks: list[str] = []
    prev_phase: str | None = None
    for stage in stages_in_order:
        ph = _stage_phase(stage)
        if ph != prev_phase:
            plabel = PHASE_LABELS_VI.get(ph, "")
            stage_blocks.append(
                f'<section class="phase-anchor" id="phase-{html.escape(ph, quote=True)}">'
                f'<h2 class="phase-h2"><span class="phase-tag">{html.escape(ph)}</span> {html.escape(plabel)}</h2>'
                "</section>"
            )
            prev_phase = ph

        desc = STAGE_DESCRIPTION_VI.get(stage, "Chưa có mô tả taxonomy.")
        per_ds = grid[stage]
        eval_html = _eval_lines_to_html(evaluate_stage(stage, grid))

        table_rows = []
        for ds in DATASET_ORDER:
            triple = per_ds.get(ds) or {}
            title_short = DATASET_TITLES.get(ds, ds).split("(")[0].strip()
            tds = "".join(_metric_cell_html(triple.get(be)) for be in BACKEND_ORDER)
            table_rows.append(f"<tr><th scope='row'>{html.escape(title_short)}</th>{tds}</tr>")

        bars_block = "".join(_dataset_bars_html(ds, per_ds.get(ds) or {}) for ds in DATASET_ORDER)

        stage_blocks.append(
            f'<article class="stage-card" id="{html.escape(stage, quote=True)}" '
            f'title="{html.escape(desc, quote=True)}">'
            '<div class="stage-card-inner">'
            f'<header class="stage-hd"><span class="stage-id">{html.escape(stage)}</span></header>'
            '<div class="metrics-eval-wrap">'
            '<div class="table-bars">'
            "<table class='metric-table'>"
            "<thead><tr><th>Dataset</th>"
            "<th><span class='th-pipeline'>pipeline</span></th>"
            "<th><span class='th-hybrid'>hybrid-auto</span></th>"
            "<th><span class='th-vlm'>vlm-auto</span></th>"
            "</tr></thead><tbody>"
            + "".join(table_rows)
            + "</tbody></table>"
            f'<div class="bars-col">{bars_block}</div>'
            "</div>"
            '<aside class="eval-aside"><h4>Đánh giá</h4>'
            f"{eval_html}"
            "</aside>"
            "</div></div></article>"
        )

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Benchmark — so sánh theo stage</title>
<style>
:root {{
  --bg: #0f1419;
  --surface: #1a2332;
  --border: #2d3a4d;
  --text: #e7ecf3;
  --muted: #8b9cb3;
  --pipeline: #38bdf8;
  --hybrid: #a78bfa;
  --vlm: #34d399;
  --accent: #f472b6;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: "Segoe UI", system-ui, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
  font-size: 15px;
}}
a {{ color: var(--pipeline); }}
.wrap {{ max-width: 1280px; margin: 0 auto; padding: 1.25rem 1.5rem 3rem; }}
header.page-hd {{ margin-bottom: 1.5rem; }}
header.page-hd h1 {{ font-size: 1.35rem; font-weight: 650; margin: 0 0 .35rem; }}
header.page-hd .sub {{ color: var(--muted); font-size: .9rem; }}
.legend {{
  display: flex; flex-wrap: wrap; gap: .75rem 1.25rem;
  margin: 1rem 0 1.5rem; padding: .75rem 1rem;
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
}}
.legend span {{ display: inline-flex; align-items: center; gap: .4rem; font-size: .85rem; }}
.dot {{ width: 10px; height: 10px; border-radius: 50%; }}
.dot-pipeline {{ background: var(--pipeline); }}
.dot-hybrid {{ background: var(--hybrid); }}
.dot-vlm {{ background: var(--vlm); }}

.flow-overview {{
  display: flex; flex-wrap: wrap; gap: .5rem;
  align-items: stretch; margin-bottom: 2rem;
  padding: 1rem; background: linear-gradient(165deg, #1e293b 0%, var(--surface) 100%);
  border: 1px solid var(--border); border-radius: 12px;
}}
.flow-overview h2 {{ width: 100%; margin: 0 0 .75rem; font-size: .95rem; color: var(--muted); font-weight: 600; }}
.phase-pill {{
  display: flex; flex-direction: column; align-items: flex-start;
  padding: .45rem .75rem; border-radius: 8px;
  background: rgba(56, 189, 248, .12); border: 1px solid var(--border);
  color: var(--text); text-decoration: none; font-size: .8rem;
  max-width: 140px; transition: background .15s, border-color .15s;
}}
.phase-pill:hover {{ background: rgba(244, 114, 182, .15); border-color: var(--accent); }}
.phase-pill-sub {{ color: var(--muted); font-size: .68rem; margin-top: .2rem; line-height: 1.25; }}

.panel {{ margin-bottom: 2rem; }}
.panel h3 {{ font-size: 1rem; margin: 0 0 .75rem; }}
.data-table {{ width: 100%; border-collapse: collapse; font-size: .82rem; }}
.data-table th, .data-table td {{ border: 1px solid var(--border); padding: .45rem .55rem; text-align: left; }}
.data-table th {{ background: #243044; color: var(--muted); font-weight: 600; }}
.data-table .num {{ text-align: right; font-variant-numeric: tabular-nums; }}

.phase-anchor {{ scroll-margin-top: 12px; }}
.phase-h2 {{
  font-size: 1rem; margin: 2rem 0 .75rem; padding-bottom: .5rem;
  border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: .65rem;
}}
.phase-tag {{
  font-family: ui-monospace, monospace; font-size: .85rem;
  background: rgba(167, 139, 250, .2); color: var(--hybrid); padding: .2rem .45rem; border-radius: 6px;
}}

.stage-card {{
  position: relative;
  margin-bottom: 1rem; margin-left: 0;
  border: 1px solid var(--border); border-radius: 12px;
  background: var(--surface);
  overflow: hidden;
}}
.stage-card::before {{
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: linear-gradient(180deg, var(--pipeline), var(--hybrid), var(--vlm));
}}
.stage-card-inner {{ padding: 1rem 1rem 1rem 1.15rem; margin-left: 4px; }}
.stage-hd {{ margin-bottom: .35rem; }}
.stage-id {{
  font-family: ui-monospace, monospace; font-size: .88rem;
  color: var(--accent); font-weight: 600;
}}

.metrics-eval-wrap {{
  display: grid;
  grid-template-columns: 1fr minmax(240px, 320px);
  gap: 1rem;
}}
@media (max-width: 960px) {{
  .metrics-eval-wrap {{ grid-template-columns: 1fr; }}
}}

.table-bars {{ min-width: 0; }}
.metric-table {{ width: 100%; border-collapse: collapse; font-size: .78rem; }}
.metric-table th, .metric-table td {{
  border: 1px solid var(--border); padding: .4rem .45rem; vertical-align: top;
}}
.metric-table th {{ background: #243044; text-align: left; }}
.metric-table th.scope-row {{ width: 120px; }}
.th-pipeline {{ color: var(--pipeline); }}
.th-hybrid {{ color: var(--hybrid); }}
.th-vlm {{ color: var(--vlm); }}
.metric-compact {{ font-size: .78rem; line-height: 1.35; }}
.metric-compact .thr {{ margin-bottom: .25rem; }}
.metric-compact .thr strong {{ font-size: .95rem; color: var(--text); }}
.metric-compact .unit {{ color: var(--muted); font-weight: 400; margin-left: .15rem; }}
.res-line {{ color: var(--muted); font-size: .72rem; word-break: break-word; }}
td.empty {{ color: var(--muted); text-align: center; }}

.bars-col {{ display: flex; flex-direction: column; gap: .75rem; }}
.bars-wrap {{
  background: rgba(0,0,0,.2); border-radius: 8px; padding: .5rem .65rem; font-size: .72rem;
}}
.bars-title {{ color: var(--muted); margin-bottom: .35rem; font-weight: 600; }}
.bar-row {{
  display: grid; grid-template-columns: 72px 1fr 52px; align-items: center; gap: .35rem;
  margin-bottom: .2rem;
}}
.bar-label {{ color: var(--muted); }}
.bar-track {{ height: 8px; background: rgba(255,255,255,.08); border-radius: 4px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 4px; min-width: 2px; }}
.bar-pipeline {{ background: var(--pipeline); }}
.bar-hybrid {{ background: var(--hybrid); }}
.bar-vlm {{ background: var(--vlm); }}
.bar-val {{ text-align: right; font-variant-numeric: tabular-nums; color: var(--text); }}

.eval-aside {{
  background: rgba(0,0,0,.18); border: 1px solid var(--border); border-radius: 10px;
  padding: .75rem .85rem; font-size: .82rem; align-self: start;
}}
.eval-aside h4 {{
  margin: 0 0 .5rem; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em;
  color: var(--accent);
}}
.eval-list {{ margin: 0; padding-left: 1.1rem; }}
.eval-list li {{ margin-bottom: .35rem; }}
.eval-list li.muted {{ color: var(--muted); list-style-type: circle; }}
.eval-hint {{ color: #93c5fd; }}
.muted {{ color: var(--muted); }}
code {{ background: rgba(255,255,255,.08); padding: .1rem .3rem; border-radius: 4px; font-size: .85em; }}
</style>
</head>
<body>
<div class="wrap">
<header class="page-hd">
<h1>So sánh benchmark — luồng pipeline theo stage</h1>
<p class="sub">Nguồn: <code>bench_*/report.md</code> + <code>stage_summary.json</code> · Mỗi ô stage: <strong>s/page</strong> và <strong>tài nguyên</strong> (CPU%, RSS, VRAM, GPU% trung bình trong cửa sổ span).
Sinh {html.escape(generated)}.</p>
</header>

<div class="legend">
<span><i class="dot dot-pipeline"></i> pipeline</span>
<span><i class="dot dot-hybrid"></i> hybrid-auto-engine</span>
<span><i class="dot dot-vlm"></i> vlm-auto-engine</span>
</div>

<section class="panel flow-wrap">
<div class="flow-overview">
<h2>Luồng tổng quan (S0 → S10) — bấm để nhảy giai đoạn</h2>
{"".join(phase_links)}
</div>
</section>

<section class="panel">
<h3>Run ID (stamp)</h3>
<table class="data-table"><thead><tr><th>Dataset</th><th>Stamp</th></tr></thead><tbody>
{"".join(stamp_rows)}
</tbody></table>
</section>

<section class="panel">
<h3>End-to-end (wall-clock)</h3>
<table class="data-table"><thead><tr><th>Dataset</th><th>Backend</th><th>OK docs</th><th>Σ trang</th>
<th>Tổng s</th><th>Mean s/doc</th><th>s/page</th><th>report</th></tr></thead><tbody>
{"".join(e2e_rows)}
</tbody></table>
</section>

<section class="panel">
<h3>Tài nguyên toàn trace</h3>
<table class="data-table"><thead><tr><th>Dataset</th><th>Backend</th><th>CPU%</th><th>RSS MiB</th><th>VRAM MiB</th><th>GPU%</th></tr></thead><tbody>
{"".join(res_rows)}
</tbody></table>
</section>

<section class="panel">
<h3>Chi tiết từng stage (thứ tự luồng)</h3>
<p class="muted" style="font-size:.85rem">Tổng các stage không bằng wall-clock (span lồng nhau). Thanh ngang = so s/page trong cùng dataset (càng dài càng chậm). Hover tên stage để xem mô tả taxonomy.</p>
{"".join(stage_blocks)}
</section>

<footer class="muted" style="margin-top:2rem;font-size:.8rem">
Regenerate: <code>cd benchmarks/mineru-stages && python3 scripts/aggregate_stage_benchmark_reports.py</code>
</footer>
</div>
</body>
</html>"""

    output_path.write_text(doc, encoding="utf-8")


def render_summary_tables(rows: list[dict], lines: list[str]) -> None:
    by_ds: dict[str, list[dict]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    lines.extend(
        [
            "## Tóm tắt end-to-end (wall-clock, hàng *Toàn pipeline*)",
            "",
            "| Dataset | Backend | Tài liệu OK | Σ trang | Tổng wall (s) | Mean (s/doc) | P95 (s/doc) | s/page | Pages/s | report |",
            "|---|---|:-:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for ds in DATASET_ORDER:
        if ds not in by_ds:
            continue
        title = DATASET_TITLES.get(ds, ds)
        for r in sorted(by_ds[ds], key=lambda x: x["backend"]):
            lat = r.get("latency") or {}
            lines.append(
                f"| {title} | `{r['backend']}` | {r['n_ok']}/{r['n_docs']} | "
                f"{r.get('pages_ok') or 'n/a'} | {lat.get('total_s', 'n/a')} | "
                f"{lat.get('mean_s', 'n/a')} | {lat.get('p95_s', 'n/a')} | "
                f"{lat.get('s_per_page', 'n/a')} | {lat.get('pages_per_s', 'n/a')} | "
                f"[link]({r['report_rel']}) |"
            )

    lines.extend(
        [
            "",
            "## Tài nguyên toàn trace (hàng *Toàn pipeline* trong report)",
            "",
            "| Dataset | Backend | CPU mean% | RSS mean MiB | VRAM mean MiB | GPU util mean% |",
            "|---|---| ---:|---:|---:|---:|",
        ]
    )
    for ds in DATASET_ORDER:
        if ds not in by_ds:
            continue
        title = DATASET_TITLES.get(ds, ds)
        for r in sorted(by_ds[ds], key=lambda x: x["backend"]):
            res = r.get("resources") or {}
            lines.append(
                f"| {title} | `{r['backend']}` | {res.get('cpu_pct', 'n/a')} | "
                f"{res.get('rss_mib', 'n/a')} | {res.get('vram_mib', 'n/a')} | "
                f"{res.get('gpu_util_pct', 'n/a')} |"
            )


def render_stage_sections(grid: dict[str, dict[str, dict[str, dict]]], lines: list[str]) -> None:
    lines.extend(
        [
            "",
            "---",
            "",
            "## Theo từng stage (thứ tự luồng S0→S10)",
            "",
            "Mỗi ô: **s/page** (tổng s span ÷ `pages_total`) · **CPU/RSS/VRAM/GPU** (trung bình trong cửa sổ span).",
            "",
            "**Lưu ý:** span **lồng nhau**; tổng các stage **không** bằng wall-clock end-to-end. "
            "`pages_total` có thể khác Σ trang toàn bài nếu stage không chạy mọi trang. Đánh giá tự động vẫn dựa trên **tổng s** span theo backend.",
            "",
        ]
    )

    seen_any = {s for s in grid}
    for stage in STAGE_DISPLAY_ORDER:
        if stage not in seen_any:
            continue
        desc = STAGE_DESCRIPTION_VI.get(stage, "_Chưa có mô tả taxonomy._")
        lines.extend(
            [
                f"### `{stage}`",
                "",
                f"*{desc}*",
                "",
                "| Dataset | pipeline | hybrid-auto-engine | vlm-auto-engine |",
                "|---|---| ---| ---|",
            ]
        )
        per_ds = grid[stage]
        for ds in DATASET_ORDER:
            triple = per_ds.get(ds) or {}
            title_short = DATASET_TITLES.get(ds, ds).split("(")[0].strip()
            cells: list[str] = []
            for be in BACKEND_ORDER:
                st = triple.get(be)
                if not st:
                    cells.append("—")
                    continue
                cells.append(_stage_cell_md_throughput_res(st))
            lines.append(f"| {title_short} | {cells[0]} | {cells[1]} | {cells[2]} |")

        lines.extend(["", "**Đánh giá (tự động, theo tổng thời gian span / dataset):**", ""])
        lines.extend(evaluate_stage(stage, grid))
        lines.append("")

    # Stages không nằm trong STAGE_DISPLAY_ORDER (hiếm)
    extra = sorted(seen_any - set(STAGE_DISPLAY_ORDER))
    if extra:
        lines.extend(["### Stage ngoài taxonomy mặc định", "", f"`{', '.join(extra)}`", ""])


def render_md(
    runs: list[dict],
    output_path: Path,
    grid: dict[str, dict[str, dict[str, dict]]] | None = None,
) -> None:
    by_ds: dict[str, list[dict]] = {}
    for r in runs:
        by_ds.setdefault(r["dataset"], []).append(r)

    lines = [
        "# So sánh benchmark — 4 dataset × 3 backend (đầy đủ theo stage)",
        "",
        "Nguồn: `output/bench_*/report.md` + `stage_summary.json`. Cấu hình run: trace bật, `method=auto`, `lang=en`.",
        "",
        "## Run ID (stamp thư mục)",
        "",
        "| Dataset | Stamp |",
        "|---|---|",
    ]
    for ds in DATASET_ORDER:
        if ds not in by_ds:
            continue
        stamps = sorted({r["stamp"] for r in by_ds[ds]})
        lines.append(f"| `{ds}` | `{'`, `'.join(stamps)}` |")

    lines.append("")

    render_summary_tables(runs, lines)

    if grid is None:
        grid = build_stage_grid(runs)
    render_stage_sections(grid, lines)

    lines.extend(
        [
            "---",
            "",
            "## Ghi chú chung",
            "",
            "- Regenerate: `cd benchmarks/mineru-stages && python3 scripts/aggregate_stage_benchmark_reports.py` → `COMPARISON_ALL_DATASETS.md` + `COMPARISON_ALL_DATASETS.html`",
            "- **S5_batch** chỉ xuất hiện rõ trên backend pure `pipeline` (vỏ batch); hybrid tách nhiều atomic S5.x.",
            "- **S4** có thể vắng trên report `vlm-auto` vì hook rasterize gắn `pipeline`/`hybrid` `load_images_from_pdf_doc`.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    out_dir = _PKG_ROOT / "output"
    runs = collect_runs(out_dir)
    if not runs:
        print("No bench_*/report.md found", file=sys.stderr)
        return 2
    grid = build_stage_grid(runs)
    render_html(runs, grid, out_dir / "COMPARISON_ALL_DATASETS.html")
    print(f"Wrote {out_dir / 'COMPARISON_ALL_DATASETS.html'}")

    render_md(runs, out_dir / "COMPARISON_ALL_DATASETS.md", grid)
    print(f"Wrote {out_dir / 'COMPARISON_ALL_DATASETS.md'} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
