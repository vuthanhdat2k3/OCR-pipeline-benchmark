# MinerU stage benchmark (`mineru-stage-bench`)

Professional per-stage tracing for [MinerU](../../MinerU): wall/monotonic timestamps, nested spans, CPU/RAM/NVML GPU sampling, `stage_summary.json`, and `report.md`. Instrumentation uses **runtime monkey-patches only** (no MinerU source edits), aligned with the spec in [`.kiro/specs/mineru-stage-tracing-benchmark/requirements.md`](.kiro/specs/mineru-stage-tracing-benchmark/requirements.md).

## Survey: what “good” looks like

- **Wall vs monotonic**: use `time.perf_counter()` for latency (immune to NTP skew); keep wall time for correlating with logs and Chrome traces.
- **Warmup**: exclude cold cache from measured runs (models, CUDA contexts). This tool runs `--warmup-count` **before** hooks install so warm passes are not traced.
- **Nested stages**: parent spans must contain child spans via an explicit stack so you do not double-count wall time when reading totals; `report.md` calls out that summed child times sit inside parents.
- **Resources**: background sampling (here: `psutil` + optional NVML) attributes CPU/RAM/GPU **by time overlap** with each stage interval—best-effort, especially for fast stages (flag `low_confidence` when span &lt; `2 * sample_interval`).
- **Baselines**: use `--no-trace` on the same fixture and compare median doc time vs traced runs to estimate instrumentation overhead (target in spec: ≤ ~5% median; tool logs a warning if you add a check script—see development notes).
- **Reproducibility**: `run_config.json` records CLI args, manifest hash, MinerU git revision, torch/CUDA, and `MINERU_*` / `CUDA_*` / `NVIDIA_*` env snapshot.

## Setup

Run from the **mineru-stages** folder (or install the package in editable mode). You need the same Python environment that can `import mineru` (typically MinerU’s venv with `mineru[pipeline]` / VLM extras as needed).

```bash
cd /path/to/ingestion-pipeline/benchmarks/mineru-stages
pip install -e ".[gpu]"   # optional [gpu] for nvidia-ml-py
```

Ensure `MinerU` is a sibling of `benchmarks/` (layout: `ingestion-pipeline/MinerU`, `ingestion-pipeline/benchmarks/mineru-stages`).

## Example: pipeline + manifest

```bash
python -m mineru_stage_bench run \
  --backend pipeline \
  --manifest ../datasets/vietnamese_legal_documents/manifest_pdf_20.jsonl \
  --dataset-label vietnamese_legal_pdf_20 \
  --method ocr \
  --lang vi \
  --warmup-count 1 \
  --repeat 1 \
  --sample-interval 0.25 \
  --output-dir ./output/run_pipeline_vi_smoke
```

Use **`--limit N`** to process only the first N rows of the manifest (or the first N paths from `--dataset`) for quick error checks.

Artifacts:

| File | Purpose |
|------|---------|
| `run_config.json` | Repro + CLI/env snapshot |
| `stage_trace.jsonl` | One JSON object per span (flush incremental) |
| `stage_trace.csv` | Flattened spans for spreadsheets |
| `resource_samples.jsonl` | Time series CPU/RAM/GPU |
| `stage_summary.json` | Aggregated latency + resource attribution per stage |
| `report.md` | Human-readable summary |
| `document_summary.json` | Per-document wall time + success |
| `chrome_trace.json` | Optional (`--chrome-trace`); open in `chrome://tracing` or Perfetto |

## Async VLM / hybrid

Backends ending in `async-engine` use MinerU’s `aio_do_parse` via `asyncio.run`. Sync `do_parse` does not support those backends (MinerU raises).

## Aggregate multiple runs

```bash
python -m mineru_stage_bench aggregate \
  --summaries './output/**/stage_summary.json' \
  --output ./output/compare_20260513
```

Produces `comparison_summary.json` and a short `comparison_report.md`.

## Smoke fixture (5-page slice, Req. 13)

Example: first DocLayNet PDF, pages 0–4:

```bash
python -m mineru_stage_bench run \
  --backend pipeline \
  --manifest ../datasets/doclaynet_pdf/manifest_20.jsonl \
  --start-page-id 0 \
  --end-page-id 4 \
  --warmup-count 1 \
  --repeat 1 \
  --method ocr
```

Confirm in `stage_summary.json` non-zero counts for stages such as `S5_1_layout`, `S9_export_md`, etc.

## Scope / caveats

- Table substages `S5_3c`–`S5_3d`, `S5_3g` may be sparse unless the model hits those code paths.
- Hybrid `S8_*` internals differ from pipeline `finalize_middle_json`; post-OCR is traced on the hybrid module’s `_apply_post_ocr`.
- `--gpu-memory-utilization` is forwarded in `**kwargs` to `do_parse` when supported by your MinerU version.
