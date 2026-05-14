# Document parsing benchmarks

Benchmark runners, dataset utilities, and reporting tools for **GLM-OCR** and **MinerU** inside the ingestion-pipeline workspace.

This repository is meant to stay small in Git: **do not commit** datasets, run outputs, or virtualenvs. Those paths are listed in [`.gitignore`](.gitignore).

---

## Table of contents

- [Overview](#overview)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Components](#components)
- [MinerU stage tracing](#mineru-stage-tracing)
- [Manifest format (JSONL)](#manifest-format-jsonl)
- [Prepare datasets](#prepare-datasets)
- [Run GLM-OCR benchmarks](#run-glm-ocr-benchmarks)
- [OmniDocBench official evaluator](#omnidocbench-official-evaluator)
- [Reports and HTML renderers](#reports-and-html-renderers)
- [Git hygiene](#git-hygiene)

---

## Overview

| Track | Purpose |
|-------|---------|
| **GLM-OCR** | End-to-end self-hosted pipeline: latency, stages, resources, artifacts, manifest-based quality metrics. |
| **MinerU** | Legacy single-runner script plus a dedicated **stage-tracing** package under `mineru-stages/` (spans, `stage_summary.json`, aggregate comparisons). |
| **Scripts** | Download small evaluation slices (PubLayNet, OmniDocBench), export predictions for the official evaluator, and render HTML reports. |

---

## Repository layout

```text
benchmarks/
├── README.md                 # This file
├── pyproject.toml            # uv project (dataset helpers); Python >= 3.12
├── uv.lock
├── glm_ocr_backend_benchmark.py
├── glm_ocr_pipeline_benchmark.py
├── mineru_pipeline_benchmark.py
├── mineru-stages/            # Stage-tracing harness (own README + pyproject)
│   ├── mineru_stage_bench/
│   └── scripts/
│       └── aggregate_stage_benchmark_reports.py
├── scripts/
│   ├── prepare_publaynet_dataset.py
│   ├── prepare_omnidocbench_official_dataset.py
│   ├── export_omnidocbench_predictions.py
│   ├── render_mineru_combined_report.py
│   └── render_omnidocbench_official_report.py
├── datasets/                 # Generated; gitignored
└── output/                   # Run artifacts; gitignored
```

---

## Requirements

- **Python 3.12+** for the root `uv` project (`pyproject.toml`).
- **`uv`** recommended for syncing lightweight dependencies used by prep scripts.
- **GLM-OCR runs**: use the **GLM-OCR virtualenv** (full stack: PyTorch, OpenCV, PyMuPDF, layout models, etc.); see [Run GLM-OCR benchmarks](#run-glm-ocr-benchmarks).
- **MinerU stage runs**: use a Python env where `mineru` imports cleanly (often MinerU’s own venv); see [`mineru-stages/README.md`](mineru-stages/README.md).

---

## Quick start

```bash
cd benchmarks
uv sync
```

Heavy runners (GLM-OCR / MinerU) are invoked with their respective interpreters, not only `uv run`.

---

## Components

| Path | Role |
|------|------|
| [`glm_ocr_pipeline_benchmark.py`](glm_ocr_pipeline_benchmark.py) | Main GLM-OCR benchmark entrypoint. |
| [`glm_ocr_backend_benchmark.py`](glm_ocr_backend_benchmark.py) | Shared helpers for the GLM runner. |
| [`mineru_pipeline_benchmark.py`](mineru_pipeline_benchmark.py) | MinerU comparison runner (single-script harness). |
| [`mineru-stages/`](mineru-stages/) | Per-stage tracing CLI, summaries, Markdown/HTML aggregate reports. |
| [`scripts/prepare_publaynet_dataset.py`](scripts/prepare_publaynet_dataset.py) | Small PubLayNet subset + manifest with layout GT. |
| [`scripts/prepare_omnidocbench_official_dataset.py`](scripts/prepare_omnidocbench_official_dataset.py) | OmniDocBench official annotations/images + manifest. |
| [`scripts/export_omnidocbench_predictions.py`](scripts/export_omnidocbench_predictions.py) | Flat layout for OmniDocBench `pdf_validation.py`. |
| [`scripts/render_mineru_combined_report.py`](scripts/render_mineru_combined_report.py) | HTML report from MinerU-style combined outputs. |
| [`scripts/render_omnidocbench_official_report.py`](scripts/render_omnidocbench_official_report.py) | HTML report for OmniDocBench official runs. |

---

## MinerU stage tracing

Package and docs live under **`mineru-stages/`**. There you will find the S0–S10 taxonomy, CLI (`python -m mineru_stage_bench`), artifacts (`stage_trace.jsonl`, `stage_summary.json`), and **multi-run aggregation** (`COMPARISON_ALL_DATASETS.md` / `.html`).

See **[`mineru-stages/README.md`](mineru-stages/README.md)** for setup and examples.

```bash
cd mineru-stages
python3 scripts/aggregate_stage_benchmark_reports.py
```

---

## Manifest format (JSONL)

Each line is one JSON object. Minimal shape:

```json
{
  "id": "sample_id",
  "path": "relative/or/absolute/input.png",
  "page_count": 1,
  "ground_truth": {
    "text": "optional text GT",
    "tables_html": ["optional table HTML"],
    "formulas_latex": ["optional formula LaTeX"],
    "reading_order": ["text", "table", "formula"],
    "layout_boxes": [
      {"label": "text", "bbox": [x1, y1, x2, y2]}
    ],
    "image_size": [width, height]
  }
}
```

Missing GT fields are reported as `n/a`. For image inputs, `image_size` lets the runner map layout coordinates before IoU-style checks.

---

## Prepare datasets

### PubLayNet (layout GT)

Layout-only ground truth: good for precision/recall/F1-style layout checks, not CER/WER.

```bash
uv run python scripts/prepare_publaynet_dataset.py \
  --output-dir datasets/publaynet_20 \
  --limit 20
```

Outputs: `datasets/publaynet_20/images/`, `datasets/publaynet_20/manifest.jsonl`.

### OmniDocBench official (small slice)

Use the official `OmniDocBench.json` GT, not image-only streaming rows.

```bash
uv run python scripts/prepare_omnidocbench_official_dataset.py \
  --output-dir datasets/omnidocbench_official_20 \
  --limit 20 \
  --strategy first
```

Outputs include `manifest_20.jsonl`, images under `images/`, and a filtered `OmniDocBench_20.json`. Use `--strategy diverse` for a slightly more varied subset.

---

## Run GLM-OCR benchmarks

Assumptions:

- Working directory: `benchmarks/`.
- GLM-OCR checkout: `../GLM-OCR` (sibling of `benchmarks/`).
- Example layout weights: `../models/Layout/PP-DocLayoutV3`.
- OpenAI-compatible OCR endpoint reachable from the runner.

```bash
../GLM-OCR/.venv/bin/python glm_ocr_pipeline_benchmark.py --help
```

### Example: OmniDocBench official 20

```bash
../GLM-OCR/.venv/bin/python glm_ocr_pipeline_benchmark.py \
  --manifest datasets/omnidocbench_official_20/manifest_20.jsonl \
  --dataset-label "OmniDocBench Official GT 20" \
  --output-dir "output/glm_ocr_pipeline_omnidocbench_official_20_$(date +%Y%m%d)" \
  --ocr-api-host <host> \
  --ocr-api-port 8080 \
  --model glm-ocr \
  --layout-device cuda:0 \
  --warmup-count 1
```

### Example: PubLayNet 20

```bash
../GLM-OCR/.venv/bin/python glm_ocr_pipeline_benchmark.py \
  --manifest datasets/publaynet_20/manifest.jsonl \
  --dataset-label "PubLayNet 20" \
  --output-dir "output/glm_ocr_pipeline_publaynet_20_$(date +%Y%m%d)" \
  --ocr-api-host <host> \
  --ocr-api-port 8080 \
  --model glm-ocr \
  --layout-device cuda:0 \
  --warmup-count 1
```

### Typical run outputs

- `report.md`, `summary.json`
- `stage_trace.jsonl`, `resource_samples.jsonl`
- `artifacts/<sample_id>/...`

---

## OmniDocBench official evaluator

Internal runner metrics are useful; for publication-style numbers, prefer the **official** OmniDocBench evaluator when possible.

1. Export markdown predictions to the layout expected by `pdf_validation.py`:

```bash
../GLM-OCR/.venv/bin/python scripts/export_omnidocbench_predictions.py \
  --summary output/<run>/summary.json \
  --manifest datasets/omnidocbench_official_20/manifest_20.jsonl \
  --output-dir output/<run>/pred_md
```

2. Point the evaluator config at your local `OmniDocBench_20.json` and `pred_md`, then run `pdf_validation.py` from the OmniDocBench repo (see that project’s docs).

Formula CDM paths often need **TeX Live**, **Ghostscript**, and **ImageMagick** with PDF support; if unavailable, rely on edit-distance metrics and note CDM as not run.

---

## Reports and HTML renderers

- **`scripts/render_mineru_combined_report.py`** — builds an HTML summary from combined MinerU benchmark outputs.
- **`scripts/render_omnidocbench_official_report.py`** — HTML for official OmniDocBench-style result folders.

Paths under `output/` are machine-specific; keep reports out of Git.

---

## Git hygiene

Do **not** commit:

- `datasets/`, `output/`, `.venv/`, `__pycache__/`
- Archives, images, PDFs, traces, or large prediction dumps

These are covered by `.gitignore`. Prefer lockfiles + source + documentation only.
