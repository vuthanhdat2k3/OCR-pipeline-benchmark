# GLM-OCR Benchmarks

Benchmark runners and dataset preparation utilities for evaluating the self-hosted GLM-OCR pipeline on document parsing datasets.

This directory is intended to be versioned without large datasets or run artifacts. Generated data lives under `datasets/` and benchmark outputs live under `output/`; both are ignored by Git.

## What Is Included

| Path | Purpose |
|---|---|
| `glm_ocr_pipeline_benchmark.py` | Main GLM-OCR self-hosted pipeline runner. Records latency, stage timing, resources, artifacts, and manifest-based quality metrics. |
| `glm_ocr_backend_benchmark.py` | Shared benchmark utilities used by the GLM runner. |
| `mineru_pipeline_benchmark.py` | MinerU benchmark runner kept for cross-pipeline comparison. |
| `scripts/prepare_publaynet_dataset.py` | Downloads a small PubLayNet subset and builds a manifest with layout GT. |
| `scripts/prepare_omnidocbench_official_dataset.py` | Downloads OmniDocBench official annotations/images and builds a manifest plus official GT subset. |
| `scripts/export_omnidocbench_predictions.py` | Exports GLM-OCR markdown artifacts to the flat file layout required by the OmniDocBench official evaluator. |

## Directory Layout

```text
benchmarks/
├── README.md
├── pyproject.toml
├── uv.lock
├── glm_ocr_backend_benchmark.py
├── glm_ocr_pipeline_benchmark.py
├── mineru_pipeline_benchmark.py
├── scripts/
│   ├── export_omnidocbench_predictions.py
│   ├── prepare_omnidocbench_official_dataset.py
│   └── prepare_publaynet_dataset.py
├── datasets/       # generated, gitignored
└── output/         # generated, gitignored
```

## Environment

These scripts assume they are run from `benchmarks/` inside the ingestion pipeline workspace:

```bash
cd benchmarks
```

Use `uv` for lightweight benchmark utilities:

```bash
uv --cache-dir /tmp/uv-cache sync
```

The GLM-OCR runner itself should use the GLM-OCR virtualenv because it needs the full self-hosted pipeline stack (`torch`, `opencv`, `pymupdf`, `transformers`, layout model dependencies):

```bash
../GLM-OCR/.venv/bin/python glm_ocr_pipeline_benchmark.py --help
```

Expected local assets:

- GLM-OCR source: `../GLM-OCR`
- Layout model: `../models/Layout/PP-DocLayoutV3`
- OCR endpoint: OpenAI-compatible GLM-OCR endpoint, for example `100.124.1.66:8080`

## Manifest Format

The runner accepts a JSONL manifest:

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

Missing GT fields are reported as `n/a`. For image datasets, `image_size` lets the runner scale GLM-OCR's 1000x1000 layout coordinates to the original image coordinate system before computing IoU.

## Prepare Datasets

### PubLayNet 20

PubLayNet is layout-only GT. It is useful for layout precision/recall/F1 and reading-order style checks, not CER/WER.

```bash
uv --cache-dir /tmp/uv-cache run python scripts/prepare_publaynet_dataset.py \
  --output-dir datasets/publaynet_20 \
  --limit 20
```

Output:

- `datasets/publaynet_20/images/`
- `datasets/publaynet_20/manifest.jsonl`

### OmniDocBench Official 20

Do not benchmark OmniDocBench using image-only streaming rows. The Hugging Face streaming dataset exposes only `image`; the real GT is in official `OmniDocBench.json`. This script downloads that annotation file, selects samples from it, then downloads the matching images by `page_info.image_path`.

```bash
uv --cache-dir /tmp/uv-cache run python scripts/prepare_omnidocbench_official_dataset.py \
  --output-dir datasets/omnidocbench_official_20 \
  --limit 20 \
  --strategy first
```

Output:

- `datasets/omnidocbench_official_20/images/`
- `datasets/omnidocbench_official_20/manifest_20.jsonl`
- `datasets/omnidocbench_official_20/OmniDocBench_20.json`

Use `--strategy diverse` if you want a small subset biased toward tables/equations and different document sources.

## Run GLM-OCR Benchmarks

Example for OmniDocBench official 20:

```bash
../GLM-OCR/.venv/bin/python glm_ocr_pipeline_benchmark.py \
  --manifest datasets/omnidocbench_official_20/manifest_20.jsonl \
  --dataset-label "OmniDocBench Official GT 20" \
  --output-dir output/glm_ocr_pipeline_omnidocbench_official_20_$(date +%Y%m%d) \
  --ocr-api-host 100.124.1.66 \
  --ocr-api-port 8080 \
  --model glm-ocr \
  --layout-device cuda:0 \
  --warmup-count 1
```

Example for PubLayNet:

```bash
../GLM-OCR/.venv/bin/python glm_ocr_pipeline_benchmark.py \
  --manifest datasets/publaynet_20/manifest.jsonl \
  --dataset-label "PubLayNet 20" \
  --output-dir output/glm_ocr_pipeline_publaynet_20_$(date +%Y%m%d) \
  --ocr-api-host 100.124.1.66 \
  --ocr-api-port 8080 \
  --model glm-ocr \
  --layout-device cuda:0 \
  --warmup-count 1
```

Each run writes:

- `report.md`
- `summary.json`
- `stage_trace.jsonl`
- `resource_samples.jsonl`
- `artifacts/<sample_id>/...`

## OmniDocBench Official Evaluator

The GLM-OCR runner computes useful internal metrics, but OmniDocBench should be reported with the official evaluator when possible.

First export GLM-OCR markdown artifacts to a flat prediction directory:

```bash
../GLM-OCR/.venv/bin/python scripts/export_omnidocbench_predictions.py \
  --summary output/glm_ocr_pipeline_omnidocbench_official_20_YYYYMMDD/summary.json \
  --manifest datasets/omnidocbench_official_20/manifest_20.jsonl \
  --output-dir output/glm_ocr_pipeline_omnidocbench_official_20_YYYYMMDD/pred_md
```

Then run the official evaluator from the cloned OmniDocBench repository. A minimal no-CDM config looks like:

```yaml
end2end_eval:
  metrics:
    text_block:
      metric: [Edit_dist]
    display_formula:
      metric: [Edit_dist]
      cdm_workers: 2
    table:
      metric: [TEDS, Edit_dist]
      teds_workers: 2
    reading_order:
      metric: [Edit_dist]
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: /path/to/ingestion-pipeline/benchmarks/datasets/omnidocbench_official_20/OmniDocBench_20.json
    prediction:
      data_path: /path/to/ingestion-pipeline/benchmarks/output/glm_ocr_pipeline_omnidocbench_official_20_YYYYMMDD/pred_md
    match_method: quick_match
    match_workers: 4
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
```

Run:

```bash
cd /tmp/OmniDocBench
uv --cache-dir /tmp/uv-cache run python pdf_validation.py --config /path/to/omnidocbench_config.yaml
```

CDM needs additional system packages: TeX Live, Ghostscript, and ImageMagick with PDF support. If these are missing, report formula edit distance and mark CDM as unavailable.

## Current Report Artifacts

The latest local combined report is generated under:

```text
output/glm_ocr_pipeline_three_datasets_20260513/report.md
```

Despite the historical directory name, that report currently compares four datasets:

- DocLayNet PDF GT
- Vietnamese Legal GT
- PubLayNet Layout GT
- OmniDocBench Official GT

## Git Hygiene

Committed files should be limited to code, lockfiles, and documentation. Do not commit:

- `datasets/`
- `output/`
- `.venv/`
- `__pycache__/`
- downloaded zips, images, PDFs, markdown predictions, or runtime traces

These are already covered by `.gitignore`.
