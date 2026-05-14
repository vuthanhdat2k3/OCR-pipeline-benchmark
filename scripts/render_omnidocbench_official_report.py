#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a short Markdown report from OmniDocBench official evaluator outputs.")
    parser.add_argument("--metric-result", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--title", default="OmniDocBench Official Evaluation")
    parser.add_argument("--cdm-enabled", action="store_true")
    parser.add_argument("--runtime-note", default="")
    args = parser.parse_args()

    metrics = load_json(Path(args.metric_result))
    text_edit = metrics["text_block"]["all"]["Edit_dist"]["ALL_page_avg"]
    formula_edit = metrics["display_formula"]["all"]["Edit_dist"]["ALL_page_avg"]
    cdm = metrics["display_formula"]["page"]["CDM"]["ALL"] * 100.0
    table_teds = metrics["table"]["page"]["TEDS"]["ALL"] * 100.0
    table_teds_structure_only = metrics["table"]["page"]["TEDS_structure_only"]["ALL"] * 100.0
    reading_order_edit = metrics["reading_order"]["all"]["Edit_dist"]["ALL_page_avg"]

    lines = [
        f"# {args.title}",
        "",
        "- Evaluator: official OmniDocBench `end2end_eval` / `quick_match`",
        f"- Ground truth: `{args.ground_truth}`",
        f"- Prediction markdown: `{args.prediction_dir}`",
        f"- CDM: {'enabled' if args.cdm_enabled else 'disabled'}",
    ]
    if args.runtime_note:
        lines.append(f"- Runtime note: {args.runtime_note}")

    lines.extend(
        [
            "",
            "| Group | Metric | Direction | Value |",
            "|---|---|---:|---:|",
            f"| Text | Edit distance | lower better | {text_edit:.3f} |",
            f"| Formula | Edit distance | lower better | {formula_edit:.3f} |",
            f"| Formula | CDM | higher better | {cdm:.3f} |",
            f"| Table | TEDS | higher better | {table_teds:.3f} |",
            f"| Table | TEDS structure-only | higher better | {table_teds_structure_only:.3f} |",
            f"| Reading order | Edit distance | lower better | {reading_order_edit:.3f} |",
            "",
        ]
    )

    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
