from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from glob import glob
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
MINERU_DIR = WORKSPACE_ROOT / "MinerU"
BENCH_STAGES_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = BENCH_STAGES_DIR / "output"


def _insert_mineru_path() -> None:
    p = str(MINERU_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="mineru-stage-bench")
    sub = p.add_subparsers(dest="command", required=False)

    run = sub.add_parser("run", help="Run traced benchmark")
    run.add_argument("--backend", required=True)
    run.add_argument("--manifest", default=None)
    run.add_argument("--dataset", nargs="*", default=None)
    run.add_argument("--dataset-label", default=None)
    run.add_argument("--output-dir", default=None)
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N samples from the manifest or --dataset list (smoke runs).",
    )
    run.add_argument("--warmup-count", type=int, default=0)
    run.add_argument("--no-trace", action="store_true")
    run.add_argument("--processing-window-size", type=int, default=None)
    run.add_argument("--method", choices=["auto", "txt", "ocr"], default="auto")
    run.add_argument("--lang", default="en")
    run.add_argument("--formula", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--table", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--server-url", default=None)
    run.add_argument("--image-analysis", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--sample-interval", type=float, default=0.25)
    run.add_argument("--max-pdf-render-procs", type=int, default=None)
    run.add_argument("--gpu-memory-utilization", type=float, default=None)
    run.add_argument("--layout-model", choices=["pp_doclayout_v2", "pp_doclayout_v3"], default=None)
    run.add_argument("--mfr-ch-support", action=argparse.BooleanOptionalAction, default=False)
    run.add_argument("--chrome-trace", action=argparse.BooleanOptionalAction, default=False)
    run.add_argument("--exit-on-failure", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--log-level", default="INFO")
    run.add_argument("--start-page-id", type=int, default=0)
    run.add_argument("--end-page-id", type=int, default=None)

    agg = sub.add_parser("aggregate", help="Combine stage_summary.json files")
    agg.add_argument("--summaries", required=True, help="Glob or directory")
    agg.add_argument("--output", required=True, type=Path)

    ns = p.parse_args()
    if not ns.command:
        p.print_help()
        ns.command = None
    return ns


def _run() -> int:
    args = _parse_args()
    if args.command != "run":
        return 2
    if args.manifest and args.dataset:
        logging.error("--manifest and --dataset are mutually exclusive")
        return 2
    if not args.manifest and not args.dataset:
        logging.error("Provide either --manifest or one or more paths via --dataset")
        return 2
    if args.backend == "vlm-http-client" and not args.server_url:
        logging.error("--server-url required for vlm-http-client")
        return 2
    if args.chrome_trace and args.no_trace:
        logging.error("--chrome-trace is incompatible with --no-trace")
        return 2
    if args.limit is not None and args.limit < 1:
        logging.error("--limit must be >= 1")
        return 2

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    _insert_mineru_path()

    from mineru.utils.enum_class import MakeMode

    from mineru_stage_bench.hooks import HookValidationError, install_hooks, validate_hooks
    from mineru_stage_bench.manifest import BenchSample, count_input_pages, load_manifest
    from mineru_stage_bench.resource_sampler import ResourceSampler
    from mineru_stage_bench.run_config import build_run_config, write_json
    from mineru_stage_bench.stages import STAGE_APPLICABILITY
    from mineru_stage_bench.summarize import build_stage_summary, load_resource_samples, load_spans, write_report_md
    from mineru_stage_bench.trace import StageTracer, TracerPaths

    manifest_path: Path | None = Path(args.manifest).resolve() if args.manifest else None
    dataset_label = args.dataset_label or (
        manifest_path.stem if manifest_path else "adhoc"
    )

    samples: list[BenchSample]
    if manifest_path:
        samples = load_manifest(manifest_path)
    else:
        samples = [
            BenchSample(
                path=Path(p).resolve(),
                sample_id=Path(p).stem,
                page_count=count_input_pages(Path(p)),
                ground_truth=None,
            )
            for p in (args.dataset or [])
        ]

    if args.limit is not None:
        samples = samples[: args.limit]

    for s in samples:
        if not s.path.is_file():
            logging.error("Missing input file: %s", s.path)
            return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (DEFAULT_OUT / f"{ts}_{args.backend}")
    )
    out.mkdir(parents=True, exist_ok=True)

    if args.processing_window_size is not None:
        import os as _os

        _os.environ["MINERU_PROCESSING_WINDOW_SIZE"] = str(args.processing_window_size)
    if args.max_pdf_render_procs is not None:
        import os as _os

        _os.environ["MAX_PDF_RENDER_PROCESSES"] = str(args.max_pdf_render_procs)
        logging.warning(
            "MAX_PDF_RENDER_PROCESSES=%s set; MinerU may or may not honor it (recorded in run_config).",
            args.max_pdf_render_procs,
        )
    if args.layout_model:
        import os as _os

        _os.environ["MINERU_LAYOUT_MODEL"] = args.layout_model
    if args.mfr_ch_support:
        import os as _os

        _os.environ["MINERU_FORMULA_CH_SUPPORT"] = "1"

    run_id = uuid.uuid4().hex
    cli_dict = {k: v for k, v in vars(args).items() if k != "command"}
    rc = build_run_config(
        cli_args=cli_dict,
        manifest_path=manifest_path,
        mineru_dir=MINERU_DIR,
        workspace_dir=WORKSPACE_ROOT,
    )
    rc["run_id"] = run_id
    rc["dataset_label"] = dataset_label
    write_json(out / "run_config.json", rc)

    from contextlib import nullcontext

    from mineru.cli.common import aio_do_parse, do_parse, read_fn

    parse_kw: dict = {}
    if args.gpu_memory_utilization is not None:
        parse_kw["gpu_memory_utilization"] = args.gpu_memory_utilization

    async_run = args.backend.endswith("async-engine")

    if not args.no_trace:
        try:
            validate_hooks(args.backend)
        except HookValidationError as exc:
            logging.error("%s", exc)
            return 3

    def _invoke_parse(art: Path, pdf: bytes, sid: str) -> None:
        if async_run:
            import asyncio

            async def _one() -> None:
                await aio_do_parse(
                    str(art),
                    [sid],
                    [pdf],
                    [args.lang],
                    backend=args.backend,
                    parse_method=args.method,
                    formula_enable=args.formula,
                    table_enable=args.table,
                    server_url=args.server_url,
                    f_draw_layout_bbox=False,
                    f_draw_span_bbox=False,
                    f_dump_md=True,
                    f_dump_middle_json=True,
                    f_dump_model_output=True,
                    f_dump_orig_pdf=False,
                    f_dump_content_list=True,
                    f_make_md_mode=MakeMode.MM_MD,
                    start_page_id=args.start_page_id,
                    end_page_id=args.end_page_id,
                    image_analysis=args.image_analysis,
                    **parse_kw,
                )

            asyncio.run(_one())
        else:
            do_parse(
                str(art),
                [sid],
                [pdf],
                [args.lang],
                backend=args.backend,
                parse_method=args.method,
                formula_enable=args.formula,
                table_enable=args.table,
                server_url=args.server_url,
                f_draw_layout_bbox=False,
                f_draw_span_bbox=False,
                f_dump_md=True,
                f_dump_middle_json=True,
                f_dump_model_output=True,
                f_dump_orig_pdf=False,
                f_dump_content_list=True,
                f_make_md_mode=MakeMode.MM_MD,
                start_page_id=args.start_page_id,
                end_page_id=args.end_page_id,
                image_analysis=args.image_analysis,
                **parse_kw,
            )

    if args.warmup_count > 0:
        warm_root = out / "artifacts" / "_warmup"
        warm_root.mkdir(parents=True, exist_ok=True)
        for _ in range(args.warmup_count):
            for sample in samples:
                art_dir = warm_root / uuid.uuid4().hex[:8]
                art_dir.mkdir(parents=True, exist_ok=True)
                pdf_bytes = read_fn(sample.path)
                _invoke_parse(art_dir, pdf_bytes, sample.sample_id)

    sampler: ResourceSampler | None = None
    tracer: StageTracer | None = None

    if not args.no_trace:
        sampler = ResourceSampler(out / "resource_samples.jsonl", args.sample_interval)
        sampler.start()
        trace_paths = TracerPaths(
            jsonl=out / "stage_trace.jsonl",
            csv=out / "stage_trace.csv",
            chrome=out / "chrome_trace.json" if args.chrome_trace else None,
        )
        tracer = StageTracer(
            run_id=run_id,
            backend=args.backend,
            dataset_label=dataset_label,
            paths=trace_paths,
            chrome_trace=bool(args.chrome_trace),
        )
        install_hooks(tracer, args.backend)

    doc_summary: list[dict] = []
    failures = 0

    for rep_i in range(1, args.repeat + 1):
        aborted = False
        for sample in samples:
            ok = True
            err = None
            t0 = time.perf_counter()
            art_dir = out / "artifacts" / f"repeat_{rep_i}"
            art_dir.mkdir(parents=True, exist_ok=True)
            cm = (
                tracer.doc_context(
                    document_id=sample.sample_id,
                    document_path=str(sample.path),
                    page_count=sample.page_count,
                    repeat_index=rep_i,
                )
                if tracer
                else nullcontext()
            )
            try:
                with cm:
                    pdf_bytes = read_fn(sample.path)
                    _invoke_parse(art_dir, pdf_bytes, sample.sample_id)
            except Exception as exc:
                ok = False
                err = f"{type(exc).__name__}: {exc}"
                failures += 1
                logging.exception("Document failed")
                if args.exit_on_failure:
                    aborted = True
            finally:
                dt = time.perf_counter() - t0
                line = f"{sample.sample_id} {'ok' if ok else 'failed'} {dt:.2f}s"
                if err:
                    line += f" {err}"
                print(line, flush=True)
                doc_summary.append(
                    {
                        "document_id": sample.sample_id,
                        "path": str(sample.path),
                        "repeat_index": rep_i,
                        "success": ok,
                        "wall_seconds": dt,
                        "page_count": int(sample.page_count),
                        "error": err,
                    }
                )
            if aborted:
                break
        if aborted:
            break

    write_json(out / "document_summary.json", {"documents": doc_summary})

    sampler_ok = True
    if sampler:
        sampler_ok = sampler.stop()
    if tracer:
        tracer.close()

    if not args.no_trace:
        spans = load_spans(out / "stage_trace.jsonl")
        resources = load_resource_samples(out / "resource_samples.jsonl")
        applicability = STAGE_APPLICABILITY.get(args.backend, frozenset())
        stage_summary = build_stage_summary(
            spans=spans,
            resource_samples=resources,
            backend=args.backend,
            sample_interval=args.sample_interval,
            applicability=applicability,
        )
        write_json(out / "stage_summary.json", stage_summary)
        write_report_md(
            out / "report.md",
            run_config=rc,
            stage_summary=stage_summary,
            sample_rows=len(resources),
            documents=doc_summary,
        )

    code = 0
    if failures:
        code = 1
    if not sampler_ok:
        code = 1
    return code


def _aggregate() -> int:
    args = _parse_args()
    if args.command != "aggregate":
        return 2
    pattern = args.summaries
    paths: list[Path]
    if Path(pattern).is_dir():
        paths = sorted(Path(pattern).glob("**/stage_summary.json"))
    else:
        paths = [Path(p) for p in glob(pattern, recursive=True)]
    if not paths:
        logging.error("No stage_summary.json matched")
        return 2

    loaded: list[dict] = []
    for p in paths:
        try:
            loaded.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception as exc:
            logging.warning("Skip %s: %s", p, exc)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, parent_ok=True)
    cmp_path = out_dir / "comparison_summary.json"
    cmp_path.write_text(json.dumps(loaded, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# MinerU stage benchmark comparison", "", f"Runs loaded: {len(loaded)}", ""]
    (out_dir / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if not argv:
        _parse_args()  # prints help via parser
        return 2
    cmd = argv[0]
    if cmd == "run":
        sys.argv = ["mineru-stage-bench", "run", *argv[1:]]
        return _run()
    if cmd == "aggregate":
        sys.argv = ["mineru-stage-bench", "aggregate", *argv[1:]]
        return _aggregate()
    if cmd in ("-h", "--help"):
        _parse_args()
        return 0
    # Legacy: no subcommand, treat as run
    sys.argv = ["mineru-stage-bench", "run", *argv]
    return _run()


if __name__ == "__main__":
    raise SystemExit(main())
