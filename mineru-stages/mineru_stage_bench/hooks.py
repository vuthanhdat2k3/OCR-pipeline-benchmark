from __future__ import annotations

import importlib
import json
import os
from typing import Any, Callable

from mineru_stage_bench import stages as S
from mineru_stage_bench.trace import StageTracer


class HookValidationError(RuntimeError):
    def __init__(self, messages: list[str]) -> None:
        self.messages = messages
        super().__init__("Hook validation failed:\n- " + "\n- ".join(messages))


def _require_symbol(module: str, name: str) -> Any:
    m = importlib.import_module(module)
    return getattr(m, name)


def validate_hooks(backend: str) -> None:
    errors: list[str] = []
    common: list[tuple[str, str]] = [
        ("mineru.cli.common", "read_fn"),
        ("mineru.cli.common", "do_parse"),
    ]
    if backend != "office":
        common.append(("mineru.cli.common", "convert_pdf_bytes_to_bytes"))
        common.append(("mineru.cli.common", "_process_output"))

    for mod_name, sym in common:
        try:
            _require_symbol(mod_name, sym)
        except Exception as exc:
            errors.append(f"{mod_name}.{sym}: {exc}")

    if backend == "office":
        for mod_name, sym in [
            ("mineru.backend.office.docx_analyze", "office_docx_analyze"),
            ("mineru.backend.office.pptx_analyze", "office_pptx_analyze"),
            ("mineru.backend.office.xlsx_analyze", "office_xlsx_analyze"),
        ]:
            try:
                _require_symbol(mod_name, sym)
            except Exception as exc:
                errors.append(f"{mod_name}.{sym}: {exc}")
        if errors:
            raise HookValidationError(errors)
        return

    if backend.startswith("hybrid-"):
        try:
            mod = importlib.import_module("mineru.backend.hybrid.hybrid_analyze")
            if backend.endswith("async-engine"):
                getattr(mod, "aio_doc_analyze")
            else:
                getattr(mod, "doc_analyze")
        except Exception as exc:
            errors.append(f"hybrid entrypoint: {exc}")
        for mod_name, sym in [
            ("mineru.backend.hybrid.hybrid_analyze", "load_images_from_pdf_doc"),
            ("mineru.backend.pipeline.batch_analyze", "BatchAnalyze"),
        ]:
            try:
                _require_symbol(mod_name, sym)
            except Exception as exc:
                errors.append(f"{mod_name}.{sym}: {exc}")
    elif backend == "pipeline":
        for mod_name, sym in [
            ("mineru.backend.pipeline.pipeline_analyze", "doc_analyze_streaming"),
            ("mineru.backend.pipeline.pipeline_analyze", "batch_image_analyze"),
            ("mineru.backend.pipeline.batch_analyze", "AtomModelSingleton"),
        ]:
            try:
                _require_symbol(mod_name, sym)
            except Exception as exc:
                errors.append(f"{mod_name}.{sym}: {exc}")
    elif backend.startswith("vlm-"):
        try:
            mod = importlib.import_module("mineru.backend.vlm.vlm_analyze")
            if backend.endswith("async-engine"):
                getattr(mod, "aio_doc_analyze")
            else:
                getattr(mod, "doc_analyze")
        except Exception as exc:
            errors.append(f"vlm entrypoint: {exc}")

    if errors:
        raise HookValidationError(errors)


def _wrap_method(
    tracer: StageTracer,
    obj: Any,
    attr: str,
    stage: str,
    classifier: Callable[..., str] | None = None,
) -> None:
    flag = f"__mineru_stage_bench_wrapped_{attr}"
    if getattr(obj, flag, False) or not hasattr(obj, attr):
        return
    original = getattr(obj, attr)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        effective = classifier(args, kwargs) if classifier else stage
        with tracer.span(effective):
            return original(*args, **kwargs)

    setattr(obj, attr, wrapped)
    setattr(obj, flag, True)


def _sync_pipeline_finalize() -> None:
    import mineru.backend.pipeline.model_json_to_middle_json as mj
    import mineru.backend.pipeline.pipeline_analyze as pa

    pa.finalize_middle_json = mj.finalize_middle_json


def _sync_hybrid_finalize() -> None:
    import mineru.backend.hybrid.hybrid_analyze as ha
    import mineru.backend.hybrid.hybrid_model_output_to_middle_json as hm

    ha.finalize_middle_json = hm.finalize_middle_json


def _install_process_output(tracer: StageTracer) -> None:
    import mineru.cli.common as common

    if getattr(common._process_output, "__mineru_stage_bench_wrapped__", False):
        return

    orig = common._process_output

    def _traced(
        pdf_info: Any,
        pdf_bytes: bytes,
        pdf_file_name: str,
        local_md_dir: str,
        local_image_dir: str,
        md_writer: Any,
        f_draw_layout_bbox: bool,
        f_draw_span_bbox: bool,
        f_dump_orig_pdf: bool,
        f_dump_md: bool,
        f_dump_content_list: bool,
        f_dump_middle_json: bool,
        f_dump_model_output: bool,
        f_make_md_mode: Any,
        middle_json: Any,
        model_output: Any = None,
        process_mode: str = "vlm",
    ) -> None:
        from loguru import logger

        from mineru.backend.office.office_middle_json_mkcontent import union_make as office_union_make
        from mineru.backend.pipeline.pipeline_middle_json_mkcontent import union_make as pipeline_union_make
        from mineru.utils.draw_bbox import draw_layout_bbox, draw_span_bbox
        from mineru.utils.enum_class import MakeMode

        if process_mode == "pipeline":
            make_func = pipeline_union_make
        elif process_mode == "vlm":
            make_func = common.vlm_union_make
        elif process_mode in common.office_suffixes:
            make_func = office_union_make
        else:
            raise Exception(f"Unknown process_mode: {process_mode}")

        if f_draw_layout_bbox:
            with tracer.span(S.S9_export_layout_bbox, file=pdf_file_name):
                try:
                    draw_layout_bbox(pdf_info, pdf_bytes, local_md_dir, f"{pdf_file_name}_layout.pdf")
                except Exception as exc:
                    logger.warning(f"Skipping layout bbox visualization for {pdf_file_name}: {exc}")

        if f_draw_span_bbox:
            with tracer.span(S.S9_export_span_bbox, file=pdf_file_name):
                try:
                    draw_span_bbox(pdf_info, pdf_bytes, local_md_dir, f"{pdf_file_name}_span.pdf")
                except Exception as exc:
                    logger.warning(f"Skipping span bbox visualization for {pdf_file_name}: {exc}")

        if f_dump_orig_pdf:
            with tracer.span(S.S9_export_orig, file=pdf_file_name):
                if process_mode in ["pipeline", "vlm"]:
                    md_writer.write(f"{pdf_file_name}_origin.pdf", pdf_bytes)
                elif process_mode in common.office_suffixes:
                    md_writer.write(f"{pdf_file_name}_origin.{process_mode}", pdf_bytes)

        image_dir = str(os.path.basename(local_image_dir))

        if f_dump_md:
            with tracer.span(S.S9_export_md, file=pdf_file_name):
                md_content_str = make_func(pdf_info, f_make_md_mode, image_dir)
                md_writer.write_string(f"{pdf_file_name}.md", md_content_str)

        if f_dump_content_list:
            with tracer.span(S.S9_export_content_list, file=pdf_file_name):
                content_list = make_func(pdf_info, MakeMode.CONTENT_LIST, image_dir)
                md_writer.write_string(
                    f"{pdf_file_name}_content_list.json",
                    json.dumps(content_list, ensure_ascii=False, indent=4),
                )
                content_list_v2 = make_func(pdf_info, MakeMode.CONTENT_LIST_V2, image_dir)
                md_writer.write_string(
                    f"{pdf_file_name}_content_list_v2.json",
                    json.dumps(content_list_v2, ensure_ascii=False, indent=4),
                )

        if f_dump_middle_json:
            with tracer.span(S.S9_export_middle_json, file=pdf_file_name):
                md_writer.write_string(
                    f"{pdf_file_name}_middle.json",
                    json.dumps(middle_json, ensure_ascii=False, indent=4),
                )

        if f_dump_model_output:
            with tracer.span(S.S9_export_model_json, file=pdf_file_name):
                md_writer.write_string(
                    f"{pdf_file_name}_model.json",
                    json.dumps(model_output, ensure_ascii=False, indent=4),
                )

        logger.debug(f"local output dir is {local_md_dir}")

    _traced.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
    common._process_output = _traced


def _install_common_io_hooks(tracer: StageTracer) -> None:
    import mineru.cli.common as common

    if not getattr(common.read_fn, "__mineru_stage_bench_wrapped__", False):
        orig_read = common.read_fn

        def read_fn_traced(path: Any, file_suffix: str | None = None) -> bytes:
            with tracer.span(S.S0_ingest):
                return orig_read(path, file_suffix)

        read_fn_traced.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        common.read_fn = read_fn_traced

    if not getattr(common.convert_pdf_bytes_to_bytes, "__mineru_stage_bench_wrapped__", False):
        orig_conv = common.convert_pdf_bytes_to_bytes

        def conv_traced(pdf_bytes: bytes, start_page_id: int = 0, end_page_id: Any = None) -> bytes:
            with tracer.span(S.S1_pdf_rewrite, start_page_id=start_page_id, end_page_id=end_page_id):
                return orig_conv(pdf_bytes, start_page_id=start_page_id, end_page_id=end_page_id)

        conv_traced.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        common.convert_pdf_bytes_to_bytes = conv_traced


def _install_pipeline_finalize_inner(tracer: StageTracer) -> None:
    import mineru.backend.pipeline.model_json_to_middle_json as mj

    if not getattr(mj.finalize_middle_json, "__mineru_stage_bench_wrapped__", False):
        orig_fin = mj.finalize_middle_json

        def fin_traced(pdf_info_list: Any, lang: Any = None, ocr_enable: bool = False) -> Any:
            with tracer.span(S.S8_finalize):
                return orig_fin(pdf_info_list, lang=lang, ocr_enable=ocr_enable)

        fin_traced.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        mj.finalize_middle_json = fin_traced

    if not getattr(mj._apply_post_ocr, "__mineru_stage_bench_wrapped__", False):
        _orig_apply_post_ocr = mj._apply_post_ocr

        def w(pdf_info_list: Any, lang: Any = None, _o=_orig_apply_post_ocr) -> Any:
            with tracer.span(S.S8_post_ocr):
                return _o(pdf_info_list, lang=lang)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        mj._apply_post_ocr = w

    if not getattr(mj._optimize_formula_number_blocks, "__mineru_stage_bench_wrapped__", False):
        _orig_opt_formula = mj._optimize_formula_number_blocks

        def w(pdf_info_list: Any, _o=_orig_opt_formula) -> Any:
            with tracer.span(S.S8_optimize_formula_number):
                return _o(pdf_info_list)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        mj._optimize_formula_number_blocks = w

    if not getattr(mj._post_block_process, "__mineru_stage_bench_wrapped__", False):
        _orig_post_block = mj._post_block_process

        def w(pdf_info_list: Any, _o=_orig_post_block) -> Any:
            with tracer.span(S.S8_post_block_process):
                return _o(pdf_info_list)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        mj._post_block_process = w

    from mineru.backend.pipeline import para_split as ps
    from mineru.backend.utils import runtime_utils as ru
    from mineru.utils import llm_aided as la

    if not getattr(ps.para_split, "__mineru_stage_bench_wrapped__", False):
        _orig_para_split = ps.para_split

        def w(pdf_info_list: Any, _o=_orig_para_split) -> Any:
            with tracer.span(S.S8_para_split):
                return _o(pdf_info_list)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        ps.para_split = w

    if not getattr(ru.cross_page_table_merge, "__mineru_stage_bench_wrapped__", False):
        _orig_cptm = ru.cross_page_table_merge

        def w(pdf_info_list: Any, _o=_orig_cptm) -> Any:
            with tracer.span(S.S8_cross_page_table_merge):
                return _o(pdf_info_list)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        ru.cross_page_table_merge = w

    if not getattr(la.llm_aided_title, "__mineru_stage_bench_wrapped__", False):
        _orig_llm_title = la.llm_aided_title

        def w(pdf_info_list: Any, cfg: Any, _o=_orig_llm_title) -> Any:
            with tracer.span(S.S8_llm_aided_title):
                return _o(pdf_info_list, cfg)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        la.llm_aided_title = w


def _install_hybrid_middle_hooks(tracer: StageTracer) -> None:
    import mineru.backend.hybrid.hybrid_model_output_to_middle_json as hm

    if not getattr(hm.finalize_middle_json, "__mineru_stage_bench_hybrid_fin__", False):
        orig_hybrid_finalize = hm.finalize_middle_json

        def fin_h(
            pdf_info_list: Any,
            hybrid_pipeline_model: Any,
            _ocr_enable: Any,
            _vlm_ocr_enable: Any,
        ) -> Any:
            with tracer.span(S.S8_finalize):
                return orig_hybrid_finalize(
                    pdf_info_list, hybrid_pipeline_model, _ocr_enable, _vlm_ocr_enable
                )

        fin_h.__mineru_stage_bench_hybrid_fin__ = True  # type: ignore[attr-defined]
        hm.finalize_middle_json = fin_h

    if not getattr(hm._apply_post_ocr, "__mineru_stage_bench_hybrid_post__", False):
        orig_hybrid_post_ocr = hm._apply_post_ocr

        def post_h(pdf_info_list: Any, hybrid_pipeline_model: Any) -> Any:
            with tracer.span(S.S8_post_ocr):
                return orig_hybrid_post_ocr(pdf_info_list, hybrid_pipeline_model)

        post_h.__mineru_stage_bench_hybrid_post__ = True  # type: ignore[attr-defined]
        hm._apply_post_ocr = post_h


def _install_model_clean_hooks(tracer: StageTracer) -> None:
    import mineru.utils.model_utils as mu

    if not getattr(mu.clean_memory, "__mineru_stage_bench_wrapped__", False):
        _orig_clean_memory = mu.clean_memory

        def w(device: Any = None, _o=_orig_clean_memory) -> Any:
            with tracer.span(S.S10_clean_memory):
                return _o(device)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        mu.clean_memory = w

    if not getattr(mu.clean_vram, "__mineru_stage_bench_wrapped__", False):
        _orig_clean_vram = mu.clean_vram

        def w(*args: Any, _o=_orig_clean_vram, **kwargs: Any) -> Any:
            with tracer.span(S.S10_clean_vram):
                return _o(*args, **kwargs)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        mu.clean_vram = w


def _install_pipeline_batch_hooks(tracer: StageTracer) -> None:
    from mineru.backend.hybrid import hybrid_analyze as hybrid_module
    from mineru.backend.pipeline import batch_analyze as batch_module
    from mineru.backend.pipeline import pipeline_analyze as pipeline_module
    from mineru.backend.pipeline.model_list import AtomicModel
    from mineru.backend.vlm import vlm_analyze as vlm_module

    if getattr(pipeline_module.load_images_from_pdf_doc, "__mineru_stage_bench_wrapped__", False):
        return

    original_load_images = pipeline_module.load_images_from_pdf_doc

    def traced_load_images(*args: Any, **kwargs: Any) -> Any:
        tracer.update_context(
            page_start=kwargs.get("start_page_id"),
            page_end=kwargs.get("end_page_id"),
        )
        with tracer.span(
            S.S4_pdf_rasterize,
            start_page_id=kwargs.get("start_page_id"),
            end_page_id=kwargs.get("end_page_id"),
        ):
            return original_load_images(*args, **kwargs)

    traced_load_images.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
    pipeline_module.load_images_from_pdf_doc = traced_load_images
    hybrid_module.load_images_from_pdf_doc = traced_load_images

    original_classify = pipeline_module.classify

    def traced_classify(*args: Any, **kwargs: Any) -> Any:
        with tracer.span(S.S1_pdf_rewrite, kind="pdf_classify"):
            return original_classify(*args, **kwargs)

    pipeline_module.classify = traced_classify
    hybrid_module.classify = traced_classify

    original_append = pipeline_module.append_batch_results_to_middle_json

    def traced_append(*args: Any, **kwargs: Any) -> Any:
        with tracer.span(S.S5_7_middle_json_append):
            return original_append(*args, **kwargs)

    pipeline_module.append_batch_results_to_middle_json = traced_append

    original_hybrid_append = hybrid_module.append_page_model_list_to_middle_json

    def traced_hybrid_append(*args: Any, **kwargs: Any) -> Any:
        with tracer.span(S.S5_7_middle_json_append):
            return original_hybrid_append(*args, **kwargs)

    hybrid_module.append_page_model_list_to_middle_json = traced_hybrid_append

    original_model_init = pipeline_module.custom_model_init

    def traced_model_init(*args: Any, **kwargs: Any) -> Any:
        with tracer.span(S.S3_pipeline_model_init):
            return original_model_init(*args, **kwargs)

    pipeline_module.custom_model_init = traced_model_init

    original_hybrid_get_model = hybrid_module.HybridModelSingleton.get_model

    def traced_hybrid_get_model(self: Any, lang: Any = None, formula_enable: Any = None) -> Any:
        key = (lang, formula_enable)
        with self._lock:
            exists = key in self._models
        if exists:
            return original_hybrid_get_model(self, lang=lang, formula_enable=formula_enable)
        with tracer.span(S.S3_hybrid_model_init):
            return original_hybrid_get_model(self, lang=lang, formula_enable=formula_enable)

    hybrid_module.HybridModelSingleton.get_model = traced_hybrid_get_model

    original_vlm_get_model = hybrid_module.ModelSingleton.get_model

    def traced_vlm_get_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        predictor = original_vlm_get_model(self, *args, **kwargs)
        _wrap_method(tracer, predictor, "batch_two_step_extract", S.S6_vlm_extract)
        _wrap_method(tracer, predictor, "aio_batch_two_step_extract", S.S6_vlm_extract)
        return predictor

    hybrid_module.ModelSingleton.get_model = traced_vlm_get_model
    vlm_module.ModelSingleton.get_model = traced_vlm_get_model

    original_hybrid_ocr_classify = hybrid_module.ocr_classify

    def traced_hybrid_ocr_classify(*args: Any, **kwargs: Any) -> Any:
        with tracer.span(S.S1_pdf_rewrite, kind="ocr_classify"):
            return original_hybrid_ocr_classify(*args, **kwargs)

    hybrid_module.ocr_classify = traced_hybrid_ocr_classify

    original_process_ocr_formulas = hybrid_module._process_ocr_and_formulas

    def traced_process_ocr_formulas(*args: Any, **kwargs: Any) -> Any:
        with tracer.span(S.S7_hybrid_pipeline_sidecar):
            return original_process_ocr_formulas(*args, **kwargs)

    hybrid_module._process_ocr_and_formulas = traced_process_ocr_formulas

    original_hybrid_ocr_det = hybrid_module.ocr_det

    def traced_hybrid_ocr_det(*args: Any, **kwargs: Any) -> Any:
        with tracer.span(S.S7_ocr_det):
            return original_hybrid_ocr_det(*args, **kwargs)

    hybrid_module.ocr_det = traced_hybrid_ocr_det

    original_batch_call = batch_module.BatchAnalyze.__call__

    def traced_batch_call(self: Any, images_with_extra_info: Any) -> Any:
        tracer.update_context(batch_size=len(images_with_extra_info or []))
        with tracer.span(S.S5_batch_image_analyze, page_count=len(images_with_extra_info or [])):
            return original_batch_call(self, images_with_extra_info)

    batch_module.BatchAnalyze.__call__ = traced_batch_call

    original_get_atom_model = batch_module.AtomModelSingleton.get_atom_model

    def ocr_classifier(args: Any, kwargs: Any) -> str:
        kw = kwargs or {}
        if kw.get("det") is True and kw.get("rec") is True:
            return S.S5_6_seal_ocr
        if kw.get("det") is False:
            return S.S5_5_text_ocr_rec
        if kw.get("rec") is False:
            return S.S5_4_text_ocr_det
        return S.S5_5_text_ocr_rec

    def traced_get_atom_model(self: Any, atom_model_name: Any, **kwargs: Any) -> Any:
        model = original_get_atom_model(self, atom_model_name, **kwargs)
        name = atom_model_name.value if hasattr(atom_model_name, "value") else str(atom_model_name)

        if atom_model_name == AtomicModel.Layout or name == "layout":
            _wrap_method(tracer, model, "batch_predict", S.S5_1_layout)
        elif atom_model_name == AtomicModel.MFR or name == "mfr":
            _wrap_method(tracer, model, "batch_predict", S.S5_2_mfr)
        elif atom_model_name == AtomicModel.OCR or name == "ocr":
            _wrap_method(tracer, model, "ocr", S.S5_4_text_ocr_det, ocr_classifier)
            if hasattr(model, "text_detector"):
                _wrap_method(tracer, model.text_detector, "batch_predict", S.S5_4_text_ocr_det)
        elif atom_model_name == AtomicModel.TableCls or name == "table_cls":
            _wrap_method(tracer, model, "batch_predict", S.S5_3b_table_cls)
        elif atom_model_name == AtomicModel.ImgOrientationCls or name == "img_orientation_cls":
            _wrap_method(tracer, model, "batch_predict", S.S5_3a_table_ori_cls)
            _wrap_method(tracer, model, "predict", S.S5_3a_table_ori_cls)
        elif atom_model_name == AtomicModel.WirelessTable or name == "wireless_table":
            _wrap_method(tracer, model, "batch_predict", S.S5_3e_table_wireless)
        elif atom_model_name == AtomicModel.WiredTable or name == "wired_table":
            _wrap_method(tracer, model, "predict", S.S5_3f_table_wired)

        return model

    batch_module.AtomModelSingleton.get_atom_model = traced_get_atom_model


def _install_vlm_entrypoints(tracer: StageTracer, async_engine: bool) -> None:
    import mineru.backend.vlm.vlm_analyze as vlm

    if async_engine:
        if getattr(vlm.aio_doc_analyze, "__mineru_stage_bench_wrapped__", False):
            return
        orig = vlm.aio_doc_analyze

        async def w(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(S.S6_vlm_extract):
                return await orig(*args, **kwargs)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        vlm.aio_doc_analyze = w
    else:
        if getattr(vlm.doc_analyze, "__mineru_stage_bench_wrapped__", False):
            return
        orig = vlm.doc_analyze

        def w(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(S.S6_vlm_extract):
                return orig(*args, **kwargs)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        vlm.doc_analyze = w


def _install_office_hooks(tracer: StageTracer) -> None:
    import mineru.backend.office.docx_analyze as dx
    import mineru.backend.office.pptx_analyze as px
    import mineru.backend.office.xlsx_analyze as sx

    def wrap(mod: Any, fname: str, stage: str) -> None:
        orig = getattr(mod, fname)
        if getattr(orig, "__mineru_stage_bench_wrapped__", False):
            return

        def w(*args: Any, **kwargs: Any) -> Any:
            with tracer.span(stage):
                return orig(*args, **kwargs)

        w.__mineru_stage_bench_wrapped__ = True  # type: ignore[attr-defined]
        setattr(mod, fname, w)

    wrap(dx, "office_docx_analyze", S.S2_docx)
    wrap(px, "office_pptx_analyze", S.S2_pptx)
    wrap(sx, "office_xlsx_analyze", S.S2_xlsx)


def install_hooks(tracer: StageTracer, backend: str) -> None:
    _install_common_io_hooks(tracer)
    _install_process_output(tracer)
    _install_pipeline_finalize_inner(tracer)
    _sync_pipeline_finalize()
    _install_model_clean_hooks(tracer)

    if backend == "office":
        _install_office_hooks(tracer)
        return

    if backend.startswith("hybrid-"):
        _install_hybrid_middle_hooks(tracer)
        _sync_hybrid_finalize()
        _install_pipeline_batch_hooks(tracer)
        _install_vlm_entrypoints(tracer, async_engine=backend.endswith("async-engine"))
        return

    if backend == "pipeline":
        _install_pipeline_batch_hooks(tracer)
        return

    if backend.startswith("vlm-"):
        _install_pipeline_batch_hooks(tracer)
        _install_vlm_entrypoints(tracer, async_engine=backend.endswith("async-engine"))
        return
