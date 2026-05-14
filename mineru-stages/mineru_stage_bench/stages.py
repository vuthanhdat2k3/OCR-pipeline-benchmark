from __future__ import annotations

from typing import Final

# --- Stage taxonomy (Requirement 1) ---

S0_ingest: Final = "S0_ingest"
S1_pdf_rewrite: Final = "S1_pdf_rewrite"

S2_docx: Final = "S2_docx"
S2_pptx: Final = "S2_pptx"
S2_xlsx: Final = "S2_xlsx"

S3_pipeline_model_init: Final = "S3_pipeline_model_init"
S3_vlm_predictor_init: Final = "S3_vlm_predictor_init"
S3_hybrid_model_init: Final = "S3_hybrid_model_init"

S4_pdf_rasterize: Final = "S4_pdf_rasterize"

S5_1_layout: Final = "S5_1_layout"
S5_2_mfr: Final = "S5_2_mfr"
S5_3a_table_ori_cls: Final = "S5_3a_table_ori_cls"
S5_3b_table_cls: Final = "S5_3b_table_cls"
S5_3c_table_ocr_det: Final = "S5_3c_table_ocr_det"
S5_3d_table_ocr_rec: Final = "S5_3d_table_ocr_rec"
S5_3e_table_wireless: Final = "S5_3e_table_wireless"
S5_3f_table_wired: Final = "S5_3f_table_wired"
S5_3g_table_html_clean: Final = "S5_3g_table_html_clean"
S5_4_text_ocr_det: Final = "S5_4_text_ocr_det"
S5_5_text_ocr_rec: Final = "S5_5_text_ocr_rec"
S5_6_seal_ocr: Final = "S5_6_seal_ocr"
S5_7_middle_json_append: Final = "S5_7_middle_json_append"

S5_batch_image_analyze: Final = "S5_batch_image_analyze"

S6_vlm_extract: Final = "S6_vlm_extract"
S6_vlm_step1_structure: Final = "S6_vlm_step1_structure"
S6_vlm_step2_extract: Final = "S6_vlm_step2_extract"

S7_hybrid_pipeline_sidecar: Final = "S7_hybrid_pipeline_sidecar"
S7_mask_regions: Final = "S7_mask_regions"
S7_inline_formula_layout: Final = "S7_inline_formula_layout"
S7_inline_formula_mfr: Final = "S7_inline_formula_mfr"
S7_ocr_det: Final = "S7_ocr_det"
S7_ocr_rec: Final = "S7_ocr_rec"

S8_finalize: Final = "S8_finalize"
S8_post_ocr: Final = "S8_post_ocr"
S8_optimize_formula_number: Final = "S8_optimize_formula_number"
S8_para_split: Final = "S8_para_split"
S8_cross_page_table_merge: Final = "S8_cross_page_table_merge"
S8_llm_aided_title: Final = "S8_llm_aided_title"
S8_post_block_process: Final = "S8_post_block_process"

S9_export_md: Final = "S9_export_md"
S9_export_content_list: Final = "S9_export_content_list"
S9_export_middle_json: Final = "S9_export_middle_json"
S9_export_model_json: Final = "S9_export_model_json"
S9_export_orig: Final = "S9_export_orig"
S9_export_layout_bbox: Final = "S9_export_layout_bbox"
S9_export_span_bbox: Final = "S9_export_span_bbox"
S9_export_bundle: Final = "S9_export_bundle"
S9_image_dump: Final = "S9_image_dump"

S10_clean_vram: Final = "S10_clean_vram"
S10_clean_memory: Final = "S10_clean_memory"

ALL_STAGE_IDS: frozenset[str] = frozenset(
    {
        S0_ingest,
        S1_pdf_rewrite,
        S2_docx,
        S2_pptx,
        S2_xlsx,
        S3_pipeline_model_init,
        S3_vlm_predictor_init,
        S3_hybrid_model_init,
        S4_pdf_rasterize,
        S5_1_layout,
        S5_2_mfr,
        S5_3a_table_ori_cls,
        S5_3b_table_cls,
        S5_3c_table_ocr_det,
        S5_3d_table_ocr_rec,
        S5_3e_table_wireless,
        S5_3f_table_wired,
        S5_3g_table_html_clean,
        S5_4_text_ocr_det,
        S5_5_text_ocr_rec,
        S5_6_seal_ocr,
        S5_7_middle_json_append,
        S5_batch_image_analyze,
        S6_vlm_extract,
        S6_vlm_step1_structure,
        S6_vlm_step2_extract,
        S7_hybrid_pipeline_sidecar,
        S7_mask_regions,
        S7_inline_formula_layout,
        S7_inline_formula_mfr,
        S7_ocr_det,
        S7_ocr_rec,
        S8_finalize,
        S8_post_ocr,
        S8_optimize_formula_number,
        S8_para_split,
        S8_cross_page_table_merge,
        S8_llm_aided_title,
        S8_post_block_process,
        S9_export_md,
        S9_export_content_list,
        S9_export_middle_json,
        S9_export_model_json,
        S9_export_orig,
        S9_export_layout_bbox,
        S9_export_span_bbox,
        S9_export_bundle,
        S9_image_dump,
        S10_clean_vram,
        S10_clean_memory,
    }
)

_S8_STAGES = frozenset(
    {
        S8_finalize,
        S8_post_ocr,
        S8_optimize_formula_number,
        S8_para_split,
        S8_cross_page_table_merge,
        S8_llm_aided_title,
        S8_post_block_process,
    }
)

_S9_STAGES = frozenset(
    {
        S9_export_md,
        S9_export_content_list,
        S9_export_middle_json,
        S9_export_model_json,
        S9_export_orig,
        S9_export_layout_bbox,
        S9_export_span_bbox,
        S9_export_bundle,
        S9_image_dump,
    }
)

_S5_STAGES = frozenset(
    {
        S5_1_layout,
        S5_2_mfr,
        S5_3a_table_ori_cls,
        S5_3b_table_cls,
        S5_3c_table_ocr_det,
        S5_3d_table_ocr_rec,
        S5_3e_table_wireless,
        S5_3f_table_wired,
        S5_3g_table_html_clean,
        S5_4_text_ocr_det,
        S5_5_text_ocr_rec,
        S5_6_seal_ocr,
        S5_7_middle_json_append,
        S5_batch_image_analyze,
    }
)

_S7_STAGES = frozenset(
    {
        S7_hybrid_pipeline_sidecar,
        S7_mask_regions,
        S7_inline_formula_layout,
        S7_inline_formula_mfr,
        S7_ocr_det,
        S7_ocr_rec,
    }
)

_S2_STAGES = frozenset({S2_docx, S2_pptx, S2_xlsx})

_S10_STAGES = frozenset({S10_clean_vram, S10_clean_memory})

_PIPELINE_STAGES = frozenset(
    {
        S0_ingest,
        S1_pdf_rewrite,
        S3_pipeline_model_init,
        S4_pdf_rasterize,
        *_S5_STAGES,
        *_S8_STAGES,
        *_S9_STAGES,
        *_S10_STAGES,
    }
)

_VLM_STAGES = frozenset(
    {
        S0_ingest,
        S1_pdf_rewrite,
        S3_vlm_predictor_init,
        S4_pdf_rasterize,
        S6_vlm_extract,
        S6_vlm_step1_structure,
        S6_vlm_step2_extract,
        *_S8_STAGES,
        *_S9_STAGES,
        *_S10_STAGES,
    }
)

_HYBRID_STAGES = frozenset(
    {
        S0_ingest,
        S1_pdf_rewrite,
        S3_vlm_predictor_init,
        S3_hybrid_model_init,
        S4_pdf_rasterize,
        S6_vlm_extract,
        S6_vlm_step1_structure,
        S6_vlm_step2_extract,
        *_S5_STAGES,
        *_S7_STAGES,
        *_S8_STAGES,
        *_S9_STAGES,
        *_S10_STAGES,
    }
)

_OFFICE_STAGES = frozenset(
    {
        S0_ingest,
        *_S2_STAGES,
        *_S9_STAGES,
    }
)

_VLM_HTTP_STAGES = frozenset(
    {
        S0_ingest,
        S1_pdf_rewrite,
        S6_vlm_extract,
        S6_vlm_step1_structure,
        S6_vlm_step2_extract,
        *_S8_STAGES,
        *_S9_STAGES,
    }
)

STAGE_APPLICABILITY: dict[str, frozenset[str]] = {
    "pipeline": _PIPELINE_STAGES,
    "vlm-vllm-engine": _VLM_STAGES,
    "vlm-vllm-async-engine": _VLM_STAGES,
    "vlm-transformers": _VLM_STAGES,
    "vlm-http-client": _VLM_HTTP_STAGES,
    "hybrid-vllm-engine": _HYBRID_STAGES,
    "hybrid-vllm-async-engine": _HYBRID_STAGES,
    "hybrid-auto-engine": _HYBRID_STAGES,
    "vlm-auto-engine": _VLM_STAGES,
    "office": _OFFICE_STAGES,
}

# Thứ tự hiển thị trong báo cáo (pipeline logic), span lạ ghép cuối theo tên.
STAGE_DISPLAY_ORDER: tuple[str, ...] = (
    S0_ingest,
    S1_pdf_rewrite,
    S2_docx,
    S2_pptx,
    S2_xlsx,
    S3_pipeline_model_init,
    S3_vlm_predictor_init,
    S3_hybrid_model_init,
    S4_pdf_rasterize,
    S5_batch_image_analyze,
    S5_1_layout,
    S5_2_mfr,
    S5_3a_table_ori_cls,
    S5_3b_table_cls,
    S5_3c_table_ocr_det,
    S5_3d_table_ocr_rec,
    S5_3e_table_wireless,
    S5_3f_table_wired,
    S5_3g_table_html_clean,
    S5_4_text_ocr_det,
    S5_5_text_ocr_rec,
    S5_6_seal_ocr,
    S5_7_middle_json_append,
    S6_vlm_extract,
    S6_vlm_step1_structure,
    S6_vlm_step2_extract,
    S7_hybrid_pipeline_sidecar,
    S7_mask_regions,
    S7_inline_formula_layout,
    S7_inline_formula_mfr,
    S7_ocr_det,
    S7_ocr_rec,
    S8_finalize,
    S8_post_ocr,
    S8_optimize_formula_number,
    S8_para_split,
    S8_cross_page_table_merge,
    S8_llm_aided_title,
    S8_post_block_process,
    S9_export_md,
    S9_export_content_list,
    S9_export_middle_json,
    S9_export_model_json,
    S9_export_orig,
    S9_export_layout_bbox,
    S9_export_span_bbox,
    S9_export_bundle,
    S9_image_dump,
    S10_clean_vram,
    S10_clean_memory,
)

_STAGE_ORDER_INDEX: dict[str, int] = {s: i for i, s in enumerate(STAGE_DISPLAY_ORDER)}

STAGE_DESCRIPTION_VI: dict[str, str] = {
    S0_ingest: "Đọc / chuẩn hóa đầu vào (PDF hoặc ảnh chuyển PDF).",
    S1_pdf_rewrite: "Viết lại PDF (PDFium), phân loại auto txt vs OCR nếu có.",
    S2_docx: "Phân tích tài liệu Word (.docx).",
    S2_pptx: "Phân tích PowerPoint (.pptx).",
    S2_xlsx: "Phân tích Excel (.xlsx).",
    S3_pipeline_model_init: "Khởi tạo bộ model pipeline (layout, OCR, bảng, công thức…).",
    S3_vlm_predictor_init: "Khởi tạo predictor VLM (vLLM/transformers…).",
    S3_hybrid_model_init: "Khởi tạo mô hình hybrid (pipeline phụ + VLM).",
    S4_pdf_rasterize: "Rasterize trang PDF → ảnh để inference.",
    S5_batch_image_analyze: "Vòng batch xử lý ảnh (pipeline) — vỏ bọc toàn bộ layout/OCR trong batch.",
    S5_1_layout: "Phát hiện layout / trích cấu trúc trang.",
    S5_2_mfr: "Nhận dạng công thức toán (MFR).",
    S5_3a_table_ori_cls: "Phân loại hướng bảng (table orientation).",
    S5_3b_table_cls: "Phân loại kiểu bảng.",
    S5_3c_table_ocr_det: "OCR detection vùng bảng.",
    S5_3d_table_ocr_rec: "OCR recognition ô/ký tự trong bảng.",
    S5_3e_table_wireless: "Bảng không kẻ dây (wireless table).",
    S5_3f_table_wired: "Bảng có kẻ dây (wired table).",
    S5_3g_table_html_clean: "Làm sạch HTML bảng (nếu có bước này).",
    S5_4_text_ocr_det: "OCR phát hiện văn bản thường.",
    S5_5_text_ocr_rec: "OCR nhận dạng văn bản thường.",
    S5_6_seal_ocr: "OCR con dấu / vùng seal.",
    S5_7_middle_json_append: "Gộp kết quả batch vào middle JSON.",
    S6_vlm_extract: "Suy luận VLM (trích layout/nội dung qua vision-language model).",
    S6_vlm_step1_structure: "VLM bước 1: cấu trúc (best-effort, nếu có hook).",
    S6_vlm_step2_extract: "VLM bước 2: trích nội dung (best-effort, nếu có hook).",
    S7_hybrid_pipeline_sidecar: "Hybrid: pipeline phụ xử lý công thức/OCR song song VLM.",
    S7_mask_regions: "Che vùng (mask) cho OCR.",
    S7_inline_formula_layout: "Layout công thức inline.",
    S7_inline_formula_mfr: "MFR cho công thức inline.",
    S7_ocr_det: "Hybrid: OCR detection.",
    S7_ocr_rec: "Hybrid: OCR recognition.",
    S8_finalize: "Hoàn thiện middle JSON (khối bọc finalize).",
    S8_post_ocr: "Post-OCR trên span còn thiếu.",
    S8_optimize_formula_number: "Tối ưu gán số công thức / loại block.",
    S8_para_split: "Tách/ghép đoạn văn.",
    S8_cross_page_table_merge: "Gộp bảng xuyên trang.",
    S8_llm_aided_title: "Tiêu đề hỗ trợ LLM (nếu bật cấu hình).",
    S8_post_block_process: "Hậu xử lý block (loại title, vertical text…).",
    S9_export_md: "Xuất Markdown.",
    S9_export_content_list: "Xuất content list JSON.",
    S9_export_middle_json: "Xuất middle.json.",
    S9_export_model_json: "Xuất model output JSON.",
    S9_export_orig: "Xuất file gốc (PDF/office).",
    S9_export_layout_bbox: "Xuất PDF/layout bbox visualization.",
    S9_export_span_bbox: "Xuất span bbox visualization.",
    S9_export_bundle: "Gói export (nếu dùng).",
    S9_image_dump: "Dump ảnh crop (nếu bật).",
    S10_clean_vram: "Dọn VRAM GPU.",
    S10_clean_memory: "Giải phóng RAM heap/process.",
}


def stage_report_sort_key(stage_name: str) -> tuple[int, str]:
    idx = _STAGE_ORDER_INDEX.get(stage_name)
    if idx is None:
        return (len(STAGE_DISPLAY_ORDER) + 1000, stage_name)
    return (idx, stage_name)


def stage_description_vi(stage_name: str) -> str:
    return STAGE_DESCRIPTION_VI.get(stage_name, "Span không có trong taxonomy mặc định; xem trace metadata.")
