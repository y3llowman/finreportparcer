"""Извлечение контента из МСФО PDF: классификация страниц, pymupdf4llm, PaddleOCR-VL, кэш и рендер PNG."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pymupdf

try:
    import pymupdf4llm  # type: ignore
except ImportError:  # pragma: no cover - optional when only OCR/date utilities are used
    pymupdf4llm = None  # type: ignore

from src.text_repair import (
    EdgeClippingInfo,
    detect_edge_clipping_from_json,
    repair_clipped_markdown,
    repair_shifted_html_tables,
    resolve_hierarchical_table_labels,
)

logger = logging.getLogger(__name__)

PageType = Literal["text", "scan", "empty"]

RU_MARKERS: tuple[str, ...] = (
    " и ",
    " в ",
    " на ",
    " не ",
    " по ",
    " от ",
    " или ",
    " для ",
    " что ",
    " с ",
)


@dataclass
class ExtractedPage:
    """Результат извлечения одной страницы PDF."""

    page_idx: int  # 0-based индекс страницы в PDF
    page_num: int  # 1-based номер страницы
    page_type: PageType
    markdown: str
    source: Literal["pymupdf4llm", "paddleocr_vl", "empty", "skipped_ocr", "skipped_no_table"]
    chars: int
    images: int
    img_coverage: float
    reason: str
    orientation_angle: int = 0  # Обнаруженный угол наклона страницы (0, 90, 180, 270)
    edge_clipping: str | None = None  # None | 'left' | 'right' | 'both'


@dataclass
class ExtractedDocument:
    """Полный результат извлечения PDF-отчета."""

    pdf_path: str
    file_hash: str
    total_pages: int
    pages: list[ExtractedPage]
    from_cache: bool = False

    def get_page(self, page_idx: int) -> ExtractedPage:
        return self.pages[page_idx]

    @property
    def text_page_indices(self) -> list[int]:
        return [p.page_idx for p in self.pages if p.page_type == "text"]

    @property
    def scan_page_indices(self) -> list[int]:
        return [p.page_idx for p in self.pages if p.page_type == "scan"]


def compute_file_hash(pdf_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Вычисляет SHA-256 хэш PDF-файла для детерминированного кэширования."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


_OCR_GARBAGE_TOKEN_RE = re.compile(
    r"[а-яёА-ЯЁ][a-zA-Z0-9~^•\\/|]+[а-яёА-ЯЁ]|[a-zA-Z][а-яёА-ЯЁ]{2,}|[а-яёА-ЯЁ]{2,}[a-zA-Z]"
)


def is_readable_text(text: str, *, has_fullpage_image: bool = False) -> bool:
    """Проверяет, что текстовый слой читаемый (нет битой кодировки / кривого встроенного OCR)."""
    if not text:
        return False
    if text.count("\ufffd") / max(len(text), 1) > 0.05:
        return False
    ru_letters = re.sub(r"[^а-яё]", "", text.lower())
    if len(ru_letters) >= 200:
        padded = f" {re.sub(r'\s+', ' ', text.lower())} "
        if sum(padded.count(m) for m in RU_MARKERS) < 3:
            return False

    # Детекция битого встроенного OCR (цифры/латиница/спецсимволы внутри кириллических слов)
    cyr_words = [w for w in re.findall(r"\S+", text) if re.search(r"[а-яёА-ЯЁ]", w)]
    if len(cyr_words) >= 30:
        garbage_cnt = sum(1 for w in cyr_words if _OCR_GARBAGE_TOKEN_RE.search(w))
        garbage_ratio = garbage_cnt / len(cyr_words)
        if garbage_ratio >= 0.06:
            return False
        if has_fullpage_image and garbage_cnt >= 3 and garbage_ratio >= 0.015:
            return False
    return True


def classify_pdf_pages(
    pdf_path: str | Path,
    min_alnum_chars: int = 30,
    scan_img_threshold: float = 0.3,
) -> pd.DataFrame:
    """Классифицирует страницы PDF: 'text' (машинный текст), 'scan' (скан) или 'empty'."""
    records: list[dict[str, Any]] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for idx, page in enumerate(doc):
            raw_text = page.get_text("text").strip()
            char_count = len(re.sub(r"\s+", "", raw_text))
            alnum_count = len(re.findall(r"[а-яёa-z0-9]", raw_text.lower()))

            images = page.get_images(full=True)
            page_area = page.rect.width * page.rect.height
            max_img_cov = 0.0
            if page_area > 0 and images:
                for img in images:
                    for rect in page.get_image_rects(img[0]):
                        clipped = rect & page.rect
                        if not clipped.is_empty:
                            max_img_cov = max(
                                max_img_cov,
                                (clipped.width * clipped.height) / page_area,
                            )

            readable = is_readable_text(raw_text, has_fullpage_image=(max_img_cov >= 0.5))

            if char_count == 0 and not images:
                page_type: PageType = "empty"
                reason = "нет текста и изображений"
            elif alnum_count < min_alnum_chars and max_img_cov >= scan_img_threshold:
                page_type = "scan"
                reason = "растровое изображение без текстового слоя"
            elif char_count > 0 and not readable:
                page_type = "scan"
                reason = "нечитаемый / битый текстовый слой"
            elif alnum_count == 0 and images:
                page_type = "scan"
                reason = "только изображения"
            else:
                page_type = "text"
                reason = "машинный текстовый слой"

            records.append(
                {
                    "page_idx": idx,
                    "page_num": idx + 1,
                    "type": page_type,
                    "chars": char_count,
                    "images": len(images),
                    "img_coverage": round(max_img_cov, 2),
                    "reason": reason,
                    "preview": re.sub(r"\s+", " ", raw_text)[:60],
                }
            )

    return pd.DataFrame(records)


def detect_text_page_orientation(page: pymupdf.Page) -> int:
    """Определяет ориентацию текста на текстовой странице PDF (0, 90, 180, 270).

    Возвращает угол в той же конвенции, что и PP-LCNet_x1_0_doc_ori:
    - 0: обычный горизонтальный текст слева направо;
    - 270: текст повернут на 90° против часовой (снизу вверх, как боковая таблица) -> нужен поворот +90° по часовой;
    - 90: текст повернут на 90° по часовой (сверху вниз) -> нужен поворот +270° по часовой;
    - 180: текст перевернут вверх ногами.
    """
    counts = {0: 0, 90: 0, 180: 0, 270: 0}
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            chars = sum(len(s.get("text", "").strip()) for s in line.get("spans", []))
            if chars == 0:
                continue
            if abs(dx) >= abs(dy):
                angle = 0 if dx >= 0 else 180
            else:
                angle = 270 if dy < 0 else 90
            counts[angle] += chars

    total = sum(counts.values())
    if total == 0:
        return 0
    dominant_angle = max(counts, key=lambda a: counts[a])
    # Считаем страницу повернутой, только если подавляющее большинство символов (>65%) идет не горизонтально
    if dominant_angle != 0 and counts[dominant_angle] / total >= 0.65:
        return dominant_angle
    return 0


def render_page_to_png(
    pdf_path: str | Path,
    page_idx: int,
    dpi: int = 220,
    output_path: str | Path | None = None,
    orientation_angle: int = 0,
) -> bytes:
    """Рендерит страницу PDF (0-based `page_idx`) в PNG-байты через PyMuPDF для Vision LLM fallback.

    Если `orientation_angle` (0/90/180/270) отличен от 0, автоматически доворачивает
    изображение в нормальную горизонтальную ориентацию: `(360 - orientation_angle) % 360`.
    """
    with pymupdf.open(str(pdf_path)) as doc:
        if page_idx < 0 or page_idx >= len(doc):
            raise IndexError(
                f"page_idx={page_idx} выходит за пределы документа (страниц: {len(doc)})"
            )
        page = doc[page_idx]
        correction_cw = (360 - int(orientation_angle)) % 360
        if correction_cw:
            zoom = dpi / 72.0
            mat = pymupdf.Matrix(zoom, zoom).prerotate(correction_cw)
            pix = page.get_pixmap(matrix=mat, alpha=False)
        else:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
        png_bytes = pix.tobytes("png")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png_bytes)
        logger.debug("Сохранен рендер стр. %d (rot=%d) -> %s", page_idx + 1, correction_cw, out)

    return png_bytes


def _export_single_page_pdf(
    pdf_path: str | Path,
    page_idx: int,
    dest_path: Path,
    *,
    extra_rotation_cw: int = 0,
) -> Path:
    """Вырезает одну страницу PDF в отдельный файл (опционально поворачивая в горизонтальную ориентацию)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(pdf_path)) as src_doc:
        single_doc = pymupdf.open()
        single_doc.insert_pdf(src_doc, from_page=page_idx, to_page=page_idx)
        if extra_rotation_cw % 360:
            p = single_doc[0]
            p.set_rotation((p.rotation + extra_rotation_cw) % 360)
        single_doc.save(str(dest_path))
        single_doc.close()
    return dest_path


def _extract_orientation_from_ocr_result(res: Any) -> int:
    """Извлекает угол ориентации (0/90/180/270), найденный PP-LCNet_x1_0_doc_ori внутри PaddleOCR/PaddleOCRVL."""
    r = getattr(res, "res", res)
    if hasattr(r, "get"):
        pre = r.get("doc_preprocessor_res")
        if pre is None and hasattr(r.get("res"), "get"):
            pre = r.get("res").get("doc_preprocessor_res")
        if hasattr(pre, "get") and pre.get("angle") is not None:
            try:
                return int(pre["angle"]) % 360
            except (TypeError, ValueError):
                return 0
    return 0


def _extract_markdown_from_ocr_result(res: Any, md_path: Path) -> str:
    """Читает сохраненный Markdown от PaddleOCRVL, либо собирает из parsing_res_list."""
    if md_path.exists():
        content = md_path.read_text(encoding="utf-8")
        if content.strip():
            return content

    # Запасной путь: извлечение блоков из словаря результата
    res_dict = getattr(res, "res", None)
    if res_dict is None and isinstance(res, dict):
        res_dict = res.get("res", res)
    if isinstance(res_dict, dict):
        blocks = res_dict.get("parsing_res_list", [])
        parts = [
            str(b.get("block_content", "")).strip()
            for b in blocks
            if isinstance(b, dict) and str(b.get("block_content", "")).strip()
        ]
        return "\n\n".join(parts)
    return ""


# Не игнорируем `header` — в МСФО там находятся заголовок формы, дата периода и масштаб (млн/тыс. руб.)!
_OCR_MARKDOWN_IGNORE_LABELS: list[str] = [
    "number",
    "footnote",
    "footer",
    "footer_image",
    "aside_text",
]


def _prepend_missing_headers_from_json(markdown: str, json_path: Path) -> str:
    """Дописывает в начало Markdown блоки `header` из `page_N.json`, если save_to_markdown их отбросил."""
    if not json_path.exists():
        return markdown
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return markdown

    blocks = data.get("parsing_res_list")
    if blocks is None and isinstance(data.get("res"), dict):
        blocks = data["res"].get("parsing_res_list")
    if not isinstance(blocks, list):
        return markdown

    header_texts: list[str] = []
    md_low = markdown.lower()
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("block_label") == "header":
            txt = str(b.get("block_content", "")).strip()
            if txt and txt.lower()[:40] not in md_low:
                header_texts.append(txt)

    if not header_texts:
        return markdown
    return "\n\n".join(header_texts) + "\n\n" + markdown


def _detect_scan_pages_with_tables(
    pdf_path: Path,
    scan_page_indices: list[int],
    doc_cache_dir: Path,
    *,
    always_keep_first_pages: int = 14,
) -> tuple[list[int], list[int]]:
    """Быстрый GPU-предфильтр через `PP-DocLayoutV3` (~0.17 сек/стр.): отделяет страницы с таблицами от текстовых сканов."""
    keep: list[int] = []
    skipped: list[int] = []

    to_check: list[int] = []
    for idx in scan_page_indices:
        if idx < always_keep_first_pages:
            keep.append(idx)
        else:
            to_check.append(idx)

    if not to_check:
        return keep, skipped

    logger.info(
        "Быстрый предфильтр таблиц (PP-DocLayoutV3) для %d скан-страниц...",
        len(to_check),
    )
    from paddleocr import LayoutDetection

    detector = LayoutDetection(model_name="PP-DocLayoutV3")
    preview_dir = doc_cache_dir / "tmp_layout_check"
    preview_dir.mkdir(parents=True, exist_ok=True)

    for idx in to_check:
        page_num = idx + 1
        preview_png = preview_dir / f"p_{page_num}.png"
        render_page_to_png(pdf_path, page_idx=idx, dpi=120, output_path=preview_png)
        preds = list(detector.predict(str(preview_png)))
        boxes = preds[0].get("boxes", []) if preds else []
        has_table = any(str(b.get("label", "")).lower() == "table" for b in boxes)
        if has_table:
            keep.append(idx)
        else:
            skipped.append(idx)

    logger.info(
        "Предфильтр таблиц завершен: к OCR допущено %d стр., пропущено без таблиц %d стр. %s",
        len(keep),
        len(skipped),
        [i + 1 for i in skipped],
    )
    return sorted(keep), sorted(skipped)


# Ленивый процессный синглтон GPU-пайплайна PaddleOCR(lang='ru'), чтобы не перегружать VRAM на каждом PDF
_SHARED_PADDLE_OCR: Any | None = None

_NUM_CELL_RE = re.compile(r"^[\(\-\–\—]?\d[\d\s,.\u00a0]*\)?$")
_COL_HEADER_RE = re.compile(
    r"^(?:20\d{2}\s*(?:г\.?|год)?|(?:на\s+)?\d{1,2}\s+[а-яё]+\s+20\d{2}(?:\s*г\.?|\s*года)?|"
    r"за\s+(?:шесть|три|девять|двенадцать|\d+)\s+месяц\w*)",
    re.IGNORECASE,
)


def _cluster_column_centers_1d(xs: list[float], k: int, min_gap: float) -> list[float]:
    """Разбивает отсортированный список X-центров на `k` (2 или 3) кластера по наибольшим разрывам."""
    if len(xs) < k:
        return []
    s = sorted(xs)
    gaps = [(s[i + 1] - s[i], i) for i in range(len(s) - 1)]
    gaps.sort(key=lambda g: g[0], reverse=True)
    # Выбираем k-1 наибольших разрывов, каждый >= min_gap
    split_indices: list[int] = []
    for gap_val, idx in gaps:
        if gap_val < min_gap:
            break
        split_indices.append(idx)
        if len(split_indices) == k - 1:
            break
    if len(split_indices) != k - 1:
        return []
    split_indices.sort()
    clusters: list[list[float]] = []
    start = 0
    for sp in split_indices:
        clusters.append(s[start : sp + 1])
        start = sp + 1
    clusters.append(s[start:])
    if any(not cl for cl in clusters):
        return []
    return [sum(cl) / len(cl) for cl in clusters]


def _get_shared_paddle_ocr() -> Any:
    """Возвращает общий GPU-экземпляр `PaddleOCR(lang='ru')` (PP-OCRv5_server_det + eslav_PP-OCRv5_mobile_rec)."""
    global _SHARED_PADDLE_OCR
    if _SHARED_PADDLE_OCR is None:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        logger.info(
            "Инициализация PaddleOCR(lang='ru', PP-OCRv5 + doc_ori) на GPU (однократно на процесс)..."
        )
        from paddleocr import PaddleOCR

        _SHARED_PADDLE_OCR = PaddleOCR(
            lang="ru",
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    return _SHARED_PADDLE_OCR


def format_paddleocr_boxes_to_markdown(res_dict: dict[str, Any]) -> str:
    """Собирает геометрически выровненный Markdown/таблицу из `rec_texts` и `rec_boxes` PaddleOCR.

    - Кластеризует текстовые боксы в визуальные строки по `y_center` (полностью исключает
      вертикальный сдвиг строк и разрезание таблиц без горизонтальных линий).
    - На стандартных 2-колоночных формах МСФО (Баланс/ОПУ/ДДС) определяет X-центры двух
      числовых колонок и подставляет `—` в пустой слот, сохраняя принадлежность числа к периоду.
    - На таблицах с 3+ числовыми колонками (Движение капитала, график погашения долга)
      сохраняет все столбцы через ` | ` без схлопывания.
    """
    texts = res_dict.get("rec_texts")
    boxes = res_dict.get("rec_boxes")
    if texts is None or boxes is None or len(texts) == 0:
        return ""

    items: list[tuple[float, float, float, float, float, float, str]] = []
    heights: list[float] = []
    max_x = 0.0
    for txt, box in zip(texts, boxes):
        clean_txt = str(txt).strip()
        if not clean_txt or len(box) < 4:
            continue
        x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        h = max(1.0, y1 - y0)
        yc = 0.5 * (y0 + y1)
        items.append((yc, x0, x1, y0, y1, h, clean_txt))
        heights.append(h)
        if x1 > max_x:
            max_x = x1

    if not items:
        return ""

    heights.sort()
    med_h = heights[len(heights) // 2]
    y_tol = max(6.0, med_h * 0.55)

    # 1. Кластеризация боксов в визуальные строки по Y
    items.sort(key=lambda t: t[0])
    rows: list[list[tuple[float, float, float, float, float, float, str]]] = []
    for it in items:
        if not rows:
            rows.append([it])
            continue
        cur_y = sum(x[0] for x in rows[-1]) / len(rows[-1])
        if abs(it[0] - cur_y) <= y_tol:
            rows[-1].append(it)
        else:
            rows.append([it])

    # 2. Склейка горизонтально близких фрагментов внутри одной строки
    merged_rows: list[list[tuple[float, float, str]]] = []
    for r in rows:
        r.sort(key=lambda t: t[1])
        cells: list[tuple[float, float, str]] = []
        for it in r:
            _, x0, x1, _, _, _, txt = it
            if cells and (x0 - cells[-1][1]) < med_h * 1.4:
                prev_x0, prev_x1, prev_txt = cells[-1]
                cells[-1] = (prev_x0, max(prev_x1, x1), f"{prev_txt} {txt}")
            else:
                cells.append((x0, x1, txt))
        merged_rows.append(cells)

    # 3. Определяем X-центры числовых колонок (поддерживаем 2- и 3-колоночные формы МСФО,
    #    включая сильно зацензуренные таблицы по ПП РФ № 1102 с опорой на шапку дат/годов!)
    right_num_counts: Counter[int] = Counter()
    right_num_x_by_k: dict[int, list[float]] = {2: [], 3: []}
    header_col_x: list[float] = []
    note_col_xs: list[float] = []
    for cells in merged_rows:
        for c in cells:
            if re.match(r"^(?:прим\.?|примечани[ея]|note[s]?)$", c[2].strip(), re.IGNORECASE):
                note_col_xs.append(0.5 * (c[0] + c[1]))
        nums_right = [c for c in cells if c[0] >= max_x * 0.42 and _NUM_CELL_RE.match(c[2])]
        hdrs_right = [c for c in cells if c[0] >= max_x * 0.42 and _COL_HEADER_RE.match(c[2])]
        if len(hdrs_right) in (2, 3):
            for c in hdrs_right:
                header_col_x.append(0.5 * (c[0] + c[1]))
        if len(nums_right) >= 2:
            # Отсекаем короткий номер примечания, если он стоит заметно левее числовых колонок
            if len(nums_right) in (3, 4) and len(re.sub(r"\D", "", nums_right[0][2])) <= 2 and nums_right[0][0] < max_x * 0.62:
                note_col_xs.append(0.5 * (nums_right[0][0] + nums_right[0][1]))
                data_nums = nums_right[1:]
            else:
                data_nums = nums_right
            k_cnt = len(data_nums)
            right_num_counts[k_cnt] += 1
            if k_cnt in (2, 3):
                for c in data_nums:
                    right_num_x_by_k[k_cnt].append(0.5 * (c[0] + c[1]))

    col_centers: list[float] = []
    min_col_gap = max(med_h * 1.5, max_x * 0.06)
    cnt2 = right_num_counts.get(2, 0)
    cnt3 = right_num_counts.get(3, 0)
    cnt4p = sum(v for k, v in right_num_counts.items() if k >= 4)

    if cnt3 >= 2 and cnt3 >= cnt2 and cnt3 >= cnt4p:
        col_centers = _cluster_column_centers_1d(right_num_x_by_k[3], 3, min_col_gap)
    elif cnt2 >= 2 and cnt2 >= cnt4p:
        col_centers = _cluster_column_centers_1d(right_num_x_by_k[2], 2, min_col_gap)
    elif cnt2 == 1 and len(header_col_x) >= 2:
        # Сильно зацензуренная 2-колоночная таблица (например, ДДС с 1 открытой строкой + шапка `2023 | 2022`)
        col_centers = _cluster_column_centers_1d(right_num_x_by_k[2] + header_col_x, 2, min_col_gap)
    elif len(header_col_x) >= 2 and cnt4p == 0:
        target_k = 3 if (len(header_col_x) % 3 == 0 and len(header_col_x) >= 3) else 2
        col_centers = _cluster_column_centers_1d(header_col_x, target_k, min_col_gap)

    note_col_center: float | None = None
    if note_col_xs and col_centers:
        valid_notes = [x for x in note_col_xs if x < col_centers[0] - min_col_gap * 0.5]
        if valid_notes:
            valid_notes.sort()
            note_col_center = valid_notes[len(valid_notes) // 2]

    lines: list[str] = []
    n_cols = len(col_centers)
    for cells in merged_rows:
        if n_cols in (2, 3):
            left_parts: list[str] = []
            col_slots: list[list[str]] = [[] for _ in range(n_cols)]
            has_num_slot = False
            col_step = col_centers[1] - col_centers[0]
            col_boundary_left = col_centers[0] - min(col_step * 0.48, max_x * 0.14)
            if note_col_center is not None:
                col_boundary_left = max(col_boundary_left, 0.5 * (note_col_center + col_centers[0]))
            for x0, x1, txt in cells:
                xc = 0.5 * (x0 + x1)
                if xc >= col_boundary_left and (
                    _NUM_CELL_RE.match(txt) or _COL_HEADER_RE.match(txt) or txt in ("-", "–", "—")
                ):
                    slot_idx = min(range(n_cols), key=lambda idx: abs(xc - col_centers[idx]))
                    if txt not in ("-", "–", "—"):
                        col_slots[slot_idx].append(txt)
                    has_num_slot = True
                else:
                    left_parts.append(txt)
            if has_num_slot:
                left_str = " | ".join(left_parts)
                slot_strs = [" ".join(s) if s else "—" for s in col_slots]
                joined_slots = " | ".join(slot_strs)
                lines.append(f"{left_str} | {joined_slots}" if left_str else f"| {joined_slots}")
                continue
        lines.append(" | ".join(c[2] for c in cells))

    return "\n".join(lines)


def _run_paddle_ocr_on_scans(
    pdf_path: Path,
    scan_page_indices: list[int],
    doc_cache_dir: Path,
    ocr_pipeline: Any | None = None,
    *,
    ocr_tables_only: bool = True,
) -> tuple[dict[int, str], dict[int, int], set[int], dict[int, str | None]]:
    """Распознает скан-страницы на GPU с автоопределением ориентации (90/180/270°).

    По умолчанию (`ocr_pipeline is None`) использует быстрый координатный `PaddleOCR(lang='ru')`
    (PP-OCRv5_server_det + eslav_PP-OCRv5_mobile_rec, ~0.5–0.8 сек/стр., общий синглтон в VRAM),
    собирая геометрически точные строки по оси Y без сдвигов и разрезания таблиц.
    Если явно передан `ocr_pipeline` (например, в тестах или кастомный `PaddleOCRVL`),
    используется совместимый интерфейс `predict(single_pdf)` + `save_to_json/save_to_markdown`.
    """
    if not scan_page_indices:
        return {}, {}, set(), {}

    skipped_no_table: set[int] = set()
    target_indices = list(scan_page_indices)

    tmp_scans_dir = doc_cache_dir / "tmp_scans"
    tmp_scans_dir.mkdir(parents=True, exist_ok=True)

    results: dict[int, str] = {}
    orientations: dict[int, int] = {}
    clippings: dict[int, str | None] = {}

    # Быстрый дефолтный путь: координатный PaddleOCR(lang='ru') на 180 DPI PNG
    if ocr_pipeline is None:
        paddle_ocr = _get_shared_paddle_ocr()
        logger.info(
            "GPU OCR (PaddleOCR PP-OCRv5 ru): распознавание %d скан-страниц...",
            len(target_indices),
        )
        with pymupdf.open(str(pdf_path)) as pdf_doc:
            for idx in target_indices:
                page_num = idx + 1
                md_path = doc_cache_dir / f"page_{page_num}.md"
                json_path = doc_cache_dir / f"page_{page_num}.json"
                png_path = tmp_scans_dir / f"page_{page_num}.png"

                pix = pdf_doc[idx].get_pixmap(dpi=180, alpha=False)
                img_width = int(pix.width)
                pix.save(str(png_path))

                preds = list(paddle_ocr.predict(str(png_path)))
                detected_angle = 0
                clip_info = EdgeClippingInfo()
                page_md_parts: list[str] = []

                for sub_idx, res in enumerate(preds):
                    if sub_idx == 0:
                        detected_angle = _extract_orientation_from_ocr_result(res)
                        if detected_angle:
                            logger.info(
                                "Стр. %d: обнаружен поворот страницы %d° -> автовыравнивание применено.",
                                page_num,
                                detected_angle,
                            )
                    target_json = (
                        json_path
                        if sub_idx == 0
                        else doc_cache_dir / f"page_{page_num}_{sub_idx}.json"
                    )
                    res.save_to_json(save_path=str(target_json))
                    # Дописываем ширину изображения в JSON для детекции клиппинга правого края
                    try:
                        saved_json = json.loads(target_json.read_text(encoding="utf-8"))
                        if isinstance(saved_json, dict) and "image_width" not in saved_json:
                            saved_json["image_width"] = img_width
                            target_json.write_text(
                                json.dumps(saved_json, ensure_ascii=False),
                                encoding="utf-8",
                            )
                    except Exception:
                        pass

                    res_dict = res if hasattr(res, "get") else getattr(res, "res", {})
                    part_md = format_paddleocr_boxes_to_markdown(res_dict)
                    if sub_idx == 0:
                        clip_info = detect_edge_clipping_from_json(target_json)
                        if clip_info.any_clipped:
                            part_md, n_fix = repair_clipped_markdown(part_md, clip_info)
                            logger.info(
                                "Стр. %d: обнаружен клиппинг края (%s) -> словарем восстановлено %d строк.",
                                page_num,
                                clip_info.label,
                                n_fix,
                            )
                            if clip_info.right_clipped:
                                logger.warning(
                                    "Стр. %d: клиппинг ПРАВОГО края — проверьте правую числовую колонку!",
                                    page_num,
                                )
                    part_md, n_hier = resolve_hierarchical_table_labels(part_md)
                    if n_hier > 0:
                        logger.debug("Стр. %d: развернуто %d иерархических подзаголовков.", page_num, n_hier)
                    page_md_parts.append(part_md)

                combined = "\n\n".join(p for p in page_md_parts if p).strip()
                md_path.write_text(combined, encoding="utf-8")
                results[idx] = combined
                orientations[idx] = detected_angle
                clippings[idx] = clip_info.label

        logger.info("GPU OCR (PaddleOCR PP-OCRv5 ru): завершено %d скан-страниц.", len(target_indices))
        return results, orientations, skipped_no_table, clippings

    # Явно переданный внешний пайплайн (например, моки в unit-тестах или кастомный PaddleOCRVL)
    for idx in target_indices:
        page_num = idx + 1
        md_path = doc_cache_dir / f"page_{page_num}.md"
        json_path = doc_cache_dir / f"page_{page_num}.json"

        single_pdf = _export_single_page_pdf(
            pdf_path, idx, tmp_scans_dir / f"page_{page_num}.pdf"
        )
        logger.info("GPU OCR (custom pipeline): обработка стр. %d (индекс %d)...", page_num, idx)

        output = ocr_pipeline.predict(str(single_pdf))
        page_md_parts = []
        detected_angle = 0
        clip_info = EdgeClippingInfo()
        for sub_idx, res in enumerate(output):
            if sub_idx == 0:
                detected_angle = _extract_orientation_from_ocr_result(res)
                if detected_angle:
                    logger.info(
                        "Стр. %d: обнаружен поворот страницы %d° -> автовыравнивание применено.",
                        page_num,
                        detected_angle,
                    )
            target_md = md_path if sub_idx == 0 else doc_cache_dir / f"page_{page_num}_{sub_idx}.md"
            target_json = json_path if sub_idx == 0 else doc_cache_dir / f"page_{page_num}_{sub_idx}.json"
            res.save_to_json(save_path=str(target_json))
            res.save_to_markdown(save_path=str(target_md))
            part_md = _extract_markdown_from_ocr_result(res, target_md)
            part_md = _prepend_missing_headers_from_json(part_md, target_json)
            part_md, n_shift_fix = repair_shifted_html_tables(part_md)
            if n_shift_fix > 0:
                logger.info(
                    "Стр. %d: обнаружен и исправлен сдвиг строк в HTML-таблице (%d блоков).",
                    page_num,
                    n_shift_fix,
                )
            if sub_idx == 0:
                clip_info = detect_edge_clipping_from_json(target_json)
                if clip_info.any_clipped:
                    part_md, n_fix = repair_clipped_markdown(part_md, clip_info)
                    logger.info(
                        "Стр. %d: обнаружен клиппинг края (%s) -> словарем восстановлено %d строк.",
                        page_num,
                        clip_info.label,
                        n_fix,
                    )
                    if clip_info.right_clipped:
                        logger.warning(
                            "Стр. %d: клиппинг ПРАВОГО края — проверьте правую числовую колонку!",
                            page_num,
                        )
            page_md_parts.append(part_md)

        combined = "\n\n".join(p for p in page_md_parts if p).strip()
        md_path.write_text(combined, encoding="utf-8")
        results[idx] = combined
        orientations[idx] = detected_angle
        clippings[idx] = clip_info.label

    return results, orientations, skipped_no_table, clippings


def _try_load_from_cache(
    pdf_path: Path, file_hash: str, doc_cache_dir: Path
) -> ExtractedDocument | None:
    """Загружает ранее извлеченный документ из cache/<file_hash>/, если кэш валиден и полон."""
    manifest_path = doc_cache_dir / "manifest.json"
    if not manifest_path.exists():
        return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("file_hash") != file_hash:
            return None

        pages: list[ExtractedPage] = []
        for item in manifest["pages"]:
            page_num = int(item["page_num"])
            md_path = doc_cache_dir / f"page_{page_num}.md"
            json_path = doc_cache_dir / f"page_{page_num}.json"
            if item["page_type"] != "empty" and item.get("source") != "skipped_no_table" and not md_path.exists():
                return None
            markdown = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
            edge_clipping = item.get("edge_clipping")
            if item["page_type"] == "scan" and json_path.exists():
                markdown = _prepend_missing_headers_from_json(markdown, json_path)
                clip_info = detect_edge_clipping_from_json(json_path)
                if clip_info.any_clipped:
                    edge_clipping = clip_info.label
                    markdown, n_fix = repair_clipped_markdown(markdown, clip_info)
                    if n_fix > 0:
                        logger.debug(
                            "Кэш стр. %d: клиппинг (%s) -> восстановлено %d строк словарем.",
                            page_num,
                            clip_info.label,
                            n_fix,
                        )
            if item["page_type"] == "scan" and "<table" in markdown.lower():
                markdown, n_shift_fix = repair_shifted_html_tables(markdown)
                if n_shift_fix > 0:
                    logger.debug(
                        "Кэш стр. %d: исправлен сдвиг строк в HTML-таблице (%d блоков).",
                        page_num,
                        n_shift_fix,
                    )
            if markdown:
                markdown, _ = resolve_hierarchical_table_labels(markdown)
            pages.append(
                ExtractedPage(
                    page_idx=int(item["page_idx"]),
                    page_num=page_num,
                    page_type=item["page_type"],
                    markdown=markdown,
                    source=item["source"],
                    chars=int(item["chars"]),
                    images=int(item["images"]),
                    img_coverage=float(item["img_coverage"]),
                    reason=str(item["reason"]),
                    orientation_angle=int(item.get("orientation_angle", 0)),
                    edge_clipping=edge_clipping,
                )
            )

        if len(pages) != int(manifest["total_pages"]):
            return None

        logger.info(
            "Кэш найден (%s): загружено %d страниц без повторного GPU OCR.",
            doc_cache_dir,
            len(pages),
        )
        return ExtractedDocument(
            pdf_path=str(pdf_path),
            file_hash=file_hash,
            total_pages=len(pages),
            pages=pages,
            from_cache=True,
        )
    except Exception as exc:
        logger.warning("Не удалось прочитать кэш %s (%s) — пересоздаем.", doc_cache_dir, exc)
        return None


def extract_document(
    pdf_path: str | Path,
    cache_dir: str | Path = "cache",
    force_reextract: bool = False,
    skip_ocr: bool = False,
    ocr_tables_only: bool = True,
    ocr_pipeline: Any | None = None,
) -> ExtractedDocument:
    """Полное извлечение PDF-документа с кэшированием по SHA-256 хэшу файла.

    - Текстовые страницы парсятся через `pymupdf4llm.to_markdown(..., use_ocr=False)`.
    - Скан-страницы распознаются через `PaddleOCRVL(pipeline_version="v1.6")`.
    - Результаты сохраняются в `cache/<file_hash>/page_{page_num}.md` и `manifest.json`.
    """
    pdf = Path(pdf_path).resolve()
    if not pdf.exists():
        raise FileNotFoundError(f"PDF-файл не найден: {pdf}")

    file_hash = compute_file_hash(pdf)
    doc_cache_dir = Path(cache_dir) / file_hash

    if not force_reextract:
        cached = _try_load_from_cache(pdf, file_hash, doc_cache_dir)
        if cached is not None:
            return cached

    doc_cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Анализ страниц PDF: %s (sha256=%s...)", pdf.name, file_hash[:12])
    report_df = classify_pdf_pages(pdf)

    text_indices = report_df.loc[report_df["type"] == "text", "page_idx"].tolist()
    scan_indices = report_df.loc[report_df["type"] == "scan", "page_idx"].tolist()
    empty_indices = report_df.loc[report_df["type"] == "empty", "page_idx"].tolist()
    logger.info(
        "Классификация страниц: всего=%d | text=%d | scan=%d %s | empty=%d",
        len(report_df),
        len(text_indices),
        len(scan_indices),
        [i + 1 for i in scan_indices],
        len(empty_indices),
    )

    # 1. Текстовые страницы -> pymupdf4llm (с автоповоротом страниц, где текст идет вертикально)
    text_md_map: dict[int, str] = {}
    orientation_map: dict[int, int] = {}
    if text_indices:
        if pymupdf4llm is None:
            raise ImportError(
                "Пакет `pymupdf4llm` не установлен; установите его (`pip install pymupdf4llm`) для извлечения текстовых страниц PDF."
            )
        normal_text_indices: list[int] = []
        rotated_text_pages: list[tuple[int, int]] = []
        with pymupdf.open(str(pdf)) as src_doc:
            for idx in text_indices:
                angle = detect_text_page_orientation(src_doc[idx])
                orientation_map[idx] = angle
                if angle != 0:
                    rotated_text_pages.append((idx, angle))
                else:
                    normal_text_indices.append(idx)

        if normal_text_indices:
            logger.info("Извлечение %d текстовых страниц через pymupdf4llm...", len(normal_text_indices))
            chunks = pymupdf4llm.to_markdown(
                str(pdf),
                pages=normal_text_indices,
                page_chunks=True,
                use_ocr=False,
            )
            for chunk in chunks:
                p_num = int(chunk["metadata"]["page_number"])
                p_idx = p_num - 1
                md_text = str(chunk.get("text", ""))
                text_md_map[p_idx] = md_text
                (doc_cache_dir / f"page_{p_num}.md").write_text(md_text, encoding="utf-8")

        if rotated_text_pages:
            tmp_rot_dir = doc_cache_dir / "tmp_rotated"
            for idx, angle in rotated_text_pages:
                p_num = idx + 1
                correction_cw = (360 - angle) % 360
                logger.info(
                    "Текстовая стр. %d повернута на %d° -> поворачиваем на +%d° перед pymupdf4llm...",
                    p_num,
                    angle,
                    correction_cw,
                )
                rot_pdf = _export_single_page_pdf(
                    pdf, idx, tmp_rot_dir / f"page_{p_num}.pdf", extra_rotation_cw=correction_cw
                )
                rot_chunks = pymupdf4llm.to_markdown(
                    str(rot_pdf), pages=[0], page_chunks=True, use_ocr=False
                )
                md_text = str(rot_chunks[0].get("text", "")) if rot_chunks else ""
                text_md_map[idx] = md_text
                (doc_cache_dir / f"page_{p_num}.md").write_text(md_text, encoding="utf-8")

    # 2. Скан-страницы -> PaddleOCRVL (с автоопределением ориентации и предфильтром таблиц)
    scan_md_map: dict[int, str] = {}
    skipped_no_table: set[int] = set()
    clipping_map: dict[int, str | None] = {}
    if scan_indices:
        if skip_ocr:
            logger.warning("skip_ocr=True: пропуск GPU OCR для %d скан-страниц.", len(scan_indices))
            for idx in scan_indices:
                scan_md_map[idx] = ""
                (doc_cache_dir / f"page_{idx + 1}.md").write_text("", encoding="utf-8")
        else:
            scan_md_map, scan_orientations, skipped_no_table, clipping_map = _run_paddle_ocr_on_scans(
                pdf,
                scan_indices,
                doc_cache_dir,
                ocr_pipeline=ocr_pipeline,
                ocr_tables_only=ocr_tables_only,
            )
            orientation_map.update(scan_orientations)

    pages: list[ExtractedPage] = []
    manifest_pages: list[dict[str, Any]] = []
    for row in report_df.to_dict(orient="records"):
        idx = int(row["page_idx"])
        p_num = int(row["page_num"])
        p_type: PageType = row["type"]
        if p_type == "text":
            md = text_md_map.get(idx, "")
            source: Literal["pymupdf4llm", "paddleocr_vl", "empty", "skipped_ocr", "skipped_no_table"] = "pymupdf4llm"
        elif p_type == "scan":
            md = scan_md_map.get(idx, "")
            if skip_ocr:
                source = "skipped_ocr"
            elif idx in skipped_no_table:
                source = "skipped_no_table"
            else:
                source = "paddleocr_vl"
        else:
            md = ""
            source = "empty"

        page_obj = ExtractedPage(
            page_idx=idx,
            page_num=p_num,
            page_type=p_type,
            markdown=md,
            source=source,
            chars=int(row["chars"]),
            images=int(row["images"]),
            img_coverage=float(row["img_coverage"]),
            reason=str(row["reason"]),
            orientation_angle=orientation_map.get(idx, 0),
            edge_clipping=clipping_map.get(idx),
        )
        pages.append(page_obj)
        meta_entry = asdict(page_obj)
        meta_entry.pop("markdown", None)
        manifest_pages.append(meta_entry)

    # Сохраняем манифест кэша только если OCR не пропускался (иначе кэш был бы неполным)
    if not skip_ocr:
        manifest = {
            "pdf_name": pdf.name,
            "file_hash": file_hash,
            "total_pages": len(pages),
            "pages": manifest_pages,
        }
        (doc_cache_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Кэш документа сохранен в %s", doc_cache_dir)

    return ExtractedDocument(
        pdf_path=str(pdf),
        file_hash=file_hash,
        total_pages=len(pages),
        pages=pages,
        from_cache=False,
    )


# ============================================ PUBLICATION DATE FROM PDF =====

_RU_MONTHS: dict[str, int] = {
    "январ": 1,
    "феврал": 2,
    "март": 3,
    "апрел": 4,
    "ма": 5,  # мая / май / мае (OCR)
    "июн": 6,
    "июл": 7,
    "август": 8,
    "сентябр": 9,
    "октябр": 10,
    "ноябр": 11,
    "декабр": 12,
}

_DATE_NUM_RE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](20\d{2})\b")
_DATE_RU_RE = re.compile(
    r"[«\"'\s]*(\d{1,2})[»\"'\s]+"
    r"(январ[яьей]|феврал[яьей]|март[ае]?|апрел[яьей]|ма[яйе]|июн[яьей]|июл[яьей]|"
    r"август[ае]?|сентябр[яьей]|октябр[яьей]|ноябр[яьей]|декабр[яьей])"
    r"\s+(20\d{2})",
    re.IGNORECASE,
)
_PDF_META_DATE_RE = re.compile(r"D:(20\d{2})(\d{2})(\d{2})")

# Слова-исключения прямо перед датой: это НЕ дата подписания отчётности
_EXCLUDE_BEFORE_RE = re.compile(
    r"(доверенност\w*|договор\w*|соглашени\w*|сроком\s+до|по\s+состоянию\s+на|"
    r"закончивш\w*|за\s+период|с\s+1\s+января|действу\w+\s+с|вступ\w+\s+в\s+силу|"
    r"утвержден\w*\s+советом|редакц\w+|№\s*[\w/-]+\s+от)\s*$",
    re.IGNORECASE,
)

# Приоритетные маркеры строки/контекста утверждения и подписания отчётности
_APPROVAL_CONTEXT_RE = re.compile(
    r"(утвержден\w*\s+руководств|утвержден\w*\s+к\s+выпуск|разрешен\w*\s+к\s+выпуск|"
    r"подписан\w*\s+от\s+его\s+имени|дата\s+подписания|дата\s+утверждения)",
    re.IGNORECASE,
)
_AUDITOR_CONTEXT_RE = re.compile(
    r"(аудиторск\w*\s+заключен|аудиторск\w*\s+организац|обзорн\w*\s+проверк|"
    r"руководитель\s+аудита|орнз)",
    re.IGNORECASE,
)
_SIGNATORY_CONTEXT_RE = re.compile(
    r"(генеральный\s+директор|председатель\s+правления|главный\s+бухгалтер|"
    r"финансовый\s+директор)",
    re.IGNORECASE,
)


def _safe_iso_date(year: int, month: int, day: int) -> str | None:
    try:
        d = date(year, month, day)
        if 2000 <= d.year <= 2035:
            return d.isoformat()
    except ValueError:
        return None
    return None


def _month_from_ru(word: str) -> int | None:
    low = word.lower().strip()
    for prefix, num in _RU_MONTHS.items():
        if prefix == "ма":
            if low in ("мая", "май", "мае"):
                return 5
        elif low.startswith(prefix):
            return num
    return None


def _find_dates_in_text(text: str) -> list[tuple[str, int, str]]:
    """Возвращает список `(iso_date, char_pos, context_before)` всех дат в тексте."""
    found: list[tuple[str, int, str]] = []

    for m in _DATE_NUM_RE.finditer(text):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        iso = _safe_iso_date(y, mo, d)
        if iso:
            ctx_before = text[max(0, m.start() - 70) : m.start()]
            found.append((iso, m.start(), ctx_before))

    for m in _DATE_RU_RE.finditer(text):
        d, mo_word, y = int(m.group(1)), m.group(2), int(m.group(3))
        mo = _month_from_ru(mo_word)
        iso = _safe_iso_date(y, mo, d) if mo else None
        if iso:
            ctx_before = text[max(0, m.start() - 70) : m.start()]
            found.append((iso, m.start(), ctx_before))

    return found


def extract_pdf_metadata_date(pdf_path: str | Path) -> str | None:
    """Извлекает дату создания/изменения PDF из его метаданных (`creationDate` / `modDate`)."""
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            meta = doc.metadata or {}
            for key in ("creationDate", "modDate"):
                raw = str(meta.get(key) or "")
                m = _PDF_META_DATE_RE.search(raw)
                if m:
                    iso = _safe_iso_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                    if iso:
                        return iso
    except Exception:
        return None
    return None


def extract_publication_date_from_document(
    extracted_doc: ExtractedDocument | None,
    pdf_path: str | Path,
    *,
    period_end: str | None = None,
) -> tuple[str | None, str]:
    """Определяет дату утверждения/подписания (proxy для `publication_date`) напрямую из PDF.

    Приоритеты:
    1. Строка утверждения руководством / подписания отчётности (`утверждена руководством ...`).
    2. Дата подписания в аудиторском заключении / заключении по обзорной проверке.
    3. Дата рядом с подписями руководства на основных формах (стр. 1–10).
    4. Метаданные самого PDF (`creationDate` / `modDate`).
    5. Последняя валидная дата после `period_end` на первых 10 страницах.

    Даты <= `period_end` (когда `period_end` известен) и даты доверенностей/договоров отбрасываются.
    Возвращает `(iso_date, source_label)`.
    """
    period_iso = period_end if (period_end and re.match(r"^\d{4}-\d{2}-\d{2}$", period_end)) else None

    def _is_after_period(iso: str) -> bool:
        if period_iso is None:
            return True
        return iso > period_iso

    approval_hits: list[str] = []
    auditor_hits: list[str] = []
    signatory_hits: list[str] = []
    generic_hits: list[str] = []

    if extracted_doc is not None and extracted_doc.pages:
        total = len(extracted_doc.pages)
        # Смотрим первые 12 страниц (аудиторское заключение + основные формы) и последние 3 страницы
        indices = sorted(set(list(range(min(12, total))) + list(range(max(0, total - 3), total))))
        for idx in indices:
            text = extracted_doc.pages[idx].markdown or ""
            if not text.strip():
                continue
            plain = re.sub(r"<[^>]+>", " ", text)
            plain = re.sub(r"[*_`#]", " ", plain)
            plain = re.sub(r"\s+", " ", plain)

            is_auditor_page = bool(_AUDITOR_CONTEXT_RE.search(plain))
            for iso, pos, ctx_before in _find_dates_in_text(plain):
                if not _is_after_period(iso):
                    continue
                if _EXCLUDE_BEFORE_RE.search(ctx_before):
                    continue

                window = plain[max(0, pos - 160) : min(len(plain), pos + 100)]
                if _APPROVAL_CONTEXT_RE.search(window):
                    approval_hits.append(iso)
                elif is_auditor_page and pos > len(plain) * 0.4:
                    auditor_hits.append(iso)
                elif _SIGNATORY_CONTEXT_RE.search(window):
                    signatory_hits.append(iso)
                elif idx < 10:
                    generic_hits.append(iso)

    meta_date = extract_pdf_metadata_date(pdf_path)

    # Строгий Point-in-Time принцип (МСА 560/700): отчётность не может быть опубликована раньше
    # подписания аудиторского заключения И утверждения руководством. Кроме того, на формах ОПУ
    # день месяца часто вписан от руки (OCR читает "27 апреля" -> "2 апреля", "25 апреля" -> "5 апреля"),
    # тогда как дата аудиторского заключения печатная. Поэтому берём максимум из официальных дат!
    official_hits: list[tuple[str, str]] = (
        [(d, "pdf:утверждение руководством") for d in approval_hits]
        + [(d, "pdf:аудиторское заключение") for d in auditor_hits]
    )
    if official_hits:
        best_iso, best_src = max(official_hits, key=lambda x: x[0])
        # Защита от рукописного недочита первой цифры дня (например, "25 апреля" -> "5 апреля",
        # "27 апреля" -> "2 апреля"), если аудиторская дата не найдена, а creationDate в том же месяце позже на >=10 дней
        if not auditor_hits and meta_date and _is_after_period(meta_date):
            try:
                d_best = date.fromisoformat(best_iso)
                d_meta = date.fromisoformat(meta_date)
                if (
                    d_best.day <= 9
                    and d_meta > d_best
                    and (d_meta - d_best).days <= 35
                    and (d_meta - d_best).days >= 10
                ):
                    logger.warning(
                        "Подозрение на рукописный недочит дня в дате утверждения (%s vs pdf metadata %s) -> используем %s (без look-ahead bias).",
                        best_iso,
                        meta_date,
                        meta_date,
                    )
                    return meta_date, "pdf:metadata(creationDate,коррекция рукописной даты)"
            except ValueError:
                pass
        return best_iso, best_src

    if signatory_hits:
        return max(signatory_hits), "pdf:подписи на формах"

    if meta_date and _is_after_period(meta_date):
        return meta_date, "pdf:metadata(creationDate)"

    if generic_hits:
        return max(generic_hits), "pdf:текст первых страниц"

    # Последний резерв: дата модификации файла на диске
    try:
        mtime = datetime.fromtimestamp(Path(pdf_path).stat().st_mtime).date().isoformat()
        if _is_after_period(mtime):
            return mtime, "file:mtime"
    except Exception:
        pass

    return None, "not_found"
