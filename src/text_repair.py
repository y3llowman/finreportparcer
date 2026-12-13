"""Детерминированное обнаружение обрезки краев скана и восстановление обрезанных строк без LLM.

Алгоритм работает строго в два шага:
1. `detect_edge_clipping(ocr_json)` проверяет `block_bbox` из `PP-DocLayoutV3` (`page_N.json`):
   если текстовые/табличные блоки упираются в левую границу (`x0 <= margin`) или правую
   границу (`x1 >= width - margin`), выставляются флаги `left_clipped` / `right_clipped`.
2. `repair_clipped_markdown(markdown, clipping)` вызывается ТОЛЬКО при наличии клиппинга:
   - при `left_clipped` использует суффиксальный индекс по словарю стандартных статей МСФО/РСБУ
     и стартовых слов абзацев (`адолженность по НДС` -> `Задолженность по НДС`,
     `алог на землю` -> `Налог на землю`, `раведливая стоимость` -> `Справедливая стоимость`);
   - при `right_clipped` использует префиксный индекс только для текстовых (нечисловых) ячеек
     и логирует предупреждение о возможной обрезке правой колонки с цифрами.
   Если клиппинг не обнаружен, текст возвращается 1-в-1 без каких-либо замен.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Блоки, по которым детектируем обрезку текста/таблиц (игнорируем печати, номера страниц, картинки)
_CONTENT_BLOCK_LABELS: frozenset[str] = frozenset(
    {"text", "table", "paragraph_title", "doc_title", "list", "content"}
)

# Стандартные строки МСФО/РСБУ (баланс, ОПУ, ДДС, капитал, долг, налоги, примечания)
IFRS_CANONICAL_LABELS: tuple[str, ...] = (
    # --- Баланс (Активы) ---
    "Активы",
    "Внеоборотные активы",
    "Оборотные активы",
    "Основные средства",
    "Активы в форме права пользования",
    "Нематериальные активы",
    "Гудвил",
    "Инвестиции в ассоциированные организации и совместные предприятия",
    "Инвестиции в ассоциированные компании",
    "Инвестиции и прочие финансовые активы",
    "Долгосрочная дебиторская задолженность и предоплата",
    "Долгосрочная дебиторская задолженность",
    "Долгосрочные финансовые активы",
    "Отложенный налоговый актив",
    "Отложенные налоговые активы",
    "Прочие внеоборотные активы",
    "Итого внеоборотные активы",
    "Запасы",
    "Дебиторская задолженность и предоплата",
    "Дебиторская задолженность",
    "Торговая и прочая дебиторская задолженность",
    "Авансы по налогу на прибыль",
    "Налоги к возмещению",
    "Краткосрочные финансовые активы",
    "Денежные средства и их эквиваленты",
    "Денежные средства и краткосрочные депозиты",
    "Прочие оборотные активы",
    "Итого оборотные активы",
    "Итого активы",
    # --- Баланс (Капитал и обязательства) ---
    "Собственный капитал и обязательства",
    "Обязательства и капитал",
    "Собственный капитал",
    "Капитал",
    "Уставный капитал",
    "Добавочный капитал",
    "Выкупленные собственные акции",
    "Бессрочные облигации",
    "Нераспределенная прибыль (убыток)",
    "Нераспределенная прибыль и прочие резервы",
    "Нераспределенная прибыль",
    "Резерв пересчета в валюту представления",
    "Неконтролирующая доля участия",
    "Неконтролирующие доли участия",
    "Итого собственный капитал",
    "Итого капитал",
    "Долгосрочные обязательства",
    "Краткосрочные обязательства",
    "Долгосрочные кредиты и займы, векселя к уплате",
    "Долгосрочные кредиты и займы",
    "Краткосрочные кредиты и займы, векселя к уплате и текущая часть долгосрочной задолженности",
    "Краткосрочные кредиты и займы",
    "Кредиты и займы",
    "Кредиты банков",
    "Выпущенные облигации",
    "Российские облигации",
    "Облигации участия в кредите",
    "Начисленные проценты",
    "Итого долгосрочные кредиты и займы",
    "Итого краткосрочные кредиты и займы",
    "Итого долгосрочные и краткосрочные кредиты и займы",
    "Обязательства по аренде",
    "Долгосрочные обязательства по аренде",
    "Краткосрочные обязательства по аренде",
    "Отложенное налоговое обязательство",
    "Отложенные налоговые обязательства",
    "Оценочные обязательства",
    "Обязательства по резервам",
    "Кредиторская задолженность, оценочные и прочие обязательства",
    "Торговая и прочая кредиторская задолженность",
    "Кредиторская задолженность",
    "Текущие обязательства по налогу на прибыль",
    "Задолженность по текущему налогу на прибыль",
    "Задолженность по налогам и сборам, кроме налога на прибыль",
    "Задолженность по налогам",
    "Прочие долгосрочные обязательства",
    "Прочие краткосрочные обязательства",
    "Итого долгосрочные обязательства",
    "Итого краткосрочные обязательства",
    "Итого обязательства",
    "Итого обязательства и капитал",
    "Итого собственный капитал и обязательства",
    # --- Налоги (Примечания) ---
    "Задолженность по НДС",
    "Задолженность по НДФЛ",
    "Задолженность перед внебюджетными фондами",
    "Налог на имущество",
    "Налог на землю",
    "Налог на прибыль",
    "Транспортный налог",
    "Прочие налоги",
    # --- ОПУ ---
    "Выручка по договорам с покупателями",
    "Выручка от продаж",
    "Выручка",
    "Себестоимость продаж",
    "Себестоимость",
    "Валовая прибыль",
    "Коммерческие расходы",
    "Административные расходы",
    "Операционные расходы",
    "Убыток от обесценения финансовых активов",
    "Доля в прибыли ассоциированной компании",
    "Доля в прибыли ассоциированных организаций и совместных предприятий",
    "Результат выбытия ассоциированной компании",
    "Прочие доходы",
    "Прочие расходы",
    "Операционная прибыль",
    "Прибыль от продаж",
    "Финансовые доходы",
    "Финансовые расходы",
    "Прибыль до налогообложения",
    "Расход по налогу на прибыль",
    "Расходы по текущему налогу на прибыль",
    "Расходы по отложенному налогу на прибыль",
    "Чистая прибыль за год",
    "Чистая прибыль",
    "Прибыль за период",
    "Прочий совокупный доход",
    "Совокупный доход за период",
    "Итого совокупный доход за период",
    # --- ДДС ---
    "Операционная деятельность",
    "Инвестиционная деятельность",
    "Финансовая деятельность",
    "Амортизация",
    "Курсовые разницы",
    "Капитальные вложения",
    "Приобретение основных средств",
    "Приобретение нематериальных активов",
    "Предоставление займов",
    "Привлечение заемных средств",
    "Погашение заемных средств",
    "Погашение обязательств по договорам аренды",
    "Проценты уплаченные",
    "Проценты полученные",
    "Налог на прибыль уплаченный",
    "Уплаченные дивиденды",
    "Чистые денежные средства от операционной деятельности",
    "Чистые денежные средства, использованные в инвестиционной деятельности",
    "Чистые денежные средства, использованные в финансовой деятельности",
    "Денежные средства и их эквиваленты на начало периода",
    "Денежные средства и их эквиваленты на конец периода",
)

# Частотные начальные слова строк/абзацев МСФО (для восстановления 1–4 срезанных букв слева)
IFRS_LEAD_WORDS: tuple[str, ...] = (
    "Условия",
    "Справедливая",
    "Описание",
    "Примечание",
    "Примечания",
    "Примечании",
    "Задолженность",
    "Налог",
    "Налоги",
    "Прочие",
    "Прочая",
    "Итого",
    "Всего",
    "Долгосрочные",
    "Долгосрочная",
    "Краткосрочные",
    "Краткосрочная",
    "Кредиты",
    "Кредиторская",
    "Дебиторская",
    "Обязательства",
    "Оценочные",
    "Отложенный",
    "Отложенное",
    "Отложенные",
    "Основные",
    "Нематериальные",
    "Инвестиции",
    "Оборотные",
    "Внеоборотные",
    "Денежные",
    "Выручка",
    "Себестоимость",
    "Валовая",
    "Коммерческие",
    "Административные",
    "Операционные",
    "Операционная",
    "Инвестиционная",
    "Финансовая",
    "Финансовые",
    "Прибыль",
    "Убыток",
    "Расходы",
    "Доходы",
    "Амортизация",
    "Нераспределенная",
    "Неконтролирующие",
    "Неконтролирующая",
    "Уставный",
    "Добавочный",
    "Капитальные",
    "Привлечение",
    "Погашение",
    "Приобретение",
    "Чистые",
    "Чистая",
    "Собственный",
    "Консолидированный",
    "Консолидированная",
    "Промежуточный",
    "Промежуточная",
    "Бухгалтерский",
)


@dataclass(frozen=True)
class EdgeClippingInfo:
    """Результат детекции обрезки левого/правого края на скан-странице."""

    left_clipped: bool = False
    right_clipped: bool = False
    left_blocks_count: int = 0
    right_blocks_count: int = 0

    @property
    def any_clipped(self) -> bool:
        return self.left_clipped or self.right_clipped

    @property
    def label(self) -> str | None:
        if self.left_clipped and self.right_clipped:
            return "both"
        if self.left_clipped:
            return "left"
        if self.right_clipped:
            return "right"
        return None


def _build_suffix_index(
    phrases: tuple[str, ...],
    *,
    max_clip: int = 6,
    min_remaining: int = 5,
) -> dict[str, str]:
    """Строит однозначный словарь `обрезанный_суффикс (lower) -> полная фраза`.

    Если два разных термина дают одинаковый суффикс, ключ помечается как конфликтный и исключается,
    чтобы полностью исключить ложные замены.
    """
    raw: dict[str, str | None] = {}
    full_lows = {p.lower() for p in phrases}

    for phrase in phrases:
        low = phrase.lower()
        upper_k = min(max_clip, len(low) - min_remaining)
        for k in range(1, upper_k + 1):
            suffix = low[k:]
            if suffix in full_lows:
                continue  # суффикс сам является валидным полным термином — не трогаем
            if suffix not in raw:
                raw[suffix] = phrase
            elif raw[suffix] != phrase:
                raw[suffix] = None  # неоднозначный суффикс -> исключаем

    return {k: v for k, v in raw.items() if v is not None}


def _build_prefix_index(
    phrases: tuple[str, ...],
    *,
    max_clip: int = 5,
    min_remaining: int = 8,
) -> dict[str, str]:
    """Строит однозначный словарь `обрезанный_префикс (lower) -> полная фраза` для правого клиппинга."""
    raw: dict[str, str | None] = {}
    full_lows = {p.lower() for p in phrases}

    for phrase in phrases:
        low = phrase.lower()
        upper_k = min(max_clip, len(low) - min_remaining)
        for k in range(1, upper_k + 1):
            prefix = low[:-k]
            if prefix in full_lows:
                continue
            if prefix not in raw:
                raw[prefix] = phrase
            elif raw[prefix] != phrase:
                raw[prefix] = None

    return {k: v for k, v in raw.items() if v is not None}


_LABEL_SUFFIX_INDEX: dict[str, str] = _build_suffix_index(
    IFRS_CANONICAL_LABELS, max_clip=6, min_remaining=5
)
_LABEL_PREFIX_INDEX: dict[str, str] = _build_prefix_index(
    IFRS_CANONICAL_LABELS, max_clip=5, min_remaining=8
)
_WORD_SUFFIX_INDEX: dict[str, str] = _build_suffix_index(
    IFRS_LEAD_WORDS, max_clip=4, min_remaining=4
)
_CANONICAL_LOWS: frozenset[str] = frozenset(p.lower() for p in IFRS_CANONICAL_LABELS)
_LEAD_WORDS_LOWS: frozenset[str] = frozenset(w.lower() for w in IFRS_LEAD_WORDS)

# Возможный 1-символьный OCR-обрубок срезанной заглавной буквы в начале ячейки (например, `Ірочие` -> `рочие`)
_OCR_STUB_PREFIX_RE = re.compile(r"^[ІI|!l1¦/\\]([а-яё]{3,})")
_FIRST_WORD_RE = re.compile(r"^([а-яё]{4,})(\b.*)$")
_TD_CELL_RE = re.compile(r"(<td\b[^>]*>)(.*?)(</td>)", re.IGNORECASE | re.DOTALL)
_HAS_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")
_IS_NUMERIC_CELL_RE = re.compile(r"^[\s\d,.\-–—()+%]+$")


def detect_edge_clipping_from_dict(
    ocr_data: dict[str, Any],
    *,
    edge_margin_px: int = 3,
    min_edge_blocks: int = 2,
) -> EdgeClippingInfo:
    """Анализирует `page_N.json` от PaddleOCRVL (`parsing_res_list`) или PaddleOCR (`rec_boxes`) и определяет клиппинг."""
    root = ocr_data.get("res", ocr_data) if isinstance(ocr_data, dict) else {}
    if not isinstance(root, dict):
        return EdgeClippingInfo()

    width = int(root.get("width") or root.get("image_width") or 0)
    blocks = root.get("parsing_res_list") or []
    if isinstance(blocks, list) and blocks:
        left_cnt = 0
        right_cnt = 0
        table_left = False
        table_right = False

        for b in blocks:
            if not isinstance(b, dict):
                continue
            label = str(b.get("block_label", "")).lower()
            if label not in _CONTENT_BLOCK_LABELS:
                continue
            bbox = b.get("block_bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                continue
            x0, x1 = float(bbox[0]), float(bbox[2])
            if x0 <= edge_margin_px:
                left_cnt += 1
                if label == "table":
                    table_left = True
            if width > 0 and x1 >= width - edge_margin_px:
                right_cnt += 1
                if label == "table":
                    table_right = True

        return EdgeClippingInfo(
            left_clipped=(left_cnt >= min_edge_blocks or table_left),
            right_clipped=(right_cnt >= min_edge_blocks or table_right),
            left_blocks_count=left_cnt,
            right_blocks_count=right_cnt,
        )

    # Поддержка строчных bbox от PaddleOCR (`PP-OCRv5` -> `rec_boxes`)
    rec_boxes = root.get("rec_boxes") or []
    if isinstance(rec_boxes, list) and rec_boxes:
        left_cnt = 0
        right_cnt = 0
        line_threshold = max(min_edge_blocks, 3)
        for box in rec_boxes:
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            x0, x1 = float(box[0]), float(box[2])
            if x0 <= edge_margin_px:
                left_cnt += 1
            if width > 0 and x1 >= width - edge_margin_px:
                right_cnt += 1
        return EdgeClippingInfo(
            left_clipped=(left_cnt >= line_threshold),
            right_clipped=(right_cnt >= line_threshold),
            left_blocks_count=left_cnt,
            right_blocks_count=right_cnt,
        )

    return EdgeClippingInfo()


def detect_edge_clipping_from_json(
    json_path: str | Path,
    *,
    edge_margin_px: int = 3,
) -> EdgeClippingInfo:
    """Загружает `page_N.json` и проверяет клиппинг краев страницы."""
    path = Path(json_path)
    if not path.exists():
        return EdgeClippingInfo()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return EdgeClippingInfo()
    return detect_edge_clipping_from_dict(data, edge_margin_px=edge_margin_px)


def _repair_single_text(
    text: str,
    clipping: EdgeClippingInfo,
) -> tuple[str, bool]:
    """Восстанавливает обрезанную строку/ячейку по суффиксному/префиксному словарю (без LLM)."""
    stripped = text.strip()
    if not stripped or not _HAS_CYRILLIC_RE.search(stripped) or _IS_NUMERIC_CELL_RE.match(stripped):
        return text, False

    norm = re.sub(r"\s+", " ", stripped)
    low = norm.lower()

    # 1. Левый клиппинг -> суффиксальный поиск
    if clipping.left_clipped:
        # Убираем возможный 1-символьный артефакт срезанной буквы (например `Ірочие налоги`)
        candidate_low = _OCR_STUB_PREFIX_RE.sub(r"\1", low)
        if candidate_low not in _CANONICAL_LOWS:
            # 1a. Полное совпадение с суффиксом канонической статьи МСФО
            if candidate_low in _LABEL_SUFFIX_INDEX:
                return _LABEL_SUFFIX_INDEX[candidate_low], True

            # 1b. Восстановление первого обрезанного слова (только если оно начинается со строчной буквы!)
            cand_orig = _OCR_STUB_PREFIX_RE.sub(r"\1", norm)
            m = _FIRST_WORD_RE.match(cand_orig)
            if m:
                first_w, tail = m.group(1), m.group(2)
                if first_w not in _LEAD_WORDS_LOWS and first_w in _WORD_SUFFIX_INDEX:
                    restored_word = _WORD_SUFFIX_INDEX[first_w]
                    return f"{restored_word}{tail}", True

    # 2. Правый клиппинг -> префиксный поиск (только для текстовых, нечисловых фраз)
    if clipping.right_clipped:
        if low not in _CANONICAL_LOWS and low in _LABEL_PREFIX_INDEX:
            return _LABEL_PREFIX_INDEX[low], True

    return text, False


def repair_clipped_markdown(
    markdown: str,
    clipping: EdgeClippingInfo,
) -> tuple[str, int]:
    """Исправляет обрезанные названия строк в HTML/Markdown таблицах и абзацах.

    ВАЖНО: при `not clipping.any_clipped` немедленно возвращает исходный текст без замен!
    Возвращает `(repaired_markdown, replacements_count)`.
    """
    if not clipping.any_clipped or not markdown:
        return markdown, 0

    replacements = 0

    # 1. Ячейки HTML-таблиц `<td>...</td>`
    def _replace_td(match: re.Match[str]) -> str:
        nonlocal replacements
        open_tag, body, close_tag = match.group(1), match.group(2), match.group(3)
        fixed, changed = _repair_single_text(body, clipping)
        if changed:
            replacements += 1
            return f"{open_tag}{fixed}{close_tag}"
        return match.group(0)

    updated = _TD_CELL_RE.sub(_replace_td, markdown)

    # 2. Обычные текстовые строки и Markdown pipe-таблицы
    out_lines: list[str] = []
    for line in updated.splitlines():
        s = line.strip()
        if not s or "<table" in s.lower() or "<tr" in s.lower() or s.startswith("#"):
            out_lines.append(line)
            continue

        if s.startswith("|") and s.endswith("|") and "---" not in s:
            parts = line.split("|")
            # Проверяем первую непустую текстовую ячейку строки pipe-таблицы
            for i in range(1, len(parts) - 1):
                fixed, changed = _repair_single_text(parts[i], clipping)
                if changed:
                    parts[i] = f" {fixed} "
                    replacements += 1
                    break
            out_lines.append("|".join(parts))
        else:
            fixed, changed = _repair_single_text(line, clipping)
            if changed:
                replacements += 1
                out_lines.append(fixed)
            else:
                out_lines.append(line)

    repaired = "\n".join(out_lines)
    if markdown.endswith("\n"):
        repaired += "\n"
    return repaired, replacements


# =========================================== HTML TABLE ROW-SHIFT REPAIR ===

# Чистые заголовки разделов МСФО, которые в таблице НЕ должны содержать числовых значений
_SECTION_HEADER_LABELS: frozenset[str] = frozenset(
    {
        "активы",
        "внеоборотные активы",
        "оборотные активы",
        "капитал и обязательства",
        "собственный капитал и обязательства",
        "обязательства и капитал",
        "капитал",
        "собственный капитал",
        "обязательства",
        "долгосрочные обязательства",
        "краткосрочные обязательства",
        "долгосрочные кредиты и займы",
        "краткосрочные кредиты и займы",
        "операционная деятельность",
        "инвестиционная деятельность",
        "финансовая деятельность",
        "корректировки",
    }
)

_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_HAS_NUMBER_RE = re.compile(r"\d")
_VALUE_CELL_RE = re.compile(r"^[\s\d,.\-–—()+]+$")


def _norm_cell_label(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower().rstrip(":")


def _is_total_label(text: str) -> bool:
    low = _norm_cell_label(text)
    if text.strip().endswith(":"):
        return False
    return low.startswith(("итого", "всего"))


def _has_numeric_value(cells: list[str]) -> bool:
    """Возвращает True, если среди последних двух ячеек есть числовое значение (или прочерк-значение)."""
    if not cells:
        return False
    tail = cells[-2:] if len(cells) >= 2 else cells
    return any(
        bool(c.strip()) and bool(_HAS_NUMBER_RE.search(c)) and bool(_VALUE_CELL_RE.match(c.strip()))
        for c in tail
    )


def _is_empty_tail(cells: list[str]) -> bool:
    """Возвращает True, если последние 2 ячейки пустые (без чисел и текста)."""
    tail = cells[-2:] if len(cells) >= 2 else cells
    return all(not c.strip() for c in tail)


def _is_non_numeric_tail(cells: list[str]) -> bool:
    """Возвращает True, если последние 2 ячейки не содержат чисел-значений (пустые или текстовый подзаголовок)."""
    tail = cells[-2:] if len(cells) >= 2 else cells
    return not any(
        bool(c.strip()) and bool(_HAS_NUMBER_RE.search(c)) and bool(_VALUE_CELL_RE.match(c.strip()))
        for c in tail
    )


def _render_html_table(rows: list[list[str]]) -> str:
    trs: list[str] = []
    for row in rows:
        tds = "".join(f"<td>{cell}</td>" for cell in row)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table border=1>{''.join(trs)}</table>"


def _repair_single_html_table(table_html: str) -> tuple[str, int]:
    """Детерминированно исправляет вертикальный сдвиг строк на ±1 в HTML-таблице от PaddleOCR.

    Поддерживает два типовых артефакта:
    1) Сдвиг ВВЕРХ на 1 строку: чистый заголовок раздела (`Капитал`, `Долгосрочные кредиты и займы` и т.п.)
       ошибочно получил числа следующей строки, а соответствующая строка `Итого ...` ниже осталась без чисел.
    2) Сдвиг ВНИЗ на 1 строку: строка `Итого ...` осталась без чисел (или `colspan`), значения уехали на
       строку ниже, а в конце блока появилась безымянная строка `['', ..., val1, val2]`.

    Если сдвиг не обнаружен — возвращает исходный `table_html` без изменений.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(table_html, "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return table_html, 0

    raw_rows: list[list[str]] = []
    for tr in tbl.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        raw_rows.append(cells)

    if len(raw_rows) < 3:
        return table_html, 0

    # Определяем стандартное число столбцов таблицы (мода для строк с >=3 ячейками)
    col_counts = [len(r) for r in raw_rows if len(r) >= 3]
    if not col_counts:
        return table_html, 0
    num_cols = max(set(col_counts), key=col_counts.count)
    val_cols = 2 if num_cols >= 3 else 1

    rows = [list(r) for r in raw_rows]
    fixes = 0

    # --- Паттерн A: сдвиг ВВЕРХ на 1 строку (заголовок раздела с числами -> пустой `Итого ...`) ---
    i = 0
    while i < len(rows) - 1:
        row_i = rows[i]
        if (
            len(row_i) == num_cols
            and _norm_cell_label(row_i[0]) in _SECTION_HEADER_LABELS
            and _has_numeric_value(row_i)
        ):
            # Ищем ближайший `Итого ...` ниже (в пределах 12 строк) с пустыми/нечисловыми значениями
            target_j: int | None = None
            for j in range(i + 1, min(len(rows), i + 13)):
                if len(rows[j]) != num_cols:
                    break
                if _is_total_label(rows[j][0]) and _is_non_numeric_tail(rows[j]):
                    if _has_numeric_value(rows[j - 1]):
                        target_j = j
                        break
                # Если встретили другой чистый заголовок раздела с пустыми значениями — блок закончился
                if _norm_cell_label(rows[j][0]) in _SECTION_HEADER_LABELS and _is_empty_tail(rows[j]):
                    break

            if target_j is not None:
                old_tail_j = rows[target_j][1:]
                had_text_subheader = any(c.strip() for c in old_tail_j)
                for k in range(target_j, i, -1):
                    rows[k] = [rows[k][0]] + rows[k - 1][1:]
                rows[i] = [rows[i][0]] + [""] * (num_cols - 1)
                if had_text_subheader:
                    # Сохраняем вытесненный подзаголовок (например `За год, закончившийся ...`) отдельной строкой ниже
                    rows.insert(target_j + 1, [""] + old_tail_j)
                    target_j += 1
                fixes += 1
                i = target_j + 1
                continue
        i += 1

    # --- Паттерн B: сдвиг ВНИЗ на 1 строку (пустой `Итого ...` -> безымянная строка с числами) ---
    i = 0
    while i < len(rows) - 1:
        row_i = rows[i]
        is_empty_total = (
            bool(row_i)
            and _is_total_label(row_i[0])
            and (len(row_i) == 1 or _is_empty_tail(row_i))
        )
        if is_empty_total:
            target_j = None
            for j in range(i + 1, min(len(rows), i + 7)):
                if len(rows[j]) != num_cols:
                    break
                if not rows[j][0].strip() and _has_numeric_value(rows[j]):
                    target_j = j
                    break
                if not _has_numeric_value(rows[j]):
                    break

            if target_j is not None and target_j > i:
                # Дополняем строку `i` до `num_cols` и сдвигаем последние `val_cols` колонок ВВЕРХ на 1 строку
                if len(rows[i]) < num_cols:
                    rows[i] = [rows[i][0]] + [""] * (num_cols - 1)
                for k in range(i, target_j):
                    rows[k] = rows[k][:-val_cols] + rows[k + 1][-val_cols:]
                # Удаляем ставшую пустой безымянную строку `target_j`
                del rows[target_j]
                fixes += 1
                continue
        i += 1

    if fixes == 0:
        return table_html, 0
    return _render_html_table(rows), fixes


def repair_shifted_html_tables(markdown: str) -> tuple[str, int]:
    """Исправляет вертикальные сдвиги строк (±1) в HTML-таблицах OCR-страницы.

    Возвращает `(repaired_markdown, fixed_blocks_count)`. Если сдвигов нет — текст возвращается 1-в-1.
    """
    if not markdown or "<table" not in markdown.lower():
        return markdown, 0

    total_fixes = 0

    def _replace_table(match: re.Match[str]) -> str:
        nonlocal total_fixes
        fixed_html, n_fixes = _repair_single_html_table(match.group(0))
        total_fixes += n_fixes
        return fixed_html

    repaired = _HTML_TABLE_RE.sub(_replace_table, markdown)
    return repaired, total_fixes


# =================================== HIERARCHICAL SUBHEADING RESOLUTION ===

_BREAKDOWN_PARENT_RE = re.compile(
    r"^(?:поступления|платежи)\s*[-–—]?\s*всего\b",
    re.IGNORECASE,
)
_DATE_CELL_RE = re.compile(
    r"(?:20\d{2}\s*г?\.?|\b(?:январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|октябр|ноябр|декабр)[а-яё]*\b)",
    re.IGNORECASE,
)
_NON_CHILD_BOILERPLATE_RE = re.compile(
    r"^(?:на\s+рынке\s+ценных|к\s+ней\s+ограничен|доступ\s+к\s+ней|соответствии\s+с|"
    r"требованиями\s+законодательства|законодательства\s+рф|российской\s+федерации|"
    r"раскрытию\s+на\s+рынке|ограничен\s+в\s+соответствии|постановлениями\s+правительства|"
    r"за\s+(?:три|шесть|девять|\d+)\s+месяц|закончивших|неаудированн|пересмотрено|"
    r"консолидированной\s+финансовой|промежуточной\s+сокращенной|примечания\s+являются|"
    r"тыс\.\s*руб|млн\s*руб|в\s+(?:тыс|млн|руб))",
    re.IGNORECASE,
)
_DASH_OR_NUM_CELL_RE = re.compile(r"^[\s\d,.\-–—()+]+$")

# Контекстные префиксы для сиротских строчных raw_label (страховка на уровне сохранения в БД)
_LOWERCASE_METRIC_CONTEXT_PREFIX: dict[tuple[str, str], str] = {
    ("income_statement", "net_profit_attributable_to_owners"): "Чистая прибыль, приходящаяся на:",
    ("income_statement", "net_profit_nci"): "Чистая прибыль, приходящаяся на:",
    ("cash_flow", "capex"): "Платежи - всего:",
    ("cash_flow", "proceeds_from_borrowings"): "Поступления - всего:",
    ("cash_flow", "repayment_of_borrowings"): "Платежи - всего:",
    ("cash_flow", "interest_paid"): "Платежи - всего:",
    ("cash_flow", "dividends_paid"): "Платежи - всего:",
    ("debt_note", "current_portion_of_long_term_debt"): "За вычетом текущей части",
    ("debt_note", "debt_maturity_less_than_1y"): "Срок погашения долга:",
    ("debt_note", "debt_maturity_1_to_2y"): "Срок погашения долга:",
    ("debt_note", "debt_maturity_1_to_3y"): "Срок погашения долга:",
    ("debt_note", "debt_maturity_2_to_3y"): "Срок погашения долга:",
    ("debt_note", "debt_maturity_2_to_5y"): "Срок погашения долга:",
    ("debt_note", "debt_maturity_3_to_5y"): "Срок погашения долга:",
    ("debt_note", "debt_maturity_over_5y"): "Срок погашения долга:",
}

# Детерминированный словарь частых OCR-опечаток в названиях статей МСФО/РСБУ
_OCR_RAW_LABEL_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bматери[иоа]нск(ой|ая|ую|ие|их)\b", re.IGNORECASE), r"материнск\1"),
    (re.compile(r"\bматерианной\b", re.IGNORECASE), "материнской"),
    (re.compile(r"\bвексия\b", re.IGNORECASE), "векселя"),
    (re.compile(r"\bпредоплага\b", re.IGNORECASE), "предоплата"),
    (re.compile(r"\bакцнонер(ам|ов|ы)\b", re.IGNORECASE), r"акционер\1"),
    (re.compile(r"\bакуию\b", re.IGNORECASE), "акцию"),
    (re.compile(r"\bчистыде\b", re.IGNORECASE), "Чистые"),
    (re.compile(r"\bпо\s+налогом\b", re.IGNORECASE), "по налогам"),
    (re.compile(r"\bв\s+форма\s+права\b", re.IGNORECASE), "в форме права"),
    (re.compile(r"\bразводнения\s+прибыль\b", re.IGNORECASE), "разводненная прибыль"),
    (re.compile(r"\bразводенная\b", re.IGNORECASE), "разводненная"),
    (re.compile(r"\bнеконтрольные\s+доли\b", re.IGNORECASE), "неконтролирующие доли"),
    (
        re.compile(r"денежные\s+средств\s+на\s+привод\s+на\s+конец\s+периода", re.IGNORECASE),
        "Денежные средства и их эквиваленты на конец периода",
    ),
    (re.compile(r"\bприходящийся\s+на:", re.IGNORECASE), "приходящаяся на:"),
)


def _strip_md_decorations(text: str) -> str:
    clean = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    clean = re.sub(r"[*_`]+", "", clean)
    return re.sub(r"\s+", " ", clean).strip()


def _first_alpha_char(text: str) -> str:
    for ch in text:
        if ch.isalpha():
            return ch
    return ""


def _starts_with_lower(text: str) -> bool:
    s = _strip_md_decorations(text).lstrip("([«\"'•-–— ")
    if not s:
        return False
    ch = _first_alpha_char(s[:3])
    return bool(ch) and ch.islower()


def _starts_with_upper(text: str) -> bool:
    s = _strip_md_decorations(text).lstrip("([«\"' ")
    if not s:
        return False
    ch = _first_alpha_char(s[:3])
    return bool(ch) and ch.isupper()


def _row_has_data_values(cells: list[str]) -> bool:
    """True, если справа от названия строки есть хотя бы одно число (не только номер примечания)."""
    if len(cells) < 2:
        return False
    for c in cells[1:]:
        s = _strip_md_decorations(c)
        if s and _HAS_NUMBER_RE.search(s) and _DASH_OR_NUM_CELL_RE.match(s):
            return True
    return False


def _row_has_dash_or_value(cells: list[str]) -> bool:
    """True, если справа от названия строки есть число или прочерк `-` / `—` (типично для строк таблицы)."""
    if len(cells) < 2:
        return False
    for c in cells[1:]:
        s = _strip_md_decorations(c)
        if not s:
            continue
        if s in ("-", "–", "—"):
            return True
        if _HAS_NUMBER_RE.search(s) and _DASH_OR_NUM_CELL_RE.match(s):
            return True
    return False


def _row_has_date_headers(cells: list[str]) -> bool:
    if len(cells) < 2:
        return False
    return any(_DATE_CELL_RE.search(_strip_md_decorations(c)) for c in cells[1:])


def _is_pure_section_header(label: str) -> bool:
    low = _norm_cell_label(_strip_md_decorations(label))
    if low in _SECTION_HEADER_LABELS:
        return True
    return low in {
        "прочий совокупный доход",
        "выручка по договорам с покупателями",
        "активы и обязательства",
    }


def _resolve_table_rows_hierarchy(rows: list[list[str]]) -> tuple[list[list[str]], int]:
    """Разворачивает иерархические подзаголовки и переносы строк внутри разобранной таблицы `rows`.

    Обрабатывает три подтверждённых на реальных МСФО/РСБУ PDF паттерна:
    1. Перенос хвоста строки вниз: предыдущая строка с числами + следующая строчная без чисел
       (`Доля в прибыли ассоциированной | (11 476)` + `компании | |`).
    2. Перенос начала строки вверх: заглавная строка без `:` и без чисел + следующая строчная с числами
       (`За вычетом текущей части` + `долгосрочной задолженности по кредитам и займам | (1 015 372)`).
    3. Иерархический родитель + строчные подпункты:
       - родитель с `:` без чисел (`Чистая прибыль, приходящаяся на:` -> `участников материнской компании`),
       - агрегатный заголовок (`Поступления - всего` / `Платежи - всего` -> `процентов по долговым обязательствам`),
       - заголовок таблицы с датами справа (`Срок погашения кредитов и займов... | 31 марта | 31 декабря` -> `от одного года до двух лет`).
    """
    if len(rows) < 2:
        return rows, 0

    out: list[list[str]] = []
    active_parent: str | None = None
    fixes = 0
    i = 0

    while i < len(rows):
        row = list(rows[i])
        raw_label = row[0] if row else ""
        label = _strip_md_decorations(raw_label)
        has_vals = _row_has_data_values(row)
        has_val_or_dash = _row_has_dash_or_value(row)

        # Пустая строка названия (например, безымянная строка-итог `| | 270 169 | 233 676 |`) -> сбрасываем родителя
        if not label:
            # Не сбрасываем родителя на второй строке шапки дат (`| | 2026 года | 2025 года |`)
            if not _row_has_date_headers(row):
                active_parent = None
            out.append(row)
            i += 1
            continue

        # Паттерн 1: строчное продолжение БЕЗ чисел и прочерков сразу после строки с числами
        if (
            _starts_with_lower(label)
            and not has_val_or_dash
            and not _NON_CHILD_BOILERPLATE_RE.match(label)
            and out
            and _strip_md_decorations(out[-1][0])
            and _row_has_dash_or_value(out[-1])
        ):
            prev_lbl = _strip_md_decorations(out[-1][0])
            out[-1][0] = f"{prev_lbl} {label}"
            fixes += 1
            i += 1
            continue

        # Паттерн 2: заглавная строка БЕЗ `:` и БЕЗ чисел, не заголовок раздела -> следующая строчная с числами
        if (
            _starts_with_upper(label)
            and not label.endswith(":")
            and not has_val_or_dash
            and not _is_pure_section_header(label)
            and not _row_has_date_headers(row)
            and i + 1 < len(rows)
        ):
            nxt = rows[i + 1]
            nxt_label = _strip_md_decorations(nxt[0]) if nxt else ""
            if (
                _starts_with_lower(nxt_label)
                and _row_has_dash_or_value(nxt)
                and not _NON_CHILD_BOILERPLATE_RE.match(nxt_label)
            ):
                merged = list(nxt)
                merged[0] = f"{label} {nxt_label}"
                out.append(merged)
                active_parent = None
                fixes += 1
                i += 2
                continue

        # Паттерн 3: строчная дочерняя строка под активным родителем
        if (
            active_parent is not None
            and _starts_with_lower(label)
            and has_val_or_dash
            and not _NON_CHILD_BOILERPLATE_RE.match(label)
        ):
            if active_parent.endswith(":"):
                row[0] = f"{active_parent} {label}"
            else:
                row[0] = f"{active_parent}: {label}"
            out.append(row)
            fixes += 1
            i += 1
            continue

        # Обновление состояния `active_parent` на заглавных строках
        if _starts_with_upper(label):
            if label.endswith(":") and not has_vals:
                active_parent = label
            elif _BREAKDOWN_PARENT_RE.match(label):
                active_parent = label.rstrip(":").strip()
            elif _row_has_date_headers(row) and not has_vals and len(label) >= 8:
                active_parent = label.rstrip(":").strip()
            else:
                active_parent = None

        out.append(row)
        i += 1

    return out, fixes


def _resolve_html_table_hierarchy(table_html: str) -> tuple[str, int]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(table_html, "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return table_html, 0

    raw_rows: list[list[str]] = []
    for tr in tbl.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        raw_rows.append(cells)

    resolved, fixes = _resolve_table_rows_hierarchy(raw_rows)
    if fixes == 0:
        return table_html, 0
    return _render_html_table(resolved), fixes


def _is_pipe_separator_line(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    inner = s.replace("|", "").replace("-", "").replace(":", "").replace(" ", "")
    return inner == "" and "-" in s


def _resolve_pipe_tables_hierarchy(text: str) -> tuple[str, int]:
    """Применяет иерархическое разрешение подзаголовков к Markdown/координатным таблицам с `|`."""
    lines = text.splitlines()
    out_lines: list[str] = []
    total_fixes = 0

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        # Собираем непрерывный блок таблицы (строки с `|` ИЛИ одиночные заглавные заголовки `...:` прямо перед строкой с `|`)
        is_tbl_line = "|" in ln and not _is_pipe_separator_line(ln)
        is_colon_lead = (
            "|" not in ln
            and ln.strip().endswith(":")
            and _starts_with_upper(ln.strip())
            and i + 1 < n
            and "|" in lines[i + 1]
        )
        if not is_tbl_line and not is_colon_lead:
            out_lines.append(ln)
            i += 1
            continue

        # Собираем блок таблицы (сохраняя стиль: bordered `| a | b |` или bare `a | b | c`)
        block_lines: list[str] = []
        while i < n:
            cur = lines[i]
            if "|" in cur:
                block_lines.append(cur)
                i += 1
            elif (
                cur.strip().endswith(":")
                and _starts_with_upper(cur.strip())
                and i + 1 < n
                and "|" in lines[i + 1]
            ):
                block_lines.append(cur)
                i += 1
            else:
                break

        # Пропускаем разделители `|---|---|`, преобразуя остальное в rows
        sep_positions: dict[int, str] = {}
        parsed_rows: list[list[str]] = []
        row_bordered: list[bool] = []
        for idx_b, bln in enumerate(block_lines):
            if _is_pipe_separator_line(bln):
                sep_positions[len(parsed_rows)] = bln
                continue
            s = bln.strip()
            bordered = s.startswith("|") and s.endswith("|")
            if bordered:
                cells = [c.strip() for c in s[1:-1].split("|")]
            elif "|" in s:
                cells = [c.strip() for c in s.split("|")]
            else:
                cells = [s]
            parsed_rows.append(cells)
            row_bordered.append(bordered)

        resolved_rows, fixes = _resolve_table_rows_hierarchy(parsed_rows)
        if fixes == 0:
            out_lines.extend(block_lines)
            continue

        total_fixes += fixes
        use_bordered = any(row_bordered)
        # Если в блоке была строка-разделитель `|---|---|`, вставляем её после первой строки
        has_sep = bool(sep_positions)
        sep_str = next(iter(sep_positions.values()), "")
        for r_idx, cells in enumerate(resolved_rows):
            if has_sep and r_idx == 1 and sep_str:
                out_lines.append(sep_str)
            if use_bordered:
                out_lines.append("|" + "|".join(cells) + "|")
            else:
                out_lines.append(" | ".join(cells))

    rebuilt = "\n".join(out_lines)
    if text.endswith("\n"):
        rebuilt += "\n"
    return rebuilt, total_fixes


def resolve_hierarchical_table_labels(markdown: str) -> tuple[str, int]:
    """Разворачивает иерархические строчные подзаголовки и переносы строк в HTML и Markdown таблицах.

    Запускается до LLM-маппинга: каждая подстрока вроде `участников материнской компании`
    или `процентов по долговым обязательствам` получает полный контекст родителя
    (`Чистая прибыль, приходящаяся на: участников материнской компании`,
    `Платежи - всего: процентов по долговым обязательствам`).
    """
    if not markdown:
        return markdown, 0

    total_fixes = 0

    # 1. HTML-таблицы (PaddleOCRVL)
    if "<table" in markdown.lower():
        def _repl_html(match: re.Match[str]) -> str:
            nonlocal total_fixes
            fixed_html, n_fix = _resolve_html_table_hierarchy(match.group(0))
            total_fixes += n_fix
            return fixed_html

        markdown = _HTML_TABLE_RE.sub(_repl_html, markdown)

    # 2. Markdown / координатные pipe-таблицы (`pymupdf4llm` и `PaddleOCR PP-OCRv5`)
    if "|" in markdown:
        markdown, pipe_fixes = _resolve_pipe_tables_hierarchy(markdown)
        total_fixes += pipe_fixes

    return markdown, total_fixes


def normalize_raw_label(
    raw_label: str | None,
    *,
    statement_type: str = "",
    metric_name: str = "",
    canonical_label: str = "",
) -> str:
    """Нормализует `raw_label` перед записью в БД: чистит OCR-опечатки, регистр, пробелы и строчные сироты.

    - Не подменяет исходную формулировку отчёта на каноническую без необходимости — сохраняет
      аудит-след к PDF, но гарантирует отсутствие пустых строк, явных OCR-опечаток и оборванных
      строчных подзаголовков без родительского контекста.
    """
    text = _strip_md_decorations(str(raw_label or ""))
    # Запятая без пробела перед словом (`акцию,причитающийся` -> `акцию, причитающийся`)
    text = re.sub(r",([а-яёА-ЯЁa-zA-Z])", r", \1", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return canonical_label

    # 1. Исправление известных OCR-опечаток
    for pat, repl in _OCR_RAW_LABEL_FIXES:
        text = pat.sub(repl, text)

    # 2. ALL-CAPS заголовки (`ИТОГО АКТИВЫ` -> `Итого активы`)
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 5 and all(c.isupper() for c in letters):
        text = text[0].upper() + text[1:].lower()

    # 3. Если строка всё ещё начинается со строчной буквы (оборванный подзаголовок) —
    #    восстанавливаем родительский контекст по `(statement_type, metric_name)` или капитализируем
    if _starts_with_lower(text):
        if (
            statement_type == "income_statement"
            and metric_name in ("net_profit_attributable_to_owners", "net_profit_nci")
            and text.lower().startswith(("акционерам", "неконтролирующим долям", "участникам"))
        ):
            prefix = "Прибыль за период, причитающаяся:"
        else:
            prefix = _LOWERCASE_METRIC_CONTEXT_PREFIX.get((statement_type, metric_name))
        if prefix:
            if not text.lower().startswith(prefix.lower().rstrip(":")):
                text = f"{prefix} {text}"
        else:
            # Нарративная выдержка из текста примечания (например, `кредиты и займы с фиксированной ставкой...`)
            text = text[0].upper() + text[1:]

    return text
