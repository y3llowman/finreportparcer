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
