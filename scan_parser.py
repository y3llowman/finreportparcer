# -*- coding: utf-8 -*-
"""
Парсер финансовой отчётности (МСФО/РСБУ) с e-disclosure.ru на базе PyMuPDF.

Один PDF может одновременно содержать текстовые страницы (примечания,
оглавление) и сканы без текстового слоя (часто — основные формы с подписями
руководства). Скрипт сам определяет тип каждой страницы и выбирает способ
извлечения:
  - текстовая страница -> page.find_tables() (встроенный в PyMuPDF детектор
    таблиц, перебор стратегий "lines"/"lines_strict"/"text");
  - скан -> page.get_textpage_ocr() (PyMuPDF сам вызывает Tesseract, без
    pytesseract/PIL/poppler) -> page.get_text("words", textpage=tp) -> сборка
    строк/столбцов по координатам слов, той же логикой, что и для находок
    find_tables(), — координаты в обоих случаях в одних и тех же PDF-пунктах.

Почему не pymupdf4llm: у него тоже есть встроенный автo-OCR, но назначение
другое — конвертация в Markdown/JSON для RAG. В page_chunks/to_json таблица
отдаётся только как bbox+row_count+col_count, без самих значений ячеек
(они попадают в markdown-текст как pipe-таблица). Для точных числовых
значений это лишний слой: пришлось бы парсить markdown обратно в массив.
Плюс find_tables() не принимает готовый OCR-textpage, так что сборку строк
по словам всё равно пришлось бы писать самим что там, что тут.

ЗАВИСИМОСТИ (на своей машине):
    pip install pymupdf --break-system-packages
    + системный tesseract-ocr с русским языком (PyMuPDF дергает бинарник
      Tesseract через MuPDF, отдельный pytesseract не нужен):
        Ubuntu/Debian: sudo apt install tesseract-ocr tesseract-ocr-rus
        Mac:           brew install tesseract tesseract-lang
        Windows:       установщик с github.com/UB-Mannheim/tesseract, отметить rus

Важно про эту песочницу: здесь PyMuPDF не установлен (нет сети на pip install),
поэтому код с fitz целиком end-to-end здесь не прогнать. API документирован и
стабилен (page.find_tables() — с 1.23.0, page.get_textpage_ocr() — с 1.19.0,
проверено по официальной документации на 1.28.0), но саму сборку OCR-слов в
строки/ячейки стоит проверить на своих файлах — если пороги (x_gap) не
подойдут под другой шрифт/DPI, пришли пример вывода, поправим.

ИСПОЛЬЗОВАНИЕ:
    python ifrs_parser.py report.pdf output.sqlite [--lang rus+eng]
"""
import os

# Устанавливаем переменные ДО импорта pymupdf
os.environ['TESSDATA_PREFIX'] = r'C:\Program Files\Tesseract-OCR\tessdata'
os.environ['PATH'] = r'C:\Program Files\Tesseract-OCR;' + os.environ.get('PATH', '')

import re
import csv
import json
import sqlite3
import argparse
from collections import defaultdict
import logging
import pymupdf


# ============================================================== СЛОВАРИ ====

def normalize_label(text: str) -> str:
    if text is None:
        return ""
    text = str(text).replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .:-—").lower()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("processing.log", mode='w', encoding='utf-8'),
        # logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# note/заголовок формы -> statement_type (используется и для основных форм,
# и для примечаний — сопоставляется по вхождению маркера в заголовок из ToC)
STATEMENT_MARKERS = {
    "balance_sheet": ["бухгалтерский баланс"],
    "income_statement": ["отчет о совокупном доходе", "отчёт о совокупном доходе",
                          "отчет о финансовых результатах", "отчёт о финансовых результатах"],
    "cash_flow": ["отчет о движении денежных средств", "отчёт о движении денежных средств"],
    "equity_changes": ["отчет об изменениях в капитале", "отчёт об изменениях в капитале"],
    "segment_info": ["сегментная информация"],
    "revenue_note": ["выручка от продаж"],
    "debt_note": ["долгосрочные кредиты и займы"],
}

# canonical_field -> (statement_type, [синонимы названия строки, нормализованные])
# Собрано по отчётности Газпрома; под другие компании нефтегаза (Роснефть,
# Лукойл, Татнефть, Новатэк) обычно достаточно дописать 1-2 синонима на поле,
# а не переписывать логику.
CANONICAL_FIELDS = {
    # --- Баланс ---
    "cash": ("balance_sheet", ["денежные средства и их эквиваленты"]),
    "receivables_current": ("balance_sheet", ["дебиторская задолженность и предоплата"]),
    "inventories": ("balance_sheet", ["запасы"]),
    "ppe": ("balance_sheet", ["основные средства"]),
    "total_current_assets": ("balance_sheet", ["оборотные активы"]),
    "total_noncurrent_assets": ("balance_sheet", ["внеоборотные активы"]),
    "total_assets": ("balance_sheet", ["итого активы"]),
    "short_term_debt": ("balance_sheet", [
        "краткосрочные кредиты и займы, векселя к уплате и текущая часть",
        "краткосрочные кредиты и займы",
    ]),
    "long_term_debt": ("balance_sheet", ["долгосрочные кредиты и займы, векселя к уплате"]),
    "total_liabilities": ("balance_sheet", ["итого обязательства"]),
    "total_equity": ("balance_sheet", ["итого капитал"]),
    "total_equity_and_liabilities": ("balance_sheet", ["итого обязательства и капитал"]),

    # --- Отчёт о совокупном доходе ---
    "revenue": ("income_statement", ["выручка от продаж"]),
    "operating_expenses": ("income_statement", ["операционные расходы"]),
    "profit_from_sales": ("income_statement", ["прибыль от продаж"]),
    "finance_income": ("income_statement", ["финансовые доходы"]),
    "finance_expenses": ("income_statement", ["финансовые расходы"]),
    "profit_before_tax": ("income_statement", ["прибыль до налогообложения"]),
    "income_tax": ("income_statement", ["налог на прибыль"]),
    "net_profit": ("income_statement", ["прибыль за период"]),
    "eps_basic": ("income_statement", ["базовая и разводненная прибыль на акцию"]),

    # --- ДДС ---
    "operating_cf": ("cash_flow", ["чистые денежные средства от операционной деятельности"]),
    "investing_cf": ("cash_flow", ["чистые денежные средства, использованные в инвестиционной деятельности"]),
    "capex": ("cash_flow", ["капитальные вложения"]),
    "financing_cf": ("cash_flow", ["чистые денежные средства, использованные в финансовой деятельности"]),
    "dividends_paid": ("cash_flow", ["уплаченные дивиденды"]),
    "cash_end_of_period": ("cash_flow", ["денежные средства и их эквиваленты на конец периода"]),

    # --- Примечание "Выручка от продаж" ---
    "revenue_gas": ("revenue_note", ["итого выручка от продажи газа"]),
    "revenue_oil": ("revenue_note", [
        "итого выручка от продажи сырой нефти, газового конденсата и продуктов нефтегазопереработки"
    ]),
    "revenue_power": ("revenue_note", ["итого выручка от продажи электрической и тепловой энергии"]),
    "revenue_other": ("revenue_note", ["итого прочая выручка"]),
    "revenue_total": ("revenue_note", ["итого выручка от продаж"]),
}

SEGMENT_ROW_LABELS = {
    "выручка по сегментам": "segment_revenue_total",
    "выручка от межсегментных продаж": "intersegment_revenue",
    "выручка от внешних продаж": "external_revenue",
    "прибыль (убыток) по сегментам": "segment_profit",
    "амортизация": "depreciation",
    "активы по сегментам": "segment_assets",
    "капитальные вложения": "capex",
    "обязательства по сегментам": "segment_liabilities",
}

MIN_NUMERIC_RATIO = 0.3  # доля числовых ячеек, чтобы считать это таблицей, а не абзацем
CLEAN_RE = re.compile(r"[^\d,.\-()]")
NUMERIC_RE = re.compile(r"^\(?-?\d[\d\s]*(?:[.,]\d+)?\)?$")


# ============================================================== ЧИСЛА ======

def parse_number(raw):
    """'1 234 567'->1234567.0, '(1 234)'->-1234.0, '1 234,5'->1234.5, '-'->None"""
    if raw is None:
        return None
    s = str(raw).replace("\n", " ").strip()
    if s in ("", "-", "–", "—"):
        return None
    negative = s.startswith("(") and s.endswith(")")
    s = CLEAN_RE.sub("", s).replace(" ", "").replace("(", "").replace(")", "")
    if not s:
        return None
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    elif "," in s and "." in s:
        s = s.replace(",", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def cell_str(c) -> str:
    return "" if c is None else str(c).strip()


def numeric_ratio(rows) -> float:
    """Доля непустых ячеек (кроме первого столбца), похожих на число — фильтр
    отсекает абзацы текста, которые find_tables()/OCR могли принять за таблицу."""
    cells = [cell_str(c) for row in rows for c in row[1:]]
    cells = [c for c in cells if c]
    if not cells:
        return 0.0
    numeric = sum(1 for c in cells if NUMERIC_RE.match(c))
    return numeric / len(cells)


def merge_wrapped_rows(rows):
    """Склеивает строки, где длинное название перенесено на 2 строки таблицы
    (первая — только текст без чисел, вторая — конец текста + значения)."""
    merged, pending = [], ""
    for row in rows:
        label = cell_str(row[0])
        has_values = any(cell_str(c) not in ("", "-", "–", "—") for c in row[1:])
        if not has_values and label:
            pending = f"{pending} {label}".strip()
            continue
        if pending:
            label = f"{pending} {label}".strip()
            pending = ""
        merged.append([label] + list(row[1:]))
    return merged


# ===================================================== СОПОСТАВЛЕНИЕ ПОЛЕЙ ==

_LOOKUP = {}
for _field, (_stype, _syns) in CANONICAL_FIELDS.items():
    _LOOKUP.setdefault(_stype, {})
    for _syn in _syns:
        _LOOKUP[_stype][_syn] = _field


def match_canonical_field(label: str, statement_type: str):
    norm = normalize_label(label)
    if not norm:
        return None
    candidates = _LOOKUP.get(statement_type, {})
    if norm in candidates:
        return candidates[norm]
    # частичное совпадение по границе слова (длинные синонимы — первыми,
    # иначе короткое "итого выручка от продаж" ложно матчится внутри
    # "итого выручка от продажи сырой нефти...")
    for syn, field in sorted(candidates.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"(?<!\w)" + re.escape(syn) + r"(?!\w)", norm):
            return field
    return None


def rows_to_records(rows, statement_type, meta, extraction_method):
    rows = merge_wrapped_rows(rows)
    records = []
    for row in rows:
        label_raw = cell_str(row[0])
        if not label_raw:
            continue
        field = match_canonical_field(label_raw, statement_type)
        values = [parse_number(cell_str(c)) for c in row[1:]]
        values = [v for v in values if v is not None]
        if not values and field is None:
            continue
        records.append({
            "company_name": meta.get("company_name"),
            "period_end": meta.get("period_end"),
            "statement_type": statement_type,
            "canonical_field": field,
            "raw_label": label_raw,
            "segment": None,
            "value_current": values[0] if values else None,
            "value_prior": values[1] if len(values) > 1 else None,
            "extraction_method": extraction_method,
        })
    return records


def segment_table_to_records(rows, meta, extraction_method):
    """Сегментная таблица: 5 бизнес-сегментов x несколько метрик, структура
    отличается от обычных 2-колоночных форм. Конец заголовка определяем не по
    словарю (он неполный), а по первому появлению числа в строке — это
    гарантированно строка данных, а не название сегмента/периода."""
    header_rows, first_data_idx = [], None
    for i, row in enumerate(rows):
        if any(parse_number(cell_str(c)) is not None for c in row[1:]):
            first_data_idx = i
            break
        header_rows.append(i)
    if first_data_idx is None or not header_rows:
        return []

    ncols = max(len(r) for r in rows)
    header_cells = []
    for col in range(ncols):
        parts = [cell_str(rows[i][col]) for i in header_rows if col < len(rows[i])]
        header_cells.append(normalize_label(" ".join(p for p in parts if p)))

    records = []
    for row in rows[first_data_idx:]:
        label_raw = cell_str(row[0])
        norm = normalize_label(label_raw)
        metric = next((m for syn, m in SEGMENT_ROW_LABELS.items() if syn in norm), None)
        if metric is None:
            continue
        for col_idx in range(1, len(row)):
            value = parse_number(cell_str(row[col_idx]))
            if value is None:
                continue
            records.append({
                "company_name": meta.get("company_name"),
                "period_end": meta.get("period_end"),
                "statement_type": "segment_info",
                "canonical_field": metric,
                "raw_label": label_raw,
                "segment": header_cells[col_idx] if col_idx < len(header_cells) else str(col_idx),
                "value_current": value,
                "value_prior": None,
                "extraction_method": extraction_method,
            })
            logger.info(f'Сегмент, добавленный в records ({extraction_method}): {header_cells[col_idx] if col_idx < len(header_cells) else str(col_idx)}')
    return records


# ============================================================== ToC ========

DOTLEADER_RE = re.compile(r"^(.*?)\.{3,}\s*(\d+)\s*$")
NOTE_START_RE = re.compile(r"^(\d{1,2})\s+(.*)$")


def parse_toc(doc) -> dict:
    """{"_statements": {"balance_sheet": 5, ...}, "_notes": {5: {"title":..,"page":..}}}"""
    result = {"_statements": {}, "_notes": {}}
    toc_page_idx = None
    for i in range(min(5, len(doc))):
        if "оглавление" in doc[i].get_text("text").lower():
            toc_page_idx = i
            break
    if toc_page_idx is None:
        return result

    raw = doc[toc_page_idx].get_text("text")
    lines = [l for l in raw.split("\n")
             if l.strip() and l.strip() != "Оглавление" and "примечания к" not in l.lower()]

    buffer = ""
    for line in lines:
        buffer = f"{buffer} {line}".strip() if buffer else line
        m = DOTLEADER_RE.match(buffer)
        if not m:
            continue
        title_raw, page_num = m.group(1).strip(), int(m.group(2))
        buffer = ""
        title_lower = title_raw.lower()

        matched_stype = next((s for marker, s in
                               ((mk, st) for st, mks in STATEMENT_MARKERS.items() for mk in mks)
                               if marker in title_lower), None)
        if matched_stype and matched_stype in ("balance_sheet", "income_statement", "cash_flow", "equity_changes"):
            result["_statements"][matched_stype] = page_num
            continue

        note_m = NOTE_START_RE.match(title_raw)
        if note_m:
            note_title = note_m.group(2).strip()
            result["_notes"][int(note_m.group(1))] = {"title": note_title, "page": page_num}

    return result


def resolve_page_statement_types(toc: dict) -> dict:
    """page_num -> statement_type, включая примечания, заголовок которых
    совпал с известным маркером (сегменты, выручка и т.п.)."""
    page_map = dict(toc.get("_statements", {}).items())
    page_map = {v: k for k, v in page_map.items()}  # page -> type
    for note in toc.get("_notes", {}).values():
        title_lower = note["title"].lower()
        for stype, markers in STATEMENT_MARKERS.items():
            if stype in ("balance_sheet", "income_statement", "cash_flow", "equity_changes"):
                continue
            if any(marker in title_lower for marker in markers):
                page_map[note["page"]] = stype
    return page_map


# =========================================================== МЕТАДАННЫЕ ====

COMPANY_RE = re.compile(r"(ПАО|ОАО|АО)\s*«([^»]+)»")
PERIOD_RE = re.compile(r"(\d{1,2}\s+[а-яё]+\s+\d{4}\s+года)")
CURRENCY_RE = re.compile(r"\(\s*в\s+(миллионах|тысячах)\s+[а-яё]+\s+рублей\s*\)", re.IGNORECASE)


def extract_metadata(doc) -> dict:
    meta = {"company_name": None, "report_standard": "IFRS", "period_end": None, "currency_unit": None}
    title_text = doc[0].get_text("text")

    probe = title_text
    for page in doc[:12]:
        t = page.get_text("text")
        if "миллионах" in t.lower() or "тысячах" in t.lower():
            probe += "\n" + t
            break

    m = COMPANY_RE.search(title_text)
    if m:
        meta["company_name"] = f"{m.group(1)} «{m.group(2)}»"
    m = PERIOD_RE.search(title_text)
    if m:
        meta["period_end"] = m.group(1)
    m = CURRENCY_RE.search(probe)
    if m:
        meta["currency_unit"] = "RUB_mln" if m.group(1).lower() == "миллионах" else "RUB_th"
    return meta


# ============================================================ TEXT-PATH ====

def extract_tables_text_layer(page):
    """Таблицы со страницы с текстовым слоем через встроенный в PyMuPDF
    детектор (page.find_tables(), доступен с версии 1.23.0).

    Перебираем стратегии, т.к. заранее не известно, есть ли у таблиц в
    отчёте видимые линии сетки: "lines"/"lines_strict" ищут таблицу по
    векторной графике (рамкам), "text" — по выравниванию текста в колонки,
    без всякой графики. Судя по тому, что то же самое место в camelot
    находилось только через flavor='stream' (по тексту), а не 'lattice'
    (по линиям), у примечаний e-disclosure скорее всего нет рамок — но
    порядок ниже на всякий случай сначала пробует "быстрые" стратегии.
    """
    for strategy in ("lines", "lines_strict", "text"):
        try:
            finder = page.find_tables(strategy=strategy)
        except Exception:
            continue
        if finder.tables:
            return [tab.extract() for tab in finder.tables]
    return []


# ============================================================= OCR-PATH ====

def ocr_words(page, lang="rus", dpi=300):
    """OCR страницы через встроенный в PyMuPDF Tesseract — page.get_textpage_ocr()
    сам растеризует страницу и прогоняет через Tesseract, отдавая обычный
    TextPage. full=True, т.к. страница целиком картинка (текстового слоя нет
    вообще, есть только для случаев частичного OCR отдельных участков).
    Дальше page.get_text("words", textpage=tp) работает так же, как на
    обычной текстовой странице — с теми же PDF-пунктами по осям."""
    tp = page.get_textpage_ocr(flags=3, language=lang, dpi=dpi, full=False)
    # (x0, y0, x1, y1, "word", block_no, line_no, word_no)
    words = page.get_text("words", textpage=tp)
    sorted_text = page.get_text("text", textpage=tp, sort=True)
    logger.info(f'OCR-страница {page.number + 1}, слов: {len(sorted_text)}, 'f'текст: \n{[words[i][4] for i in range(len(words))]}\n')
    return words


def words_to_rows(words, x_gap=8.0):
    """Собирает строки/столбцы таблицы из слов без разметки. Строки уже
    сгруппированы MuPDF по (block_no, line_no) — остаётся разбить строку на
    ячейки по крупным разрывам по X. x_gap — в PDF-пунктах (72/дюйм), а не
    пикселях растра; 8pt — стартовое значение, на реальном файле может
    потребоваться подстройка под размер шрифта таблицы."""
    lines = defaultdict(list)

    for x0, y0, x1, y1, text, bno, lno, wno in words:
        lines[(bno, lno)].append({"text": text, "x0": x0, "x1": x1, "y0": y0})

    rows = []
    for key in sorted(lines.keys(), key=lambda k: min(w["y0"] for w in lines[k])):
        line_words = sorted(lines[key], key=lambda w: w["x0"])
        cells, cur = [], [line_words[0]]
        for prev, w in zip(line_words, line_words[1:]):
            gap = w["x0"] - prev["x1"]
            if gap > x_gap:
                cells.append(cur)
                cur = [w]   
            else:
                cur.append(w)
        cells.append(cur)
        rows.append([" ".join(x["text"] for x in c) for c in cells])
        logger.info(f'Rows: {rows}')

    logger.info(f'Распознано в words to rows: {rows[:10]}...\n')
    max_cols = max((len(r) for r in rows), default=0)
    return [r + [""] * (max_cols - len(r)) for r in rows]


def extract_table_ocr(page, lang="rus+eng", dpi=300):
    return words_to_rows(ocr_words(page, lang=lang, dpi=dpi))


# =============================================================== STORAGE ===

def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE IF NOT EXISTS raw_tables (
        source_page INTEGER, table_idx INTEGER, extraction_method TEXT, data_json TEXT
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS facts (
        company_name TEXT, period_end TEXT, statement_type TEXT, canonical_field TEXT,
        raw_label TEXT, segment TEXT, value_current REAL, value_prior REAL,
        source_page INTEGER, extraction_method TEXT
    )""")
    return conn


def save_raw_table(conn, page_num, table_idx, rows, method):
    conn.execute("INSERT INTO raw_tables VALUES (?, ?, ?, ?)",
                 (page_num, table_idx, method, json.dumps(rows, ensure_ascii=False)))


def save_records(conn, records):
    for r in records:
        conn.execute(
            "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?)",
            (r["company_name"], r["period_end"], r["statement_type"], r["canonical_field"],
             r["raw_label"], r["segment"], r["value_current"], r["value_prior"],
             r["source_page"], r["extraction_method"]),
        )


def export_csv(records, csv_path):
    if not records:
        return
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()) + ["source_page"])
        writer.writeheader()
        for r in records:
            writer.writerow(r)


# =============================================================== PIPELINE ==

def parse_report(pdf_path: str, db_path: str, ocr_lang="rus+eng", csv_path=None):
    doc = pymupdf.open(pdf_path)
    toc = parse_toc(doc)
    page_stype = resolve_page_statement_types(toc)
    meta = extract_metadata(doc)

    conn = init_db(db_path)
    all_records = []

    for pno in range(len(doc)):
        page = doc[pno]
        page_num = pno + 1
        has_text = bool(page.get_text("text").strip())
        statement_type = page_stype.get(page_num)  # None, если это просто примечание без разметки

        if has_text:
            tables = extract_tables_text_layer(page)
            method = "text"
        else:
            tables = [extract_table_ocr(page, lang=ocr_lang)]
            method = "ocr"

        for t_idx, rows in enumerate(tables):
            if not rows:
                continue
            if numeric_ratio(rows) < MIN_NUMERIC_RATIO and statement_type is None:
                continue  # похоже на абзац текста, а не финансовую таблицу
            save_raw_table(conn, page_num, t_idx, rows, method)

            stype = statement_type or f"note_page_{page_num}"
            if stype == "segment_info":
                recs = segment_table_to_records(rows, meta, method)
            else:
                recs = rows_to_records(rows, stype, meta, method)
            for r in recs:
                r["source_page"] = page_num
            all_records.extend(recs)

    save_records(conn, all_records)
    conn.commit()
    conn.close()

    if csv_path:
        export_csv(all_records, csv_path)

    return meta, all_records


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Парсер МСФО/РСБУ-отчётов (текст + сканы) на PyMuPDF")
    ap.add_argument("pdf_path")
    ap.add_argument("db_path", nargs="?", default="report.sqlite")
    ap.add_argument("--lang", default="rus+eng", help="языки для tesseract (нужен rus-пакет)")
    ap.add_argument("--csv", default=None, help="дополнительно выгрузить факты в CSV")
    args = ap.parse_args()

    meta, records = parse_report(args.pdf_path, args.db_path, ocr_lang=args.lang, csv_path=args.csv)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"Извлечено записей: {len(records)}")
    matched = sum(1 for r in records if r["canonical_field"])
    print(f"  из них сопоставлено с каноническим полем: {matched}")
    print(f"  сохранено в {args.db_path}" + (f" и {args.csv}" if args.csv else ""))
