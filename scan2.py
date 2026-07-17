# -*- coding: utf-8 -*-
"""
Парсер финансовой отчётности (МСФО/РСБУ) с e-disclosure.ru на базе PyMuPDF.

КЛЮЧЕВАЯ ИДЕЯ: нельзя решать "это скан или текст" по одному факту наличия
текстового слоя. Часть сканов на e-disclosure.ru уже прогнана через
встроенный OCR системы раскрытия информации — текстовый слой ЕСТЬ, но
низкого качества (перепутанные буквы). Поэтому для каждой страницы:
  1) берём текстовый слой,
  2) проверяем его "читабельность" дешёвой эвристикой (частота базовых
     предлогов "и/в/на/по/от..." — в связном русском тексте они встречаются
     часто, в перепутанном шрифте — почти никогда),
  3) если слой ненадёжен или его нет вообще — рендерим страницу и
     распознаём через Tesseract (page.get_textpage_ocr).

Тип формы/примечания (баланс, ДДС, примечание "Выручка" и т.п.) определяем
не по номеру страницы из оглавления (печатный номер в PDF почти никогда не
совпадает с физическим индексом страницы — источник тихих потерь данных),
а по самому тексту в начале страницы: ищем там маркер из STATEMENT_MARKERS.

ДВА ДОПОЛНИТЕЛЬНЫХ ИСПРАВЛЕНИЯ (по логам реального прогона):

1) Tesseract на full-page OCR иногда целиком теряет верхнюю часть страницы
   (шапку формы + первые строки таблицы) — не отдельные слова, а весь блок
   разметки: если первое распознанное слово оказывается заметно ниже верха
   страницы, значит там что-то пропало. В этом случае верхняя полоса
   страницы дораспознаётся отдельным OCR-вызовом (через временный
   set_cropbox) — меньше конкурирующего контента вокруг, Tesseract обычно
   сегментирует её верно.

2) Подпись строки и её числовые значения в OCR почти всегда оказываются в
   РАЗНЫХ группах (block_no, line_no), а не в одной строке с делением по X.
   words_to_rows поэтому не режет "строку" по X-разрывам, а идёт по группам
   подряд: текстовая группа начинает новую строку таблицы, последующие
   числовые группы — её значения, пока не наберётся ожидаемое число колонок
   (обычно 2) или не встретится следующая подпись. Одинокое число 1-25 перед
   подписью — это номер примечания ("12", "14" в левой колонке), а не
   значение, отбрасывается.

ЗАВИСИМОСТИ:
    pip install pymupdf pandas --break-system-packages
    + системный tesseract-ocr с русским языком:
        Ubuntu/Debian: sudo apt install tesseract-ocr tesseract-ocr-rus
        Mac:           brew install tesseract tesseract-lang
        Windows:       установщик с github.com/UB-Mannheim/tesseract, отметить rus

ИСПОЛЬЗОВАНИЕ:
    python ifrs_parser.py report.pdf output.sqlite [--lang rus+eng] [--dpi 300]
"""
import os
import re
import csv
import json
import sqlite3
import logging
import argparse
from collections import defaultdict

import pymupdf

# Путь к Tesseract нужен только на Windows и только если он там стоит в
# стандартном месте — на Linux/Mac переменные не трогаем.
_TESS_DIR = r"C:\Program Files\Tesseract-OCR"
if os.name == "nt" and os.path.isdir(_TESS_DIR):
    os.environ.setdefault("TESSDATA_PREFIX", _TESS_DIR + r"\tessdata")
    os.environ["PATH"] = _TESS_DIR + ";" + os.environ.get("PATH", "")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("processing.log", mode="w", encoding="utf-8")],
)
logger = logging.getLogger(__name__)


# ============================================================== СЛОВАРИ ====

def normalize_label(text: str) -> str:
    if text is None:
        return ""
    text = re.sub(r"\s+", " ", str(text).replace("\n", " "))
    return text.strip(" .:-—").lower()


# заголовок формы/примечания -> statement_type. Ищется в начале текста
# самой страницы (а не по номеру страницы из оглавления).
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
# Собрано по отчётности Газпрома; под другие компании нефтегаза обычно
# достаточно дописать 1-2 синонима на поле.
CANONICAL_FIELDS = {
    "cash": ("balance_sheet", ["денежные средства и их эквиваленты"]),
    "receivables_current": ("balance_sheet", ["дебиторская задолженность и предоплата"]),
    "inventories": ("balance_sheet", ["запасы"]),
    "ppe": ("balance_sheet", ["основные средства"]),
    "total_current_assets": ("balance_sheet", ["оборотные активы"]),
    "total_noncurrent_assets": ("balance_sheet", ["внеоборотные активы"]),
    "total_assets": ("balance_sheet", ["итого активы"]),
    "short_term_debt": ("balance_sheet", [
        "краткосрочные кредиты и займы, векселя к уплате и текущая часть",
        "краткосрочные кредиты и займы"]),
    "long_term_debt": ("balance_sheet", ["долгосрочные кредиты и займы, векселя к уплате"]),
    "total_liabilities": ("balance_sheet", ["итого обязательства"]),
    "total_equity": ("balance_sheet", ["итого капитал"]),
    "total_equity_and_liabilities": ("balance_sheet", ["итого обязательства и капитал"]),

    "revenue": ("income_statement", ["выручка от продаж"]),
    "operating_expenses": ("income_statement", ["операционные расходы"]),
    "profit_from_sales": ("income_statement", ["прибыль от продаж"]),
    "finance_income": ("income_statement", ["финансовые доходы"]),
    "finance_expenses": ("income_statement", ["финансовые расходы"]),
    "profit_before_tax": ("income_statement", ["прибыль до налогообложения"]),
    "income_tax": ("income_statement", ["налог на прибыль"]),
    "net_profit": ("income_statement", ["прибыль за период"]),
    "eps_basic": ("income_statement", ["базовая и разводненная прибыль на акцию"]),

    "operating_cf": ("cash_flow", ["чистые денежные средства от операционной деятельности"]),
    "investing_cf": ("cash_flow", ["чистые денежные средства, использованные в инвестиционной деятельности"]),
    "capex": ("cash_flow", ["капитальные вложения"]),
    "financing_cf": ("cash_flow", ["чистые денежные средства, использованные в финансовой деятельности"]),
    "dividends_paid": ("cash_flow", ["уплаченные дивиденды"]),
    "cash_end_of_period": ("cash_flow", ["денежные средства и их эквиваленты на конец периода"]),

    "revenue_gas": ("revenue_note", ["итого выручка от продажи газа"]),
    "revenue_oil": ("revenue_note", [
        "итого выручка от продажи сырой нефти, газового конденсата и продуктов нефтегазопереработки"]),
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

MIN_NUMERIC_RATIO = 0.3  # доля числовых ячеек, чтобы считать таблицу финансовой, а не абзацем
CLEAN_RE = re.compile(r"[^\d,.\-()]")
NUMERIC_RE = re.compile(r"^\(?-?\d[\d\s]*(?:[.,]\d+)?\)?$")

# для проверки читабельности текстового слоя: частотные предлоги, которые
# почти невозможно случайно получить на "рассыпанном" шрифте
RU_MARKERS = (" и ", " в ", " на ", " не ", " по ", " от ", " или ", " для ", " что ", " как ")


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
    cells = [cell_str(c) for row in rows for c in row[1:]]
    cells = [c for c in cells if c]
    if not cells:
        return 0.0
    return sum(1 for c in cells if NUMERIC_RE.match(c)) / len(cells)


def merge_wrapped_rows(rows):
    """Склеивает строки, где длинное название перенесено на 2 строки таблицы."""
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
    # длинные синонимы проверяем первыми, иначе короткое "итого выручка от
    # продаж" ложно матчится внутри "итого выручка от продажи сырой нефти..."
    for syn, field in sorted(candidates.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"(?<!\w)" + re.escape(syn) + r"(?!\w)", norm):
            return field
    return None


def detect_statement_type(page_text: str):
    """Тип формы/примечания — по заголовку в начале текста самой страницы."""
    head = normalize_label(page_text[:400])
    for stype, markers in STATEMENT_MARKERS.items():
        if any(marker in head for marker in markers):
            return stype
    return None


def detect_period_columns(page_text: str):
    """Настоящие подписи столбцов таблицы ("31 марта 2026 года", "31 декабря
    2025 года") — вместо условных "текущий/предыдущий период". Именно они
    и есть тот самый индекс, по которому потом удобно строить широкий
    DataFrame (см. load_wide_df). Использует PERIOD_RE, объявленную ниже в
    файле — к моменту вызова этой функции модуль уже полностью загружен."""
    labels = list(dict.fromkeys(PERIOD_RE.findall(page_text)))  # без повторов, по порядку
    return labels[:2] if len(labels) >= 2 else ["value_current", "value_prior"]


def rows_to_records(rows, statement_type, meta, extraction_method, period_labels=("value_current", "value_prior")):
    rows = merge_wrapped_rows(rows)
    records = []
    for row in rows:
        label_raw = cell_str(row[0])
        if not label_raw:
            continue
        field = match_canonical_field(label_raw, statement_type)
        values = [v for v in (parse_number(cell_str(c)) for c in row[1:]) if v is not None]
        if not values and field is None:
            continue
        records.append({
            "company_name": meta.get("company_name"), "period_end": meta.get("period_end"),
            "statement_type": statement_type, "canonical_field": field, "raw_label": label_raw,
            "segment": None, "value_current": values[0] if values else None,
            "value_prior": values[1] if len(values) > 1 else None,
            "period_current_label": period_labels[0] if len(period_labels) > 0 else None,
            "period_prior_label": period_labels[1] if len(period_labels) > 1 else None,
            "extraction_method": extraction_method,
        })
    return records


def segment_table_to_records(rows, meta, extraction_method):
    """Сегментная таблица: конец заголовка ищем по первому появлению числа
    в строке — это гарантированно строка данных, а не название сегмента."""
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
                "company_name": meta.get("company_name"), "period_end": meta.get("period_end"),
                "statement_type": "segment_info", "canonical_field": metric, "raw_label": label_raw,
                "segment": header_cells[col_idx] if col_idx < len(header_cells) else str(col_idx),
                "value_current": value, "value_prior": None,
                "period_current_label": None, "period_prior_label": None,
                "extraction_method": extraction_method,
            })
    return records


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

    if m := COMPANY_RE.search(title_text):
        meta["company_name"] = f"{m.group(1)} «{m.group(2)}»"
    if m := PERIOD_RE.search(title_text):
        meta["period_end"] = m.group(1)
    if m := CURRENCY_RE.search(probe):
        meta["currency_unit"] = "RUB_mln" if m.group(1).lower() == "миллионах" else "RUB_th"
    return meta


# ============================================================ TEXT-PATH ====

def is_reliable_text(text: str) -> bool:
    """Проверка качества текстового слоя. На e-disclosure.ru часть сканов уже
    прогнана через встроенный OCR системы раскрытия — слой есть, но кривой.
    На страницах с малым числом букв (в основном цифры) не проверяем —
    там не с чем сравнивать, и трогать их OCR-ом смысла нет."""
    letters = re.sub(r"[^а-яё]", "", text.lower())
    if len(letters) < 200:
        return True
    padded = f" {re.sub(r'\s+', ' ', text.lower())} "
    return sum(padded.count(m) for m in RU_MARKERS) >= 3


def extract_tables_text_layer(page):
    """Таблицы со страницы с текстовым слоем через встроенный в PyMuPDF
    детектор (find_tables, с версии 1.23.0). Перебираем стратегии: "lines"/
    "lines_strict" ищут таблицу по рамкам, "text" — по выравниванию текста
    в колонки без всякой графики (у примечаний e-disclosure рамок обычно нет)."""
    for strategy in ("lines", "lines_strict", "text"):
        try:
            finder = page.find_tables(strategy=strategy)
        except Exception:
            continue
        if finder.tables:
            return [tab.extract() for tab in finder.tables]
    return []


# ============================================================= OCR-PATH ====

def ocr_words(page, lang="rus+eng", dpi=300):
    """page.get_textpage_ocr() сам растеризует страницу и прогоняет через
    Tesseract (без pytesseract/PIL). full=True — страница целиком картинка."""
    tp = page.get_textpage_ocr(flags=3, language=lang, dpi=dpi, full=True)
    words = page.get_text("words", textpage=tp)  # (x0,y0,x1,y1,"word",block,line,word_no)
    words = _recover_missing_top(page, words, lang, dpi)
    logger.info(f"OCR стр. {page.number + 1}: распознано слов — {len(words)}")
    return words


def _recover_missing_top(page, words, lang, dpi, margin=1):
    """Иногда Tesseract на full-page OCR целиком теряет верхнюю часть
    страницы (шапку формы + первые строки таблицы) — не отдельные слова,
    а весь блок разметки разом. Признак: первое распознанное слово лежит
    заметно ниже верхней границы страницы, хотя визуально там точно есть
    текст. В этом случае дораспознаём только верхнюю полосу отдельным
    OCR-вызовом (через временный set_cropbox — меньше конкурирующего
    контента вокруг, Tesseract обычно сегментирует её верно) и добавляем
    эти слова впереди остальных (с заведомо меньшим block_no, чтобы порядок
    строк в таблице не сбился)."""
    if not words:
        return words
    top_y = min(w[1] for w in words)
    orig_box = page.cropbox
    if top_y - orig_box.y0 < margin:
        return words  # верх страницы и так распознан — терять там нечего

    page.set_cropbox(pymupdf.Rect(orig_box.x0, orig_box.y0, orig_box.x1, top_y))
    tp = page.get_textpage_ocr(flags=3, language=lang, dpi=dpi, full=True)
    logger.info(f'Дораспознание, text_page: {tp}')
    top_words = page.get_text("words", textpage=tp)
    page.set_cropbox(orig_box)  # обязательно вернуть обратно

    if top_words:
        logger.info(f"Стр. {page.number + 1}: довосстановлено {len(top_words)} слов в верхней полосе")
    NEG = -100000  # гарантированно меньше любого исходного block_no — эти слова идут первыми
    top_words = [(x0, y0, x1, y1, t, bno + NEG, lno, wno) for x0, y0, x1, y1, t, bno, lno, wno in top_words]
    return top_words + words


def _is_number_token(text: str) -> bool:
    """Группа слов — число, а не подпись: без букв и парсится как число."""
    return not re.search(r"[а-яёa-z]", text.lower()) and parse_number(text.replace(" ", "")) is not None


def words_to_rows(words, n_cols=2):
    """Собирает строки таблицы из слов без разметки. Строки уже сгруппированы
    MuPDF по (block_no, line_no) — но, судя по логам реальных прогонов,
    подпись строки и её числовые значения почти всегда попадают в РАЗНЫЕ
    такие группы (а не делятся по X внутри одной), поэтому идём по группам
    подряд, в порядке (block_no, line_no):
      - текстовая группа начинает новую строку таблицы;
      - следующие подряд числовые группы — её значения, пока не наберётся
        n_cols штук (тогда строка сразу закрывается — иначе безымянные
        строки-подытоги слипаются со строкой выше);
      - одинокое число 1-25 перед подписью — это номер примечания в левой
        колонке ("12", "14"...), а не значение, отбрасывается.
    n_cols подберите под свою таблицу (обычно 2: текущий/предыдущий период;
    для многоколоночных сегментных таблиц может понадобиться больше)."""
    groups = defaultdict(list)
    for x0, y0, x1, y1, text, bno, lno, wno in words:
        groups[(bno, lno)].append((x0, text))
    ordered = [" ".join(t for _, t in sorted(groups[key], key=lambda p: p[0]))
               for key in sorted(groups)]

    rows, label, values = [], "", []
    for i, text in enumerate(ordered):
        if _is_number_token(text):
            is_note_ref = (not values and re.fullmatch(r"\d{1,2}", text) and int(text) <= 25
                           and i + 1 < len(ordered) and not _is_number_token(ordered[i + 1]))
            if is_note_ref:
                continue
            values.append(parse_number(text.replace(" ", "")))
            if len(values) == n_cols:
                rows.append([label] + values)
                label, values = "", []
        else:
            if label or values:
                rows.append([label] + values)
            label, values = text, []
    if label or values:
        rows.append([label] + values)
    return rows


def get_page_content(page, ocr_lang, dpi):
    """Возвращает (tables, page_text, method). Решение "OCR или текстовый
    слой" принимается по КАЧЕСТВУ слоя, а не по факту его наличия."""
    text_layer = page.get_text("text")
    if text_layer.strip() and is_reliable_text(text_layer):
        return extract_tables_text_layer(page), text_layer, "text"
    words = ocr_words(page, lang=ocr_lang, dpi=dpi)
    page_text = " ".join(w[4] for w in words)
    logger.info(f"OCR стр. {page.number + 1}, текст: {page_text[:80]}...")
    n_cols = len(detect_period_columns(page_text))
    return [words_to_rows(words, n_cols=n_cols)], page_text, "ocr"


# =============================================================== STORAGE ===

def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE IF NOT EXISTS raw_tables (
        source_page INTEGER, table_idx INTEGER, extraction_method TEXT, data_json TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS facts (
        company_name TEXT, period_end TEXT, statement_type TEXT, canonical_field TEXT,
        raw_label TEXT, segment TEXT, value_current REAL, value_prior REAL,
        period_current_label TEXT, period_prior_label TEXT,
        source_page INTEGER, extraction_method TEXT)""")
    return conn


def save_raw_table(conn, page_num, table_idx, rows, method):
    conn.execute("INSERT INTO raw_tables VALUES (?, ?, ?, ?)",
                 (page_num, table_idx, method, json.dumps(rows, ensure_ascii=False)))


def save_records(conn, records):
    for r in records:
        conn.execute("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (r["company_name"], r["period_end"], r["statement_type"], r["canonical_field"],
                       r["raw_label"], r["segment"], r["value_current"], r["value_prior"],
                    #    r.get("period_current_label"), r.get("period_prior_label"),
                       r["source_page"], r["extraction_method"]))


def export_csv(records, csv_path):
    if not records:
        return
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def load_facts_df(db_path: str):
    """Факты в pandas.DataFrame (длинный формат) — для дальнейшего анализа."""
    import pandas as pd
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql("SELECT * FROM facts", conn)


def load_wide_df(db_path: str):
    """Широкий DataFrame для моделирования: индекс — реальная дата периода
    ("31 марта 2026 года" и т.п.), столбцы — показатели (canonical_field,
    если распознан, иначе raw_label)."""
    import pandas as pd
    long_df = load_facts_df(db_path)
    cur = long_df[["period_current_label", "canonical_field", "raw_label", "value_current"]] \
        .rename(columns={"period_current_label": "period", "value_current": "value"})
    prior = long_df[["period_prior_label", "canonical_field", "raw_label", "value_prior"]] \
        .rename(columns={"period_prior_label": "period", "value_prior": "value"})
    both = pd.concat([cur, prior]).dropna(subset=["value", "period"])
    both["field"] = both["canonical_field"].fillna(both["raw_label"])
    return both.pivot_table(index="period", columns="field", values="value", aggfunc="first")


# =============================================================== PIPELINE ==

def parse_report(pdf_path: str, db_path: str, ocr_lang="rus+eng", dpi=300, csv_path=None):
    doc = pymupdf.open(pdf_path)
    meta = extract_metadata(doc)
    conn = init_db(db_path)
    all_records, skipped_low_numeric = [], 0

    for pno in range(len(doc)):
        page_num = pno + 1
        try:
            tables, page_text, method = get_page_content(doc[pno], ocr_lang, dpi)
        except Exception as e:
            logger.warning(f"Стр. {page_num}: ошибка извлечения — {e}")
            continue

        statement_type = detect_statement_type(page_text)
        period_labels = detect_period_columns(page_text)

        for t_idx, rows in enumerate(tables):
            if not rows:
                continue
            save_raw_table(conn, page_num, t_idx, rows, method)  # сохраняем всё — для аудита

            if statement_type is None and numeric_ratio(rows) < MIN_NUMERIC_RATIO:
                skipped_low_numeric += 1  # похоже на абзац текста, а не финансовую таблицу
                continue

            stype = statement_type or f"note_page_{page_num}"
            recs = (segment_table_to_records(rows, meta, method) if stype == "segment_info"
                    else rows_to_records(rows, stype, meta, method, period_labels))
            for r in recs:
                r["source_page"] = page_num
            all_records.extend(recs)

        if page_num % 20 == 0:
            conn.commit()  # инкрементальный commit — падение на одной странице не убьёт весь прогон

    save_records(conn, all_records)
    conn.commit()
    conn.close()

    if csv_path:
        export_csv(all_records, csv_path)

    logger.info(f"Пропущено таблиц как нефинансовые (низкая доля чисел): {skipped_low_numeric}")
    return meta, all_records


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Парсер МСФО/РСБУ-отчётов (текст + сканы) на PyMuPDF")
    ap.add_argument("pdf_path")
    ap.add_argument("db_path", nargs="?", default="report.sqlite")
    ap.add_argument("--lang", default="rus+eng", help="языки для tesseract (нужен rus-пакет)")
    ap.add_argument("--dpi", type=int, default=300, help="DPI рендера страницы для OCR")
    ap.add_argument("--csv", default=None, help="дополнительно выгрузить факты в CSV")
    args = ap.parse_args()

    meta, records = parse_report(args.pdf_path, args.db_path, ocr_lang=args.lang,
                                  dpi=args.dpi, csv_path=args.csv)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"Извлечено записей: {len(records)}")
    print(f"  сопоставлено с каноническим полем: {sum(1 for r in records if r['canonical_field'])}")
    print(f"  сохранено в {args.db_path}" + (f" и {args.csv}" if args.csv else ""))
