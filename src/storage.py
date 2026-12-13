"""Point-in-Time хранилище МСФО-метрик в SQLite и экспорт панельных данных."""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd

from src.schemas import (
    PER_SHARE_METRICS,
    ParsedIFRSReport,
    get_canonical_label,
    iter_statement_metrics,
)
from src.text_repair import normalize_raw_label

logger = logging.getLogger(__name__)

ExportFormat = Literal["parquet", "csv", "json"]

# Моментные формы (снимки на дату — никогда не суммируются и не вычитаются между периодами)
INSTANT_STATEMENTS: frozenset[str] = frozenset({"balance_sheet", "debt_note"})

# Моментные/удельные метрики внутри потоковых форм (тоже НЕ вычитаются при расчёте H2/Q4)
NON_ADDITIVE_FLOW_METRICS: frozenset[str] = frozenset(
    {"cash_beginning_of_period", "cash_end_of_period", "basic_eps", "diluted_eps"}
)

_ISO_MONTH_RE = re.compile(r"^\d{4}-(\d{2})-\d{2}$")

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS financial_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    period_end TEXT NOT NULL,
    period_months INTEGER DEFAULT 0,
    period_type TEXT DEFAULT 'instant',
    publication_date TEXT NOT NULL,
    statement_type TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    canonical_label TEXT,
    value_rub REAL,
    raw_label TEXT,
    page_num INTEGER,
    source_file TEXT NOT NULL,
    file_hash TEXT,
    validation_status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_pit_lookup
ON financial_metrics (ticker, period_end, period_months, publication_date, statement_type, metric_name);
"""

_CREATE_HASH_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_pit_file_hash
ON financial_metrics (file_hash, source_file, ticker);
"""


def _infer_period_months(statement_type: str, stmt_obj: object, period_end: str) -> tuple[int, str]:
    """Определяет длительность периода (в месяцах) и тип (`instant` vs `ytd`)."""
    if statement_type in INSTANT_STATEMENTS:
        return 0, "instant"

    explicit = getattr(stmt_obj, "period_months", None)
    if isinstance(explicit, int) and explicit > 0:
        return explicit, "ytd"

    m = _ISO_MONTH_RE.match((period_end or "").strip())
    if m:
        month = int(m.group(1))
        if month in (3, 6, 9, 12):
            return month, "ytd"
    return 12, "ytd"


def _migrate_schema_if_needed(conn: sqlite3.Connection) -> None:
    """Мягкая миграция существующей БД: добавляет `period_months`, `period_type`, `file_hash`, `canonical_label`."""
    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(financial_metrics)").fetchall()
    }
    if "period_months" not in existing_cols:
        conn.execute("ALTER TABLE financial_metrics ADD COLUMN period_months INTEGER DEFAULT 0")
    if "period_type" not in existing_cols:
        conn.execute("ALTER TABLE financial_metrics ADD COLUMN period_type TEXT DEFAULT 'instant'")
    if "file_hash" not in existing_cols:
        conn.execute("ALTER TABLE financial_metrics ADD COLUMN file_hash TEXT")
    if "canonical_label" not in existing_cols:
        conn.execute("ALTER TABLE financial_metrics ADD COLUMN canonical_label TEXT")


def init_db(db_path: str | Path) -> Path:
    """Инициализирует SQLite базу данных Point-in-Time (создает директории, таблицу, миграции и индексы)."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(_CREATE_TABLE_SQL)
        _migrate_schema_if_needed(conn)
        conn.execute(_CREATE_INDEX_SQL)
        conn.execute(_CREATE_HASH_INDEX_SQL)
        conn.commit()
    return path


def is_report_already_parsed(
    db_path: str | Path,
    *,
    file_hash: str | None = None,
    source_file: str | None = None,
    ticker: str | None = None,
) -> bool:
    """Проверяет, есть ли уже в SQLite распарсенные записи для данного PDF (по SHA-256 хэшу или имени файла)."""
    path = Path(db_path)
    if not path.exists():
        return False

    with sqlite3.connect(str(path)) as conn:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "financial_metrics" not in tables:
            return False
        _migrate_schema_if_needed(conn)

        if file_hash:
            row = conn.execute(
                "SELECT 1 FROM financial_metrics WHERE file_hash = ? LIMIT 1",
                (file_hash,),
            ).fetchone()
            if row is not None:
                return True

        if source_file:
            fname = Path(source_file).name
            if ticker:
                row = conn.execute(
                    "SELECT 1 FROM financial_metrics WHERE source_file = ? AND ticker = ? LIMIT 1",
                    (fname, ticker.upper()),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT 1 FROM financial_metrics WHERE source_file = ? LIMIT 1",
                    (fname,),
                ).fetchone()
            if row is not None:
                return True

    return False


def save_report_pit(
    db_path: str | Path,
    report: ParsedIFRSReport,
    publication_date: str,
    *,
    skip_failed_statements: bool = False,
) -> int:
    """Сохраняет метрики отчета в Point-in-Time SQLite (строго append-only, без перезаписи старых записей).

    Важно про периоды МСФО:
    - Баланс (`balance_sheet`) и Примечание по долгу (`debt_note`) сохраняются как `period_type='instant'`,
      `period_months=0` (снимок на дату `period_end`).
    - ОПУ (`income_statement`) и ДДС (`cash_flow`) сохраняются как `period_type='ytd'` с явным
      `period_months` (3 / 6 / 9 / 12) — т.е. нарастающим итогом с начала года, как в первоисточнике.
    - При `skip_failed_statements=True` формы со статусом `needs_review` не записываются в БД,
      чтобы непроверенные/искажённые числа не попадали в количественный анализ.
    """
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    ticker = report.ticker.upper()
    period_end = report.infer_period_end()
    source_name = Path(report.source_file).name

    rows_to_insert: list[tuple] = []
    statements = [
        ("balance_sheet", report.balance_sheet),
        ("income_statement", report.income_statement),
        ("cash_flow", report.cash_flow),
        ("debt_note", report.debt_note),
    ]

    for statement_type, stmt_obj in statements:
        if stmt_obj is None:
            continue
        stmt_period = stmt_obj.period_end or period_end
        period_months, period_type = _infer_period_months(statement_type, stmt_obj, stmt_period)
        stmt_status = report.statement_statuses.get(statement_type, report.validation_status)

        if stmt_status == "needs_review":
            if skip_failed_statements:
                logger.warning(
                    "SKIP записи формы `%s` (ticker=%s, period=%s): статус `needs_review` и skip_failed_statements=True.",
                    statement_type,
                    ticker,
                    stmt_period,
                )
                continue
            logger.warning(
                "ВНИМАНИЕ: запись формы `%s` (ticker=%s, period=%s) со статусом `needs_review` в %s — требуется ручная проверка!",
                statement_type,
                ticker,
                stmt_period,
                db_path,
            )

        for metric_name, item, scale in iter_statement_metrics(stmt_obj):
            if item.value is None:
                continue
            multiplier = 1.0 if metric_name in PER_SHARE_METRICS else scale
            value_rub = float(item.value) * multiplier
            canonical_label = get_canonical_label(statement_type, metric_name)
            clean_raw_label = normalize_raw_label(
                item.raw_label,
                statement_type=statement_type,
                metric_name=metric_name,
                canonical_label=canonical_label,
            )
            rows_to_insert.append(
                (
                    ticker,
                    stmt_period,
                    period_months,
                    period_type,
                    publication_date,
                    statement_type,
                    metric_name,
                    canonical_label,
                    value_rub,
                    clean_raw_label,
                    int(item.page_num),
                    source_name,
                    report.file_hash,
                    stmt_status,
                    created_at,
                )
            )

    if not rows_to_insert:
        logger.warning("Нет ненулевых метрик для записи в БД %s.", db_path)
        return 0

    with sqlite3.connect(str(db_path)) as conn:
        # Идемпотентная защита от повторной вставки того же снимка (при сохранении append-only для новых publication_date)
        existing_keys = set(
            conn.execute(
                """
                SELECT ticker, period_end, COALESCE(period_months, 0), publication_date,
                       statement_type, metric_name, COALESCE(file_hash, '')
                FROM financial_metrics
                WHERE ticker = ? AND publication_date = ?
                """,
                (ticker, publication_date),
            ).fetchall()
        )
        deduped_rows: list[tuple] = []
        seen_in_batch: set[tuple] = set()
        for row in rows_to_insert:
            key = (row[0], row[1], row[2], row[4], row[5], row[6], row[12] or "")
            if key in existing_keys or key in seen_in_batch:
                continue
            seen_in_batch.add(key)
            deduped_rows.append(row)

        if not deduped_rows:
            logger.info(
                "Point-in-Time запись пропущена (все %d строк уже существуют для ticker=%s, pub_date=%s).",
                len(rows_to_insert),
                ticker,
                publication_date,
            )
            return 0

        conn.executemany(
            """
            INSERT INTO financial_metrics (
                ticker, period_end, period_months, period_type,
                publication_date, statement_type, metric_name, canonical_label,
                value_rub, raw_label, page_num, source_file, file_hash,
                validation_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            deduped_rows,
        )
        conn.commit()

    rows_to_insert = deduped_rows

    logger.info(
        "Point-in-Time запись в %s: добавлено %d строк (ticker=%s, period=%s, pub_date=%s, status=%s).",
        db_path,
        len(rows_to_insert),
        ticker,
        period_end,
        publication_date,
        report.validation_status,
    )
    return len(rows_to_insert)


def load_panel(
    db_path: str | Path,
    tickers: str | Iterable[str] | None = None,
    as_of: str | None = None,
    wide: bool = False,
) -> pd.DataFrame:
    """Загружает Point-in-Time панель метрик в pandas DataFrame (без look-ahead bias).

    Для каждой комбинации `(ticker, period_end, period_months, statement_type, metric_name)`
    выбирается последняя редакция отчета, опубликованная не позднее `as_of` (если задана).
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"База данных не найдена: {path}")

    with sqlite3.connect(str(path)) as conn:
        _migrate_schema_if_needed(conn)
        where_clauses: list[str] = []
        params: list[object] = []

        if tickers is not None:
            ticker_list = (
                [tickers.upper()] if isinstance(tickers, str) else [t.upper() for t in tickers]
            )
            if ticker_list:
                placeholders = ", ".join("?" for _ in ticker_list)
                where_clauses.append(f"ticker IN ({placeholders})")
                params.extend(ticker_list)

        if as_of is not None:
            where_clauses.append("publication_date <= ?")
            params.append(as_of)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        query = f"""
        WITH ranked AS (
            SELECT
                ticker,
                period_end,
                COALESCE(period_months, 0) AS period_months,
                COALESCE(period_type, 'instant') AS period_type,
                publication_date,
                statement_type,
                metric_name,
                canonical_label,
                value_rub,
                raw_label,
                page_num,
                source_file,
                validation_status,
                created_at,
                ROW_NUMBER() OVER (
                    PARTITION BY ticker, period_end, COALESCE(period_months, 0), statement_type, metric_name
                    ORDER BY publication_date DESC, created_at DESC, id DESC
                ) AS rn
            FROM financial_metrics
            {where_sql}
        )
        SELECT
            ticker,
            period_end,
            period_months,
            period_type,
            publication_date,
            statement_type,
            metric_name,
            canonical_label,
            value_rub,
            raw_label,
            page_num,
            source_file,
            validation_status,
            created_at
        FROM ranked
        WHERE rn = 1
        ORDER BY ticker, period_end, period_months, statement_type, metric_name
        """
        df = pd.read_sql_query(query, conn, params=params)

    if wide and not df.empty:
        df["col_key"] = df["statement_type"] + "." + df["metric_name"]
        pivoted = df.pivot_table(
            index=["ticker", "period_end", "period_months"],
            columns="col_key",
            values="value_rub",
            aggfunc="first",
        ).reset_index()
        pivoted.columns.name = None
        return pivoted

    return df


def compute_standalone_periods(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет чистые (дискретные) периоды из нарастающих YTD-метрик внутри одного года.

    Пример:
    - Если есть 6M 2025 (`period_months=6`) и FY 2025 (`period_months=12`), то для ОПУ/ДДС
      добавляется столбец `standalone_value_rub` и `standalone_months`:
        * для 6M 2025 -> `H1` (`standalone_months=6`, значение = 6M)
        * для FY 2025 -> `H2` (`standalone_months=6`, значение = `FY_2025 - 6M_2025`, БЕЗ суммирования!)
    - Для моментных показателей (Баланс, Долг, остаток кэша на начало/конец, EPS)
      `standalone_value_rub` равен исходному значению (моментный снимок не вычитается).
    """
    if panel_df.empty:
        out = panel_df.copy()
        out["standalone_months"] = pd.Series(dtype="int64")
        out["standalone_value_rub"] = pd.Series(dtype="float64")
        return out

    df = panel_df.copy()
    df["fiscal_year"] = df["period_end"].astype(str).str.slice(0, 4)
    df = df.sort_values(
        ["ticker", "fiscal_year", "statement_type", "metric_name", "period_months", "period_end"]
    ).reset_index(drop=True)

    standalone_months: list[int] = []
    standalone_vals: list[float] = []

    prev_key: tuple[str, str, str, str] | None = None
    prev_months = 0
    prev_val = 0.0

    for row in df.itertuples(index=False):
        key = (str(row.ticker), str(row.fiscal_year), str(row.statement_type), str(row.metric_name))
        p_months = int(getattr(row, "period_months", 0) or 0)
        p_type = str(getattr(row, "period_type", "instant") or "instant")
        val = float(row.value_rub)

        is_flow_additive = (
            p_type == "ytd"
            and p_months > 0
            and str(row.statement_type) not in INSTANT_STATEMENTS
            and str(row.metric_name) not in NON_ADDITIVE_FLOW_METRICS
        )

        if not is_flow_additive:
            standalone_months.append(p_months)
            standalone_vals.append(val)
            prev_key = None
            continue

        if prev_key == key and p_months > prev_months:
            standalone_months.append(p_months - prev_months)
            standalone_vals.append(val - prev_val)
        else:
            standalone_months.append(p_months)
            standalone_vals.append(val)

        prev_key = key
        prev_months = p_months
        prev_val = val

    df["standalone_months"] = standalone_months
    df["standalone_value_rub"] = standalone_vals
    return df.drop(columns=["fiscal_year"])


def export_panel(
    db_path: str | Path,
    output_path: str | Path,
    *,
    tickers: str | Iterable[str] | None = None,
    as_of: str | None = None,
    fmt: ExportFormat = "parquet",
    wide: bool = False,
) -> Path:
    """Экспортирует Point-in-Time панель в Parquet, CSV или JSON."""
    df = load_panel(db_path, tickers=tickers, as_of=as_of, wide=wide)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "parquet":
        df.to_parquet(out, index=False)
    elif fmt == "csv":
        df.to_csv(out, index=False, encoding="utf-8-sig")
    elif fmt == "json":
        df.to_json(out, orient="records", force_ascii=False, indent=2)
    else:
        raise ValueError(f"Неподдерживаемый формат экспорта: {fmt!r}")

    logger.info("Экспортировано %d строк (%s) -> %s", len(df), fmt, out)
    return out


def canonicalize_and_deduplicate_db(db_path: str | Path) -> dict[str, int]:
    """Унифицирует `canonical_label` / `raw_label` и удаляет точные дубликаты одного и того же снимка в SQLite.

    Не удаляет легитимные Point-in-Time ревизии с разными `publication_date` и разными `file_hash`,
    но удаляет повторные вставки одного и того же отчёта (`same ticker, period_end, period_months,
    publication_date, statement_type, metric_name, file_hash`).
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"База данных не найдена: {path}")

    init_db(path)
    updated_labels = 0
    deleted_dups = 0

    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row

        # 1. Удаляем точные дубликаты одного и того же снимка (оставляем самую свежую запись `MAX(id)`)
        dup_ids = [
            r[0]
            for r in conn.execute(
                """
                WITH ranked AS (
                    SELECT id,
                           ROW_NUMBER() OVER (
                               PARTITION BY ticker, period_end, COALESCE(period_months, 0),
                                            publication_date, statement_type, metric_name,
                                            COALESCE(file_hash, '')
                               ORDER BY id DESC
                           ) AS rn
                    FROM financial_metrics
                )
                SELECT id FROM ranked WHERE rn > 1
                """
            ).fetchall()
        ]
        if dup_ids:
            conn.executemany("DELETE FROM financial_metrics WHERE id = ?", [(i,) for i in dup_ids])
            deleted_dups = len(dup_ids)

        # 2. Проставляем `canonical_label` и нормализуем `raw_label` на всех строках
        rows = conn.execute(
            "SELECT id, statement_type, metric_name, canonical_label, raw_label FROM financial_metrics"
        ).fetchall()
        updates: list[tuple[str, str, int]] = []
        for r in rows:
            canon = get_canonical_label(r["statement_type"], r["metric_name"])
            clean_raw = normalize_raw_label(
                r["raw_label"],
                statement_type=r["statement_type"],
                metric_name=r["metric_name"],
                canonical_label=canon,
            )
            if r["canonical_label"] != canon or r["raw_label"] != clean_raw:
                updates.append((canon, clean_raw, int(r["id"])))

        if updates:
            conn.executemany(
                "UPDATE financial_metrics SET canonical_label = ?, raw_label = ? WHERE id = ?",
                updates,
            )
            updated_labels = len(updates)

        conn.commit()

    logger.info(
        "Унификация БД %s завершена: обновлено меток=%d, удалено дубликатов=%d.",
        path,
        updated_labels,
        deleted_dups,
    )
    return {"updated_labels": updated_labels, "deleted_duplicates": deleted_dups}
