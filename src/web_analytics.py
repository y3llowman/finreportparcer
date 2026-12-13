"""Универсальный аналитический движок для веб-интерфейса IFRS Point-in-Time EDA.

Поддерживает ЛЮБОЙ тикер из `data/ifrs_pit.sqlite`, воспроизводя и расширяя функционал
разведочных и форензик-блокнотов (`incab_eda.ipynb`, `irkt_eda.ipynb`):
  1. Аудит данных и детерминированная проверка через `src.validator`
  2. Финансовая траектория (годовые, полугодовые, standalone H2, LTM) и структура долга
  3. Форензик-анализ качества прибыли (Sloan Accruals, CCC, DSO/DIO/DPO, структура капитала)
  4. Скоринг кредитоспособности и эффективности (Altman Z'' EM, Piotroski F-Score, ROE/ROA/ROIC)
  5. Интерактивная матрица чувствительности и Monte Carlo (10 000 симуляций)
  6. Рыночная аналитика MOEX (нормированные котировки, просадки, обороты, Multi-Event Study CAR)
  7. Кросс-рыночная матрица корреляций, скользящая бета и многофакторная OLS-регрессия
  8. Секторальный и кросс-БД бенчмаркинг + табличный обозреватель PiT SQLite
"""

from __future__ import annotations

import logging
import math
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from scipy import stats

from src.schemas import (
    BalanceSheet,
    CashFlowStatement,
    DebtNote,
    IncomeStatement,
    MetricItem,
    ParsedIFRSReport,
)
from src.validator import validate_report

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "ifrs_pit.sqlite"
MOEX_CACHE_DIR = REPO_ROOT / "data" / "moex_cache"

NIECHES = {
    'finance': ['SBER', 'VTBR'],
    'gas': ['GAZP']
}

# Справочник профилей известных тикеров (для любого нового тикера в БД автоматически строится дефолтный профиль)
TICKER_PROFILES: dict[str, dict[str, Any]] = {
    "INCB": {
        "company_name": "ПАО «Инкаб Холдинг»",
        "sector": "Оптический и специальный кабель / Электротехника",
        "moex_board": "TQBR",
        "moex_peers": ["IMOEX", "MOEXEU", "MOEXMM", "RGBI", "VSMO", "CHMF", "RUAL", "TRMK"],
        "ols_factors": ["IMOEX", "MOEXEU", "MOEXMM", "RGBI"],
        "is_redacted_expected": False,
        "forensic_overlays": {
            "shareholder_receivables": {
                "2022-12-31": 0.0,
                "2023-12-31": 0.0,
                "2024-12-31": 0.0,
                "2025-12-31": 1522.673,
                "2026-06-30": 1641.414,
            },
            "contract_advances": {
                "2022-12-31": 0.0,
                "2023-12-31": 0.0,
                "2024-12-31": 0.0,
                "2025-12-31": 293.530,
                "2026-06-30": 1610.139,
            },
            "notes": [
                "Дебиторская задолженность акционера (1 522.7 млн в FY25 → 1 641.4 млн в 6M26) очищается при расчёте DSO_clean и форензик-капитала.",
                "Авансы покупателей (договорные обязательства) выросли с 293.5 млн до 1 610.1 млн руб., обеспечив положительный OCF.",
            ],
        },
        "valuation_defaults": {
            "revenue_base_m": 6200.0,
            "ebitda_margin_pct": 28.0,
            "da_m": 250.0,
            "gross_debt_m": 2000.0,
            "cash_m": 1500.0,
            "key_rate_pct": 16.0,
            "debt_spread_pct": 3.0,
            "cash_spread_pct": -0.5,
            "tax_rate_pct": 25.0,
            "payout_ratio_pct": 50.0,
            "target_ev_ebitda": 5.5,
            "shares_m": 80.0,
            "fallback_price": 83.66,
            "margin_grid": [20.0, 23.0, 26.0, 28.0, 31.0, 34.0, 38.0],
        },
        "sector_peers": [
            {"company": "INCB (Инкаб)", "segment": "Спецкабели / ВОК", "revenue_b": 4.9, "rev_growth_pct": 24.0, "ebitda_m_25": 23.0, "ebitda_m_26": 33.7, "nd_ebitda": 1.43, "is_target": True},
            {"company": "IEK Group", "segment": "Электротехника", "revenue_b": 45.0, "rev_growth_pct": 18.0, "ebitda_m_25": 19.5, "ebitda_m_26": 18.5, "nd_ebitda": 1.80, "is_target": False},
            {"company": "EKF", "segment": "Электротехника", "revenue_b": 28.0, "rev_growth_pct": 15.0, "ebitda_m_25": 17.0, "ebitda_m_26": 16.2, "nd_ebitda": 2.10, "is_target": False},
            {"company": "ELMT (Элемент)", "segment": "Микроэлектроника", "revenue_b": 44.0, "rev_growth_pct": 22.0, "ebitda_m_25": 24.0, "ebitda_m_26": 21.5, "nd_ebitda": 0.90, "is_target": False},
            {"company": "KMAZ (КАМАЗ)", "segment": "Машиностроение", "revenue_b": 382.1, "rev_growth_pct": -2.9, "ebitda_m_25": 6.0, "ebitda_m_26": 4.5, "nd_ebitda": 6.50, "is_target": False},
            {"company": "TRMK (ТМК)", "segment": "Трубная отрасль", "revenue_b": 532.0, "rev_growth_pct": -6.0, "ebitda_m_25": 17.5, "ebitda_m_26": 15.0, "nd_ebitda": 2.80, "is_target": False},
        ],
    },
    "IRKT": {
        "company_name": "ПАО «Яковлев» (Иркут)",
        "sector": "Гражданское авиастроение (МС-21 / SJ-100)",
        "moex_board": "TQBR",
        "moex_peers": ["UNAC", "VSMO", "AFLT", "KMAZ", "SVAV", "UWGN", "IMOEX", "MOEXTN", "MOEXMM", "RGBI", "FLOT", "CHMF", "RUAL"],
        "ols_factors": ["IMOEX", "MOEXTN", "MOEXMM", "RGBI", "UNAC"],
        "is_redacted_expected": True,
        "forensic_overlays": {
            "notes": [
                "Отчётность раскрывается в ограниченном объёме по ПП РФ № 1102 (выручка, себестоимость и структура долга частично скрыты).",
                "Высокая доля отложенных налоговых активов (ОНА ≈ 21–24 млрд руб.) и накопленный убыток (−155…−174 млрд руб.) компенсированы допэмиссиями уставного капитала (УК вырос до 289.2 млрд руб.).",
                "В 6M26 операционная прибыль упала г/г, чистый убыток составил −5 388 млн руб., доля краткосрочных обязательств превышает 75% пассивов.",
            ],
        },
        "valuation_defaults": {
            "revenue_base_m": 160000.0,
            "ebitda_margin_pct": 19.0,
            "da_m": 11500.0,
            "gross_debt_m": 210000.0,
            "cash_m": 78000.0,
            "key_rate_pct": 16.0,
            "debt_spread_pct": 1.5,
            "cash_spread_pct": -2.0,
            "tax_rate_pct": 25.0,
            "payout_ratio_pct": 0.0,
            "target_ev_ebitda": 5.0,
            "shares_m": 24438.0,
            "fallback_price": 23.5,
            "margin_grid": [8.0, 12.0, 15.0, 19.0, 22.0, 26.0, 30.0],
        },
        "sector_peers": [
            {"company": "IRKT (Яковлев)", "segment": "Гражд. авиапром", "revenue_b": 160.0, "rev_growth_pct": 28.0, "ebitda_m_25": 19.5, "ebitda_m_26": 19.0, "nd_ebitda": 4.40, "is_target": True},
            {"company": "UNAC (ОАК)", "segment": "Авиахолдинг", "revenue_b": 759.0, "rev_growth_pct": 8.0, "ebitda_m_25": 15.0, "ebitda_m_26": 12.0, "nd_ebitda": 3.60, "is_target": False},
            {"company": "VSMO (ВСМПО)", "segment": "Титан для авиапрома", "revenue_b": 96.8, "rev_growth_pct": -24.3, "ebitda_m_25": 23.0, "ebitda_m_26": 10.4, "nd_ebitda": 1.50, "is_target": False},
            {"company": "AFLT (Аэрофлот)", "segment": "Авиаперевозки", "revenue_b": 902.3, "rev_growth_pct": 7.4, "ebitda_m_25": 22.0, "ebitda_m_26": 22.1, "nd_ebitda": 2.60, "is_target": False},
            {"company": "KMAZ (КАМАЗ)", "segment": "Машиностроение", "revenue_b": 382.1, "rev_growth_pct": -2.9, "ebitda_m_25": 6.0, "ebitda_m_26": 4.5, "nd_ebitda": 6.50, "is_target": False},
            {"company": "SVAV (Соллерс)", "segment": "Автопром", "revenue_b": 62.4, "rev_growth_pct": 29.0, "ebitda_m_25": 11.1, "ebitda_m_26": 0.4, "nd_ebitda": 0.80, "is_target": False},
            {"company": "UWGN (ОВК)", "segment": "Вагоностроение", "revenue_b": 65.4, "rev_growth_pct": -55.0, "ebitda_m_25": 33.0, "ebitda_m_26": -3.0, "nd_ebitda": 6.90, "is_target": False},
        ],
    },
    "GAZP": {
        "company_name": "ПАО «Газпром»",
        "sector": "Нефть и газ / Энергетика",
        "moex_board": "TQBR",
        "moex_peers": ["IMOEX", "MOEXEU", "MOEXMM", "RGBI", "CHMF", "RUAL", "FLOT"],
        "ols_factors": ["IMOEX", "MOEXEU", "MOEXMM", "RGBI"],
        "is_redacted_expected": False,
        "forensic_overlays": {
            "notes": [
                "В БД присутствует срез 3M 2026 (Q1 2026) с полным раскрытием примечания по долгу (фикс vs плавающая ставка и график погашения).",
                "Доступны два Point-in-Time снимка публикации (`2026-05-27` и `2026-11-23`), позволяющие тестировать срез `as_of`.",
            ],
        },
        "valuation_defaults": {
            "revenue_base_m": 11196836.0,
            "ebitda_margin_pct": 34.9,
            "da_m": 1470996.0,
            "gross_debt_m": 6795495.0,
            "cash_m": 915937.0,
            "key_rate_pct": 16.0,
            "debt_spread_pct": 1.5,
            "cash_spread_pct": -1.5,
            "tax_rate_pct": 25.0,
            "payout_ratio_pct": 50.0,
            "target_ev_ebitda": 3.5,
            "shares_m": 23673.5,
            "fallback_price": 135.0,
            "margin_grid": [24.0, 28.0, 31.0, 35.0, 38.0, 42.0, 46.0],
        },
        "sector_peers": [
            {"company": "GAZP (Газпром)", "segment": "Газ / Нефть", "revenue_b": 11197.0, "rev_growth_pct": 5.0, "ebitda_m_25": 31.0, "ebitda_m_26": 34.9, "nd_ebitda": 1.50, "is_target": True},
            {"company": "NVTK (Новатэк)", "segment": "СПГ / Газ", "revenue_b": 1546.0, "rev_growth_pct": 12.0, "ebitda_m_25": 58.0, "ebitda_m_26": 54.0, "nd_ebitda": 0.20, "is_target": False},
            {"company": "LKOH (Лукойл)", "segment": "Нефть и газ", "revenue_b": 8620.0, "rev_growth_pct": 6.5, "ebitda_m_25": 24.5, "ebitda_m_26": 23.0, "nd_ebitda": -0.40, "is_target": False},
            {"company": "ROSN (Роснефть)", "segment": "Нефть и газ", "revenue_b": 10139.0, "rev_growth_pct": 10.7, "ebitda_m_25": 29.8, "ebitda_m_26": 27.5, "nd_ebitda": 1.20, "is_target": False},
            {"company": "SIBN (Газпром нефть)", "segment": "Нефть", "revenue_b": 4100.0, "rev_growth_pct": 15.0, "ebitda_m_25": 33.5, "ebitda_m_26": 31.0, "nd_ebitda": 0.65, "is_target": False},
        ],
    },
}

CBR_KEY_RATE_BY_YEAR: dict[int, float] = {
    2021: 8.5,
    2022: 7.5,
    2023: 16.0,
    2024: 21.0,
    2025: 18.0,
    2026: 16.0,
}

# Индексы MOEX и их пути в ISS API
MOEX_INDEX_SYMBOLS: frozenset[str] = frozenset(
    {"IMOEX", "RGBI", "MOEXEU", "MOEXMM", "MOEXTN", "MOEXOG", "MOEXFN", "MOEXIT", "MOEXCH"}
)


def _clean_num(val: Any, ndigits: int = 2) -> float | None:
    """Конвертирует числовое значение в безопасный JSON float или None."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits)


def _sanitize_json(obj: Any) -> Any:
    """Рекурсивно очищает NaN/Inf/numpy-типы для строгого JSON."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _get_profile(ticker: str) -> dict[str, Any]:
    t = ticker.upper()
    if t in TICKER_PROFILES:
        return TICKER_PROFILES[t]
    return {
        "company_name": f"Эмитент {t}",
        "sector": "МСФО-отчётность (SQLite)",
        "moex_board": "TQBR",
        "moex_peers": ["IMOEX", "MOEXEU", "MOEXMM", "MOEXTN", "RGBI"],
        "ols_factors": ["IMOEX", "MOEXEU", "MOEXMM", "RGBI"],
        "is_redacted_expected": False,
        "forensic_overlays": {"notes": []},
        "valuation_defaults": {
            "revenue_base_m": None,
            "ebitda_margin_pct": 20.0,
            "da_m": 0.0,
            "gross_debt_m": None,
            "cash_m": None,
            "key_rate_pct": 16.0,
            "debt_spread_pct": 2.5,
            "cash_spread_pct": -1.5,
            "tax_rate_pct": 25.0,
            "payout_ratio_pct": 50.0,
            "target_ev_ebitda": 5.0,
            "shares_m": 100.0,
            "fallback_price": 100.0,
            "margin_grid": [10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 34.0],
        },
        "sector_peers": [],
    }


def _infer_months_from_period(period_end: str, raw_months: int | None, stmt_type: str) -> int:
    if stmt_type in ("balance_sheet", "debt_note"):
        return 0
    if raw_months and int(raw_months) > 0:
        return int(raw_months)
    try:
        m = int(str(period_end).split("-")[1])
        if m in (3, 6, 9, 12):
            return m
    except Exception:
        pass
    return 12


def _format_period_label(period_end: str, months: int) -> str:
    if period_end.startswith("H2_"):
        return period_end.replace("H2_", "H2 ") + "*"
    if period_end.startswith("LTM_"):
        return period_end.replace("_", " ")
    y = period_end[:4]
    if months == 12:
        return f"FY {y}"
    if months == 6:
        return f"6M {y}"
    if months == 3:
        return f"3M {y}"
    if months == 9:
        return f"9M {y}"
    return period_end


def list_available_tickers(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Возвращает список всех тикеров в Point-in-Time SQLite с краткой сводкой."""
    if not db_path.exists():
        return []
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                ticker,
                COUNT(*) AS total_rows,
                COUNT(DISTINCT period_end) AS periods_count,
                MIN(period_end) AS min_period,
                MAX(period_end) AS max_period,
                MIN(publication_date) AS min_pub_date,
                MAX(publication_date) AS max_pub_date,
                GROUP_CONCAT(DISTINCT statement_type) AS statements,
                GROUP_CONCAT(DISTINCT validation_status) AS statuses
            FROM financial_metrics
            GROUP BY ticker
            ORDER BY ticker
            """
        ).fetchall()

        result: list[dict[str, Any]] = []
        for r in rows:
            t = str(r["ticker"]).upper()
            prof = _get_profile(t)
            pub_dates = [
                x[0]
                for x in conn.execute(
                    "SELECT DISTINCT publication_date FROM financial_metrics WHERE ticker=? ORDER BY publication_date",
                    (t,),
                ).fetchall()
            ]
            # Быстрая выборка последних ключевых показателей (млн руб.)
            latest_q = conn.execute(
                """
                SELECT metric_name, value_rub / 1e6 AS val_m, period_end
                FROM financial_metrics
                WHERE ticker = ?
                  AND period_end = (SELECT MAX(period_end) FROM financial_metrics WHERE ticker = ?)
                  AND metric_name IN ('total_assets', 'revenue', 'net_profit', 'total_equity')
                ORDER BY publication_date DESC, id DESC
                """,
                (t, t),
            ).fetchall()
            latest_vals: dict[str, float | None] = {}
            for lr in latest_q:
                if lr["metric_name"] not in latest_vals:
                    latest_vals[lr["metric_name"]] = _clean_num(lr["val_m"], 1)

            statuses = sorted(set((r["statuses"] or "").split(",")) - {""})
            statements = sorted(set((r["statements"] or "").split(",")) - {""})
            result.append(
                {
                    "ticker": t,
                    "company_name": prof["company_name"],
                    "sector": prof["sector"],
                    "total_rows": int(r["total_rows"]),
                    "periods_count": int(r["periods_count"]),
                    "min_period": r["min_period"],
                    "max_period": r["max_period"],
                    "min_pub_date": r["min_pub_date"],
                    "max_pub_date": r["max_pub_date"],
                    "publication_dates": pub_dates,
                    "statements": statements,
                    "statuses": statuses,
                    "is_redacted": bool(prof.get("is_redacted_expected", False)),
                    "latest_metrics_m": latest_vals,
                }
            )
    return result


def load_pit_dataframe(
    db_path: Path,
    ticker: str,
    as_of: str | None = None,
) -> pd.DataFrame:
    """Загружает Point-in-Time срез метрик для тикера из SQLite (без look-ahead bias)."""
    t = ticker.upper()
    with sqlite3.connect(str(db_path)) as conn:
        query = """
            SELECT id, ticker, period_end, period_months, period_type, publication_date,
                   statement_type, metric_name, value_rub, raw_label, page_num,
                   source_file, validation_status, created_at
            FROM financial_metrics
            WHERE ticker = ?
        """
        params: list[Any] = [t]
        if as_of:
            query += " AND publication_date <= ?"
            params.append(as_of)
        query += " ORDER BY period_end ASC, publication_date ASC, id ASC"
        df = pd.read_sql_query(query, conn, params=params)

    if df.empty:
        return df

    df["period_months_norm"] = [
        _infer_months_from_period(p, m, s)
        for p, m, s in zip(df["period_end"], df["period_months"], df["statement_type"])
    ]
    # Point-in-Time дедупликация: последний известный снимок (по publication_date и id)
    df_pit = (
        df.sort_values(["publication_date", "id"])
        .groupby(["period_end", "statement_type", "metric_name"], as_index=False)
        .last()
    )
    df_pit["value_m"] = df_pit["value_rub"].astype(float) / 1e6
    return df_pit


def _safe_div(num: float | None, den: float | None, scale: float = 1.0) -> float | None:
    if num is None or den is None or abs(den) < 1e-9:
        return None
    return _clean_num((num / den) * scale, 2)


def build_financial_panel(df_pit: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Строит сводную финансовую панель (млн руб.), включая H2 standalone, LTM и Debt Note."""
    if df_pit.empty:
        return {"periods": [], "derived_periods": [], "debt_note": None, "summary_kpis": {}}

    # Группируем по period_end
    periods_raw: dict[str, dict[str, Any]] = {}
    for _, r in df_pit.iterrows():
        p = str(r["period_end"])
        entry = periods_raw.setdefault(
            p,
            {
                "period_end": p,
                "flow_months": 0,
                "publication_date": str(r["publication_date"]),
                "metrics": {},
                "debt_note": {},
                "statuses": set(),
                "statements": set(),
            },
        )
        stype = str(r["statement_type"])
        mname = str(r["metric_name"])
        val_m = float(r["value_m"]) if pd.notna(r["value_m"]) else None
        entry["statuses"].add(str(r["validation_status"]))
        entry["statements"].add(stype)
        if str(r["publication_date"]) > entry["publication_date"]:
            entry["publication_date"] = str(r["publication_date"])
        if stype in ("income_statement", "cash_flow"):
            entry["flow_months"] = max(entry["flow_months"], int(r["period_months_norm"]))
        if stype == "debt_note":
            entry["debt_note"][mname] = val_m
        else:
            # Если метрика есть и в BS, и в CF (например, cash), приоритет BS
            if mname not in entry["metrics"] or stype == "balance_sheet":
                entry["metrics"][mname] = val_m

    def _enrich_row(p_key: str, months: int, m: dict[str, float | None], pub_date: str | None, is_derived: bool = False) -> dict[str, Any]:
        rev = m.get("revenue")
        cogs = m.get("cost_of_sales")
        gp = m.get("gross_profit")
        if gp is None and rev is not None and cogs is not None:
            gp = rev - abs(cogs)
        ebit = m.get("operating_profit")
        da = m.get("depreciation_and_amortization")
        ebitda = None
        if ebit is not None and da is not None:
            ebitda = ebit + abs(da)
        elif ebit is not None:
            ebitda = ebit  # proxy если D&A не раскрыт

        pbt = m.get("profit_before_tax")
        tax = m.get("income_tax_expense")
        ni = m.get("net_profit")
        ocf = m.get("operating_cash_flow")
        capex = m.get("capex")
        fcf = (ocf - abs(capex)) if (ocf is not None and capex is not None) else None

        cash = m.get("cash_and_equivalents")
        if cash is None:
            cash = m.get("cash_end_of_period")
        lt_debt = m.get("long_term_debt")
        st_debt = m.get("short_term_debt")
        lt_lease = m.get("long_term_lease_liabilities")
        st_lease = m.get("short_term_lease_liabilities")
        total_debt = None
        if lt_debt is not None or st_debt is not None:
            total_debt = (lt_debt or 0.0) + (st_debt or 0.0) + (lt_lease or 0.0) + (st_lease or 0.0)
        net_debt = (total_debt - cash) if (total_debt is not None and cash is not None) else None

        ta = m.get("total_assets")
        tca = m.get("total_current_assets")
        tnca = m.get("total_non_current_assets")
        tl = m.get("total_liabilities")
        tcl = m.get("total_current_liabilities")
        tncl = m.get("total_non_current_liabilities")
        eq = m.get("total_equity")
        eq_own = m.get("equity_attributable_to_owners")
        sc = m.get("share_capital")
        re_val = m.get("retained_earnings_and_reserves")
        dta = m.get("deferred_tax_assets")
        fin_exp = m.get("finance_expenses")
        fin_inc = m.get("finance_income")
        int_paid = m.get("interest_paid")
        inv = m.get("inventories")
        rec = m.get("trade_and_other_receivables_current")
        pay = m.get("trade_and_other_payables")

        ann_factor = (12.0 / months) if months in (3, 6, 9) else 1.0
        ebitda_ann = ebitda * ann_factor if ebitda is not None else None
        nd_ebitda = _safe_div(net_debt, ebitda_ann) if (net_debt is not None and ebitda_ann and ebitda_ann > 0) else None
        int_cov = _safe_div(ebit, abs(fin_exp)) if (ebit is not None and fin_exp is not None and abs(fin_exp) > 0) else None

        return {
            "period_end": p_key,
            "label": _format_period_label(p_key, months),
            "flow_months": months,
            "publication_date": pub_date,
            "is_derived": is_derived,
            "revenue": _clean_num(rev),
            "cost_of_sales": _clean_num(cogs),
            "gross_profit": _clean_num(gp),
            "operating_profit": _clean_num(ebit),
            "depreciation_and_amortization": _clean_num(abs(da) if da is not None else None),
            "ebitda": _clean_num(ebitda),
            "ebitda_is_proxy": bool(ebit is not None and da is None),
            "finance_income": _clean_num(fin_inc),
            "finance_expenses": _clean_num(fin_exp),
            "profit_before_tax": _clean_num(pbt),
            "income_tax_expense": _clean_num(tax),
            "net_profit": _clean_num(ni),
            "operating_cash_flow": _clean_num(ocf),
            "investing_cash_flow": _clean_num(m.get("investing_cash_flow")),
            "financing_cash_flow": _clean_num(m.get("financing_cash_flow")),
            "capex": _clean_num(capex),
            "fcf": _clean_num(fcf),
            "interest_paid": _clean_num(int_paid),
            "dividends_paid": _clean_num(m.get("dividends_paid")),
            "total_assets": _clean_num(ta),
            "total_current_assets": _clean_num(tca),
            "total_non_current_assets": _clean_num(tnca),
            "cash_and_equivalents": _clean_num(cash),
            "inventories": _clean_num(inv),
            "receivables": _clean_num(rec),
            "payables": _clean_num(pay),
            "deferred_tax_assets": _clean_num(dta),
            "total_liabilities": _clean_num(tl),
            "total_current_liabilities": _clean_num(tcl),
            "total_non_current_liabilities": _clean_num(tncl),
            "long_term_debt": _clean_num(lt_debt),
            "short_term_debt": _clean_num(st_debt),
            "total_debt": _clean_num(total_debt),
            "net_debt": _clean_num(net_debt),
            "total_equity": _clean_num(eq),
            "equity_attributable_to_owners": _clean_num(eq_own),
            "share_capital": _clean_num(sc),
            "retained_earnings": _clean_num(re_val),
            "gross_margin_pct": _safe_div(gp, rev, 100.0),
            "ebitda_margin_pct": _safe_div(ebitda, rev, 100.0),
            "ebit_margin_pct": _safe_div(ebit, rev, 100.0),
            "net_margin_pct": _safe_div(ni, rev, 100.0),
            "nd_ebitda": nd_ebitda,
            "equity_ratio_pct": _safe_div(eq, ta, 100.0),
            "current_ratio": _safe_div(tca, tcl),
            "interest_coverage": int_cov,
            "st_liab_share_pct": _safe_div(tcl, tl, 100.0),
            "dta_to_equity_pct": _safe_div(dta, eq, 100.0) if (eq and eq > 0) else None,
            "cash_to_assets_pct": _safe_div(cash, ta, 100.0),
            "basic_eps": _clean_num(m.get("basic_eps") * 1e6 if m.get("basic_eps") is not None and abs(m.get("basic_eps", 0)) < 0.01 else m.get("basic_eps"), 2),
        }

    sorted_keys = sorted(periods_raw.keys())
    base_rows = [
        _enrich_row(
            k,
            periods_raw[k]["flow_months"],
            periods_raw[k]["metrics"],
            periods_raw[k]["publication_date"],
            is_derived=False,
        )
        for k in sorted_keys
    ]

    # Автоматический расчёт standalone H2 и LTM (если есть пары FY и 6M)
    by_key = {k: periods_raw[k] for k in sorted_keys}
    flow_fields = [
        "revenue", "cost_of_sales", "gross_profit", "operating_profit",
        "depreciation_and_amortization", "finance_income", "finance_expenses",
        "profit_before_tax", "income_tax_expense", "net_profit",
        "operating_cash_flow", "investing_cash_flow", "financing_cash_flow",
        "capex", "interest_paid", "dividends_paid",
    ]
    derived_rows: list[dict[str, Any]] = []

    # 1. Standalone H2 (для каждого года Y, где есть Y-06-30 и Y-12-31)
    years = sorted({k[:4] for k in sorted_keys})
    for y in years:
        h1_k, fy_k = f"{y}-06-30", f"{y}-12-31"
        if h1_k in by_key and fy_k in by_key and by_key[h1_k]["flow_months"] == 6 and by_key[fy_k]["flow_months"] == 12:
            m_h2 = dict(by_key[fy_k]["metrics"])
            for f in flow_fields:
                v_fy = by_key[fy_k]["metrics"].get(f)
                v_h1 = by_key[h1_k]["metrics"].get(f)
                m_h2[f] = (v_fy - v_h1) if (v_fy is not None and v_h1 is not None) else None
            derived_rows.append(_enrich_row(f"H2_{y}", 6, m_h2, by_key[fy_k]["publication_date"], is_derived=True))

    # 2. LTM по последнему 6M-периоду (если есть FY_{Y-1} и 6M_{Y-1})
    latest_k = sorted_keys[-1]
    if latest_k.endswith("-06-30") and by_key[latest_k]["flow_months"] == 6:
        y_curr = int(latest_k[:4])
        prev_fy = f"{y_curr - 1}-12-31"
        prev_h1 = f"{y_curr - 1}-06-30"
        if prev_fy in by_key and prev_h1 in by_key:
            m_ltm = dict(by_key[latest_k]["metrics"])
            for f in flow_fields:
                v_fy = by_key[prev_fy]["metrics"].get(f)
                v_p1 = by_key[prev_h1]["metrics"].get(f)
                v_c1 = by_key[latest_k]["metrics"].get(f)
                if v_fy is not None and v_p1 is not None and v_c1 is not None:
                    m_ltm[f] = v_fy - v_p1 + v_c1
                else:
                    m_ltm[f] = None
            derived_rows.append(
                _enrich_row(f"LTM_6M{str(y_curr)[2:]}", 12, m_ltm, by_key[latest_k]["publication_date"], is_derived=True)
            )

    # Извлекаем последний доступный Debt Note (фиксированный vs плавающий долг и график погашения)
    debt_note_summary: dict[str, Any] | None = None
    for k in reversed(sorted_keys):
        dn = periods_raw[k]["debt_note"]
        if dn:
            debt_note_summary = {
                "period_end": k,
                "fixed_rate_debt": _clean_num(dn.get("fixed_rate_debt")),
                "floating_rate_debt": _clean_num(dn.get("floating_rate_debt")),
                "total_long_term_debt_gross": _clean_num(dn.get("total_long_term_debt_gross")),
                "current_portion_of_long_term_debt": _clean_num(
                    abs(dn["current_portion_of_long_term_debt"])
                    if dn.get("current_portion_of_long_term_debt") is not None
                    else None
                ),
                "total_long_term_debt_net": _clean_num(dn.get("total_long_term_debt_net")),
                "maturity_buckets": [
                    {"bucket": "До 1 года (тек. часть)", "value": _clean_num(abs(dn["current_portion_of_long_term_debt"]))}
                    if dn.get("current_portion_of_long_term_debt") is not None
                    else None,
                    {"bucket": "1–2 года", "value": _clean_num(dn.get("debt_maturity_1_to_2y"))}
                    if dn.get("debt_maturity_1_to_2y") is not None
                    else None,
                    {"bucket": "2–5 лет", "value": _clean_num(dn.get("debt_maturity_2_to_5y"))}
                    if dn.get("debt_maturity_2_to_5y") is not None
                    else None,
                    {"bucket": "Свыше 5 лет", "value": _clean_num(dn.get("debt_maturity_over_5y"))}
                    if dn.get("debt_maturity_over_5y") is not None
                    else None,
                ],
            }
            debt_note_summary["maturity_buckets"] = [b for b in debt_note_summary["maturity_buckets"] if b is not None]
            break

    # Формируем верхнюю KPI-полоску (приоритет LTM -> последний FY -> последний отчёт)
    ltm_rows = [r for r in derived_rows if r["period_end"].startswith("LTM_")]
    latest_row = base_rows[-1]
    kpi_flow = ltm_rows[-1] if ltm_rows else next((r for r in reversed(base_rows) if r["flow_months"] == 12), latest_row)

    summary_kpis = {
        "latest_period": latest_row["period_end"],
        "latest_label": latest_row["label"],
        "flow_basis_label": kpi_flow["label"],
        "total_assets": latest_row["total_assets"],
        "total_equity": latest_row["total_equity"],
        "cash": latest_row["cash_and_equivalents"],
        "net_debt": latest_row["net_debt"],
        "revenue": kpi_flow["revenue"],
        "ebitda": kpi_flow["ebitda"],
        "ebitda_is_proxy": kpi_flow["ebitda_is_proxy"],
        "net_profit": kpi_flow["net_profit"],
        "fcf": kpi_flow["fcf"],
        "ebitda_margin_pct": kpi_flow["ebitda_margin_pct"],
        "nd_ebitda": kpi_flow["nd_ebitda"] if kpi_flow["nd_ebitda"] is not None else latest_row["nd_ebitda"],
        "equity_ratio_pct": latest_row["equity_ratio_pct"],
        "current_ratio": latest_row["current_ratio"],
    }

    return {
        "periods": base_rows,
        "derived_periods": derived_rows,
        "debt_note": debt_note_summary,
        "summary_kpis": summary_kpis,
    }


def build_audit_section(df_pit: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Запускает актуальный детерминированный валидатор `src.validator` на каждом отчёте тикера."""
    if df_pit.empty:
        return {"reports": [], "total_reports": 0, "passed_reports": 0, "is_redacted_any": False}

    prof = _get_profile(ticker)
    reports_out: list[dict[str, Any]] = []

    for (period_end, src_file), grp in df_pit.groupby(["period_end", "source_file"], sort=True):
        stmts: dict[str, dict[str, MetricItem]] = {}
        months = 12
        pub_date = str(grp["publication_date"].max())
        db_statuses = sorted(set(grp["validation_status"].astype(str)))
        for _, r in grp.iterrows():
            st = str(r["statement_type"])
            if st in ("income_statement", "cash_flow"):
                months = int(r["period_months_norm"])
            stmts.setdefault(st, {})[str(r["metric_name"])] = MetricItem(
                value=float(r["value_m"]),
                raw_label=str(r["raw_label"] or r["metric_name"]),
                page_num=int(r["page_num"] or 1),
            )

        is_red = bool(prof.get("is_redacted_expected", False)) or (
            "revenue" not in stmts.get("income_statement", {}) and "income_statement" in stmts
        )
        bs_fields = stmts.get("balance_sheet", {})
        inc_fields = stmts.get("income_statement", {})
        cf_fields = stmts.get("cash_flow", {})
        dn_fields = stmts.get("debt_note", {})

        rep = ParsedIFRSReport(
            ticker=ticker.upper(),
            source_file=str(src_file),
            file_hash="pit_ui_audit",
            balance_sheet=BalanceSheet(
                period_end=str(period_end),
                is_redacted=is_red,
                **{k: v for k, v in bs_fields.items() if k in BalanceSheet.model_fields},
            )
            if bs_fields
            else None,
            income_statement=IncomeStatement(
                period_end=str(period_end),
                period_months=months,
                is_redacted=is_red,
                **{k: v for k, v in inc_fields.items() if k in IncomeStatement.model_fields},
            )
            if inc_fields
            else None,
            cash_flow=CashFlowStatement(
                period_end=str(period_end),
                period_months=months,
                is_redacted=is_red,
                **{k: v for k, v in cf_fields.items() if k in CashFlowStatement.model_fields},
            )
            if cf_fields
            else None,
            debt_note=DebtNote(
                period_end=str(period_end),
                is_redacted=is_red,
                **{k: v for k, v in dn_fields.items() if k in DebtNote.model_fields},
            )
            if dn_fields
            else None,
        )
        val = validate_report(rep)
        reports_out.append(
            {
                "period_end": str(period_end),
                "period_months": months,
                "publication_date": pub_date,
                "source_file": str(src_file),
                "row_count": int(len(grp)),
                "statements": sorted(stmts.keys()),
                "db_statuses": db_statuses,
                "is_redacted": is_red,
                "live_valid": bool(val.is_valid),
                "error_count": len(val.errors),
                "warning_count": len(val.warnings),
                "errors": [
                    {"scope": e.scope, "rule_id": e.rule_id, "message": e.message}
                    for e in val.errors
                ],
                "warnings": [
                    {"scope": w.scope, "rule_id": w.rule_id, "message": w.message}
                    for w in val.warnings
                ],
            }
        )

    passed = sum(1 for r in reports_out if r["live_valid"])
    return {
        "reports": reports_out,
        "total_reports": len(reports_out),
        "passed_reports": passed,
        "is_redacted_any": any(r["is_redacted"] for r in reports_out),
    }


def build_forensic_section(panel: dict[str, Any], ticker: str) -> dict[str, Any]:
    """Форензик-анализ качества прибыли, оборотного капитала (CCC) и качества капитала."""
    prof = _get_profile(ticker)
    overlays = prof.get("forensic_overlays", {})
    sh_rec_map = overlays.get("shareholder_receivables", {})
    adv_map = overlays.get("contract_advances", {})

    rows: list[dict[str, Any]] = []
    for r in panel["periods"]:
        p = r["period_end"]
        months = r["flow_months"] or 12
        ann_mult = 12.0 / months if months in (3, 6, 9) else 1.0

        ta = r["total_assets"]
        ni = r["net_profit"]
        ocf = r["operating_cash_flow"]
        rev = r["revenue"]
        cogs = r["cost_of_sales"]
        rec = r["receivables"]
        inv = r["inventories"]
        pay = r["payables"]
        eq = r["total_equity"]

        sh_rec = float(sh_rec_map.get(p, 0.0))
        adv = float(adv_map.get(p, 0.0))

        sloan = None
        if ni is not None and ocf is not None and ta and ta > 0:
            sloan = _clean_num(((ni * ann_mult) - (ocf * ann_mult)) / ta * 100.0, 2)

        cash_conv = _safe_div(ocf, ni) if (ni is not None and abs(ni) > 1e-6) else None

        rev_ann = rev * ann_mult if (rev and rev > 0) else None
        cogs_ann = abs(cogs) * ann_mult if (cogs and abs(cogs) > 0) else None

        dso_raw = _safe_div(rec, rev_ann, 365.0) if (rec is not None and rev_ann) else None
        rec_clean = max(0.0, rec - sh_rec) if rec is not None else None
        dso_clean = _safe_div(rec_clean, rev_ann, 365.0) if (rec_clean is not None and rev_ann) else None
        dio = _safe_div(inv, cogs_ann, 365.0) if (inv is not None and cogs_ann) else None
        dpo = _safe_div(pay, cogs_ann, 365.0) if (pay is not None and cogs_ann) else None
        ccc_clean = (
            _clean_num(dso_clean + dio - dpo, 1)
            if (dso_clean is not None and dio is not None and dpo is not None)
            else None
        )
        eq_adj = _clean_num(eq - sh_rec, 1) if eq is not None else None

        rows.append(
            {
                "period_end": p,
                "label": r["label"],
                "sloan_accruals_pct": sloan,
                "cash_conversion": cash_conv,
                "dso_raw_days": dso_raw,
                "dso_clean_days": dso_clean,
                "dio_days": dio,
                "dpo_days": dpo,
                "ccc_clean_days": ccc_clean,
                "equity_reported": eq,
                "equity_forensic_adj": eq_adj,
                "shareholder_receivables": _clean_num(sh_rec) if sh_rec > 0 else 0.0,
                "contract_advances": _clean_num(adv) if adv > 0 else 0.0,
                "share_capital": r["share_capital"],
                "retained_earnings": r["retained_earnings"],
                "deferred_tax_assets": r["deferred_tax_assets"],
                "dta_to_equity_pct": r["dta_to_equity_pct"],
                "st_liab_share_pct": r["st_liab_share_pct"],
                "net_profit": ni,
                "operating_cash_flow": ocf,
            }
        )

    has_working_capital = any(r["ccc_clean_days"] is not None or r["dso_raw_days"] is not None for r in rows)
    has_sloan = any(r["sloan_accruals_pct"] is not None for r in rows)
    return {
        "rows": rows,
        "has_working_capital": has_working_capital,
        "has_sloan": has_sloan,
        "has_shareholder_overlay": any(v > 0 for v in sh_rec_map.values()),
        "notes": overlays.get("notes", []),
    }


def build_scoring_section(panel: dict[str, Any], ticker: str) -> dict[str, Any]:
    """Расчёт Altman Z''-Score (EM), Piotroski F-Score (0–9), ROE, ROA, ROIC и стоимости долга."""
    periods = panel["periods"]
    altman_series: list[dict[str, Any]] = []
    efficiency_series: list[dict[str, Any]] = []

    for r in periods:
        p = r["period_end"]
        yr = int(p[:4])
        months = r["flow_months"] or 12
        ann_mult = 12.0 / months if months in (3, 6, 9) else 1.0

        ta = r["total_assets"]
        tca = r["total_current_assets"]
        tcl = r["total_current_liabilities"]
        tl = r["total_liabilities"]
        eq = r["total_equity"]
        re_val = r["retained_earnings"]
        if re_val is None and eq is not None and r["share_capital"] is not None:
            re_val = eq - r["share_capital"]

        ebit = r["operating_profit"]
        ni = r["net_profit"]
        total_debt = r["total_debt"]
        cash = r["cash_and_equivalents"]
        fin_exp = r["finance_expenses"]
        int_paid = r["interest_paid"]

        # Altman Z'' (Emerging Markets): Z'' = 3.25 + 6.56*X1 + 3.26*X2 + 6.72*X3 + 1.05*X4
        z_score = None
        zone = "Н/Д"
        x1 = x2 = x3 = x4 = None
        if ta and ta > 0 and tl and tl > 0 and eq is not None:
            wc = (tca - tcl) if (tca is not None and tcl is not None) else 0.0
            x1 = wc / ta
            x2 = (re_val / ta) if re_val is not None else 0.0
            ebit_ann = (ebit * ann_mult) if ebit is not None else ((ni * ann_mult) if ni is not None else 0.0)
            x3 = ebit_ann / ta
            x4 = eq / tl
            z_score = _clean_num(3.25 + 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4, 2)
            if z_score is not None:
                zone = "Безопасная (>5.85)" if z_score >= 5.85 else ("Серая (4.15–5.85)" if z_score >= 4.15 else "Дистресс (<4.15)")

        altman_series.append(
            {
                "period_end": p,
                "label": r["label"],
                "z_score": z_score,
                "zone": zone,
                "x1_wc_ta": _clean_num(x1, 3),
                "x2_re_ta": _clean_num(x2, 3),
                "x3_ebit_ta": _clean_num(x3, 3),
                "x4_eq_tl": _clean_num(x4, 3),
            }
        )

        # Эффективность: ROE, ROA, ROIC и эффективная ставка по долгу
        roa = _safe_div((ni * ann_mult) if ni is not None else None, ta, 100.0)
        roe = _safe_div((ni * ann_mult) if ni is not None else None, eq, 100.0) if (eq and eq > 0) else None
        inv_cap = (eq + total_debt - (cash or 0.0)) if (eq is not None and total_debt is not None) else None
        nopat = (ebit * ann_mult * 0.75) if ebit is not None else None
        roic = _safe_div(nopat, inv_cap, 100.0) if (nopat is not None and inv_cap and inv_cap > 0) else None

        debt_cost_base = abs(fin_exp) if fin_exp is not None else (abs(int_paid) if int_paid is not None else None)
        eff_rate = (
            _safe_div(debt_cost_base * ann_mult, total_debt, 100.0)
            if (debt_cost_base is not None and total_debt and total_debt > 0)
            else None
        )
        efficiency_series.append(
            {
                "period_end": p,
                "label": r["label"],
                "roa_pct": roa,
                "roe_pct": roe,
                "roic_pct": roic,
                "eff_debt_rate_pct": eff_rate,
                "cbr_key_rate_pct": CBR_KEY_RATE_BY_YEAR.get(yr, 16.0),
            }
        )

    # Piotroski F-Score (0-9) по последнему периоду в сравнении с предыдущим сопоставимым периодом
    piotroski: dict[str, Any] = {"score": None, "max_evaluable": 0, "period_label": None, "prev_label": None, "criteria": []}
    if periods:
        curr = periods[-1]
        # Ищем предыдущий период (предпочтительно с тем же flow_months или предыдущий год)
        prev = None
        for cand in reversed(periods[:-1]):
            if cand["flow_months"] == curr["flow_months"]:
                prev = cand
                break
        if prev is None and len(periods) >= 2:
            prev = periods[-2]

        c_mult = 12.0 / curr["flow_months"] if curr["flow_months"] in (3, 6, 9) else 1.0
        p_mult = (12.0 / prev["flow_months"] if prev and prev["flow_months"] in (3, 6, 9) else 1.0)

        c_roa = _safe_div(curr["net_profit"] * c_mult if curr["net_profit"] is not None else None, curr["total_assets"], 100.0)
        p_roa = (
            _safe_div(prev["net_profit"] * p_mult if prev["net_profit"] is not None else None, prev["total_assets"], 100.0)
            if prev
            else None
        )
        c_lev = _safe_div(curr["total_liabilities"], curr["total_assets"], 100.0)
        p_lev = _safe_div(prev["total_liabilities"], prev["total_assets"], 100.0) if prev else None
        c_cr = curr["current_ratio"]
        p_cr = prev["current_ratio"] if prev else None
        c_gm = curr["gross_margin_pct"]
        p_gm = prev["gross_margin_pct"] if prev else None
        c_at = _safe_div(curr["revenue"] * c_mult if curr["revenue"] is not None else None, curr["total_assets"])
        p_at = _safe_div(prev["revenue"] * p_mult if prev and prev["revenue"] is not None else None, prev["total_assets"]) if prev else None

        def _crit(cid: str, name: str, cat: str, passed: bool | None, detail: str) -> dict[str, Any]:
            return {"id": cid, "name": name, "category": cat, "passed": passed, "detail": detail}

        criteria = [
            _crit(
                "F1", "Положительная ROA (> 0)", "Рентабельность",
                (c_roa > 0) if c_roa is not None else None,
                f"ROA = {c_roa:.2f}%" if c_roa is not None else "Н/Д",
            ),
            _crit(
                "F2", "Положительный OCF (> 0)", "Рентабельность",
                (curr["operating_cash_flow"] > 0) if curr["operating_cash_flow"] is not None else None,
                f"OCF = {curr['operating_cash_flow']:,.1f} млн" if curr["operating_cash_flow"] is not None else "Скрыто / Н/Д",
            ),
            _crit(
                "F3", "Рост ROA (ΔROA > 0)", "Рентабельность",
                (c_roa > p_roa) if (c_roa is not None and p_roa is not None) else None,
                f"{p_roa:.2f}% → {c_roa:.2f}%" if (c_roa is not None and p_roa is not None) else "Нет пары периодов",
            ),
            _crit(
                "F4", "Качество прибыли (OCF > Чистой прибыли)", "Рентабельность",
                (curr["operating_cash_flow"] > curr["net_profit"]) if (curr["operating_cash_flow"] is not None and curr["net_profit"] is not None) else None,
                f"OCF {curr['operating_cash_flow']:,.0f} vs NI {curr['net_profit']:,.0f}" if (curr["operating_cash_flow"] is not None and curr["net_profit"] is not None) else "Скрыто / Н/Д",
            ),
            _crit(
                "F5", "Снижение долговой нагрузки (ΔLiab/Assets ≤ 0)", "Ликвидность и долг",
                (c_lev <= p_lev) if (c_lev is not None and p_lev is not None) else None,
                f"{p_lev:.1f}% → {c_lev:.1f}%" if (c_lev is not None and p_lev is not None) else "Нет пары периодов",
            ),
            _crit(
                "F6", "Рост текущей ликвидности (ΔCurrent Ratio > 0)", "Ликвидность и долг",
                (c_cr > p_cr) if (c_cr is not None and p_cr is not None) else None,
                f"{p_cr:.2f}x → {c_cr:.2f}x" if (c_cr is not None and p_cr is not None) else "Н/Д",
            ),
            _crit(
                "F7", "Отсутствие размытия акционеров (ΔУК ≤ 0)", "Ликвидность и долг",
                (curr["share_capital"] <= prev["share_capital"] * 1.005) if (prev and curr["share_capital"] is not None and prev["share_capital"] is not None) else None,
                f"УК: {prev['share_capital']:,.0f} → {curr['share_capital']:,.0f}" if (prev and curr["share_capital"] is not None and prev["share_capital"] is not None) else "Н/Д",
            ),
            _crit(
                "F8", "Рост валовой маржи (ΔGross Margin > 0)", "Операц. эффективность",
                (c_gm > p_gm) if (c_gm is not None and p_gm is not None) else None,
                f"{p_gm:.1f}% → {c_gm:.1f}%" if (c_gm is not None and p_gm is not None) else "Выручка/Себест. скрыты",
            ),
            _crit(
                "F9", "Рост оборачиваемости активов (ΔRev/Assets > 0)", "Операц. эффективность",
                (c_at > p_at) if (c_at is not None and p_at is not None) else None,
                f"{p_at:.2f}x → {c_at:.2f}x" if (c_at is not None and p_at is not None) else "Выручка скрыта / Н/Д",
            ),
        ]
        evaluable = [c for c in criteria if c["passed"] is not None]
        score = sum(1 for c in evaluable if c["passed"])
        piotroski = {
            "score": score,
            "max_evaluable": len(evaluable),
            "period_label": curr["label"],
            "prev_label": prev["label"] if prev else None,
            "criteria": criteria,
        }

    return {
        "altman": altman_series,
        "efficiency": efficiency_series,
        "piotroski": piotroski,
    }


def run_valuation_simulation(
    panel: dict[str, Any],
    ticker: str,
    market_price: float | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Строит 2D-матрицу чувствительности (КС ЦБ × EBITDA-маржа) и 10 000-прогонный Monte Carlo."""
    prof = _get_profile(ticker)
    defaults = dict(prof["valuation_defaults"])
    kpis = panel.get("summary_kpis", {})

    # Динамически подставляем реальные числа из БД, если они не заданы явно в профиле
    rev_base = defaults.get("revenue_base_m")
    if rev_base is None:
        if kpis.get("revenue"):
            # Если в KPI полугодие/квартал, аннуализируем
            latest_m = next((r["flow_months"] for r in panel["periods"] if r["label"] == kpis.get("flow_basis_label")), 12)
            rev_base = float(kpis["revenue"]) * (12.0 / latest_m if latest_m in (3, 6, 9) else 1.0)
        elif kpis.get("total_assets"):
            rev_base = float(kpis["total_assets"]) * 0.5
        else:
            rev_base = 10000.0

    ebitda_margin = float(defaults.get("ebitda_margin_pct") or kpis.get("ebitda_margin_pct") or 20.0)
    da_m = float(defaults.get("da_m") or 0.0)
    gross_debt = float(defaults.get("gross_debt_m") if defaults.get("gross_debt_m") is not None else (panel["periods"][-1]["total_debt"] or 0.0 if panel["periods"] else 0.0))
    cash_m = float(defaults.get("cash_m") if defaults.get("cash_m") is not None else (kpis.get("cash") or 0.0))
    key_rate = float(defaults.get("key_rate_pct", 16.0))
    debt_spread = float(defaults.get("debt_spread_pct", 2.0))
    cash_spread = float(defaults.get("cash_spread_pct", -1.0))
    tax_rate = float(defaults.get("tax_rate_pct", 25.0))
    payout_ratio = float(defaults.get("payout_ratio_pct", 50.0))
    target_mult = float(defaults.get("target_ev_ebitda", 5.0))
    shares_m = float(defaults.get("shares_m", 100.0))
    cur_price = float(market_price if (market_price and market_price > 0) else defaults.get("fallback_price", 100.0))

    if overrides:
        if overrides.get("revenue_base_m") is not None:
            rev_base = float(overrides["revenue_base_m"])
        if overrides.get("ebitda_margin_pct") is not None:
            ebitda_margin = float(overrides["ebitda_margin_pct"])
        if overrides.get("key_rate_pct") is not None:
            key_rate = float(overrides["key_rate_pct"])
        if overrides.get("target_ev_ebitda") is not None:
            target_mult = float(overrides["target_ev_ebitda"])
        if overrides.get("gross_debt_m") is not None:
            gross_debt = float(overrides["gross_debt_m"])
        if overrides.get("cash_m") is not None:
            cash_m = float(overrides["cash_m"])
        if overrides.get("payout_ratio_pct") is not None:
            payout_ratio = float(overrides["payout_ratio_pct"])
        if overrides.get("current_price") is not None and float(overrides["current_price"]) > 0:
            cur_price = float(overrides["current_price"])

    # 1. Матрица чувствительности: КС ЦБ (строки) × EBITDA-маржа (столбцы)
    ks_grid = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
    base_margin_grid = defaults.get("margin_grid")
    if overrides and overrides.get("ebitda_margin_pct") is not None:
        m_step = max(2.0, round(ebitda_margin * 0.12, 1))
        margin_grid = [round(max(2.0, ebitda_margin + (i - 3) * m_step), 1) for i in range(7)]
    elif base_margin_grid:
        margin_grid = [float(x) for x in base_margin_grid]
    else:
        margin_grid = [round(max(2.0, ebitda_margin + (i - 3) * 3.0), 1) for i in range(7)]

    mcap_m = cur_price * shares_m
    np_matrix: list[list[float]] = []
    dy_matrix: list[list[float]] = []
    for ks in ks_grid:
        np_row: list[float] = []
        dy_row: list[float] = []
        net_fin = -(gross_debt * max(0.0, (ks + debt_spread) / 100.0)) + (cash_m * max(0.0, (ks + cash_spread) / 100.0))
        for mg in margin_grid:
            ebitda = rev_base * (mg / 100.0)
            ebit = ebitda - da_m
            pbt = ebit + net_fin
            net_p = pbt * (1.0 - tax_rate / 100.0) if pbt > 0 else pbt
            np_row.append(round(net_p, 1))
            dy = (max(0.0, net_p) * (payout_ratio / 100.0) / mcap_m * 100.0) if mcap_m > 0 else 0.0
            dy_row.append(round(dy, 2))
        np_matrix.append(np_row)
        dy_matrix.append(dy_row)

    # 2. Monte Carlo (10 000 симуляций, 3 режима: Base / Bull / Bear)
    rng = np.random.default_rng(42)
    n_sim = 10_000
    net_debt_base = gross_debt - cash_m

    def _sim_regime(rev_mu: float, rev_sd: float, mg_mu: float, mg_sd: float, mult_mu: float, mult_sd: float, nd_shift: float) -> np.ndarray:
        s_rev = rng.normal(rev_mu, rev_sd, n_sim).clip(min=rev_mu * 0.4)
        s_mg = rng.normal(mg_mu, mg_sd, n_sim).clip(min=2.0, max=75.0)
        s_mult = rng.normal(mult_mu, mult_sd, n_sim).clip(min=1.5, max=15.0)
        s_ebitda = s_rev * (s_mg / 100.0)
        s_ev = s_ebitda * s_mult
        s_eq = np.maximum(0.0, s_ev - (net_debt_base + nd_shift))
        return s_eq / max(shares_m, 1e-6)

    # Корректируем мультипликатор слегка на отклонение КС от 16%
    ks_mult_adj = (16.0 - key_rate) * 0.08
    mc_base = _sim_regime(rev_base, rev_base * 0.10, ebitda_margin, max(2.0, ebitda_margin * 0.14), max(2.0, target_mult + ks_mult_adj), 0.75, 0.0)
    mc_bull = _sim_regime(rev_base * 1.15, rev_base * 0.12, ebitda_margin + 3.5, max(2.0, ebitda_margin * 0.15), max(2.5, target_mult + 1.1 + ks_mult_adj), 0.85, -abs(net_debt_base) * 0.12)
    mc_bear = _sim_regime(rev_base * 0.85, rev_base * 0.10, max(3.0, ebitda_margin - 4.0), max(2.0, ebitda_margin * 0.14), max(1.8, target_mult - 1.0 + ks_mult_adj), 0.65, abs(net_debt_base) * 0.12)

    all_vals = np.concatenate([mc_base, mc_bull, mc_bear])
    lo = float(np.percentile(all_vals, 1))
    hi = float(np.percentile(all_vals, 99))
    if hi <= lo:
        hi = lo + 10.0
    bin_edges = np.linspace(lo, hi, 36)
    bin_centers = [round(float(0.5 * (bin_edges[i] + bin_edges[i + 1])), 2) for i in range(len(bin_edges) - 1)]

    def _summarize(arr: np.ndarray, name: str) -> dict[str, Any]:
        counts, _ = np.histogram(arr, bins=bin_edges)
        p50 = float(np.median(arr))
        return {
            "name": name,
            "counts": [int(c) for c in counts],
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p25": round(float(np.percentile(arr, 25)), 2),
            "median": round(p50, 2),
            "mean": round(float(np.mean(arr)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "prob_upside_pct": round(float(np.mean(arr > cur_price) * 100.0), 1),
            "upside_median_pct": round((p50 / cur_price - 1.0) * 100.0, 1) if cur_price > 0 else 0.0,
        }

    return {
        "params": {
            "revenue_base_m": round(rev_base, 1),
            "ebitda_margin_pct": round(ebitda_margin, 1),
            "da_m": round(da_m, 1),
            "gross_debt_m": round(gross_debt, 1),
            "cash_m": round(cash_m, 1),
            "net_debt_m": round(net_debt_base, 1),
            "key_rate_pct": round(key_rate, 1),
            "tax_rate_pct": round(tax_rate, 1),
            "payout_ratio_pct": round(payout_ratio, 1),
            "target_ev_ebitda": round(target_mult, 2),
            "shares_m": round(shares_m, 2),
            "current_price": round(cur_price, 2),
        },
        "sensitivity": {
            "ks_grid": ks_grid,
            "margin_grid": margin_grid,
            "net_profit_m": np_matrix,
            "div_yield_pct": dy_matrix,
        },
        "monte_carlo": {
            "n_simulations": n_sim,
            "current_price": round(cur_price, 2),
            "bin_centers": bin_centers,
            "regimes": {
                "base": _summarize(mc_base, "Базовый"),
                "bull": _summarize(mc_bull, "Оптимистичный"),
                "bear": _summarize(mc_bear, "Стресс"),
            },
        },
    }


def _fetch_moex_series(symbol: str, start_date: str = "2023-01-01", refresh: bool = False) -> pd.DataFrame | None:
    """Читает историю котировок из `data/moex_cache/<SYM>.csv` или подгружает через MOEX ISS HTTP."""
    sym = symbol.upper()
    MOEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = MOEX_CACHE_DIR / f"{sym}.csv"

    if cache_file.exists() and not refresh:
        try:
            df = pd.read_csv(cache_file)
            if not df.empty and "date" in df.columns and "close" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df["close"] = pd.to_numeric(df["close"], errors="coerce")
                df["value"] = pd.to_numeric(df.get("value", 0), errors="coerce").fillna(0.0)
                df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")
                return df
        except Exception as exc:
            logger.warning("Ошибка чтения кэша MOEX %s: %s", cache_file, exc)

    # При обычном переключении тикера не блокируем UI сетевыми запросами к MOEX ISS —
    # сеть опрашивается только при явном нажатии `↻ MOEX` (`refresh=True`)!
    if not refresh:
        return None

    # Пытаемся подгрузить из MOEX ISS по HTTP (`candles.json`, interval=24 — до 500 дней за запрос)
    is_idx = sym in MOEX_INDEX_SYMBOLS
    market = "index" if is_idx else "shares"
    board = "SNDX" if is_idx else "TQBR"
    url = f"http://iss.moex.com/iss/engines/stock/markets/{market}/boards/{board}/securities/{sym}/candles.json"

    rows_all: list[dict[str, Any]] = []
    start_idx = 0
    try:
        with httpx.Client(
            timeout=6.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0"},
        ) as client:
            for _ in range(10):
                resp = client.get(
                    url,
                    params={
                        "from": start_date,
                        "till": date.today().isoformat(),
                        "interval": 24,
                        "start": start_idx,
                        "iss.meta": "off",
                    },
                )
                if resp.status_code != 200:
                    break
                payload = resp.json()
                candles = payload.get("candles", {})
                cols = candles.get("columns", [])
                data = candles.get("data", [])
                if not data or not cols:
                    break
                col_idx = {c: i for i, c in enumerate(cols)}
                for row in data:
                    dt_raw = row[col_idx["begin"]] if "begin" in col_idx else None
                    cl_val = row[col_idx["close"]] if "close" in col_idx else None
                    if dt_raw and cl_val is not None:
                        rows_all.append(
                            {
                                "date": str(dt_raw)[:10],
                                "open": row[col_idx["open"]] if "open" in col_idx else cl_val,
                                "high": row[col_idx["high"]] if "high" in col_idx else cl_val,
                                "low": row[col_idx["low"]] if "low" in col_idx else cl_val,
                                "close": cl_val,
                                "volume": row[col_idx["volume"]] if "volume" in col_idx else 0,
                                "value": row[col_idx["value"]] if "value" in col_idx else 0,
                            }
                        )
                if len(data) < 500:
                    break
                start_idx += len(data)
    except Exception as exc:
        logger.debug("MOEX ISS недоступен для %s: %s", sym, exc)

    if rows_all:
        df_new = pd.DataFrame(rows_all)
        df_new.to_csv(cache_file, index=False)
        df_new["date"] = pd.to_datetime(df_new["date"])
        df_new["close"] = pd.to_numeric(df_new["close"], errors="coerce")
        df_new["value"] = pd.to_numeric(df_new["value"], errors="coerce").fillna(0.0)
        return df_new.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")

    return None


def _run_ols(df_ret: pd.DataFrame, target: str, factors: list[str], freq_label: str) -> dict[str, Any] | None:
    use_factors = [f for f in factors if f in df_ret.columns and f != target]
    if not use_factors or len(df_ret) < len(use_factors) + 10:
        return None
    sub = df_ret[[target] + use_factors].dropna()
    if len(sub) < len(use_factors) + 10:
        return None

    y = sub[target].values
    X = np.column_stack([np.ones(len(sub))] + [sub[f].values for f in use_factors])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    n, k = len(y), X.shape[1]
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - k)
    s2 = float(np.sum(resid ** 2)) / max(1, n - k)
    try:
        cov = s2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    except Exception:
        se = np.ones(k)
    t_vals = coef / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=max(1, n - k)))

    rows = []
    names = ["Alpha (const)"] + use_factors
    for nm, c, s, tv, pv in zip(names, coef, se, t_vals, p_vals):
        rows.append(
            {
                "factor": nm,
                "coef": round(float(c), 4),
                "std_err": round(float(s), 4),
                "t_stat": round(float(tv), 2),
                "p_value": round(float(pv), 4),
                "significant": bool(pv < 0.05),
            }
        )
    return {
        "freq": freq_label,
        "n_obs": int(n),
        "r2": round(float(r2), 4),
        "adj_r2": round(float(adj_r2), 4),
        "factors": rows,
    }


def build_market_section(
    ticker: str,
    pub_events: list[dict[str, str]],
    refresh_moex: bool = False,
) -> dict[str, Any]:
    """Рыночная динамика MOEX, просадки, обороты, Multi-Event Study CAR, корреляции и OLS."""
    t = ticker.upper()
    prof = _get_profile(t)

    df_target = _fetch_moex_series(t, refresh=refresh_moex)
    if df_target is None or df_target.empty:
        return {
            "available": False,
            "message": f"Нет рыночных данных MOEX для {t} (кэш `data/moex_cache/{t}.csv` не найден, а MOEX ISS недоступен).",
            "latest_price": None,
        }

    # Подгружаем IMOEX + отраслевые индексы + пиры
    symbols = [t] + [s for s in prof.get("moex_peers", ["IMOEX", "MOEXEU", "MOEXMM", "RGBI"]) if s != t]
    series_map: dict[str, pd.Series] = {}
    for sym in symbols:
        df_s = df_target if sym == t else _fetch_moex_series(sym, refresh=False)
        if df_s is not None and not df_s.empty:
            s_close = df_s.set_index("date")["close"].sort_index()
            if len(s_close) >= 20:
                series_map[sym] = s_close

    px_df = pd.DataFrame(series_map).sort_index()
    # Выравниваем по торговым дням основного тикера (и IMOEX если доступен)
    if "IMOEX" in px_df.columns:
        common_idx = px_df[[t, "IMOEX"]].dropna().index
    else:
        common_idx = px_df[[t]].dropna().index

    px_aligned = px_df.reindex(common_idx).ffill()
    target_px = px_aligned[t].dropna()
    latest_price = round(float(target_px.iloc[-1]), 2)
    latest_date = target_px.index[-1].strftime("%Y-%m-%d")

    # Нормированные кривые (база = 100) для главного графика (тикер + IMOEX + до 3 ключевых серий)
    chart_syms = [t] + [s for s in ["IMOEX", "UNAC", "MOEXTN", "MOEXEU", "MOEXMM", "RGBI"] if s in px_aligned.columns and s != t][:4]
    norm_series: dict[str, list[float | None]] = {}
    dates_str = [d.strftime("%Y-%m-%d") for d in target_px.index]
    for s in chart_syms:
        ser = px_aligned[s].reindex(target_px.index)
        first_valid = ser.dropna()
        if first_valid.empty:
            continue
        base = float(first_valid.iloc[0])
        norm_series[s] = [_clean_num((v / base) * 100.0, 2) if pd.notna(v) and base > 0 else None for v in ser]

    # Просадка (Drawdown %) и дневной оборот (млн руб.)
    roll_max = target_px.cummax()
    dd_pct = ((target_px / roll_max) - 1.0) * 100.0
    turnover_ser = df_target.set_index("date")["value"].reindex(target_px.index).fillna(0.0) / 1e6

    # Multi-Event Study вокруг дат публикации из SQLite ([-10, +20] торговых дней)
    event_curves: list[dict[str, Any]] = []
    event_table: list[dict[str, Any]] = []
    ret_t = target_px.pct_change().fillna(0.0)
    ret_m = px_aligned["IMOEX"].reindex(target_px.index).pct_change().fillna(0.0) if "IMOEX" in px_aligned.columns else pd.Series(0.0, index=target_px.index)
    abn_ret = ret_t - ret_m

    seen_pub: set[str] = set()
    rel_days = list(range(-10, 21))
    car_matrix: list[list[float | None]] = []

    for ev in sorted(pub_events, key=lambda x: x["publication_date"]):
        pub_dt = ev["publication_date"]
        if pub_dt in seen_pub:
            continue
        seen_pub.add(pub_dt)
        ts = pd.Timestamp(pub_dt)
        pos = int(target_px.index.searchsorted(ts))
        if pos >= len(target_px) or pos < 3:
            continue
        # Проверяем, что дата не слишком далеко от диапазона котировок
        if abs((target_px.index[pos] - ts).days) > 15:
            continue
        car_vals: list[float | None] = []
        raw_abn: dict[int, float] = {}
        for d_off in rel_days:
            idx_i = pos + d_off
            if 0 <= idx_i < len(abn_ret):
                raw_abn[d_off] = float(abn_ret.iloc[idx_i])
        # Считаем кумулятивную аномальную доходность, центрированную на T=0
        cum_map: dict[int, float] = {0: 0.0}
        acc = 0.0
        for d_off in range(1, 21):
            if d_off in raw_abn:
                acc += raw_abn[d_off]
                cum_map[d_off] = acc * 100.0
        acc = 0.0
        for d_off in range(0, -10, -1):
            if d_off in raw_abn:
                acc -= raw_abn[d_off]
                cum_map[d_off - 1] = acc * 100.0
        for d_off in rel_days:
            car_vals.append(_clean_num(cum_map.get(d_off), 2))

        car_matrix.append(car_vals)
        lbl = f"{ev['period_end']} ({pub_dt})"
        event_curves.append({"label": lbl, "pub_date": pub_dt, "period_end": ev["period_end"], "car_pct": car_vals})
        event_table.append(
            {
                "period_end": ev["period_end"],
                "pub_date": pub_dt,
                "t0_trade_date": target_px.index[pos].strftime("%Y-%m-%d"),
                "t0_price": round(float(target_px.iloc[pos]), 2),
                "car_t1": _clean_num(cum_map.get(1), 2),
                "car_t5": _clean_num(cum_map.get(5), 2),
                "car_t10": _clean_num(cum_map.get(10), 2),
                "car_t20": _clean_num(cum_map.get(20), 2),
            }
        )

    avg_car: list[float | None] = []
    if car_matrix:
        for i in range(len(rel_days)):
            col_vals = [row[i] for row in car_matrix if row[i] is not None]
            avg_car.append(_clean_num(float(np.mean(col_vals)), 2) if col_vals else None)

    # Корреляции, Бета и Многофакторная OLS-регрессия
    full_cols = [c for c in px_aligned.columns if px_aligned[c].dropna().shape[0] >= max(30, int(len(px_aligned) * 0.6))]
    sub_px = px_aligned[full_cols].dropna()
    rets_d = sub_px.pct_change().dropna()
    rets_w = sub_px.resample("W-FRI").last().pct_change().dropna()

    corr_table: list[dict[str, Any]] = []
    corr_matrix_labels: list[str] = []
    corr_matrix_values: list[list[float | None]] = []
    rolling_beta: dict[str, Any] = {"dates": [], "beta_vs_imoex": [], "corr_vs_imoex": [], "window": 30}
    ols_daily = None
    ols_weekly = None

    if len(rets_d) >= 25 and t in rets_d.columns:
        for col in full_cols:
            if col == t:
                continue
            r_d, p_d = stats.pearsonr(rets_d[t], rets_d[col])
            rs_d, _ = stats.spearmanr(rets_d[t], rets_d[col])
            var_d = float(np.var(rets_d[col], ddof=1))
            beta_d = float(np.cov(rets_d[t], rets_d[col])[0, 1] / var_d) if var_d > 0 else 0.0

            r_w = p_w = beta_w = None
            if len(rets_w) >= 12 and col in rets_w.columns:
                rw, pw = stats.pearsonr(rets_w[t], rets_w[col])
                vw = float(np.var(rets_w[col], ddof=1))
                bw = float(np.cov(rets_w[t], rets_w[col])[0, 1] / vw) if vw > 0 else 0.0
                r_w, p_w, beta_w = round(float(rw), 3), round(float(pw), 4), round(float(bw), 2)

            corr_table.append(
                {
                    "symbol": col,
                    "pearson_daily": round(float(r_d), 3),
                    "p_daily": round(float(p_d), 4),
                    "spearman_daily": round(float(rs_d), 3),
                    "pearson_weekly": r_w,
                    "p_weekly": p_w,
                    "beta_daily": round(float(beta_d), 2),
                    "beta_weekly": beta_w,
                }
            )
        corr_table.sort(key=lambda x: x["pearson_weekly"] if x["pearson_weekly"] is not None else x["pearson_daily"], reverse=True)

        # Матрица корреляций (недельные, либо дневные если < 15 недель)
        mat_df = rets_w.corr() if len(rets_w) >= 15 else rets_d.corr()
        corr_matrix_labels = list(mat_df.columns)
        corr_matrix_values = [[_clean_num(v, 2) for v in row] for row in mat_df.values]

        # Скользящая бета и корреляция (30 или 60 дней)
        if "IMOEX" in rets_d.columns:
            win = 60 if len(rets_d) >= 180 else 30
            cov_roll = rets_d[t].rolling(win).cov(rets_d["IMOEX"])
            var_roll = rets_d["IMOEX"].rolling(win).var()
            beta_r = cov_roll / var_roll
            corr_r = rets_d[t].rolling(win).corr(rets_d["IMOEX"])
            rolling_beta = {
                "window": win,
                "dates": [d.strftime("%Y-%m-%d") for d in rets_d.index],
                "beta_vs_imoex": [_clean_num(v, 2) for v in beta_r],
                "corr_vs_imoex": [_clean_num(v, 2) for v in corr_r],
            }

        ols_factors = prof.get("ols_factors", ["IMOEX", "MOEXEU", "MOEXMM", "RGBI"])
        ols_daily = _run_ols(rets_d, t, ols_factors, "Дневные доходности")
        if len(rets_w) >= 15:
            ols_weekly = _run_ols(rets_w, t, ols_factors, "Недельные доходности")

    # Итоговые рыночные KPI
    total_ret_pct = round(float((target_px.iloc[-1] / target_px.iloc[0] - 1.0) * 100.0), 1)
    max_dd_pct = round(float(dd_pct.min()), 1)
    ann_vol_pct = round(float(ret_t.std() * np.sqrt(252) * 100.0), 1)
    avg_turnover_m = round(float(turnover_ser.tail(60).mean()), 1)

    return {
        "available": True,
        "latest_price": latest_price,
        "latest_date": latest_date,
        "n_days": int(len(target_px)),
        "total_return_pct": total_ret_pct,
        "max_drawdown_pct": max_dd_pct,
        "ann_volatility_pct": ann_vol_pct,
        "avg_turnover_60d_m": avg_turnover_m,
        "dates": dates_str,
        "price_series": [_clean_num(v, 2) for v in target_px],
        "normalized": norm_series,
        "drawdown_pct": [_clean_num(v, 2) for v in dd_pct],
        "turnover_m": [_clean_num(v, 2) for v in turnover_ser],
        "event_study": {
            "rel_days": rel_days,
            "events": event_curves,
            "avg_car_pct": avg_car,
            "table": event_table,
        },
        "correlations": {
            "table": corr_table,
            "matrix_labels": corr_matrix_labels,
            "matrix_values": corr_matrix_values,
            "matrix_freq": "Недельные доходности" if len(rets_w) >= 15 else "Дневные доходности",
            "rolling": rolling_beta,
        },
        "ols": {
            "daily": ols_daily,
            "weekly": ols_weekly,
        },
    }


def build_benchmarking_section(db_path: Path, ticker: str, panel: dict[str, Any]) -> dict[str, Any]:
    """Секторальный бенчмаркинг + живое кросс-сравнение всех тикеров в SQLite БД."""
    t = ticker.upper()
    prof = _get_profile(t)
    sector_peers = list(prof.get("sector_peers", []))

    # Живое сравнение всех тикеров, присутствующих в SQLite БД
    db_comparison: list[dict[str, Any]] = []
    for item in list_available_tickers(db_path):
        tk = item["ticker"]
        df_tk = load_pit_dataframe(db_path, tk)
        p_tk = build_financial_panel(df_tk, tk)
        k = p_tk["summary_kpis"]
        db_comparison.append(
            {
                "ticker": tk,
                "company_name": item["company_name"],
                "sector": item["sector"],
                "latest_period": k.get("latest_period"),
                "flow_basis": k.get("flow_basis_label"),
                "total_assets_m": k.get("total_assets"),
                "total_equity_m": k.get("total_equity"),
                "revenue_m": k.get("revenue"),
                "ebitda_m": k.get("ebitda"),
                "net_profit_m": k.get("net_profit"),
                "ebitda_margin_pct": k.get("ebitda_margin_pct"),
                "nd_ebitda": k.get("nd_ebitda"),
                "equity_ratio_pct": k.get("equity_ratio_pct"),
                "current_ratio": k.get("current_ratio"),
                "is_target": tk == t,
            }
        )

    medians = {}
    non_target = [p for p in sector_peers if not p.get("is_target")]
    if non_target:
        medians = {
            "ebitda_m_26": round(float(np.median([p["ebitda_m_26"] for p in non_target])), 1),
            "nd_ebitda": round(float(np.median([p["nd_ebitda"] for p in non_target])), 2),
            "rev_growth_pct": round(float(np.median([p["rev_growth_pct"] for p in non_target])), 1),
        }

    return {
        "sector_peers": sector_peers,
        "sector_medians": medians,
        "db_comparison": db_comparison,
    }


def build_raw_explorer(df_pit: pd.DataFrame) -> dict[str, Any]:
    """Подготавливает табличные данные SQLite для интерактивного обозревателя и экспорта CSV."""
    if df_pit.empty:
        return {"rows": [], "statements": [], "periods": []}

    rows = []
    for _, r in df_pit.sort_values(["statement_type", "metric_name", "period_end"]).iterrows():
        rows.append(
            {
                "period_end": str(r["period_end"]),
                "period_months": int(r["period_months_norm"]),
                "publication_date": str(r["publication_date"]),
                "statement_type": str(r["statement_type"]),
                "metric_name": str(r["metric_name"]),
                "value_m": _clean_num(r["value_m"], 2),
                "raw_label": str(r["raw_label"] or ""),
                "page_num": int(r["page_num"] or 0),
                "validation_status": str(r["validation_status"]),
                "source_file": str(r["source_file"]),
            }
        )
    return {
        "rows": rows,
        "statements": sorted(df_pit["statement_type"].astype(str).unique().tolist()),
        "periods": sorted(df_pit["period_end"].astype(str).unique().tolist()),
    }


def build_ticker_dashboard(
    ticker: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    as_of: str | None = None,
    refresh_moex: bool = False,
) -> dict[str, Any]:
    """Собирает полный аналитический JSON-пакет для выбранного тикера."""
    t = ticker.upper()
    prof = _get_profile(t)
    df_pit = load_pit_dataframe(db_path, t, as_of=as_of)

    # Все доступные даты публикации для этого тикера (для Point-in-Time селектора)
    all_pub_dates: list[str] = []
    if db_path.exists():
        with sqlite3.connect(str(db_path)) as conn:
            all_pub_dates = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT publication_date FROM financial_metrics WHERE ticker=? ORDER BY publication_date",
                    (t,),
                ).fetchall()
            ]

    panel = build_financial_panel(df_pit, t)
    audit = build_audit_section(df_pit, t)
    forensic = build_forensic_section(panel, t)
    scoring = build_scoring_section(panel, t)

    pub_events = [
        {"period_end": r["period_end"], "publication_date": r["publication_date"]}
        for r in panel["periods"]
        if r.get("publication_date")
    ]
    market = build_market_section(t, pub_events, refresh_moex=refresh_moex)
    valuation = run_valuation_simulation(panel, t, market_price=market.get("latest_price"))
    benchmarking = build_benchmarking_section(db_path, t, panel)
    explorer = build_raw_explorer(df_pit)

    payload = {
        "ticker": t,
        "company_name": prof["company_name"],
        "sector": prof["sector"],
        "as_of": as_of,
        "all_publication_dates": all_pub_dates,
        "audit": audit,
        "financials": panel,
        "forensic": forensic,
        "scoring": scoring,
        "valuation": valuation,
        "market": market,
        "benchmarking": benchmarking,
        "explorer": explorer,
    }
    return _sanitize_json(payload)
