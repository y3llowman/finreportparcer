"""Pydantic v2 схемы для Structured Outputs и представления МСФО-отчетности."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

StatementType = Literal[
    "balance_sheet",
    "income_statement",
    "cash_flow",
    "debt_note",
]

ValidationStatus = Literal[
    "validated",
    "healed",
    "needs_review",
    "unvalidated",
]

# Метрики, выраженные в единицах валюты на акцию (не умножаются на scale_multiplier)
PER_SHARE_METRICS: frozenset[str] = frozenset({"basic_eps", "diluted_eps"})


class MetricItem(BaseModel):
    """Единая структура извлеченного финансового показателя."""

    value: float | None = Field(
        default=None,
        description=(
            "Числовое значение в единицах отчета (как указано в таблице). "
            "Числа в скобках (1 200) должны быть отрицательными: -1200.0. "
            "Прочерк '-' или пустая ячейка -> null."
        ),
    )
    raw_label: str = Field(
        default="",
        description="Оригинальное название строки из таблицы отчета.",
    )
    note_ref: str | None = Field(
        default=None,
        description="Номер примечания из колонки 'Прим.' (если указан), НЕ числовое значение показателя.",
    )
    page_num: int = Field(
        default=0,
        ge=0,
        description="1-based номер страницы PDF, с которой извлечен показатель.",
    )

    @field_validator("note_ref", mode="before")
    @classmethod
    def _coerce_note_ref(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        return s or None

    @field_validator("raw_label", mode="before")
    @classmethod
    def _coerce_raw_label(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    @field_validator("page_num", mode="before")
    @classmethod
    def _coerce_page_num(cls, v: Any) -> int:
        if v is None or v == "":
            return 0
        try:
            return max(0, int(v))
        except (TypeError, ValueError):
            return 0

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_value(cls, v: Any) -> float | None:
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip()
        if s in ("", "-", "–", "—", "null", "None", "N/A"):
            return None
        neg = s.startswith("(") and s.endswith(")")
        s = s.strip("()").replace(" ", "").replace("\u00a0", "")
        if "," in s and "." not in s:
            s = s.replace(",", ".")
        elif "," in s and "." in s:
            s = s.replace(",", "")
        val = float(s)
        return -abs(val) if neg else val


class StatementHeader(BaseModel):
    """Общие реквизиты финансовой формы."""

    period_end: str = Field(
        default="unknown",
        description="Дата окончания самого свежего отчетного периода в формате ISO YYYY-MM-DD (например, '2026-03-31').",
    )
    currency: str = Field(
        default="RUB",
        description="Код валюты отчетности по ISO 4217 (например, 'RUB', 'USD').",
    )
    scale_multiplier: float = Field(
        default=1_000_000.0,
        gt=0,
        description="Множитель масштаба таблицы: 1e6 для 'в миллионах рублей', 1e3 для 'в тысячах рублей', 1.0 для 'в рублях'.",
    )
    is_redacted: bool = Field(
        default=False,
        description="Флаг закрытой/сокращенной отчетности (ПП РФ № 1102), когда часть строк скрыта эмитентом.",
    )

    @field_validator("is_redacted", mode="before")
    @classmethod
    def _coerce_is_redacted(cls, v: Any) -> bool:
        return bool(v) if v is not None else False

    @field_validator("period_end", mode="before")
    @classmethod
    def _coerce_period_end(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return "unknown"
        return str(v).strip()

    @field_validator("currency", mode="before")
    @classmethod
    def _coerce_currency(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return "RUB"
        return str(v).strip().upper()

    @field_validator("scale_multiplier", mode="before")
    @classmethod
    def _coerce_scale(cls, v: Any) -> float:
        if v is None or str(v).strip() == "":
            return 1_000_000.0
        val = float(v)
        return val if val > 0 else 1_000_000.0


class BalanceSheet(StatementHeader):
    """Консолидированный бухгалтерский баланс (Отчет о финансовом положении)."""

    # Оборотные активы
    cash_and_equivalents: MetricItem | None = Field(
        default=None, description="Денежные средства и их эквиваленты."
    )
    short_term_financial_assets: MetricItem | None = Field(
        default=None, description="Краткосрочные финансовые активы."
    )
    trade_and_other_receivables_current: MetricItem | None = Field(
        default=None, description="Краткосрочная дебиторская задолженность и предоплата."
    )
    inventories: MetricItem | None = Field(default=None, description="Запасы.")
    other_current_assets: MetricItem | None = Field(
        default=None, description="Прочие оборотные активы."
    )
    total_current_assets: MetricItem | None = Field(
        default=None, description="Итого оборотные активы."
    )

    # Внеоборотные активы
    property_plant_and_equipment: MetricItem | None = Field(
        default=None, description="Основные средства."
    )
    right_of_use_assets: MetricItem | None = Field(
        default=None, description="Активы в форме права пользования."
    )
    goodwill: MetricItem | None = Field(default=None, description="Гудвил.")
    investments_in_associates_and_jv: MetricItem | None = Field(
        default=None,
        description="Инвестиции в ассоциированные организации и совместные предприятия.",
    )
    long_term_receivables: MetricItem | None = Field(
        default=None, description="Долгосрочная дебиторская задолженность и предоплата."
    )
    long_term_financial_assets: MetricItem | None = Field(
        default=None, description="Долгосрочные финансовые активы."
    )
    deferred_tax_assets: MetricItem | None = Field(
        default=None, description="Отложенный налоговый актив."
    )
    other_non_current_assets: MetricItem | None = Field(
        default=None, description="Прочие внеоборотные активы."
    )
    total_non_current_assets: MetricItem | None = Field(
        default=None, description="Итого внеоборотные активы."
    )

    total_assets: MetricItem | None = Field(default=None, description="Итого активы.")

    # Краткосрочные обязательства
    trade_and_other_payables: MetricItem | None = Field(
        default=None, description="Кредиторская задолженность, оценочные и прочие обязательства."
    )
    short_term_debt: MetricItem | None = Field(
        default=None,
        description="Краткосрочные кредиты и займы, векселя к уплате и текущая часть долгосрочного долга.",
    )
    current_tax_liabilities: MetricItem | None = Field(
        default=None, description="Задолженность по текущему налогу на прибыль."
    )
    other_current_liabilities: MetricItem | None = Field(
        default=None, description="Прочие краткосрочные обязательства (в т.ч. прочие налоги, авансы и пр.)."
    )
    total_current_liabilities: MetricItem | None = Field(
        default=None, description="Итого краткосрочные обязательства."
    )

    # Долгосрочные обязательства
    long_term_debt: MetricItem | None = Field(
        default=None, description="Долгосрочные кредиты и займы, векселя к уплате."
    )
    provisions_non_current: MetricItem | None = Field(
        default=None, description="Оценочные обязательства (долгосрочные)."
    )
    deferred_tax_liabilities: MetricItem | None = Field(
        default=None, description="Отложенное налоговое обязательство."
    )
    long_term_lease_liabilities: MetricItem | None = Field(
        default=None, description="Долгосрочные обязательства по аренде."
    )
    other_non_current_liabilities: MetricItem | None = Field(
        default=None, description="Прочие долгосрочные обязательства."
    )
    total_non_current_liabilities: MetricItem | None = Field(
        default=None, description="Итого долгосрочные обязательства."
    )

    total_liabilities: MetricItem | None = Field(
        default=None, description="Итого обязательства."
    )

    # Капитал
    share_capital: MetricItem | None = Field(default=None, description="Уставный капитал.")
    treasury_shares: MetricItem | None = Field(
        default=None, description="Выкупленные собственные акции."
    )
    perpetual_bonds: MetricItem | None = Field(
        default=None, description="Бессрочные облигации."
    )
    retained_earnings_and_reserves: MetricItem | None = Field(
        default=None, description="Нераспределенная прибыль и прочие резервы."
    )
    equity_attributable_to_owners: MetricItem | None = Field(
        default=None, description="Капитал, относящийся к акционерам материнской компании."
    )
    non_controlling_interest: MetricItem | None = Field(
        default=None, description="Неконтролирующая доля участия."
    )
    total_equity: MetricItem | None = Field(default=None, description="Итого капитал.")
    total_liabilities_and_equity: MetricItem | None = Field(
        default=None, description="Итого обязательства и капитал."
    )


class IncomeStatement(StatementHeader):
    """Консолидированный отчет о совокупном доходе / прибылях и убытках (ОПУ)."""

    period_months: int | None = Field(
        default=None,
        description="Длительность отчетного периода в месяцах (например, 3, 6, 9 или 12).",
    )

    revenue: MetricItem | None = Field(default=None, description="Выручка от продаж.")
    cost_of_sales: MetricItem | None = Field(
        default=None, description="Себестоимость продаж (со знаком минус, если в скобках)."
    )
    gross_profit: MetricItem | None = Field(
        default=None, description="Валовая прибыль (если выделена отдельной строкой)."
    )
    operating_expenses: MetricItem | None = Field(
        default=None, description="Операционные / коммерческие и административные расходы (со знаком минус, если в скобках)."
    )
    impairment_loss_financial_assets: MetricItem | None = Field(
        default=None, description="Убыток от обесценения финансовых активов."
    )
    other_operating_income_expense: MetricItem | None = Field(
        default=None, description="Прочие операционные доходы (расходы)."
    )
    operating_profit: MetricItem | None = Field(
        default=None, description="Прибыль от продаж / операционная прибыль."
    )

    finance_income: MetricItem | None = Field(default=None, description="Финансовые доходы.")
    finance_expenses: MetricItem | None = Field(
        default=None, description="Финансовые расходы (со знаком минус, если в скобках)."
    )
    share_of_profit_of_associates: MetricItem | None = Field(
        default=None,
        description="Доля в прибыли ассоциированных организаций и совместных предприятий.",
    )
    fx_gain_loss: MetricItem | None = Field(
        default=None,
        description="Прибыль (убыток) от курсовых разниц, нетто (если выделена отдельной строкой).",
    )
    other_non_operating_income_expense: MetricItem | None = Field(
        default=None,
        description="Прочие финансовые / неоперационные доходы (расходы), нетто (кроме курсовых разниц, если они выделены отдельно).",
    )
    profit_before_tax: MetricItem | None = Field(
        default=None, description="Прибыль (убыток) до налогообложения."
    )

    current_income_tax: MetricItem | None = Field(
        default=None, description="Расходы по текущему налогу на прибыль."
    )
    deferred_income_tax: MetricItem | None = Field(
        default=None, description="Расходы (доходы) по отложенному налогу на прибыль."
    )
    income_tax_expense: MetricItem | None = Field(
        default=None, description="Налог на прибыль (итого)."
    )
    net_profit: MetricItem | None = Field(
        default=None, description="Прибыль (убыток) за период (чистая прибыль)."
    )
    net_profit_attributable_to_owners: MetricItem | None = Field(
        default=None, description="Прибыль за период, относящаяся к акционерам компании."
    )
    net_profit_nci: MetricItem | None = Field(
        default=None, description="Прибыль за период, относящаяся к неконтролирующей доле участия."
    )
    other_comprehensive_income: MetricItem | None = Field(
        default=None, description="Итого прочий совокупный доход за период, за вычетом налога."
    )
    total_comprehensive_income: MetricItem | None = Field(
        default=None, description="Совокупный доход за период."
    )
    basic_eps: MetricItem | None = Field(
        default=None,
        description="Базовая и разводненная прибыль на акцию (в рублях на акцию, без масштабирования).",
    )


class CashFlowStatement(StatementHeader):
    """Консолидированный отчет о движении денежных средств (ДДС)."""

    period_months: int | None = Field(
        default=None,
        description="Длительность отчетного периода в месяцах (например, 3, 6, 9 или 12).",
    )

    starting_profit: MetricItem | None = Field(
        default=None,
        description="Стартовая строка операционного ДДС (Прибыль до налогообложения или Прибыль за период).",
    )
    starting_profit_basis: Literal["profit_before_tax", "net_profit", "unknown"] = Field(
        default="unknown",
        description="На какой показатель ОПУ опирается стартовая строка ДДС.",
    )

    @field_validator("starting_profit_basis", mode="before")
    @classmethod
    def _coerce_starting_profit_basis(cls, value: Any) -> str:
        if value is None:
            return "unknown"
        s = str(value).strip().lower()
        if s in ("profit_before_tax", "net_profit", "unknown"):
            return s
        return "unknown"
    depreciation_and_amortization: MetricItem | None = Field(
        default=None, description="Амортизация."
    )
    operating_cf_before_working_capital: MetricItem | None = Field(
        default=None,
        description="Движение денежных средств от операционной деятельности до изменений в оборотном капитале.",
    )
    operating_cash_flow: MetricItem | None = Field(
        default=None,
        description="Чистые денежные средства от операционной деятельности.",
    )

    capex: MetricItem | None = Field(
        default=None,
        description="Капитальные вложения (обычно отрицательное число в скобках).",
    )
    investing_cash_flow: MetricItem | None = Field(
        default=None,
        description="Чистые денежные средства, использованные в / полученные от инвестиционной деятельности.",
    )

    proceeds_from_borrowings: MetricItem | None = Field(
        default=None, description="Поступления по кредитам и займам."
    )
    repayment_of_borrowings: MetricItem | None = Field(
        default=None, description="Погашение кредитов и займов."
    )
    dividends_paid: MetricItem | None = Field(
        default=None, description="Уплаченные дивиденды."
    )
    interest_paid: MetricItem | None = Field(
        default=None, description="Уплаченные проценты."
    )
    financing_cash_flow: MetricItem | None = Field(
        default=None,
        description="Чистые денежные средства, использованные в / полученные от финансовой деятельности.",
    )

    fx_effect_on_cash: MetricItem | None = Field(
        default=None,
        description="Влияние изменений обменных курсов валют на денежные средства и их эквиваленты.",
    )
    net_change_in_cash: MetricItem | None = Field(
        default=None,
        description="Чистое увеличение (уменьшение) денежных средств и их эквивалентов.",
    )
    cash_beginning_of_period: MetricItem | None = Field(
        default=None,
        description="Денежные средства и их эквиваленты на начало периода.",
    )
    cash_end_of_period: MetricItem | None = Field(
        default=None,
        description="Денежные средства и их эквиваленты на конец периода.",
    )


class DebtMaturityBucket(BaseModel):
    """Один интервал графика погашения долгосрочного долга."""

    bucket_key: str = Field(
        description=(
            "Нормализованный ключ срока погашения: например 'less_than_1y', "
            "'1_to_2y', '2_to_3y', '2_to_5y', '3_to_5y', 'over_5y'."
        )
    )
    item: MetricItem = Field(description="Сумма погашения в данном интервале.")

    @field_validator("bucket_key", mode="before")
    @classmethod
    def _coerce_bucket_key(cls, value: Any) -> str:
        return normalize_maturity_bucket_key(str(value or ""))


_MATURITY_BUCKET_CANONICAL_LABELS: dict[str, str] = {
    "less_than_1y": "Срок погашения долга: до 1 года",
    "1_to_2y": "Срок погашения долга: от 1 до 2 лет",
    "1_to_3y": "Срок погашения долга: от 1 до 3 лет",
    "2_to_3y": "Срок погашения долга: от 2 до 3 лет",
    "2_to_5y": "Срок погашения долга: от 2 до 5 лет",
    "3_to_5y": "Срок погашения долга: от 3 до 5 лет",
    "over_5y": "Срок погашения долга: свыше 5 лет",
}


def normalize_maturity_bucket_key(raw_key: str) -> str:
    """Нормализует ключ интервала погашения долга к закрытому каноническому виду."""
    low = re.sub(r"[\s\-–—]+", "_", raw_key.strip().lower()).strip("_")
    low = re.sub(r"^debt_maturity_", "", low)
    if low in _MATURITY_BUCKET_CANONICAL_LABELS:
        return low
    if any(p in low for p in ("less_than_1", "under_1", "up_to_1", "within_1", "до_1", "менее_1", "0_to_1")):
        return "less_than_1y"
    if any(p in low for p in ("1_to_2", "1_2", "от_1_до_2", "одного_года_до_двух")):
        return "1_to_2y"
    if any(p in low for p in ("1_to_3", "1_3", "от_1_до_3")):
        return "1_to_3y"
    if any(p in low for p in ("2_to_3", "2_3", "от_2_до_3")):
        return "2_to_3y"
    if any(p in low for p in ("2_to_5", "2_5", "от_2_до_5", "двух_до_пяти")):
        return "2_to_5y"
    if any(p in low for p in ("3_to_5", "3_5", "от_3_до_5", "трех_до_пяти")):
        return "3_to_5y"
    if any(p in low for p in ("over_5", "more_than_5", "gt_5", "above_5", "свыше_5", "более_5", "свыше_пяти")):
        return "over_5y"
    return re.sub(r"[^a-z0-9_]+", "_", low).strip("_") or "other"


# Единый канонический русскоязычный справочник наименований всех метрик (1-к-1 с (statement_type, metric_name)).
# Используется для гарантированной унификации аналитических группировок независимо от формулировок в PDF.
CANONICAL_METRIC_LABELS: dict[tuple[str, str], str] = {
    # --- Баланс (balance_sheet) ---
    ("balance_sheet", "cash_and_equivalents"): "Денежные средства и их эквиваленты",
    ("balance_sheet", "short_term_financial_assets"): "Краткосрочные финансовые активы",
    ("balance_sheet", "trade_and_other_receivables_current"): "Краткосрочная торговая и прочая дебиторская задолженность",
    ("balance_sheet", "inventories"): "Запасы",
    ("balance_sheet", "other_current_assets"): "Прочие оборотные активы",
    ("balance_sheet", "total_current_assets"): "Итого оборотные активы",
    ("balance_sheet", "property_plant_and_equipment"): "Основные средства",
    ("balance_sheet", "right_of_use_assets"): "Активы в форме права пользования",
    ("balance_sheet", "goodwill"): "Гудвил",
    ("balance_sheet", "investments_in_associates_and_jv"): "Инвестиции в ассоциированные организации и СП",
    ("balance_sheet", "long_term_receivables"): "Долгосрочная дебиторская задолженность",
    ("balance_sheet", "long_term_financial_assets"): "Долгосрочные финансовые активы",
    ("balance_sheet", "deferred_tax_assets"): "Отложенные налоговые активы",
    ("balance_sheet", "other_non_current_assets"): "Прочие внеоборотные активы",
    ("balance_sheet", "total_non_current_assets"): "Итого внеоборотные активы",
    ("balance_sheet", "total_assets"): "Итого активы",
    ("balance_sheet", "trade_and_other_payables"): "Торговая и прочая кредиторская задолженность",
    ("balance_sheet", "short_term_debt"): "Краткосрочные кредиты и займы",
    ("balance_sheet", "current_tax_liabilities"): "Текущие обязательства по налогу на прибыль",
    ("balance_sheet", "other_current_liabilities"): "Прочие краткосрочные обязательства",
    ("balance_sheet", "total_current_liabilities"): "Итого краткосрочные обязательства",
    ("balance_sheet", "long_term_debt"): "Долгосрочные кредиты и займы",
    ("balance_sheet", "provisions_non_current"): "Долгосрочные оценочные обязательства",
    ("balance_sheet", "deferred_tax_liabilities"): "Отложенные налоговые обязательства",
    ("balance_sheet", "long_term_lease_liabilities"): "Долгосрочные обязательства по аренде",
    ("balance_sheet", "other_non_current_liabilities"): "Прочие долгосрочные обязательства",
    ("balance_sheet", "total_non_current_liabilities"): "Итого долгосрочные обязательства",
    ("balance_sheet", "total_liabilities"): "Итого обязательства",
    ("balance_sheet", "share_capital"): "Уставный капитал",
    ("balance_sheet", "treasury_shares"): "Собственные выкупленные акции",
    ("balance_sheet", "perpetual_bonds"): "Бессрочные облигации",
    ("balance_sheet", "retained_earnings_and_reserves"): "Нераспределенная прибыль (убыток) и резервы",
    ("balance_sheet", "equity_attributable_to_owners"): "Капитал, относящийся к акционерам материнской компании",
    ("balance_sheet", "non_controlling_interest"): "Неконтролирующие доли участия",
    ("balance_sheet", "total_equity"): "Итого капитал",
    ("balance_sheet", "total_liabilities_and_equity"): "Итого капитал и обязательства",
    # --- ОПУ (income_statement) ---
    ("income_statement", "revenue"): "Выручка",
    ("income_statement", "cost_of_sales"): "Себестоимость продаж",
    ("income_statement", "gross_profit"): "Валовая прибыль",
    ("income_statement", "operating_expenses"): "Операционные расходы (коммерческие и административные)",
    ("income_statement", "impairment_loss_financial_assets"): "Убыток от обесценения финансовых активов",
    ("income_statement", "other_operating_income_expense"): "Прочие операционные доходы (расходы), нетто",
    ("income_statement", "operating_profit"): "Операционная прибыль (убыток)",
    ("income_statement", "finance_income"): "Финансовые (процентные) доходы",
    ("income_statement", "finance_expenses"): "Финансовые (процентные) расходы",
    ("income_statement", "share_of_profit_of_associates"): "Доля в прибыли (убытке) ассоциированных организаций и СП",
    ("income_statement", "fx_gain_loss"): "Прибыль (убыток) от курсовых разниц, нетто",
    ("income_statement", "other_non_operating_income_expense"): "Прочие неоперационные доходы (расходы), нетто",
    ("income_statement", "profit_before_tax"): "Прибыль (убыток) до налогообложения",
    ("income_statement", "current_income_tax"): "Текущий налог на прибыль",
    ("income_statement", "deferred_income_tax"): "Отложенный налог на прибыль",
    ("income_statement", "income_tax_expense"): "Налог на прибыль (расход / доход)",
    ("income_statement", "net_profit"): "Чистая прибыль (убыток) за период",
    ("income_statement", "net_profit_attributable_to_owners"): "Чистая прибыль, относящаяся к акционерам материнской компании",
    ("income_statement", "net_profit_nci"): "Чистая прибыль, относящаяся к неконтролирующим долям участия",
    ("income_statement", "other_comprehensive_income"): "Прочий совокупный доход (расход), нетто",
    ("income_statement", "total_comprehensive_income"): "Итого совокупный доход (расход) за период",
    ("income_statement", "basic_eps"): "Базовая прибыль (убыток) на акцию, руб.",
    ("income_statement", "diluted_eps"): "Разводненная прибыль (убыток) на акцию, руб.",
    # --- ДДС (cash_flow) ---
    ("cash_flow", "starting_profit"): "Прибыль (убыток) до налогообложения (старт ДДС)",
    ("cash_flow", "depreciation_and_amortization"): "Амортизация",
    ("cash_flow", "operating_cf_before_working_capital"): "Операционный ДДС до изменений оборотного капитала",
    ("cash_flow", "operating_cash_flow"): "Чистые денежные потоки от операционной деятельности",
    ("cash_flow", "capex"): "Капитальные вложения (приобретение ОС и НМА)",
    ("cash_flow", "investing_cash_flow"): "Чистые денежные потоки от инвестиционной деятельности",
    ("cash_flow", "proceeds_from_borrowings"): "Поступления от привлечения кредитов и займов",
    ("cash_flow", "repayment_of_borrowings"): "Погашение кредитов и займов",
    ("cash_flow", "dividends_paid"): "Уплаченные дивиденды",
    ("cash_flow", "interest_paid"): "Уплаченные проценты",
    ("cash_flow", "financing_cash_flow"): "Чистые денежные потоки от финансовой деятельности",
    ("cash_flow", "fx_effect_on_cash"): "Влияние изменений валютных курсов на денежные средства",
    ("cash_flow", "net_change_in_cash"): "Чистое изменение денежных средств и их эквивалентов",
    ("cash_flow", "cash_beginning_of_period"): "Денежные средства и их эквиваленты на начало периода",
    ("cash_flow", "cash_end_of_period"): "Денежные средства и их эквиваленты на конец периода",
    # --- Примечание по долгу (debt_note) ---
    ("debt_note", "total_long_term_debt_gross"): "Итого долгосрочные кредиты и займы (брутто)",
    ("debt_note", "current_portion_of_long_term_debt"): "Текущая часть долгосрочной задолженности по кредитам и займам",
    ("debt_note", "total_long_term_debt_net"): "Долгосрочные кредиты и займы (нетто)",
    ("debt_note", "fixed_rate_debt"): "Кредиты и займы с фиксированной процентной ставкой",
    ("debt_note", "floating_rate_debt"): "Кредиты и займы с плавающей процентной ставкой",
}


def get_canonical_label(statement_type: str, metric_name: str) -> str:
    """Возвращает единое каноническое русскоязычное наименование для `(statement_type, metric_name)`."""
    key = (statement_type, metric_name)
    if key in CANONICAL_METRIC_LABELS:
        return CANONICAL_METRIC_LABELS[key]
    if metric_name.startswith("debt_maturity_"):
        bucket = normalize_maturity_bucket_key(metric_name)
        return _MATURITY_BUCKET_CANONICAL_LABELS.get(
            bucket, f"Срок погашения долга ({bucket})"
        )
    return metric_name


class DebtNote(StatementHeader):
    """Примечание по кредитам и займам: структура ставок (фикс/плав) и график погашения."""

    total_long_term_debt_gross: MetricItem | None = Field(
        default=None,
        description="Итого долгосрочные кредиты и займы до вычета текущей части.",
    )
    current_portion_of_long_term_debt: MetricItem | None = Field(
        default=None,
        description="Текущая часть долгосрочной задолженности по кредитам и займам (обычно со знаком минус в таблице).",
    )
    total_long_term_debt_net: MetricItem | None = Field(
        default=None,
        description="Долгосрочные кредиты и займы за вычетом текущей части (итог в балансе).",
    )
    fixed_rate_debt: MetricItem | None = Field(
        default=None,
        description="Балансовая стоимость долгосрочных кредитов и займов с фиксированной процентной ставкой.",
    )
    floating_rate_debt: MetricItem | None = Field(
        default=None,
        description="Балансовая стоимость долгосрочных кредитов и займов с плавающей процентной ставкой.",
    )
    maturity_schedule: list[DebtMaturityBucket] = Field(
        default_factory=list,
        description="График погашения долгосрочных кредитов и займов по срокам.",
    )

    @field_validator("maturity_schedule", mode="before")
    @classmethod
    def _coerce_maturity_schedule(cls, value: Any) -> Any:
        if value is None:
            return []
        return value


class ParsedIFRSReport(BaseModel):
    """Агрегированный результат парсинга одного МСФО-отчета."""

    ticker: str
    period_end: str | None = None
    source_file: str
    file_hash: str
    routed_pages: dict[str, list[int]] = Field(
        default_factory=dict,
        description="Словарь statement_type -> список 0-based индексов страниц PDF.",
    )
    page_orientations: dict[int, int] = Field(
        default_factory=dict,
        description="Обнаруженный угол ориентации страниц (0-based page_idx -> 0/90/180/270) для выравнивания PNG.",
    )
    balance_sheet: BalanceSheet | None = None
    income_statement: IncomeStatement | None = None
    cash_flow: CashFlowStatement | None = None
    debt_note: DebtNote | None = None
    validation_status: ValidationStatus = "unvalidated"
    statement_statuses: dict[str, ValidationStatus] = Field(
        default_factory=dict,
        description="Статус валидации по каждой форме отдельно (balance_sheet / income_statement / cash_flow / debt_note).",
    )

    def infer_period_end(self) -> str:
        """Возвращает дату окончания периода из доступных форм."""
        if self.period_end:
            return self.period_end
        for stmt in (
            self.balance_sheet,
            self.income_statement,
            self.cash_flow,
            self.debt_note,
        ):
            if stmt is not None and stmt.period_end:
                return stmt.period_end
        return "unknown"


def iter_statement_metrics(
    statement: BaseModel,
) -> list[tuple[str, MetricItem, float]]:
    """Разворачивает Pydantic-форму в плоский список `(metric_name, MetricItem, scale_multiplier)`."""
    scale = float(getattr(statement, "scale_multiplier", 1.0))
    items: list[tuple[str, MetricItem, float]] = []

    for field_name in type(statement).model_fields:
        val = getattr(statement, field_name)
        if isinstance(val, MetricItem):
            items.append((field_name, val, scale))
        elif field_name == "maturity_schedule" and isinstance(val, list):
            for bucket in val:
                if isinstance(bucket, DebtMaturityBucket):
                    metric_name = f"debt_maturity_{bucket.bucket_key}"
                    items.append((metric_name, bucket.item, scale))

    return items
