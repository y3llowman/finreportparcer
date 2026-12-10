"""Детерминированная бухгалтерская валидация извлеченных форм МСФО с расчетом точных расхождений."""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field

from src.schemas import (
    BalanceSheet,
    CashFlowStatement,
    DebtNote,
    IncomeStatement,
    MetricItem,
    ParsedIFRSReport,
)

logger = logging.getLogger(__name__)

IssueScope = Literal[
    "balance_sheet",
    "income_statement",
    "cash_flow",
    "debt_note",
    "cross_statement",
]


IssueSeverity = Literal["error", "warning"]


class ValidationIssue(BaseModel):
    """Одна конкретная бухгалтерская ошибка (`error`) или мягкое предупреждение (`warning`)."""

    scope: IssueScope
    rule_id: str
    message: str
    severity: IssueSeverity = "error"
    expected: float | None = None
    actual: float | None = None
    diff: float | None = None
    affected_statements: list[str] = Field(default_factory=list)

    def format_for_prompt(self) -> str:
        prefix = f"[{self.rule_id}]" if self.severity == "error" else f"[WARN:{self.rule_id}]"
        if self.expected is not None and self.actual is not None and self.diff is not None:
            return (
                f"{prefix} {self.message} "
                f"(ожидалось={self.expected:,.2f}, получено={self.actual:,.2f}, diff={self.diff:+,.2f})"
            )
        return f"{prefix} {self.message}"


class ValidationResult(BaseModel):
    """Итог детерминированной валидации отчета."""

    is_valid: bool
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def issues_for_statement(
        self, statement_type: str, *, only_errors: bool = True
    ) -> list[ValidationIssue]:
        return [
            i
            for i in self.issues
            if statement_type in i.affected_statements
            and (not only_errors or i.severity == "error")
        ]


_SUSPICIOUS_RAW_LABEL_RE = re.compile(r"^[\s\d,.\-–—()+/%]*$")


def _check_suspicious_raw_labels(
    stmt: BalanceSheet | IncomeStatement | CashFlowStatement,
    *,
    scope: IssueScope,
    rule_prefix: str,
    affected_statements: list[str],
) -> list[ValidationIssue]:
    """Проверяет, что LLM не подставлял числа наугад из таблицы без названий строк (`raw_label == '42 636'`)."""
    populated: list[tuple[str, str]] = []
    for fname in type(stmt).model_fields:
        val = getattr(stmt, fname, None)
        if isinstance(val, MetricItem) and val.value is not None:
            populated.append((fname, (val.raw_label or "").strip()))

    if len(populated) < 2:
        return []

    suspicious = [
        f"{fname}={label!r}"
        for fname, label in populated
        if label and _SUSPICIOUS_RAW_LABEL_RE.match(label)
    ]
    if len(suspicious) >= 1 and len(suspicious) / len(populated) >= 0.5:
        return [
            ValidationIssue(
                scope=scope,
                rule_id=f"{rule_prefix}_suspicious_raw_labels",
                message=(
                    f"Подозрительные raw_label без текста статьи ({', '.join(suspicious[:4])}): "
                    "возможно, таблица потеряла левую колонку названий строк при OCR"
                ),
                severity="error",
                affected_statements=affected_statements,
            )
        ]
    return []


def _val(item: MetricItem | None) -> float | None:
    return item.value if item is not None else None


def _check_equal(
    issues: list[ValidationIssue],
    *,
    scope: IssueScope,
    rule_id: str,
    description: str,
    expected: float,
    actual: float,
    tolerance: float,
    affected_statements: list[str],
    severity: IssueSeverity = "error",
) -> None:
    diff = actual - expected
    if abs(diff) > tolerance:
        issues.append(
            ValidationIssue(
                scope=scope,
                rule_id=rule_id,
                message=description,
                severity=severity,
                expected=expected,
                actual=actual,
                diff=diff,
                affected_statements=affected_statements,
            )
        )


def validate_balance_sheet(
    bs: BalanceSheet, tolerance: float = 2.0
) -> list[ValidationIssue]:
    """Проверяет внутренние тождества Бухгалтерского баланса."""
    issues: list[ValidationIssue] = []
    affected = ["balance_sheet"]
    issues.extend(
        _check_suspicious_raw_labels(
            bs, scope="balance_sheet", rule_prefix="bs", affected_statements=affected
        )
    )

    missing_sev: IssueSeverity = "warning" if bs.is_redacted else "error"
    for field_name in ("total_assets", "total_liabilities", "total_equity", "cash_and_equivalents"):
        if _val(getattr(bs, field_name)) is None:
            issues.append(
                ValidationIssue(
                    scope="balance_sheet",
                    rule_id=f"bs_missing_{field_name}",
                    message=(
                        f"Отсутствует показатель Баланса (скрыт в закрытой отчетности): {field_name}"
                        if bs.is_redacted
                        else f"Отсутствует обязательный показатель Баланса: {field_name}"
                    ),
                    severity=missing_sev,
                    affected_statements=affected,
                )
            )

    total_assets = _val(bs.total_assets)
    total_liabilities = _val(bs.total_liabilities)
    total_equity = _val(bs.total_equity)
    total_l_and_e = _val(bs.total_liabilities_and_equity)

    # 1. Итого активы == Итого обязательства + Итого капитал
    if total_assets is not None and total_liabilities is not None and total_equity is not None:
        _check_equal(
            issues,
            scope="balance_sheet",
            rule_id="bs_assets_eq_liab_plus_equity",
            description="Итого активы != Итого обязательства + Итого капитал",
            expected=total_liabilities + total_equity,
            actual=total_assets,
            tolerance=tolerance,
            affected_statements=affected,
        )

    if total_assets is not None and total_l_and_e is not None:
        _check_equal(
            issues,
            scope="balance_sheet",
            rule_id="bs_assets_eq_total_liab_and_equity",
            description="Итого активы != Итого обязательства и капитал",
            expected=total_l_and_e,
            actual=total_assets,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 2. Оборотные активы + Внеоборотные активы == Итого активы
    cur_assets = _val(bs.total_current_assets)
    noncur_assets = _val(bs.total_non_current_assets)
    if cur_assets is not None and noncur_assets is not None and total_assets is not None:
        _check_equal(
            issues,
            scope="balance_sheet",
            rule_id="bs_assets_breakdown",
            description="Оборотные активы + Внеоборотные активы != Итого активы",
            expected=total_assets,
            actual=cur_assets + noncur_assets,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 3. Краткосрочные обязательства + Долгосрочные обязательства == Итого обязательства
    cur_liab = _val(bs.total_current_liabilities)
    noncur_liab = _val(bs.total_non_current_liabilities)
    if cur_liab is not None and noncur_liab is not None and total_liabilities is not None:
        _check_equal(
            issues,
            scope="balance_sheet",
            rule_id="bs_liabilities_breakdown",
            description="Краткосрочные обязательства + Долгосрочные обязательства != Итого обязательства",
            expected=total_liabilities,
            actual=cur_liab + noncur_liab,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 4. Капитал акционеров + НДУ == Итого капитал
    eq_owners = _val(bs.equity_attributable_to_owners)
    nci = _val(bs.non_controlling_interest)
    if eq_owners is not None and nci is not None and total_equity is not None:
        _check_equal(
            issues,
            scope="balance_sheet",
            rule_id="bs_equity_breakdown",
            description="Капитал акционеров + Неконтролирующая доля != Итого капитал",
            expected=total_equity,
            actual=eq_owners + nci,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 5. Компоненты капитала акционеров (проверка на сдвиг строк или пропуск Накопленной прибыли/убытка)
    share_cap = _val(bs.share_capital)
    retained = _val(bs.retained_earnings_and_reserves)
    treasury = _val(bs.treasury_shares) or 0.0
    perpetual = _val(bs.perpetual_bonds) or 0.0
    target_owners = (
        eq_owners
        if eq_owners is not None
        else (total_equity - nci if total_equity is not None and nci is not None else total_equity)
    )
    if share_cap is not None and retained is not None:
        comp_sum = share_cap + treasury + perpetual + retained
        if target_owners is not None:
            _check_equal(
                issues,
                scope="balance_sheet",
                rule_id="bs_equity_components",
                description=(
                    "Сумма компонентов капитала (Уставный + Нераспределенная прибыль и др.) "
                    "расходится с итогом капитала акционеров (проверьте сдвиг строк или неучтенный резерв)"
                ),
                expected=target_owners,
                actual=comp_sum,
                tolerance=tolerance,
                affected_statements=affected,
                severity="warning",
            )
    elif share_cap is not None and retained is None and target_owners is not None:
        # Если блок Капитал открыт (есть share_capital и target_owners), но пропущена нераспределенная прибыль/убыток
        partial_sum = share_cap + treasury + perpetual
        if abs(partial_sum - target_owners) > max(tolerance, abs(target_owners) * 0.25):
            issues.append(
                ValidationIssue(
                    scope="balance_sheet",
                    rule_id="bs_missing_retained_earnings",
                    message=(
                        "В открытом блоке Капитала отсутствует строка `retained_earnings_and_reserves` "
                        "(Нераспределенная прибыль / Накопленный убыток), хотя сумма прочих статей сильно расходится с итогом капитала"
                    ),
                    severity="error",
                    expected=target_owners,
                    actual=partial_sum,
                    diff=partial_sum - target_owners,
                    affected_statements=affected,
                )
            )

    # 6. Sanity-check: Денежные средства не могут превышать Итого оборотные активы
    bs_cash = _val(bs.cash_and_equivalents)
    if bs_cash is not None and cur_assets is not None and bs_cash > cur_assets + tolerance:
        _check_equal(
            issues,
            scope="balance_sheet",
            rule_id="bs_cash_exceeds_current_assets",
            description=(
                "Денежные средства превышают Итого оборотные активы — вероятен сдвиг колонки/строки "
                "или подстановка чужого числа в закрытую по ПП РФ № 1102 строку"
            ),
            expected=cur_assets,
            actual=bs_cash,
            tolerance=tolerance,
            affected_statements=affected,
            severity="error",
        )

    return issues


def validate_income_statement(
    inc: IncomeStatement, tolerance: float = 2.0
) -> list[ValidationIssue]:
    """Проверяет ключевые итоги ОПУ (`operating_profit`, `profit_before_tax`, `net_profit`)."""
    issues: list[ValidationIssue] = []
    affected = ["income_statement"]
    issues.extend(
        _check_suspicious_raw_labels(
            inc, scope="income_statement", rule_prefix="is", affected_statements=affected
        )
    )

    missing_sev: IssueSeverity = "warning" if inc.is_redacted else "error"
    for field_name in ("revenue", "profit_before_tax", "net_profit"):
        if _val(getattr(inc, field_name)) is None:
            issues.append(
                ValidationIssue(
                    scope="income_statement",
                    rule_id=f"is_missing_{field_name}",
                    message=(
                        f"Отсутствует показатель ОПУ (скрыт в закрытой отчетности): {field_name}"
                        if inc.is_redacted
                        else f"Отсутствует обязательный показатель ОПУ: {field_name}"
                    ),
                    severity=missing_sev,
                    affected_statements=affected,
                )
            )

    revenue = _val(inc.revenue)
    cost_of_sales = _val(inc.cost_of_sales)
    gross_profit = _val(inc.gross_profit)
    opex = _val(inc.operating_expenses)
    impairment = _val(inc.impairment_loss_financial_assets)
    other_op = _val(inc.other_operating_income_expense)
    op_profit = _val(inc.operating_profit)
    fin_inc = _val(inc.finance_income)
    fin_exp = _val(inc.finance_expenses)
    assoc = _val(inc.share_of_profit_of_associates)
    fx_gl = _val(inc.fx_gain_loss)
    other_nonop = _val(inc.other_non_operating_income_expense)
    pbt = _val(inc.profit_before_tax)

    # 1a. Валовая прибыль = Выручка + Себестоимость (если обе строки присутствуют)
    if revenue is not None and cost_of_sales is not None and gross_profit is not None:
        _check_equal(
            issues,
            scope="income_statement",
            rule_id="is_gross_profit",
            description="Выручка + Себестоимость != Валовая прибыль",
            expected=gross_profit,
            actual=revenue + cost_of_sales,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 1b. Операционная прибыль:
    # В МСФО бывает одноступенчатый ОПУ (Выручка + Опер. расходы = Опер. прибыль) и многоступенчатый
    # (с Себестоимостью, Коммерческими, Административными, Прочими и Долей в СП выше опер. прибыли).
    # Поэтому проверяем несколько допустимых вариантов, а расхождение по промежуточным расходам
    # (когда ключевые итоги op_profit -> pbt -> net_profit бьются) помечаем мягким warning.
    if revenue is not None and opex is not None and op_profit is not None:
        base_top = gross_profit if gross_profit is not None else (
            revenue + cost_of_sales if cost_of_sales is not None else revenue
        )
        op_candidates = [
            base_top + opex + (impairment or 0.0) + (other_op or 0.0),
            base_top + opex + (impairment or 0.0) + (other_op or 0.0) + (assoc or 0.0) + (other_nonop or 0.0),
        ]
        if all(abs(c - op_profit) > tolerance for c in op_candidates):
            closest_op = min(op_candidates, key=lambda c: abs(c - op_profit))
            _check_equal(
                issues,
                scope="income_statement",
                rule_id="is_operating_profit",
                description="Промежуточные статьи до операционной прибыли не сходятся в точную сумму (возможны неучтенные в схеме подстроки расходов)",
                expected=op_profit,
                actual=closest_op,
                tolerance=tolerance,
                affected_statements=affected,
                severity="warning",
            )

    # 2. Прибыль до налогообложения:
    # Поддерживаем оба стандарта МСФО: когда доля в СП/прочие стоят НИЖЕ операционной прибыли (Газпром)
    # И когда они уже включены ВЫШЕ операционной прибыли (Инкаб и большинство промкомпаний).
    if op_profit is not None and pbt is not None and any(
        v is not None for v in (fin_inc, fin_exp, assoc, fx_gl, other_nonop)
    ):
        pbt_fin_only = op_profit + (fin_inc or 0.0) + (fin_exp or 0.0)
        pbt_with_fx = pbt_fin_only + (fx_gl or 0.0)
        pbt_with_all = pbt_with_fx + (assoc or 0.0) + (other_nonop or 0.0)
        pbt_with_assoc = pbt_fin_only + (assoc or 0.0)
        pbt_candidates = [pbt_fin_only, pbt_with_fx, pbt_with_all, pbt_with_assoc]

        if all(abs(c - pbt) > tolerance for c in pbt_candidates):
            closest_pbt = min(pbt_candidates, key=lambda c: abs(c - pbt))
            # В закрытой отчетности (ПП РФ № 1102) часть финансовых статей (например, процентные расходы)
            # может быть скрыта между операционной прибылью и PBT — не считаем это ошибкой парсинга
            pbt_sev: IssueSeverity = (
                "warning"
                if (inc.is_redacted and (fin_inc is None or fin_exp is None))
                else "error"
            )
            _check_equal(
                issues,
                scope="income_statement",
                rule_id="is_profit_before_tax",
                description="Операционная прибыль + финансовые/ассоциированные статьи != Прибыль до налогообложения",
                expected=pbt,
                actual=closest_pbt,
                tolerance=tolerance,
                affected_statements=affected,
                severity=pbt_sev,
            )

    # 3. Разбивка налога на прибыль
    cur_tax = _val(inc.current_income_tax)
    def_tax = _val(inc.deferred_income_tax)
    total_tax = _val(inc.income_tax_expense)
    if cur_tax is not None and def_tax is not None and total_tax is not None:
        _check_equal(
            issues,
            scope="income_statement",
            rule_id="is_income_tax_breakdown",
            description="Текущий налог + Отложенный налог != Итого налог на прибыль",
            expected=total_tax,
            actual=cur_tax + def_tax,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 4. Чистая прибыль = Прибыль до налогообложения + Налог на прибыль
    net_profit = _val(inc.net_profit)
    if pbt is not None and total_tax is not None and net_profit is not None:
        _check_equal(
            issues,
            scope="income_statement",
            rule_id="is_net_profit",
            description="Прибыль до налогообложения + Налог на прибыль != Чистая прибыль",
            expected=net_profit,
            actual=pbt + total_tax,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 5. Распределение чистой прибыли (акционеры + НДУ)
    np_owners = _val(inc.net_profit_attributable_to_owners)
    np_nci = _val(inc.net_profit_nci)
    if np_owners is not None and np_nci is not None and net_profit is not None:
        _check_equal(
            issues,
            scope="income_statement",
            rule_id="is_net_profit_attribution",
            description="Прибыль акционеров + Прибыль НДУ != Чистая прибыль",
            expected=net_profit,
            actual=np_owners + np_nci,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 6. Совокупный доход = Чистая прибыль + Прочий совокупный доход
    oci = _val(inc.other_comprehensive_income)
    tci = _val(inc.total_comprehensive_income)
    if net_profit is not None and oci is not None and tci is not None:
        _check_equal(
            issues,
            scope="income_statement",
            rule_id="is_total_comprehensive_income",
            description="Чистая прибыль + Прочий совокупный доход != Совокупный доход за период",
            expected=tci,
            actual=net_profit + oci,
            tolerance=tolerance,
            affected_statements=affected,
        )

    return issues


def validate_cash_flow(
    cf: CashFlowStatement, tolerance: float = 2.0
) -> list[ValidationIssue]:
    """Проверяет полноту и внутреннюю сходимость Отчета о движении денежных средств."""
    issues: list[ValidationIssue] = []
    affected = ["cash_flow"]
    issues.extend(
        _check_suspicious_raw_labels(
            cf, scope="cash_flow", rule_prefix="cf", affected_statements=affected
        )
    )

    missing_sev: IssueSeverity = "warning" if cf.is_redacted else "error"
    for field_name in (
        "operating_cash_flow",
        "investing_cash_flow",
        "financing_cash_flow",
        "cash_end_of_period",
    ):
        if _val(getattr(cf, field_name)) is None:
            issues.append(
                ValidationIssue(
                    scope="cash_flow",
                    rule_id=f"cf_missing_{field_name}",
                    message=(
                        f"Отсутствует показатель ДДС (скрыт в закрытой отчетности): {field_name}"
                        if cf.is_redacted
                        else f"Отсутствует обязательный показатель ДДС: {field_name}"
                    ),
                    severity=missing_sev,
                    affected_statements=affected,
                )
            )

    # При прямом методе ДДС (Поступления / Платежи) стартовой строки прибыли нет — это мягкое предупреждение
    if _val(cf.starting_profit) is None:
        issues.append(
            ValidationIssue(
                scope="cash_flow",
                rule_id="cf_missing_starting_profit",
                message="Отсутствует стартовая прибыль в ДДС (нормально для прямого метода ДДС)",
                severity="warning",
                affected_statements=affected,
            )
        )

    ocf = _val(cf.operating_cash_flow)
    icf = _val(cf.investing_cash_flow)
    fcf = _val(cf.financing_cash_flow)
    fx = _val(cf.fx_effect_on_cash)
    net_change = _val(cf.net_change_in_cash)
    cash_beg = _val(cf.cash_beginning_of_period)
    cash_end = _val(cf.cash_end_of_period)

    # 0. Семантическая защита: `operating_cash_flow` НЕ может быть промежуточной строкой "до уплаты налогов/процентов/изменений ОК"
    if cf.operating_cash_flow is not None and cf.operating_cash_flow.value is not None:
        ocf_lbl = (cf.operating_cash_flow.raw_label or "").lower()
        _SUBTOTAL_MARKERS = (
            "до уплаты налог",
            "до уплаты процент",
            "до изменения рабочего капитала",
            "до изменений в оборотном капитале",
            "до изменений оборотного капитала",
            "без учета изменений",
            "before income tax",
            "before tax",
            "before working capital",
        )
        if any(m in ocf_lbl for m in _SUBTOTAL_MARKERS):
            issues.append(
                ValidationIssue(
                    scope="cash_flow",
                    rule_id="cf_ocf_subtotal_misclassified",
                    message=(
                        f"В `operating_cash_flow` ошибочно попала промежуточная строка ({cf.operating_cash_flow.raw_label!r}), "
                        "а не итоговый чистый операционный денежный поток (если итог закрыт ПП РФ № 1102 — нужно поставить null!)"
                    ),
                    severity="error",
                    affected_statements=affected,
                )
            )

    # 1. Сверка остатка денежных средств: Начало + OCF + ICF + FCF + FX == Конец
    if (
        cash_beg is not None
        and cash_end is not None
        and ocf is not None
        and icf is not None
        and fcf is not None
    ):
        computed_end = cash_beg + ocf + icf + fcf + (fx or 0.0)
        _check_equal(
            issues,
            scope="cash_flow",
            rule_id="cf_cash_reconciliation",
            description="ДС на начало + OCF + ICF + FCF + курсовые разницы != ДС на конец периода",
            expected=cash_end,
            actual=computed_end,
            tolerance=tolerance,
            affected_statements=affected,
        )

    # 2. Сверка чистого изменения ДС (если строка присутствует)
    if net_change is not None and ocf is not None and icf is not None and fcf is not None:
        sum_without_fx = ocf + icf + fcf
        sum_with_fx = sum_without_fx + (fx or 0.0)
        if abs(sum_without_fx - net_change) > tolerance and abs(sum_with_fx - net_change) > tolerance:
            _check_equal(
                issues,
                scope="cash_flow",
                rule_id="cf_net_change_reconciliation",
                description="OCF + ICF + FCF (+ FX) != Чистое изменение денежных средств",
                expected=net_change,
                actual=sum_with_fx,
                tolerance=tolerance,
                affected_statements=affected,
            )

    # 3. Сверка Начало + Чистое изменение (+ FX) == Конец (работает даже при закрытых OCF/ICF!)
    if cash_beg is not None and cash_end is not None and net_change is not None:
        end_no_fx = cash_beg + net_change
        end_with_fx = cash_beg + net_change + (fx or 0.0)
        if abs(end_no_fx - cash_end) > tolerance and abs(end_with_fx - cash_end) > tolerance:
            closest = end_with_fx if abs(end_with_fx - cash_end) <= abs(end_no_fx - cash_end) else end_no_fx
            _check_equal(
                issues,
                scope="cash_flow",
                rule_id="cf_cash_change_vs_balances",
                description="ДС на начало + Чистое изменение (+ FX) != ДС на конец периода",
                expected=cash_end,
                actual=closest,
                tolerance=tolerance,
                affected_statements=affected,
            )

    return issues


def validate_debt_note(
    debt: DebtNote,
    bs: BalanceSheet | None = None,
    tolerance: float = 2.0,
) -> list[ValidationIssue]:
    """Проверяет внутреннюю сходимость примечания по долгу и связку с Балансом."""
    issues: list[ValidationIssue] = []

    gross = _val(debt.total_long_term_debt_gross)
    cur_part = _val(debt.current_portion_of_long_term_debt)
    net = _val(debt.total_long_term_debt_net)

    if gross is not None and cur_part is not None and net is not None:
        # Поддерживаем оба формата Примечания по долгу:
        # 1) Долгосрочный брутто - Текущая часть == Долгосрочный нетто (Газпром)
        # 2) Долгосрочный долг + Краткосрочный долг == Итого долг (Инкаб и др.)
        cand_minus = gross - abs(cur_part)
        cand_plus = gross + abs(cur_part)
        if abs(cand_minus - net) > tolerance and abs(cand_plus - net) > tolerance:
            closest = cand_minus if abs(cand_minus - net) <= abs(cand_plus - net) else cand_plus
            _check_equal(
                issues,
                scope="debt_note",
                rule_id="debt_gross_minus_current_eq_net",
                description="Примечание по долгу: не сходится итог долгосрочного/совокупного долга",
                expected=net,
                actual=closest,
                tolerance=tolerance,
                affected_statements=["debt_note"],
                severity="warning",
            )

    fixed = _val(debt.fixed_rate_debt)
    floating = _val(debt.floating_rate_debt)
    if fixed is not None and floating is not None and gross is not None:
        _check_equal(
            issues,
            scope="debt_note",
            rule_id="debt_fixed_plus_floating_eq_gross",
            description="Долг с фикс. ставкой + Долг с плавающей ставкой != Итого долгосрочный долг (брутто)",
            expected=gross,
            actual=fixed + floating,
            tolerance=tolerance,
            affected_statements=["debt_note"],
            severity="warning",
        )

    if debt.maturity_schedule and net is not None:
        bucket_vals = [b.item.value for b in debt.maturity_schedule if b.item.value is not None]
        if bucket_vals:
            _check_equal(
                issues,
                scope="debt_note",
                rule_id="debt_maturity_sum_eq_net",
                description="Сумма графика погашения != Итого долг в примечании",
                expected=net,
                actual=sum(bucket_vals),
                tolerance=tolerance,
                affected_statements=["debt_note"],
                severity="warning",
            )

    if bs is not None and net is not None and _val(bs.long_term_debt) is not None:
        bs_lt = _val(bs.long_term_debt)
        bs_st = _val(bs.short_term_debt)
        assert bs_lt is not None
        scale_ratio = bs.scale_multiplier / debt.scale_multiplier
        bs_lt_scaled = bs_lt * scale_ratio
        bs_total_debt_scaled = (bs_lt + (bs_st or 0.0)) * scale_ratio

        # Сходится, если примечание соответствует либо долгосрочному долгу, либо сумме долгосрочного + краткосрочного долга
        candidates = [bs_lt_scaled]
        if bs_st is not None:
            candidates.append(bs_total_debt_scaled)
        if all(abs(net - c) > tolerance for c in candidates) and (
            gross is None or all(abs(gross - c) > tolerance for c in candidates)
        ):
            closest = min(candidates, key=lambda c: abs(net - c))
            _check_equal(
                issues,
                scope="cross_statement",
                rule_id="cross_debt_note_eq_bs_lt_debt",
                description="Примечание по долгу не совпадает с кредитами и займами в Балансе",
                expected=closest,
                actual=net,
                tolerance=tolerance,
                affected_statements=["debt_note"],
                severity="warning",
            )

    return issues


def validate_cross_statements(
    report: ParsedIFRSReport, tolerance: float = 2.0
) -> list[ValidationIssue]:
    """Проверяет межтабличные связки между Балансом, ОПУ и ДДС."""
    issues: list[ValidationIssue] = []

    bs = report.balance_sheet
    inc = report.income_statement
    cf = report.cash_flow

    # 1. Стартовая строка ДДС == Прибыль до налогообложения ИЛИ Чистая прибыль из ОПУ
    if cf is not None and inc is not None:
        cf_start = _val(cf.starting_profit)
        is_pbt = _val(inc.profit_before_tax)
        is_np = _val(inc.net_profit)

        if cf_start is not None and (is_pbt is not None or is_np is not None):
            scale_ratio = inc.scale_multiplier / cf.scale_multiplier
            pbt_scaled = is_pbt * scale_ratio if is_pbt is not None else None
            np_scaled = is_np * scale_ratio if is_np is not None else None

            if cf.starting_profit_basis == "profit_before_tax" and pbt_scaled is not None:
                _check_equal(
                    issues,
                    scope="cross_statement",
                    rule_id="cross_cf_start_eq_is_pbt",
                    description="Стартовая прибыль в ДДС != Прибыль до налогообложения в ОПУ",
                    expected=pbt_scaled,
                    actual=cf_start,
                    tolerance=tolerance,
                    affected_statements=["cash_flow", "income_statement"],
                )
            elif cf.starting_profit_basis == "net_profit" and np_scaled is not None:
                _check_equal(
                    issues,
                    scope="cross_statement",
                    rule_id="cross_cf_start_eq_is_net_profit",
                    description="Стартовая прибыль в ДДС != Чистая прибыль в ОПУ",
                    expected=np_scaled,
                    actual=cf_start,
                    tolerance=tolerance,
                    affected_statements=["cash_flow", "income_statement"],
                )
            else:
                candidates = [v for v in (pbt_scaled, np_scaled) if v is not None]
                diffs = [abs(cf_start - c) for c in candidates]
                if min(diffs) > tolerance:
                    closest = candidates[diffs.index(min(diffs))]
                    _check_equal(
                        issues,
                        scope="cross_statement",
                        rule_id="cross_cf_start_eq_is_profit",
                        description=(
                            "Стартовая прибыль в ДДС не совпадает ни с прибылью до налогообложения, "
                            "ни с чистой прибылью из ОПУ"
                        ),
                        expected=closest,
                        actual=cf_start,
                        tolerance=tolerance,
                        affected_statements=["cash_flow", "income_statement"],
                    )

    # 2. Денежные средства на конец периода в ДДС == Денежные средства и эквиваленты в Балансе
    if cf is not None and bs is not None:
        cf_cash_end = _val(cf.cash_end_of_period)
        bs_cash = _val(bs.cash_and_equivalents)
        if cf_cash_end is not None and bs_cash is not None:
            scale_ratio = bs.scale_multiplier / cf.scale_multiplier
            desc = "Денежные средства на конец периода в ДДС != Денежные средства в Балансе"
            if bs.is_redacted:
                desc += (
                    " (Баланс помечен как закрытый по ПП РФ № 1102 — проверьте, не скрыта ли строка "
                    "`Денежные средства` в Балансе и не взято ли ошибочно число из чужого столбца/строки!)"
                )
            _check_equal(
                issues,
                scope="cross_statement",
                rule_id="cross_cf_cash_end_eq_bs_cash",
                description=desc,
                expected=bs_cash * scale_ratio,
                actual=cf_cash_end,
                tolerance=tolerance,
                affected_statements=["cash_flow", "balance_sheet"],
            )

    # 3. Согласованность отчетной даты (`period_end`) между формами (защита от извлечения сравнительного года)
    period_by_stmt: dict[str, str] = {}
    for stype in ("balance_sheet", "income_statement", "cash_flow", "debt_note"):
        stmt = getattr(report, stype, None)
        if stmt is not None and getattr(stmt, "period_end", None):
            period_by_stmt[stype] = str(stmt.period_end).strip()

    unique_periods = sorted(set(period_by_stmt.values()))
    if len(unique_periods) > 1:
        latest_period = unique_periods[-1]
        mismatched = [st for st, pe in period_by_stmt.items() if pe != latest_period]
        issues.append(
            ValidationIssue(
                scope="cross_statement",
                rule_id="cross_period_end_mismatch",
                message=(
                    f"Несоответствие отчетной даты между формами ({period_by_stmt}): "
                    f"формы {mismatched} могли извлечь сравнительный прошлый период вместо {latest_period}"
                ),
                severity="error",
                affected_statements=mismatched,
            )
        )

    return issues


def validate_report(
    report: ParsedIFRSReport, tolerance: float = 2.0
) -> ValidationResult:
    """Запускает все детерминированные бухгалтерские ассерты для `ParsedIFRSReport`."""
    issues: list[ValidationIssue] = []

    if report.balance_sheet is not None:
        issues.extend(validate_balance_sheet(report.balance_sheet, tolerance=tolerance))
    if report.income_statement is not None:
        issues.extend(validate_income_statement(report.income_statement, tolerance=tolerance))
    if report.cash_flow is not None:
        issues.extend(validate_cash_flow(report.cash_flow, tolerance=tolerance))
    if report.debt_note is not None:
        issues.extend(
            validate_debt_note(report.debt_note, bs=report.balance_sheet, tolerance=tolerance)
        )

    issues.extend(validate_cross_statements(report, tolerance=tolerance))

    hard_errors = [i for i in issues if i.severity == "error"]
    soft_warnings = [i for i in issues if i.severity == "warning"]
    is_valid = len(hard_errors) == 0

    if is_valid:
        if soft_warnings:
            logger.info(
                "Валидация пройдена (критических ошибок: 0, мягких предупреждений: %d, допуск ±%.1f).",
                len(soft_warnings),
                tolerance,
            )
            for w in soft_warnings:
                logger.info("  - %s", w.format_for_prompt())
        else:
            logger.info("Валидация пройдена успешно: расхождений не обнаружено (допуск ±%.1f).", tolerance)
    else:
        logger.warning(
            "Валидация выявила %d критических ошибок (и %d предупреждений):",
            len(hard_errors),
            len(soft_warnings),
        )
        for issue in hard_errors:
            logger.warning("  - %s", issue.format_for_prompt())

    return ValidationResult(is_valid=is_valid, issues=issues)
