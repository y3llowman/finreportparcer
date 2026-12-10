"""Самоисправление ошибок OCR/сдвига столбцов через Vision LLM fallback и очередь ручной проверки."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.extractor import render_page_to_png
from src.mapper import LLMClient, STATEMENT_SCHEMAS, STRICT_MAPPING_SYSTEM_PROMPT
from src.schemas import ParsedIFRSReport, StatementType
from src.validator import ValidationIssue, ValidationResult, validate_report

logger = logging.getLogger(__name__)

VISION_HEALING_SYSTEM_PROMPT = (
    STRICT_MAPPING_SYSTEM_PROMPT
    + """

РЕЖИМ ВИЗУАЛЬНОГО САМОИСПРАВЛЕНИЯ (VISION FALLBACK):
- Тебе переданы: (1) оригинальное изображение страницы финансовой отчетности (PNG), (2) ранее извлеченный JSON с ошибками OCR/сдвига колонок, (3) список точных математических расхождений от детерминированного валидатора.
- Истиной является ТОЛЬКО изображение таблицы! Не доверяй ранее извлеченному JSON там, где OCR потерял названия строк или сдвинул колонки.
- Внимательно проследи соответствие каждой строки её числовой колонке САМОГО СВЕЖЕГО (самого позднего по дате) периода — обязательно сверь год/дату в заголовке столбца и не бери сравнительный прошлый период (включая 2-й и 3-й столбцы!).
- Если на изображении блок строк закрыт плашкой «Информация не подлежит раскрытию / Сведения не раскрываются» (ПП РФ № 1102 / № 1587) — ОБЯЗАТЕЛЬНО ставь `null` для всех закрытых строк и `is_redacted = true`! НЕ подставляй в закрытую строку число из чужого столбца, из строки «Итого» или из промежуточной строки («до уплаты налогов и процентов»).
- Если в колонке самого свежего периода стоит прочерк `-` / `—` или пусто, а число стоит только в колонке прошлого года — ставь `null`!
- По-прежнему СТРОГО ЗАПРЕЩЕНО придумывать или вычислять суммы — переноси только реально напечатанные на изображении числа!
"""
)


@dataclass
class HealingOutcome:
    """Итог работы цикла валидации и самоисправления."""

    report: ParsedIFRSReport
    validation: ValidationResult
    attempts_used: int = 0
    healed_statements: list[str] = field(default_factory=list)
    review_file: Path | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


def _select_statements_to_heal(
    issues: list[ValidationIssue],
    routed_pages: dict[str, list[int]],
    *,
    attempt: int = 1,
    report: ParsedIFRSReport | None = None,
) -> list[StatementType]:
    """Определяет, какие формы нужно перепарсить через Vision LLM (только по критическим ошибкам `error`).

    Логика межтабличных (`cross_statement`) ошибок:
    - Если `cross_cf_cash_end_eq_bs_cash` сработал при закрытом Балансе (`bs.is_redacted`) ИЛИ сильном
      расхождении (>50%), Баланс включается в healing СРАЗУ на 1-й попытке (иначе ложное число в Балансе
      вроде чужой колонки 2021 г. никогда не исправится, пока чинится только ДДС!).
    - На попытке `attempt >= 2` (эскалация) для любой неустранённой `cross_statement` ошибки перепарсиваются
      ВСЕ затронутые формы (`affected_statements`), а не только secondary.
    """
    hard_issues = [i for i in issues if i.severity == "error"]
    direct_failing: set[str] = set()
    for issue in hard_issues:
        if issue.scope in STATEMENT_SCHEMAS:
            direct_failing.add(issue.scope)

    targets: set[str] = set(direct_failing)

    bs_redacted = bool(
        report is not None
        and report.balance_sheet is not None
        and getattr(report.balance_sheet, "is_redacted", False)
    )

    for issue in hard_issues:
        if issue.scope != "cross_statement":
            continue
        affected = [s for s in issue.affected_statements if s in STATEMENT_SCHEMAS]
        if attempt >= 2:
            # Эскалация: на 2-й+ попытке чиним ВСЕ затронутые формы
            targets.update(affected)
            continue
        if issue.rule_id == "cross_cf_cash_end_eq_bs_cash":
            # При расхождении кэша BS vs CF (особенно в закрытом Балансе или при кратном расхождении)
            # чиним обе стороны, чтобы не зациклиться на исправном ДДС при битом Балансе
            large_gap = (
                issue.expected is not None
                and issue.actual is not None
                and abs(issue.expected - issue.actual) > max(abs(issue.actual), 1.0) * 0.5
            )
            if bs_redacted or large_gap:
                targets.update(affected)
                continue
        if any(s in direct_failing for s in affected):
            continue
        secondary = [s for s in affected if s in ("cash_flow", "debt_note")]
        targets.update(secondary or affected)

    ordered: list[StatementType] = []
    for stype in ("balance_sheet", "income_statement", "cash_flow", "debt_note"):
        if stype in targets and routed_pages.get(stype):
            ordered.append(stype)  # type: ignore[arg-type]
    return ordered


def _assign_statement_statuses(
    report: ParsedIFRSReport,
    validation: ValidationResult,
    healed_statements: list[str],
) -> None:
    """Проставляет независимый статус валидации для КАЖДОЙ формы (чтобы ошибка в одной форме не портила остальные)."""
    statuses: dict[str, str] = {}
    for stype in ("balance_sheet", "income_statement", "cash_flow", "debt_note"):
        if getattr(report, stype) is None:
            continue
        stmt_errors = validation.issues_for_statement(stype, only_errors=True)
        if stmt_errors:
            statuses[stype] = "needs_review"
        elif stype in healed_statements:
            statuses[stype] = "healed"
        else:
            statuses[stype] = "validated"
    report.statement_statuses = statuses  # type: ignore[assignment]


def _build_vision_healing_prompt(
    statement_type: StatementType,
    previous_json: str,
    issues: list[ValidationIssue],
    page_nums: list[int],
) -> str:
    issues_text = "\n".join(f"- {i.format_for_prompt()}" for i in issues)
    return (
        f"Исправь извлечение формы `{statement_type}` по приложенным изображениям страниц {page_nums}.\n\n"
        f"Обнаруженные математические расхождения (нужно устранить, корректно прочитав таблицу с картинки):\n"
        f"{issues_text}\n\n"
        f"Ранее извлеченный JSON (может содержать сдвиг столбцов или потерянные строки из-за OCR):\n"
        f"```json\n{previous_json}\n```\n\n"
        f"Прочитай таблицу напрямую с изображения и верни исправленный JSON строго по схеме `{statement_type}`."
    )


def _sanitize_filename_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()) or "unknown"


def save_to_review_queue(
    report: ParsedIFRSReport,
    validation: ValidationResult,
    review_queue_dir: str | Path,
    history: list[dict[str, Any]],
) -> Path:
    """Сохраняет не прошедший валидацию отчет в review_queue/<ticker>_<period>.json."""
    out_dir = Path(review_queue_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ticker_safe = _sanitize_filename_part(report.ticker)
    period_safe = _sanitize_filename_part(report.infer_period_end())
    out_path = out_dir / f"{ticker_safe}_{period_safe}.json"

    payload = {
        "status": "needs_review",
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "ticker": report.ticker,
        "period_end": report.infer_period_end(),
        "source_file": report.source_file,
        "file_hash": report.file_hash,
        "issues": [issue.model_dump() for issue in validation.issues],
        "healing_history": history,
        "report": report.model_dump(),
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.error(
        "Отчет не прошел валидацию после ретраев -> сохранен в очередь проверки: %s",
        out_path,
    )
    return out_path


def validate_and_heal(
    report: ParsedIFRSReport,
    pdf_path: str | Path,
    llm_client: LLMClient,
    *,
    max_attempts: int = 2,
    dpi: int = 220,
    tolerance: float = 2.0,
    review_queue_dir: str | Path = "review_queue",
) -> HealingOutcome:
    """Валидирует отчет и при ошибках запускает до `max_attempts` попыток Vision LLM fallback."""
    validation = validate_report(report, tolerance=tolerance)
    if validation.is_valid:
        report.validation_status = "validated"
        _assign_statement_statuses(report, validation, [])
        return HealingOutcome(report=report, validation=validation, attempts_used=0)

    history: list[dict[str, Any]] = []
    healed_statements: list[str] = []

    for attempt in range(1, max_attempts + 1):
        targets = _select_statements_to_heal(
            validation.issues,
            report.routed_pages,
            attempt=attempt,
            report=report,
        )
        if not targets:
            logger.warning(
                "Нет страниц в routed_pages для автоматического исправления ошибок (попытка %d).",
                attempt,
            )
            break

        logger.info(
            "Self-healing попытка %d/%d: перепарсинг форм %s через Vision LLM (DPI=%d)...",
            attempt,
            max_attempts,
            targets,
            dpi,
        )

        attempt_log: dict[str, Any] = {
            "attempt": attempt,
            "targets": list(targets),
            "issues_before": [i.model_dump() for i in validation.issues],
        }

        for stype in targets:
            page_indices = report.routed_pages.get(stype, [])
            if not page_indices:
                continue

            images_png = [
                render_page_to_png(
                    pdf_path,
                    page_idx=idx,
                    dpi=dpi,
                    orientation_angle=report.page_orientations.get(idx, 0),
                )
                for idx in page_indices
            ]
            current_obj = getattr(report, stype)
            previous_json = (
                current_obj.model_dump_json(indent=2)
                if current_obj is not None
                else "{}"
            )
            relevant_issues = validation.issues_for_statement(stype) or validation.issues

            prompt = _build_vision_healing_prompt(
                statement_type=stype,
                previous_json=previous_json,
                issues=relevant_issues,
                page_nums=[i + 1 for i in page_indices],
            )
            schema_cls = STATEMENT_SCHEMAS[stype]
            logger.info(
                "Отправка %d PNG (стр. %s) в Vision LLM для формы '%s'...",
                len(images_png),
                [i + 1 for i in page_indices],
                stype,
            )
            healed_obj = llm_client.parse_vision_structured(
                system_prompt=VISION_HEALING_SYSTEM_PROMPT,
                user_prompt=prompt,
                images_png=images_png,
                response_model=schema_cls,
            )
            if current_obj is not None and getattr(current_obj, "is_redacted", False):
                healed_obj.is_redacted = True  # type: ignore[attr-defined]
            setattr(report, stype, healed_obj)
            if stype not in healed_statements:
                healed_statements.append(stype)

        report.period_end = report.infer_period_end()
        validation = validate_report(report, tolerance=tolerance)
        attempt_log["issues_after"] = [i.model_dump() for i in validation.issues]
        history.append(attempt_log)

        if validation.is_valid:
            report.validation_status = "healed"
            _assign_statement_statuses(report, validation, healed_statements)
            logger.info(
                "Self-healing успешен на попытке %d/%d! Исправлены формы: %s",
                attempt,
                max_attempts,
                healed_statements,
            )
            return HealingOutcome(
                report=report,
                validation=validation,
                attempts_used=attempt,
                healed_statements=healed_statements,
                history=history,
            )

    # Все попытки исчерпаны, но критические ассерты все еще падают -> review_queue
    # При этом формы, которые прошли валидацию чисто, сохраняют свой статус 'validated'/'healed'!
    report.validation_status = "needs_review"
    _assign_statement_statuses(report, validation, healed_statements)
    review_path = save_to_review_queue(
        report=report,
        validation=validation,
        review_queue_dir=review_queue_dir,
        history=history,
    )
    return HealingOutcome(
        report=report,
        validation=validation,
        attempts_used=len(history),
        healed_statements=healed_statements,
        review_file=review_path,
        history=history,
    )
