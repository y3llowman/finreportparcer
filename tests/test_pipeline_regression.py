"""Регрессионные тесты исправлений пайплайна МСФО (инциденты аудита IRKT / ПП РФ № 1102)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pymupdf

from src.extractor import (
    ExtractedDocument,
    ExtractedPage,
    extract_publication_date_from_document,
    format_paddleocr_boxes_to_markdown,
)
from src.mapper import has_redaction_markers, map_document, route_pages
from src.schemas import (
    BalanceSheet,
    CashFlowStatement,
    IncomeStatement,
    MetricItem,
    ParsedIFRSReport,
)
from src.self_healing import _select_statements_to_heal, validate_and_heal
from src.storage import save_report_pit
from src.validator import (
    validate_balance_sheet,
    validate_cash_flow,
    validate_income_statement,
    validate_report,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
IRKT_REPORTS_DIR = REPO_ROOT / "reports" / "ПАО ЯКОВЛЕВ"
PIT_DB_PATH = REPO_ROOT / "data" / "ifrs_pit.sqlite"


def _m(val: float | None, label: str = "строка", page: int = 5) -> MetricItem:
    return MetricItem(value=val, raw_label=label, page_num=page)


def _page(idx: int, md: str) -> ExtractedPage:
    return ExtractedPage(
        page_idx=idx,
        page_num=idx + 1,
        page_type="scan",
        markdown=md,
        source="paddleocr_vl",
        chars=len(md),
        images=1,
        img_coverage=0.9,
        reason="test",
    )


class _DummyLLMClient:
    """Мок LLMClient для проверки промптов и цикла Vision self-healing без сетевых вызовов."""

    def __init__(
        self,
        text_responses: dict[str, Any] | None = None,
        vision_responses: dict[str, Any] | None = None,
    ) -> None:
        self.text_responses = text_responses or {}
        self.vision_responses = vision_responses or {}
        self.text_calls: list[tuple[str, str, str]] = []
        self.vision_calls: list[tuple[str, str, str]] = []

    def parse_structured(self, system_prompt: str, user_prompt: str, response_model: type[Any]) -> Any:
        name = response_model.__name__
        self.text_calls.append((name, system_prompt, user_prompt))
        if name in self.text_responses:
            return self.text_responses[name]
        raise KeyError(f"Unexpected text parse_structured call for {name}")

    def parse_vision_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        images_png: list[bytes],
        response_model: type[Any],
    ) -> Any:
        name = response_model.__name__
        self.vision_calls.append((name, system_prompt, user_prompt))
        if name in self.vision_responses:
            return self.vision_responses[name]
        raise KeyError(f"Unexpected vision call for {name}")


class TestRedactionDetectionAndRouting(unittest.TestCase):
    def test_redaction_markers_detects_all_decree_and_irkut_variants(self) -> None:
        positive_samples = [
            "Сведения не раскрываются в соответствии с Постановлением Правительства РФ от 04.07.2023 № 1102.",
            "На основании Постановления Правительства РФ № 1587 доступ ограничен.",
            "В соответствии с ПП РФ № 416 информация раскрыта в неполном объеме.",
            "Данные раскрыты с изъятиями согласно постановлению № 1490.",
            "Сведения не подлежат раскрытию (ограничение раскрытия информации).",
            "И н ф о р м а ц и я  н е  р а с к р ы в а е т с я",
        ]
        for text in positive_samples:
            with self.subTest(text=text[:45]):
                self.assertTrue(has_redaction_markers(text))

        self.assertFalse(
            has_redaction_markers(
                "Консолидированный отчет о финансовом положении по состоянию на 31 декабря 2024 года. Выручка 100 000."
            )
        )

    def test_route_pages_includes_second_page_other_comprehensive_income(self) -> None:
        pages = [
            _page(0, "Аудиторское заключение независимого аудитора"),
            _page(1, "Консолидированный отчет о финансовом положении\nАктивы\nИтого активы | 100 | 90"),
            _page(2, "Консолидированный отчет о прибылях и убытках\nВыручка | 50 | 40\nПрибыль за год | 10 | 8"),
            _page(
                3,
                "Консолидированный отчет о прочем совокупном доходе\n"
                "Прочий совокупный доход | 2 | 1\n"
                "Итого совокупный доход за год | 12 | 9",
            ),
            _page(4, "Консолидированный отчет о движении денежных средств\nДенежные потоки от операционной деятельности"),
        ]
        routed = route_pages(pages)
        self.assertIn(2, routed["income_statement"])
        self.assertIn(3, routed["income_statement"])
        self.assertEqual(routed["balance_sheet"], [1])
        self.assertEqual(routed["cash_flow"], [4])

    def test_map_document_injects_redaction_warning_before_llm_call(self) -> None:
        # Оговорка о ПП РФ № 1102 стоит только на стр. 1 (аудиторское заключение),
        # а на стр. 2 (Баланс) её нет — парсер всё равно обязан предупредить LLM ДО вызова!
        doc = ExtractedDocument(
            pdf_path="dummy.pdf",
            file_hash="abc123",
            total_pages=2,
            pages=[
                _page(
                    0,
                    "Аудиторское заключение. Сведения не раскрываются в соответствии с "
                    "Постановлением Правительства РФ от 04.07.2023 № 1102.",
                ),
                _page(
                    1,
                    "Консолидированный отчет о финансовом положении на 30 июня 2023 года\n"
                    "В млн руб.\nИтого активы | 500 000 | 450 000\nИтого капитал и обязательства | 500 000 | 450 000",
                ),
            ],
        )
        bs_stub = BalanceSheet(
            period_end="2023-06-30",
            total_assets=_m(500000, "Итого активы", 2),
            total_liabilities_and_equity=_m(500000, "Итого капитал и обязательства", 2),
        )
        llm = _DummyLLMClient(text_responses={"BalanceSheet": bs_stub})
        report = map_document(
            extracted_doc=doc,
            ticker="IRKT",
            llm_client=llm,
            routed_pages={"balance_sheet": [1], "income_statement": [], "cash_flow": [], "debt_note": []},
        )
        self.assertIsNotNone(report.balance_sheet)
        assert report.balance_sheet is not None
        self.assertTrue(report.balance_sheet.is_redacted)
        self.assertEqual(len(llm.text_calls), 1)
        _, _, user_prompt = llm.text_calls[0]
        self.assertIn("ПП РФ № 1102", user_prompt)
        self.assertIn("null", user_prompt)


class TestOCRColumnAlignment(unittest.TestCase):
    def test_three_column_balance_sheet_preserves_columns_and_note_column(self) -> None:
        # 3-колоночный баланс (2023 | 2022 | 2021) + колонка `Прим.`
        res_dict = {
            "rec_texts": [
                "Активы", "Прим.", "31.12.2023", "31.12.2022", "31.12.2021",
                "Основные средства", "8", "120 000", "110 000", "95 000",
                "Денежные средства", "14", "96 589", "70 000", "50 000",
                "Только 2021 строка", "15", "12 345",
                "Итого активы", "500 000", "450 000", "400 000",
            ],
            "rec_boxes": [
                [50, 100, 220, 120], [560, 100, 620, 120], [720, 100, 840, 120], [900, 100, 1020, 120], [1080, 100, 1200, 120],
                [50, 150, 300, 170], [580, 150, 600, 170], [740, 150, 830, 170], [920, 150, 1010, 170], [1100, 150, 1190, 170],
                [50, 200, 300, 220], [575, 200, 605, 220], [740, 200, 830, 220], [920, 200, 1010, 220], [1100, 200, 1190, 220],
                [50, 250, 300, 270], [575, 250, 605, 270], [1100, 250, 1190, 270],
                [50, 300, 260, 320], [740, 300, 830, 320], [920, 300, 1010, 320], [1100, 300, 1190, 320],
            ],
        }
        md = format_paddleocr_boxes_to_markdown(res_dict)
        lines = md.splitlines()
        # Строка с цифрой только в 2021 НЕ должна сдвинуться в 2023, а примечание `15` остаётся слева
        only_2021 = next(l for l in lines if "Только 2021 строка" in l)
        self.assertEqual(only_2021, "Только 2021 строка | 15 | — | — | 12 345")
        cash_line = next(l for l in lines if "Денежные средства" in l)
        self.assertEqual(cash_line, "Денежные средства | 14 | 96 589 | 70 000 | 50 000")

    def test_heavily_redacted_2col_cash_flow_does_not_shift_dividends_left(self) -> None:
        # Точная реконструкция ДДС IRKT за 2023 FY: почти все строки замазаны,
        # открыты шапка `2023 | 2022`, одна итоговая строка и `Выплаченные дивиденды` только в 2022 = (10)
        res_dict = {
            "rec_texts": [
                "В миллионах российских рублей", "2023", "2022",
                "Выплаченные дивиденды", "(10)",
                "Денежные средства на конец года", "64 120", "70 300",
            ],
            "rec_boxes": [
                [50, 100, 420, 120], [820, 100, 880, 120], [1060, 100, 1120, 120],
                [50, 220, 380, 240], [1065, 220, 1115, 240],
                [50, 320, 460, 340], [810, 320, 890, 340], [1050, 320, 1130, 340],
            ],
        }
        md = format_paddleocr_boxes_to_markdown(res_dict)
        div_line = next(l for l in md.splitlines() if "Выплаченные дивиденды" in l)
        self.assertEqual(div_line, "Выплаченные дивиденды | — | (10)")


class TestPublicationDateExtraction(unittest.TestCase):
    def test_auditor_typed_date_overrides_corrupted_handwritten_approval_date(self) -> None:
        # Воспроизводим баг 2025_FY: OCR прочитал рукописную "27 апреля 2026" как "2 апреля 2026",
        # тогда как аудиторское заключение имеет печатную дату "28 апреля 2026".
        doc = ExtractedDocument(
            pdf_path="dummy.pdf",
            file_hash="hash",
            total_pages=3,
            pages=[
                _page(
                    0,
                    "Аудиторское заключение независимого аудитора\n"
                    "Мнение: консолидированная финансовая отчетность достоверно отражает...\n"
                    "Руководитель аудита ООО ЦАТР 28 апреля 2026 года",
                ),
                _page(
                    1,
                    "Консолидированный отчет о прибылях и убытках за 2025 год\n"
                    "Отчетность утверждена руководством 2 апреля 2026 года.",
                ),
            ],
        )
        with patch("src.extractor.extract_pdf_metadata_date", return_value="2026-04-28"):
            iso, src = extract_publication_date_from_document(doc, "dummy.pdf", period_end="2025-12-31")
        self.assertEqual(iso, "2026-04-28")
        self.assertIn("аудиторское", src)

    def test_single_digit_approval_date_corrected_by_pdf_creation_date_when_no_auditor(self) -> None:
        # Если аудиторская страница отсутствует, а рукописный день "25 апреля 2025" прочитан как "5 апреля 2025",
        # но creationDate = 2025-04-25 (позже на 20 дней) -> используем creationDate без look-ahead bias.
        doc = ExtractedDocument(
            pdf_path="dummy.pdf",
            file_hash="hash",
            total_pages=1,
            pages=[
                _page(0, "Отчетность утверждена руководством 5 апреля 2025 года."),
            ],
        )
        with patch("src.extractor.extract_pdf_metadata_date", return_value="2025-04-25"):
            iso, src = extract_publication_date_from_document(doc, "dummy.pdf", period_end="2024-12-31")
        self.assertEqual(iso, "2025-04-25")
        self.assertIn("metadata", src)

    def test_real_irkt_2025_and_2024_pdfs_avoid_handwritten_lookahead_bias(self) -> None:
        pdf_2025 = IRKT_REPORTS_DIR / "Консолидированная Фин.отчетность  за 2025 год_ИНТЕРФАКС.pdf"
        pdf_2024 = IRKT_REPORTS_DIR / "Консолидированная финансовая отчетность за 2024_интерфакс.pdf"
        if not (pdf_2025.exists() and pdf_2024.exists()):
            self.skipTest("Реальные PDF ПАО Яковлев отсутствуют в reports/")

        def _quick_doc(pdf_path: Path) -> ExtractedDocument:
            with pymupdf.open(str(pdf_path)) as d:
                pages = [_page(i, d[i].get_text("text")) for i in range(min(12, len(d)))]
                return ExtractedDocument(pdf_path=str(pdf_path), file_hash="real", total_pages=len(pages), pages=pages)

        iso_2025, _ = extract_publication_date_from_document(_quick_doc(pdf_2025), pdf_2025, period_end="2025-12-31")
        self.assertGreaterEqual(iso_2025 or "", "2026-04-27")
        self.assertNotEqual(iso_2025, "2026-04-02")

        iso_2024, _ = extract_publication_date_from_document(_quick_doc(pdf_2024), pdf_2024, period_end="2024-12-31")
        self.assertGreaterEqual(iso_2024 or "", "2025-04-25")
        self.assertNotEqual(iso_2024, "2025-04-05")


class TestValidatorsAndSelfHealing(unittest.TestCase):
    def test_validate_balance_sheet_catches_cash_gt_current_assets_and_missing_retained(self) -> None:
        bs_bad_cash = BalanceSheet(
            period_end="2023-06-30",
            is_redacted=True,
            cash_and_equivalents=_m(287318, "Денежные средства"),
            total_current_assets=_m(250000, "Итого оборотные активы"),
            total_assets=_m(600000, "Итого активы"),
            total_liabilities_and_equity=_m(600000, "Итого капитал и обязательства"),
        )
        issues = validate_balance_sheet(bs_bad_cash)
        codes = {e.rule_id for e in issues if e.severity == "error"}
        self.assertIn("bs_cash_exceeds_current_assets", codes)

        bs_missing_re = BalanceSheet(
            period_end="2024-12-31",
            is_redacted=False,
            total_assets=_m(1163580),
            total_liabilities_and_equity=_m(1163580),
            share_capital=_m(135211, "Уставный капитал"),
            retained_earnings_and_reserves=None,
            equity_attributable_to_owners=_m(-33905, "Итого капитал акционеров"),
            total_equity=_m(-33905, "Итого капитал"),
        )
        issues2 = validate_balance_sheet(bs_missing_re)
        self.assertIn("bs_missing_retained_earnings", {e.rule_id for e in issues2 if e.severity == "error"})

    def test_validate_income_statement_supports_fx_gain_loss_alongside_other_nonop(self) -> None:
        inc = IncomeStatement(
            period_end="2025-12-31",
            period_months=12,
            revenue=_m(100000),
            cost_of_sales=_m(-80000),
            gross_profit=_m(20000),
            operating_profit=_m(10000),
            finance_income=_m(2000),
            finance_expenses=_m(-5000),
            fx_gain_loss=_m(-3000, "Убыток от курсовых разниц"),
            other_non_operating_income_expense=_m(1264, "Прочие финансовые доходы"),
            profit_before_tax=_m(5264),
            income_tax_expense=_m(-1000),
            net_profit=_m(4264),
        )
        issues = validate_income_statement(inc)
        errors = [e for e in issues if e.severity == "error"]
        self.assertEqual(errors, [], f"Unexpected errors: {errors}")

    def test_validate_cash_flow_catches_ocf_subtotal_and_cash_change_mismatch(self) -> None:
        cf = CashFlowStatement(
            period_end="2023-06-30",
            period_months=6,
            is_redacted=True,
            operating_cash_flow=_m(
                -15873,
                "Денежные потоки от операционной деятельности до уплаты налога на прибыль и процентов",
                page=8,
            ),
            cash_beginning_of_period=_m(100000),
            net_change_in_cash=_m(-5000),
            fx_effect_on_cash=_m(0),
            cash_end_of_period=_m(96589),
        )
        issues = validate_cash_flow(cf)
        codes = {e.rule_id for e in issues if e.severity == "error"}
        self.assertIn("cf_ocf_subtotal_misclassified", codes)
        self.assertIn("cf_cash_change_vs_balances", codes)

    def test_self_healing_selects_and_heals_balance_sheet_on_irkut_6m23_case(self) -> None:
        # Точное воспроизведение инцидента 6M23 IRKT:
        # - balance_sheet: cash_and_equivalents = 287 318 (ошибка — взято из соседней строки при цензуре),
        #   причём total_assets == total_liabilities_and_equity (прямых ошибок в BS нет!)
        # - cash_flow: operating_cash_flow = -15 873 (под-итог до налога/процентов), cash_end = 96 589
        # Раньше balance_sheet НЕ попадал в self-healing, потому что cash_flow уже был в direct_failing!
        report = ParsedIFRSReport(
            ticker="IRKT",
            source_file="6m2023.pdf",
            file_hash="hash_6m23",
            routed_pages={"balance_sheet": [4], "cash_flow": [7]},
            balance_sheet=BalanceSheet(
                period_end="2023-06-30",
                is_redacted=True,
                cash_and_equivalents=_m(287318, "Денежные средства", page=5),
                total_assets=_m(818345, "Итого активы", page=5),
                total_liabilities_and_equity=_m(818345, "Итого капитал и обязательства", page=5),
            ),
            cash_flow=CashFlowStatement(
                period_end="2023-06-30",
                period_months=6,
                is_redacted=True,
                operating_cash_flow=_m(
                    -15873,
                    "Денежные потоки от операционной деятельности до уплаты налога на прибыль и процентов",
                    page=8,
                ),
                cash_beginning_of_period=_m(100000, page=8),
                net_change_in_cash=_m(-3411, page=8),
                cash_end_of_period=_m(96589, "Денежные средства на конец периода", page=8),
            ),
        )
        initial_val = validate_report(report)
        targets = _select_statements_to_heal(initial_val.issues, report.routed_pages, attempt=1, report=report)
        self.assertIn("balance_sheet", targets)
        self.assertIn("cash_flow", targets)

        # Проверка эскалации на attempt >= 2: для любого нерешённого cross_statement лечим ВСЕ затронутые формы
        targets_attempt2 = _select_statements_to_heal(initial_val.issues, report.routed_pages, attempt=2, report=report)
        self.assertEqual(set(targets_attempt2), {"balance_sheet", "cash_flow"})

        healed_bs = BalanceSheet(
            period_end="2023-06-30",
            is_redacted=True,
            cash_and_equivalents=None,
            total_assets=_m(818345, "Итого активы", page=5),
            total_liabilities_and_equity=_m(818345, "Итого капитал и обязательства", page=5),
        )
        healed_cf = CashFlowStatement(
            period_end="2023-06-30",
            period_months=6,
            is_redacted=True,
            operating_cash_flow=None,
            cash_beginning_of_period=_m(100000, page=8),
            net_change_in_cash=_m(-3411, page=8),
            cash_end_of_period=_m(96589, "Денежные средства на конец периода", page=8),
        )
        llm = _DummyLLMClient(
            vision_responses={
                "BalanceSheet": healed_bs,
                "CashFlowStatement": healed_cf,
            }
        )
        with patch("src.self_healing.render_page_to_png", return_value=b"PNG"):
            outcome = validate_and_heal(report=report, pdf_path="dummy.pdf", llm_client=llm, max_attempts=2)

        self.assertTrue(outcome.validation.is_valid, f"Residual errors: {outcome.validation.errors}")
        self.assertEqual(outcome.report.validation_status, "healed")
        self.assertIsNone(outcome.report.balance_sheet.cash_and_equivalents)
        self.assertIsNone(outcome.report.cash_flow.operating_cash_flow)
        called_models = {c[0] for c in llm.vision_calls}
        self.assertEqual(called_models, {"BalanceSheet", "CashFlowStatement"})


class TestStorageAndRealDatabase(unittest.TestCase):
    def test_save_report_pit_skip_failed_statements_guard(self) -> None:
        report = ParsedIFRSReport(
            ticker="IRKT",
            source_file="test.pdf",
            file_hash="hash_test",
            validation_status="needs_review",
            statement_statuses={"balance_sheet": "validated", "cash_flow": "needs_review"},
            balance_sheet=BalanceSheet(
                period_end="2023-06-30",
                total_assets=_m(818345, "Итого активы"),
                total_liabilities_and_equity=_m(818345, "Итого капитал и обязательства"),
            ),
            cash_flow=CashFlowStatement(
                period_end="2023-06-30",
                period_months=6,
                operating_cash_flow=_m(-15873, "broken"),
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "pit.sqlite"
            n_strict = save_report_pit(db_path, report, "2023-08-29", skip_failed_statements=True)
            self.assertEqual(n_strict, 2)
            with sqlite3.connect(str(db_path)) as conn:
                stmts = {r[0] for r in conn.execute("SELECT DISTINCT statement_type FROM financial_metrics")}
            self.assertEqual(stmts, {"balance_sheet"})

    def test_cleaned_irkt_sqlite_records_pass_updated_validator(self) -> None:
        if not PIT_DB_PATH.exists():
            self.skipTest("data/ifrs_pit.sqlite отсутствует")
        with sqlite3.connect(str(PIT_DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT period_end, period_months, source_file, statement_type, metric_name, value_rub, raw_label, page_num
                FROM financial_metrics
                WHERE ticker = 'IRKT'
                """
            ).fetchall()
        self.assertGreater(len(rows), 0)

        # Группируем по (source_file, period_end) и валидируем каждый отчёт обновлённым валидатором
        by_report: dict[tuple[str, str], dict[str, dict[str, MetricItem]]] = {}
        months_by_report: dict[tuple[str, str], int] = {}
        for r in rows:
            key = (r["source_file"], r["period_end"])
            by_report.setdefault(key, {}).setdefault(r["statement_type"], {})[r["metric_name"]] = MetricItem(
                value=float(r["value_rub"]) / 1e6,
                raw_label=r["raw_label"] or r["metric_name"],
                page_num=int(r["page_num"] or 1),
            )
            if r["period_months"]:
                months_by_report[key] = int(r["period_months"])

        for (src_file, period_end), stmts in sorted(by_report.items()):
            bs_fields = stmts.get("balance_sheet", {})
            inc_fields = stmts.get("income_statement", {})
            cf_fields = stmts.get("cash_flow", {})
            is_red = True
            rep = ParsedIFRSReport(
                ticker="IRKT",
                source_file=src_file,
                file_hash="sqlite_check",
                balance_sheet=BalanceSheet(
                    period_end=period_end,
                    is_redacted=is_red,
                    **{k: v for k, v in bs_fields.items() if k in BalanceSheet.model_fields},
                )
                if bs_fields
                else None,
                income_statement=IncomeStatement(
                    period_end=period_end,
                    period_months=months_by_report.get((src_file, period_end), 12),
                    is_redacted=is_red,
                    **{k: v for k, v in inc_fields.items() if k in IncomeStatement.model_fields},
                )
                if inc_fields
                else None,
                cash_flow=CashFlowStatement(
                    period_end=period_end,
                    period_months=months_by_report.get((src_file, period_end), 12),
                    is_redacted=is_red,
                    **{k: v for k, v in cf_fields.items() if k in CashFlowStatement.model_fields},
                )
                if cf_fields
                else None,
            )
            val = validate_report(rep)
            with self.subTest(source_file=src_file, period_end=period_end):
                self.assertTrue(
                    val.is_valid,
                    f"Валидация упала на очищенном отчёте IRKT {period_end} ({src_file}): {val.errors}",
                )


if __name__ == "__main__":
    unittest.main()
