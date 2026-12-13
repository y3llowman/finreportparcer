"""Unit- и интеграционные тесты продакшн-пайплайна парсинга МСФО."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import TypeVar

import pandas as pd
import pytest
from pydantic import BaseModel

from src.extractor import (
    ExtractedDocument,
    ExtractedPage,
    classify_pdf_pages,
    extract_document,
    render_page_to_png,
)
from src.mapper import route_pages
from src.schemas import (
    BalanceSheet,
    CashFlowStatement,
    DebtMaturityBucket,
    DebtNote,
    IncomeStatement,
    MetricItem,
    ParsedIFRSReport,
)
from src.self_healing import validate_and_heal
from src.storage import export_panel, load_panel, save_report_pit
from src.validator import validate_report

T = TypeVar("T", bound=BaseModel)

_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF = (
    _ROOT / "sample_report.pdf"
    if (_ROOT / "sample_report.pdf").exists()
    else _ROOT / "reports" / "sample_report.pdf"
)


def _m(value: float | None, label: str = "", page: int = 1, note: str | None = None) -> MetricItem:
    return MetricItem(value=value, raw_label=label, note_ref=note, page_num=page)


def make_valid_gazprom_balance_sheet() -> BalanceSheet:
    """Реальные данные Бухгалтерского баланса ПАО «Газпром» на 31.03.2026 (стр. 5, млн руб.)."""
    return BalanceSheet(
        period_end="2026-03-31",
        currency="RUB",
        scale_multiplier=1e6,
        cash_and_equivalents=_m(915_937, "Денежные средства и их эквиваленты", 5, "6"),
        short_term_financial_assets=_m(16_313, "Краткосрочные финансовые активы", 5),
        trade_and_other_receivables_current=_m(1_378_885, "Дебиторская задолженность и предоплата", 5),
        inventories=_m(1_190_290, "Запасы", 5),
        other_current_assets=_m(374_302, "Прочие оборотные активы", 5),
        total_current_assets=_m(3_875_727, "Итого оборотные активы", 5),
        property_plant_and_equipment=_m(22_957_888, "Основные средства", 5, "8"),
        right_of_use_assets=_m(417_957, "Активы в форме права пользования", 5),
        goodwill=_m(112_314, "Гудвил", 5),
        investments_in_associates_and_jv=_m(1_312_426, "Инвестиции в ассоциированные организации и СП", 5),
        long_term_receivables=_m(2_039_891, "Долгосрочная дебиторская задолженность и предоплата", 5),
        long_term_financial_assets=_m(563_254, "Долгосрочные финансовые активы", 5),
        deferred_tax_assets=_m(533_912, "Отложенный налоговый актив", 5),
        other_non_current_assets=_m(716_364, "Прочие внеоборотные активы", 5),
        total_non_current_assets=_m(28_654_006, "Итого внеоборотные активы", 5),
        total_assets=_m(32_529_733, "Итого активы", 5),
        trade_and_other_payables=_m(2_170_617, "Кредиторская задолженность", 5),
        short_term_debt=_m(1_564_590, "Краткосрочные кредиты и займы", 5),
        current_tax_liabilities=_m(70_277, "Задолженность по текущему налогу на прибыль", 5),
        total_current_liabilities=_m(4_734_781, "Итого краткосрочные обязательства", 5),
        long_term_debt=_m(5_230_905, "Долгосрочные кредиты и займы, векселя к уплате", 5),
        provisions_non_current=_m(691_012, "Оценочные обязательства", 5),
        deferred_tax_liabilities=_m(1_989_581, "Отложенное налоговое обязательство", 5),
        long_term_lease_liabilities=_m(330_726, "Долгосрочные обязательства по аренде", 5),
        other_non_current_liabilities=_m(276_729, "Прочие долгосрочные обязательства", 5),
        total_non_current_liabilities=_m(8_518_953, "Итого долгосрочные обязательства", 5),
        total_liabilities=_m(13_253_734, "Итого обязательства", 5),
        share_capital=_m(325_194, "Уставный капитал", 5, "15"),
        treasury_shares=_m(-331, "Выкупленные собственные акции", 5),
        perpetual_bonds=_m(714_247, "Бессрочные облигации", 5),
        retained_earnings_and_reserves=_m(17_404_176, "Нераспределенная прибыль и прочие резервы", 5),
        equity_attributable_to_owners=_m(18_443_286, "Итого капитал акционеров", 5),
        non_controlling_interest=_m(832_713, "Неконтролирующая доля участия", 5),
        total_equity=_m(19_275_999, "Итого капитал", 5),
        total_liabilities_and_equity=_m(32_529_733, "Итого обязательства и капитал", 5),
    )


def make_valid_gazprom_income_statement() -> IncomeStatement:
    """Реальные данные ОПУ ПАО «Газпром» за 3M 2026 (стр. 6, млн руб.)."""
    return IncomeStatement(
        period_end="2026-03-31",
        period_months=3,
        currency="RUB",
        scale_multiplier=1e6,
        revenue=_m(2_799_209, "Выручка от продаж", 6, "17"),
        operating_expenses=_m(-2_171_537, "Операционные расходы", 6, "18"),
        impairment_loss_financial_assets=_m(-17_873, "Убыток от обесценения финансовых активов", 6),
        operating_profit=_m(609_799, "Прибыль от продаж", 6),
        finance_income=_m(128_708, "Финансовые доходы", 6, "19"),
        finance_expenses=_m(-189_206, "Финансовые расходы", 6, "19"),
        share_of_profit_of_associates=_m(45_691, "Доля в прибыли ассоциированных организаций и СП", 6, "10"),
        profit_before_tax=_m(594_992, "Прибыль до налогообложения", 6),
        current_income_tax=_m(-111_636, "Расходы по текущему налогу на прибыль", 6),
        deferred_income_tax=_m(-107_701, "Расходы по отложенному налогу на прибыль", 6),
        income_tax_expense=_m(-219_337, "Налог на прибыль", 6),
        net_profit=_m(375_655, "Прибыль за период", 6),
        net_profit_attributable_to_owners=_m(345_229, "Акционерам ПАО «Газпром»", 6),
        net_profit_nci=_m(30_426, "Неконтролирующей доле участия", 6),
        other_comprehensive_income=_m(32_320, "Итого прочий совокупный доход за период", 6),
        total_comprehensive_income=_m(407_975, "Совокупный доход за период", 6),
        basic_eps=_m(13.56, "Базовая и разводненная прибыль на акцию", 6),
    )


def make_valid_gazprom_cash_flow() -> CashFlowStatement:
    """Корректные данные ДДС ПАО «Газпром» за 3M 2026 (стр. 7, млн руб.)."""
    return CashFlowStatement(
        period_end="2026-03-31",
        period_months=3,
        currency="RUB",
        scale_multiplier=1e6,
        starting_profit=_m(594_992, "Прибыль до налогообложения", 7),
        starting_profit_basis="profit_before_tax",
        depreciation_and_amortization=_m(367_749, "Амортизация", 7, "18"),
        operating_cf_before_working_capital=_m(1_021_562, "ДДС от операционной деятельности до изменений в ОК", 7),
        operating_cash_flow=_m(1_027_242, "Чистые ДС от операционной деятельности", 7),
        capex=_m(-403_110, "Капитальные вложения", 7),
        investing_cash_flow=_m(-511_290, "Чистые ДС, использованные в инвестиционной деятельности", 7),
        financing_cash_flow=_m(-234_520, "Чистые ДС, использованные в финансовой деятельности", 7),
        fx_effect_on_cash=_m(1_315, "Влияние изменений обменных курсов", 7),
        net_change_in_cash=_m(282_747, "Чистое увеличение денежных средств", 7),
        cash_beginning_of_period=_m(633_190, "Денежные средства и эквиваленты на начало периода", 7),
        cash_end_of_period=_m(915_937, "Денежные средства и эквиваленты на конец периода", 7),
    )


def make_corrupted_ocr_cash_flow() -> CashFlowStatement:
    """Воспроизводит реальный сбой PaddleOCR на стр. 7 sample_report.pdf (потеря строк и сдвиг колонок)."""
    return CashFlowStatement(
        period_end="2026-03-31",
        period_months=3,
        currency="RUB",
        scale_multiplier=1e6,
        starting_profit=_m(594_992, "Прибыль до налогообложения", 7),
        starting_profit_basis="profit_before_tax",
        operating_cash_flow=_m(1_027_242, "Строка без названия (OCR)", 7),
        investing_cash_flow=_m(-511_290, "Строка без названия (OCR)", 7),
        financing_cash_flow=None,  # OCR потерял название строки финансового потока
        cash_beginning_of_period=_m(633_190, "Сдвинутая колонка", 7),
        cash_end_of_period=_m(896_830, "Сдвиг из колонки 2025 года!", 7),
    )


def make_valid_gazprom_debt_note() -> DebtNote:
    """Реальные данные Примечания 13 ПАО «Газпром» (стр. 17, млн руб.)."""
    return DebtNote(
        period_end="2026-03-31",
        currency="RUB",
        scale_multiplier=1e6,
        total_long_term_debt_gross=_m(6_246_277, "Итого долгосрочные кредиты и займы, векселя к уплате", 17, "13"),
        current_portion_of_long_term_debt=_m(-1_015_372, "За вычетом текущей части долгосрочной задолженности", 17, "13"),
        total_long_term_debt_net=_m(5_230_905, "Итого долгосрочные кредиты и займы (нетто)", 17, "13"),
        fixed_rate_debt=_m(2_073_429, "Кредиты и займы с фиксированной процентной ставкой", 17, "13"),
        floating_rate_debt=_m(4_172_848, "Кредиты и займы с плавающей процентной ставкой", 17, "13"),
        maturity_schedule=[
            DebtMaturityBucket(bucket_key="1_to_2y", item=_m(1_063_367, "от одного года до двух лет", 17, "13")),
            DebtMaturityBucket(bucket_key="2_to_5y", item=_m(2_691_255, "от двух до пяти лет", 17, "13")),
            DebtMaturityBucket(bucket_key="over_5y", item=_m(1_476_283, "свыше пяти лет", 17, "13")),
        ],
    )


def make_report(cash_flow: CashFlowStatement | None = None) -> ParsedIFRSReport:
    return ParsedIFRSReport(
        ticker="GAZP",
        period_end="2026-03-31",
        source_file=str(SAMPLE_PDF),
        file_hash="mockhash123",
        routed_pages={
            "balance_sheet": [4],
            "income_statement": [5],
            "cash_flow": [6],
            "debt_note": [16],
        },
        balance_sheet=make_valid_gazprom_balance_sheet(),
        income_statement=make_valid_gazprom_income_statement(),
        cash_flow=cash_flow if cash_flow is not None else make_valid_gazprom_cash_flow(),
        debt_note=make_valid_gazprom_debt_note(),
    )


class MockVisionLLMClient:
    """Мок-клиент LLM/VLM для тестирования Vision self-healing без реальных API-вызовов."""

    def __init__(self, vision_responses: list[BaseModel]) -> None:
        self._vision_responses = list(vision_responses)
        self.vision_calls: list[dict] = []

    def parse_structured(self, system_prompt: str, user_prompt: str, response_model: type[T]) -> T:
        raise NotImplementedError("В этом тесте проверяется только vision fallback.")

    def parse_vision_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        images_png: list[bytes],
        response_model: type[T],
    ) -> T:
        self.vision_calls.append(
            {
                "prompt": user_prompt,
                "num_images": len(images_png),
                "image_sizes": [len(b) for b in images_png],
                "model": response_model.__name__,
            }
        )
        return self._vision_responses.pop(0)  # type: ignore[return-value]


# ============================================================ TESTS =========


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample_report.pdf отсутствует")
def test_classify_and_render_sample_pdf():
    df = classify_pdf_pages(SAMPLE_PDF)
    assert len(df) == 38
    scan_pages = df.loc[df["type"] == "scan", "page_idx"].tolist()
    text_pages = df.loc[df["type"] == "text", "page_idx"].tolist()
    assert scan_pages == [2, 3, 4, 5, 6, 7]
    assert len(text_pages) == 32

    # Рендер страницы ДДС (индекс 6 -> стр. 7) в PNG
    png_bytes = render_page_to_png(SAMPLE_PDF, page_idx=6, dpi=150)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 20_000


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample_report.pdf отсутствует")
def test_cache_and_page_routing_with_mock_ocr(tmp_path: Path):
    """Проверяет кэширование по хэшу (без повторного вызова OCR) и точность роутера на sample_report.pdf."""
    ocr_calls = {"count": 0}

    class FakeOCRResult:
        def __init__(self, md: str) -> None:
            self._md = md

        def save_to_json(self, save_path: str) -> None:
            Path(save_path).write_text("{}", encoding="utf-8")

        def save_to_markdown(self, save_path: str) -> None:
            Path(save_path).write_text(self._md, encoding="utf-8")

    fake_scan_headers = {
        3: "Заключение по результатам обзорной проверки",
        4: "Заключение по результатам обзорной проверки (продолжение)",
        5: "ПАО «Газпром»\nКонсолидированный промежуточный сокращенный бухгалтерский баланс\nна 31 марта 2026 года",
        6: "ПАО «Газпром»\nКонсолидированный промежуточный сокращенный отчет о совокупном доходе",
        7: "ПАО «Газпром»\nКонсолидированный промежуточный сокращенный отчет о движении денежных средств",
        8: "ПАО «Газпром»\nКонсолидированный промежуточный сокращенный отчет об изменениях в капитале",
    }

    class FakeOCRPipeline:
        def predict(self, pdf_path: str):
            ocr_calls["count"] += 1
            page_num = int(Path(pdf_path).stem.split("_")[1])
            return [FakeOCRResult(fake_scan_headers[page_num])]

    cache_dir = tmp_path / "cache"
    doc1 = extract_document(SAMPLE_PDF, cache_dir=cache_dir, ocr_pipeline=FakeOCRPipeline())
    assert doc1.from_cache is False
    assert ocr_calls["count"] == 6

    # Проверяем, что баг перезаписи файлов исправлен — все страницы 3..8 сохранены под своими именами
    doc_cache = cache_dir / doc1.file_hash
    for p_num in range(3, 9):
        assert (doc_cache / f"page_{p_num}.md").exists()
        assert (doc_cache / f"page_{p_num}.json").exists()

    # Повторный запуск должен загрузить всё из кэша и НЕ вызывать OCR
    doc2 = extract_document(SAMPLE_PDF, cache_dir=cache_dir, ocr_pipeline=FakeOCRPipeline())
    assert doc2.from_cache is True
    assert ocr_calls["count"] == 6

    # Автоматический роутер должен точно найти Баланс, ОПУ, ДДС и Примечание 13 (и проигнорировать Оглавление на стр. 2!)
    routes = route_pages(doc2.pages)
    assert routes["balance_sheet"] == [4]      # стр. 5
    assert routes["income_statement"] == [5]   # стр. 6
    assert routes["cash_flow"] == [6]          # стр. 7
    assert routes["debt_note"] == [16]         # стр. 17


def test_validator_passes_on_valid_gazprom_report():
    report = make_report()
    res = validate_report(report, tolerance=2.0)
    assert res.is_valid is True
    assert res.issues == []


def test_validator_catches_balance_sheet_and_opu_discrepancies():
    report = make_report()
    assert report.balance_sheet is not None
    assert report.income_statement is not None

    # Искажаем Итого активы на +500 млн руб.
    report.balance_sheet.total_assets = _m(32_530_233, "Итого активы", 5)
    # Искажаем чистую прибыль на -100 млн руб.
    report.income_statement.net_profit = _m(375_555, "Прибыль за период", 6)

    res = validate_report(report, tolerance=2.0)
    assert res.is_valid is False
    by_rule = {i.rule_id: i for i in res.issues}

    assert "bs_assets_eq_liab_plus_equity" in by_rule
    assert by_rule["bs_assets_eq_liab_plus_equity"].diff == pytest.approx(500.0)
    assert "bs_assets_breakdown" in by_rule
    assert by_rule["bs_assets_breakdown"].diff == pytest.approx(-500.0)
    assert "is_net_profit" in by_rule
    assert by_rule["is_net_profit"].diff == pytest.approx(100.0)


def test_validator_respects_rounding_tolerance():
    report = make_report()
    assert report.balance_sheet is not None
    # Сдвиг на +2 укладывается в допуск ±2
    report.balance_sheet.total_current_assets = _m(3_875_729, "Оборотные активы", 5)
    assert validate_report(report, tolerance=2.0).is_valid is True

    # Сдвиг на +3 выходит за допуск ±2
    report.balance_sheet.total_current_assets = _m(3_875_730, "Оборотные активы", 5)
    res = validate_report(report, tolerance=2.0)
    assert res.is_valid is False
    assert res.issues[0].rule_id == "bs_assets_breakdown"
    assert res.issues[0].diff == pytest.approx(3.0)


def test_validator_catches_corrupted_cash_flow_ocr_bug():
    report = make_report(cash_flow=make_corrupted_ocr_cash_flow())
    res = validate_report(report, tolerance=2.0)
    assert res.is_valid is False

    by_rule = {i.rule_id: i for i in res.issues}
    assert "cf_missing_financing_cash_flow" in by_rule
    assert "cross_cf_cash_end_eq_bs_cash" in by_rule
    assert by_rule["cross_cf_cash_end_eq_bs_cash"].expected == pytest.approx(915_937.0)
    assert by_rule["cross_cf_cash_end_eq_bs_cash"].actual == pytest.approx(896_830.0)
    assert by_rule["cross_cf_cash_end_eq_bs_cash"].diff == pytest.approx(-19_107.0)


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample_report.pdf отсутствует")
def test_self_healing_fixes_corrupted_cash_flow_via_vision_fallback(tmp_path: Path):
    """Vision LLM получает PNG стр. 7, битый JSON и точные diff-ошибки -> исправляет ДДС за 1 попытку."""
    broken_report = make_report(cash_flow=make_corrupted_ocr_cash_flow())
    mock_client = MockVisionLLMClient(vision_responses=[make_valid_gazprom_cash_flow()])

    outcome = validate_and_heal(
        report=broken_report,
        pdf_path=SAMPLE_PDF,
        llm_client=mock_client,
        max_attempts=2,
        dpi=150,
        tolerance=2.0,
        review_queue_dir=tmp_path / "review_queue",
    )

    assert outcome.validation.is_valid is True
    assert outcome.report.validation_status == "healed"
    assert outcome.attempts_used == 1
    assert outcome.healed_statements == ["cash_flow"]
    assert outcome.review_file is None

    # Убеждаемся, что Vision-вызов был только по cash_flow (Баланс и ОПУ не трогались!)
    assert len(mock_client.vision_calls) == 1
    call = mock_client.vision_calls[0]
    assert call["model"] == "CashFlowStatement"
    assert call["num_images"] == 1
    assert call["image_sizes"][0] > 20_000
    assert "-19,107.00" in call["prompt"]


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample_report.pdf отсутствует")
def test_self_healing_sends_to_review_queue_after_max_attempts(tmp_path: Path):
    """Если Vision LLM не смог починить ДДС за 2 попытки -> review_queue/GAZP_2026-03-31.json."""
    broken_report = make_report(cash_flow=make_corrupted_ocr_cash_flow())
    mock_client = MockVisionLLMClient(
        vision_responses=[
            make_corrupted_ocr_cash_flow(),       # попытка 1: cash_flow
            make_valid_gazprom_balance_sheet(),   # попытка 2 (эскалация cross_statement): balance_sheet
            make_corrupted_ocr_cash_flow(),       # попытка 2: cash_flow
        ]
    )

    outcome = validate_and_heal(
        report=broken_report,
        pdf_path=SAMPLE_PDF,
        llm_client=mock_client,
        max_attempts=2,
        dpi=150,
        tolerance=2.0,
        review_queue_dir=tmp_path / "review_queue",
    )

    assert outcome.validation.is_valid is False
    assert outcome.report.validation_status == "needs_review"
    assert outcome.attempts_used == 2
    assert len(mock_client.vision_calls) == 3
    assert outcome.review_file is not None
    assert outcome.review_file.name == "GAZP_2026-03-31.json"

    saved = json.loads(outcome.review_file.read_text(encoding="utf-8"))
    assert saved["status"] == "needs_review"
    assert len(saved["issues"]) >= 2
    assert len(saved["healing_history"]) == 2


def test_pit_storage_never_overwrites_and_supports_as_of_and_parquet(tmp_path: Path):
    """Проверяет Point-in-Time иммутабельность, фильтр as_of, масштаб EPS и экспорт в Parquet."""
    db_path = tmp_path / "ifrs_pit.sqlite"

    # 1. Первичная публикация 2026-05-27
    report_v1 = make_report()
    report_v1.validation_status = "validated"
    count_v1 = save_report_pit(db_path, report_v1, publication_date="2026-05-27")
    assert count_v1 > 40

    # 2. Уточненная отчетность (рестейтмент выручки) 2026-08-15
    report_v2 = make_report()
    report_v2.validation_status = "validated"
    assert report_v2.income_statement is not None
    report_v2.income_statement.revenue = _m(2_810_000, "Выручка от продаж (пересчитано)", 6, "17")
    count_v2 = save_report_pit(db_path, report_v2, publication_date="2026-08-15")
    assert count_v2 == count_v1

    # В таблице должны сохраниться ОБЕ редакции (append-only, без перезаписи!)
    with sqlite3.connect(str(db_path)) as conn:
        total_rows = conn.execute("SELECT COUNT(*) FROM financial_metrics").fetchone()[0]
    assert total_rows == count_v1 + count_v2

    # Срез на 2026-06-01 (до рестейтмента) -> старая выручка 2 799 209 млн руб.
    panel_june = load_panel(db_path, tickers=["GAZP"], as_of="2026-06-01")
    rev_june = panel_june.loc[panel_june["metric_name"] == "revenue", "value_rub"].iloc[0]
    assert rev_june == pytest.approx(2_799_209 * 1e6)

    # Проверяем, что EPS НЕ умножен на 1e6
    eps_val = panel_june.loc[panel_june["metric_name"] == "basic_eps", "value_rub"].iloc[0]
    assert eps_val == pytest.approx(13.56)

    # Проверяем наличие метрик из Примечания по долгу (фикс/плав и график погашения)
    fixed_debt = panel_june.loc[panel_june["metric_name"] == "fixed_rate_debt", "value_rub"].iloc[0]
    mat_2_5y = panel_june.loc[panel_june["metric_name"] == "debt_maturity_2_to_5y", "value_rub"].iloc[0]
    assert fixed_debt == pytest.approx(2_073_429 * 1e6)
    assert mat_2_5y == pytest.approx(2_691_255 * 1e6)

    # Срез на 2026-09-01 (после рестейтмента) -> новая выручка 2 810 000 млн руб.
    panel_sept = load_panel(db_path, tickers="GAZP", as_of="2026-09-01")
    rev_sept = panel_sept.loc[panel_sept["metric_name"] == "revenue", "value_rub"].iloc[0]
    assert rev_sept == pytest.approx(2_810_000 * 1e6)

    # Экспорт в Parquet
    parquet_path = export_panel(db_path, tmp_path / "GAZP.parquet", tickers="GAZP", fmt="parquet")
    df_pq = pd.read_parquet(parquet_path)
    assert len(df_pq) == len(panel_sept)
    assert set(["ticker", "period_end", "publication_date", "metric_name", "value_rub"]).issubset(
        df_pq.columns
    )


def test_cli_help_and_provider_menu(tmp_path: Path, monkeypatch, capsys):
    """Проверяет команду help, универсальные настройки и меню выбора провайдера (включая 'другое')."""
    import main as cli
    from src.config import Settings, load_settings
    from src.mapper import (
        ClaudeStructuredClient,
        GeminiStructuredClient,
        OpenAIStructuredClient,
        create_llm_client,
    )

    # 1. Команда `help` и `help parse`
    assert cli.main(["help"]) == 0
    out = capsys.readouterr().out
    assert "СПРАВКА ПО КОМАНДАМ" in out
    assert "python main.py provider" in out
    assert "python main.py parse" in out

    assert cli.main(["help", "parse"]) == 0
    out_parse = capsys.readouterr().out
    assert "--provider" in out_parse

    # 2. Меню выбора провайдера через questionary: выбор 'other' (произвольный провайдер)
    class _StubPrompt:
        def __init__(self, value):
            self._value = value

        def ask(self):
            return self._value

    monkeypatch.setattr(cli.questionary, "select", lambda *a, **kw: _StubPrompt("other"))
    texts = iter(["openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-3.7-sonnet", "openai/gpt-4o"])
    monkeypatch.setattr(cli.questionary, "text", lambda *a, **kw: _StubPrompt(next(texts)))
    monkeypatch.setattr(cli.questionary, "password", lambda *a, **kw: _StubPrompt("sk-universal-key"))
    monkeypatch.setattr(cli.questionary, "confirm", lambda *a, **kw: _StubPrompt(True))

    temp_env = tmp_path / ".env"
    base_settings = Settings()
    updated = cli.select_provider_menu(base_settings, env_path=temp_env, allow_save=True)

    assert updated is not None
    assert updated.llm_provider == "openrouter"
    assert updated.api_key == "sk-universal-key"
    assert updated.api_base_url == "https://openrouter.ai/api/v1"
    assert updated.text_model == "anthropic/claude-3.7-sonnet"
    assert updated.vision_model == "openai/gpt-4o"
    assert updated.has_llm_credentials() is True

    # Проверяем запись универсальных полей в .env и загрузку без ошибок
    env_text = temp_env.read_text(encoding="utf-8")
    assert "LLM_PROVIDER=openrouter" in env_text
    assert "API_KEY=sk-universal-key" in env_text
    assert "TEXT_MODEL=anthropic/claude-3.7-sonnet" in env_text
    assert "VISION_MODEL=openai/gpt-4o" in env_text

    reloaded = load_settings(env_path=temp_env, override_env=True)
    assert reloaded.llm_provider == "openrouter"
    assert reloaded.api_key == "sk-universal-key"
    assert reloaded.text_model == "anthropic/claude-3.7-sonnet"
    assert reloaded.vision_model == "openai/gpt-4o"

    # 3. Проверяем фабрику клиентов для всех поддерживаемых провайдеров
    assert isinstance(
        create_llm_client(Settings(llm_provider="gemini", api_key="k", text_model="m1", vision_model="m2")),
        GeminiStructuredClient,
    )
    assert isinstance(
        create_llm_client(Settings(llm_provider="claude", api_key="k", text_model="m1", vision_model="m2")),
        ClaudeStructuredClient,
    )
    ds_client = create_llm_client(Settings(llm_provider="deepseek", api_key="k", text_model="deepseek-chat", vision_model="deepseek-flash"))
    assert isinstance(ds_client, OpenAIStructuredClient)
    assert ds_client._base_url == "https://api.deepseek.com/v1"
    assert ds_client._use_json_object_mode is True
    assert isinstance(create_llm_client(reloaded), OpenAIStructuredClient)


def test_deepseek_json_mode_format_and_empty_retry():
    """Проверяет формат запросов под DeepSeek API (json_object, EXAMPLE JSON OUTPUT, max_tokens, reasoner, retry)."""
    from types import SimpleNamespace
    from src.mapper import OpenAIStructuredClient, build_json_example

    # 1. Валидный JSON-пример без Python dict repr и без $defs
    for model_cls in (BalanceSheet, IncomeStatement, CashFlowStatement, DebtNote):
        example_str = build_json_example(model_cls)
        parsed = json.loads(example_str)
        assert "period_end" in parsed
        assert "$defs" not in example_str

    # 2. DeepSeek client: использует json_object напрямую, ретраит пустой ответ, не передает temperature для deepseek-reasoner
    client = OpenAIStructuredClient(
        api_key="sk-ds",
        text_model="deepseek-reasoner",
        vision_model="deepseek-flash",
        base_url="https://api.deepseek.com/v1",
        use_json_object_mode=True,
    )

    valid_json = make_valid_gazprom_cash_flow().model_dump_json()
    captured_calls: list[dict] = []
    responses = iter(["   ", valid_json])  # 1-й ответ пустой (особенность DeepSeek), 2-й валидный

    def fake_create(**kwargs):
        captured_calls.append(kwargs)
        content = next(responses)
        return SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=5000,
                completion_tokens=1200,
                total_tokens=6200,
                prompt_cache_hit_tokens=1000,
                prompt_cache_miss_tokens=4000,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=300),
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=content),
                )
            ],
        )

    client._client.chat.completions.create = fake_create  # type: ignore[method-assign]
    result = client.parse_structured("system", "user", CashFlowStatement)

    assert isinstance(result, CashFlowStatement)
    assert result.cash_end_of_period is not None
    assert result.cash_end_of_period.value == pytest.approx(915_937.0)
    assert len(captured_calls) == 2
    assert client.usage_tracker.requests == 2
    assert client.usage_tracker.total_tokens == 12_400
    assert client.usage_tracker.cache_hit_tokens == 2_000
    assert client.usage_tracker.reasoning_tokens == 600

    req = captured_calls[0]
    assert req["response_format"] == {"type": "json_object"}
    assert req["max_tokens"] == 16384
    assert "temperature" not in req  # для deepseek-reasoner temperature не передается
    sys_msg = req["messages"][0]["content"]
    assert "json" in sys_msg.lower()
    assert "EXAMPLE JSON OUTPUT:" in sys_msg

    # 3. deepseek-flash получает extra_body={"thinking": {"type": "disabled"}}
    flash_client = OpenAIStructuredClient(
        api_key="sk-ds",
        text_model="deepseek-flash",
        vision_model="deepseek-flash",
        base_url="https://api.deepseek.com/v1",
        use_json_object_mode=True,
    )
    flash_calls: list[dict] = []

    def fake_flash_create(**kwargs):
        flash_calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=valid_json),
                )
            ]
        )

    flash_client._client.chat.completions.create = fake_flash_create  # type: ignore[method-assign]
    flash_client.parse_structured("system", "user", CashFlowStatement)
    assert flash_calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert flash_calls[0]["temperature"] == 0.0


def test_edisclosure_report_selection_and_cookie_helpers(tmp_path: Path):
    """Проверяет фильтрацию строк таблицы отчетов и сохранение/загрузку cookie в edisclosure_parser."""
    from src.edisclosure_parser import ReportRow, load_cookies, save_cookies, select_report_row

    rows = [
        (
            ReportRow("1", "Промежуточная бухгалтерская отчетность (все формы)", "2026, 9 месяцев", "30.10.2026", "30.10.2026", "zip, 755.61 КБ", "1948804", "https://example/1"),
            "el1",
        ),
        (
            ReportRow("4", "Годовая бухгалтерская отчетность (все формы)", "2025", "25.02.2026", "25.02.2026", "zip, 4.47 МБ", "1800001", "https://example/4"),
            "el4",
        ),
    ]

    # По умолчанию берется самая свежая строка (индекс 0)
    picked, el = select_report_row(rows)
    assert picked.file_id == "1948804"
    assert el == "el1"

    # Фильтр по периоду и типу документа
    picked_annual, _ = select_report_row(rows, period_contains="2025", doc_type_contains="Годовая")
    assert picked_annual.file_id == "1800001"

    # Сохранение и загрузка cookie
    class _FakeDriver:
        def __init__(self):
            self.added = []

        def get_cookies(self):
            return [{"name": "ASP.NET_SessionId", "value": "abc123", "path": "/", "sameSite": "Lax"}]

        def add_cookie(self, cookie):
            self.added.append(cookie)

    cookies_file = tmp_path / "cookies.json"
    drv = _FakeDriver()
    save_cookies(drv, cookies_file)  # type: ignore[arg-type]
    assert cookies_file.exists()
    assert load_cookies(drv, cookies_file) == 1  # type: ignore[arg-type]
    assert drv.added[0]["name"] == "ASP.NET_SessionId"


def test_demo_companies_and_year_selection_algorithm(tmp_path: Path, monkeypatch):
    """Проверяет словарь 5 демо-компаний, все 3 ветки выбора по годам и отложенное скачивание."""
    import zipfile
    import main as cli
    from src.config import Settings
    from src.edisclosure_parser import (
        DEMO_COMPANIES,
        ReportRow,
        build_year_download_options,
        extract_pdfs_from_zip,
        group_reports_by_year,
        parse_ru_date_to_iso,
        resolve_company,
    )

    # 1. Словарь демо-компаний и синонимы (включая ПАО «Инкаб Холдинг»)
    assert len(DEMO_COMPANIES) >= 5
    assert resolve_company("сбер").ticker == "SBER"  # type: ignore[union-attr]
    assert resolve_company("ПАО «Сбербанк»").inn == "7707083893"  # type: ignore[union-attr]
    assert resolve_company("газпром").ticker == "GAZP"  # type: ignore[union-attr]
    assert resolve_company("Банк ВТБ").ticker == "VTBR"  # type: ignore[union-attr]
    assert resolve_company("Лукойл").ticker == "LKOH"  # type: ignore[union-attr]
    assert resolve_company("НК Роснефть").ticker == "ROSN"  # type: ignore[union-attr]
    assert resolve_company("инкаб").inn == "5948073993"  # type: ignore[union-attr]
    assert resolve_company("7707083893").ticker == "SBER"  # type: ignore[union-attr]
    assert resolve_company("Неизвестная Компания") is None

    # 2. Реалистичный набор строк таблицы e-disclosure (как на скриншоте ВТБ)
    sample_rows = [
        # 2026: только 3, 6, 9 месяцев (без годового -> no_annual)
        ReportRow("1", "Промежуточная бухгалтерская отчетность (все формы)", "2026, 9 месяцев", "30.10.2026", "30.10.2026", "zip, 755 КБ", "101", "https://ex/101"),
        ReportRow("2", "Промежуточная бухгалтерская отчетность (все формы)", "2026, 6 месяцев", "28.07.2026", "28.07.2026", "zip, 693 КБ", "102", "https://ex/102"),
        ReportRow("3", "Промежуточная бухгалтерская отчетность (все формы)", "2026, 3 месяца", "28.04.2026", "28.04.2026", "zip, 754 КБ", "103", "https://ex/103"),
        # 2025: полный комплект (3, 6, 9 и годовой -> full_set)
        ReportRow("4", "Годовая бухгалтерская отчетность (все формы)", "2025", "25.02.2026", "25.02.2026", "zip, 4.47 МБ", "201", "https://ex/201"),
        ReportRow("5", "Промежуточная бухгалтерская отчетность (все формы)", "2025, 9 месяцев", "24.10.2025", "24.10.2025", "zip, 728 КБ", "202", "https://ex/202"),
        ReportRow("6", "Промежуточная бухгалтерская отчетность (все формы)", "2025, 6 месяцев", "31.07.2025", "31.07.2025", "zip, 843 КБ", "203", "https://ex/203"),
        ReportRow("7", "Промежуточная бухгалтерская отчетность (все формы)", "2025, 3 месяца", "25.04.2025", "25.04.2025", "zip, 786 КБ", "204", "https://ex/204"),
        # 2023: неполный комплект с годовым (нет 3 мес -> partial_with_annual)
        ReportRow("12", "Годовая бухгалтерская отчетность (все формы)", "2023", "29.02.2024", "01.03.2024", "zip, 3 МБ", "301", "https://ex/301"),
        ReportRow("13", "Промежуточная бухгалтерская отчетность (все формы)", "2023, 9 месяцев", "27.10.2023", "27.10.2023", "zip, 3.67 МБ", "302", "https://ex/302"),
        ReportRow("14", "Промежуточная бухгалтерская отчетность (все формы)", "2023, 6 месяцев", "27.07.2023", "02.08.2023", "zip, 8.61 МБ", "303", "https://ex/303"),
    ]

    grouped = group_reports_by_year(sample_rows)
    assert list(grouped.keys()) == [2026, 2025, 2023]

    # Ветка 1: 2025 -> полный комплект -> 2 опции (все 4 или только годовой)
    assert grouped[2025].mode == "full_set"
    opts_2025 = build_year_download_options(grouped[2025])
    assert len(opts_2025) == 2
    assert len(opts_2025[0][1]) == 4
    assert [r.file_id for r in opts_2025[1][1]] == ["201"]

    # Ветка 2: 2023 -> неполный с годовым -> 2 опции (все 3 доступные или только годовой)
    assert grouped[2023].mode == "partial_with_annual"
    opts_2023 = build_year_download_options(grouped[2023])
    assert len(opts_2023) == 2
    assert len(opts_2023[0][1]) == 3
    assert [r.file_id for r in opts_2023[1][1]] == ["301"]

    # Ветка 3: 2026 -> годового нет -> "все доступные" + 3 отдельных отчета
    assert grouped[2026].mode == "no_annual"
    opts_2026 = build_year_download_options(grouped[2026])
    assert len(opts_2026) == 4
    assert len(opts_2026[0][1]) == 3
    assert [r.file_id for r in opts_2026[1][1]] == ["101"]

    # 3. Утилиты даты и распаковки .zip
    assert parse_ru_date_to_iso("30.10.2026") == "2026-10-30"
    zpath = tmp_path / "report.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("nested/balance_2025.pdf", b"%PDF-1.4 fake")
        zf.writestr("readme.txt", b"ignore")
    pdfs = extract_pdfs_from_zip(zpath)
    assert [p.name for p in pdfs] == ["balance_2025.pdf"]

    # 4. End-to-end проверка интерактивного мастера (сначала fetch без скачивания, потом download выбранного)
    downloaded_ids: list[str] = []

    class _FakeSession:
        def __init__(self, download_dir, cookies_path):
            self.download_dir = download_dir

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def fetch_reports(self, search_value, *, section_title):
            assert search_value == "7707083893"  # "сбер" разрешился в ИНН Сбербанка
            assert section_title == "Бухгалтерская (финансовая)"
            return sample_rows

        def download_rows(self, rows):
            downloaded_ids.extend(r.file_id or "" for r in rows)
            return [(r, zpath) for r in rows]

    class _StubPrompt:
        def __init__(self, value):
            self._value = value

        def ask(self):
            return self._value

    monkeypatch.setattr(cli, "EDisclosureSession", _FakeSession)
    # Выбор: раздел -> год 2025 -> опция 1 (только годовой)
    select_answers = iter(["Бухгалтерская (финансовая)", 2025, 1])
    monkeypatch.setattr(cli.questionary, "select", lambda *a, **kw: _StubPrompt(next(select_answers)))
    monkeypatch.setattr(cli.questionary, "confirm", lambda *a, **kw: _StubPrompt(False))

    rc = cli._interactive_edisclosure_wizard(
        Settings(),
        preset_query="сбер",
        download_dir=tmp_path / "downloads",
    )
    assert rc == 0
    assert downloaded_ids == ["201"]


def test_ytd_vs_instant_storage_standalone_and_sidecar_metadata(tmp_path: Path):
    """Проверяет 6M+FY в SQLite без искажений (H2 = FY - 6M), автоповорот и sidecar metadata.json."""
    import zipfile
    import pymupdf
    from src.edisclosure_parser import ReportRow, extract_pdfs_from_zip, load_pdf_metadata
    from src.extractor import detect_text_page_orientation, render_page_to_png
    from src.storage import compute_standalone_periods, load_panel, save_report_pit

    db_path = tmp_path / "incab_pit.sqlite"

    # 1. Сохраняем 6M 2025 (pub_date=2025-12-30) и FY 2025 (pub_date=2026-04-30)
    rep_6m = ParsedIFRSReport(
        ticker="INCAB",
        period_end="2025-06-30",
        source_file="6M2025.pdf",
        file_hash="h6m",
        balance_sheet=BalanceSheet(
            period_end="2025-06-30", currency="RUB", scale_multiplier=1e3,
            total_assets=_m(5_100_000, "Итого активы", 7),
            cash_and_equivalents=_m(150_000, "Денежные средства", 7),
        ),
        income_statement=IncomeStatement(
            period_end="2025-06-30", period_months=6, currency="RUB", scale_multiplier=1e3,
            revenue=_m(2_200_000, "Выручка", 6),
            net_profit=_m(30_000, "Чистая прибыль", 6),
        ),
        cash_flow=CashFlowStatement(
            period_end="2025-06-30", period_months=6, currency="RUB", scale_multiplier=1e3,
            operating_cash_flow=_m(100_000, "OCF", 9),
            cash_end_of_period=_m(150_000, "ДС на конец", 9),
        ),
        validation_status="validated",
    )
    rep_fy = ParsedIFRSReport(
        ticker="INCAB",
        period_end="2025-12-31",
        source_file="FY2025.pdf",
        file_hash="hfy",
        balance_sheet=BalanceSheet(
            period_end="2025-12-31", currency="RUB", scale_multiplier=1e3,
            total_assets=_m(5_520_035, "Итого активы", 8),
            cash_and_equivalents=_m(197_655, "Денежные средства", 8),
        ),
        income_statement=IncomeStatement(
            period_end="2025-12-31", period_months=12, currency="RUB", scale_multiplier=1e3,
            revenue=_m(4_997_905, "Выручка", 7),
            net_profit=_m(79_820, "Чистая прибыль", 7),
        ),
        cash_flow=CashFlowStatement(
            period_end="2025-12-31", period_months=12, currency="RUB", scale_multiplier=1e3,
            operating_cash_flow=_m(-57_166, "OCF", 10),
            cash_end_of_period=_m(197_655, "ДС на конец", 10),
        ),
        validation_status="validated",
    )

    save_report_pit(db_path, rep_6m, publication_date="2025-12-30")
    save_report_pit(db_path, rep_fy, publication_date="2026-04-30")

    panel = load_panel(db_path, tickers="INCAB")
    standalone = compute_standalone_periods(panel)

    # Для ОПУ (YTD): H2 2025 = FY 2025 - 6M 2025 (4_997_905 - 2_200_000 = 2_797_905 тыс. руб.)
    rev_fy = standalone[
        (standalone["metric_name"] == "revenue") & (standalone["period_end"] == "2025-12-31")
    ].iloc[0]
    assert rev_fy["period_months"] == 12
    assert rev_fy["standalone_months"] == 6
    assert rev_fy["standalone_value_rub"] == pytest.approx((4_997_905 - 2_200_000) * 1e3)

    # Для Баланса (instant) и cash_end_of_period вычитание НЕ применяется!
    assets_fy = standalone[
        (standalone["metric_name"] == "total_assets") & (standalone["period_end"] == "2025-12-31")
    ].iloc[0]
    assert assets_fy["period_type"] == "instant"
    assert assets_fy["standalone_value_rub"] == pytest.approx(5_520_035 * 1e3)

    cash_end_fy = standalone[
        (standalone["metric_name"] == "cash_end_of_period") & (standalone["period_end"] == "2025-12-31")
    ].iloc[0]
    assert cash_end_fy["standalone_value_rub"] == pytest.approx(197_655 * 1e3)

    # 2. Проверка детекции вертикального текста и автоповорота PNG в горизонталь
    rot_pdf = tmp_path / "rotated_text.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((200, 600), "Консолидированный отчет об изменениях в капитале за 2025 год", rotate=90)
    doc.save(str(rot_pdf))
    assert detect_text_page_orientation(doc[0]) == 270
    doc.close()

    upright_png = render_page_to_png(rot_pdf, page_idx=0, dpi=72, orientation_angle=270)
    pix_check = pymupdf.Pixmap(upright_png)
    assert pix_check.width > pix_check.height  # портретная 595x842 стала горизонтальной 842x595!

    # 3. Проверка сохранения и автозагрузки publication_date в metadata.json из последнего date-cell
    zpath = tmp_path / "incab_2025.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("kfo_2025.pdf", b"%PDF-1.4")
    row = ReportRow("2", "Годовая консолидированная", "2025", "30.04.2026", "30.04.2026", "zip, 11.8 МБ", "999", "https://ex/999")
    pdfs = extract_pdfs_from_zip(zpath, row_meta=row, ticker="INCAB", inn="5948073993")
    meta = load_pdf_metadata(pdfs[0])
    assert meta is not None
    assert meta["publication_date"] == "2026-04-30"
    assert meta["ticker"] == "INCAB"


def test_extract_pub_date_from_pdf_and_parse_dir_skips_existing(tmp_path: Path, monkeypatch):
    """Проверяет извлечение даты подписания из текста/метаданных PDF и скип распарсенных в parse-dir."""
    import argparse
    import pymupdf
    import main as cli
    from src.config import Settings
    from src.extractor import (
        ExtractedDocument,
        ExtractedPage,
        compute_file_hash,
        extract_publication_date_from_document,
    )
    from src.storage import is_report_already_parsed, save_report_pit

    # 1. Извлечение даты утверждения руководством (приоритет 1) и игнорирование дат доверенностей
    dummy_pdf = tmp_path / "incab_fy2025.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.set_metadata({"creationDate": "D:20260430192755+03'00'"})
    doc.save(str(dummy_pdf))
    doc.close()

    doc_approval = ExtractedDocument(
        pdf_path=str(dummy_pdf),
        file_hash=compute_file_hash(dummy_pdf),
        total_pages=2,
        pages=[
            ExtractedPage(
                0, 1, "scan",
                "Лицо, действующее на основании доверенности №1 от 01 июля 2025 г. сроком до 30 июня 2026 г.\n"
                "Аудиторская организация «ФинЭкспертиза»\n« 30 » Апреля 2026 г.",
                "paddleocr_vl", 0, 1, 1.0, "scan",
            ),
            ExtractedPage(
                1, 2, "scan",
                "Отчет о финансовом положении на 31 декабря 2025 года.\n"
                "Данная консолидированная финансовая отчетность была утверждена руководством 30.04.2026 года и подписана от его имени.",
                "paddleocr_vl", 0, 1, 1.0, "scan",
            ),
        ],
    )
    dt, src = extract_publication_date_from_document(doc_approval, dummy_pdf, period_end="2025-12-31")
    assert dt == "2026-04-30"
    assert src == "pdf:утверждение руководством"

    # Аудиторское заключение без строки утверждения -> берет 30.04.2026 и игнорирует "сроком до 30 июня 2026"!
    doc_auditor_only = ExtractedDocument(
        pdf_path=str(dummy_pdf),
        file_hash=doc_approval.file_hash,
        total_pages=1,
        pages=[doc_approval.pages[0]],
    )
    dt2, src2 = extract_publication_date_from_document(doc_auditor_only, dummy_pdf, period_end="2025-12-31")
    assert dt2 == "2026-04-30"
    assert src2 == "pdf:аудиторское заключение"

    # Пустой текст -> берет из метаданных PDF (creationDate)
    doc_empty_text = ExtractedDocument(
        pdf_path=str(dummy_pdf),
        file_hash=doc_approval.file_hash,
        total_pages=1,
        pages=[ExtractedPage(0, 1, "text", "Отчет за 2025 год", "pymupdf4llm", 10, 0, 0.0, "text")],
    )
    dt3, src3 = extract_publication_date_from_document(doc_empty_text, dummy_pdf, period_end="2025-12-31")
    assert dt3 == "2026-04-30"
    assert src3 == "pdf:metadata(creationDate)"

    # 2. Проверка parse-dir: один файл уже в БД -> скипается, второй -> парсится с тикером INCAB
    sub = tmp_path / "reports" / "ПАО ИНКАБ ХОЛДИНГ"
    sub.mkdir(parents=True)
    pdf_done = sub / "already_done.pdf"
    pdf_new = sub / "new_report.pdf"
    pdf_done.write_bytes(b"%PDF-1.4 done-content")
    pdf_new.write_bytes(b"%PDF-1.4 new-content")

    db_path = tmp_path / "pit.sqlite"
    existing_rep = make_report()
    existing_rep.ticker = "INCAB"
    existing_rep.source_file = str(pdf_done)
    existing_rep.file_hash = compute_file_hash(pdf_done)
    save_report_pit(db_path, existing_rep, publication_date="2025-12-30")

    assert is_report_already_parsed(db_path, file_hash=compute_file_hash(pdf_done)) is True
    assert is_report_already_parsed(db_path, file_hash=compute_file_hash(pdf_new)) is False

    parsed_calls: list[tuple[str, str]] = []

    def fake_cmd_parse(ns, *, settings_override=None):
        parsed_calls.append((Path(ns.pdf_path).name, ns.ticker))
        return 0

    monkeypatch.setattr(cli, "cmd_parse", fake_cmd_parse)
    rc = cli.cmd_parse_dir(
        argparse.Namespace(
            dir_path=str(sub),
            ticker=None,
            force=False,
            provider=None,
            db=str(db_path),
            cache_dir=None,
            no_cache=False,
            skip_ocr=False,
            extract_only=False,
        ),
        settings_override=Settings(db_path=db_path),
    )
    assert rc == 0
    assert parsed_calls == [("new_report.pdf", "INCAB")]


def test_edge_clipping_detection_and_suffix_repair():
    """Проверяет детекцию клиппинга по bbox и суффиксально-префиксное восстановление БЕЗ LLM."""
    from src.text_repair import (
        EdgeClippingInfo,
        detect_edge_clipping_from_dict,
        repair_clipped_markdown,
    )

    sample_md = (
        "овия по вышеуказанным финансовым обязательствам:\n"
        "раведливая стоимость кредиторской задолженности примерно равна ее балансовой.\n"
        "исание процессов управления рисками.\n"
        "<table>"
        "<tr><td>адолженность по НДС</td><td>77 077</td><td>116 387</td></tr>"
        "<tr><td>алог на имущество</td><td>3 495</td><td>4 109</td></tr>"
        "<tr><td>алог на землю</td><td>107</td><td>218</td></tr>"
        "<tr><td>адолженность перед внебюджетными фондами</td><td>777</td><td>30 502</td></tr>"
        "<tr><td>адолженность по НДФЛ</td><td>–</td><td>7 214</td></tr>"
        "<tr><td>Ірочие налоги</td><td>30</td><td>226</td></tr>"
        "</table>"
    )

    # 1. Без клиппинга -> функция НЕ делает НИ ОДНОЙ замены!
    no_clip = detect_edge_clipping_from_dict(
        {
            "width": 1191,
            "parsing_res_list": [
                {"block_label": "text", "block_bbox": [80, 100, 900, 150]},
                {"block_label": "table", "block_bbox": [75, 200, 1050, 700]},
            ],
        }
    )
    assert no_clip.any_clipped is False
    untouched, count_zero = repair_clipped_markdown(sample_md, no_clip)
    assert count_zero == 0
    assert untouched == sample_md

    # 2. Левый клиппинг (как на стр. 45 INCAB 2024: x0 == 0) -> восстанавливает все обрезанные строки
    left_clip = detect_edge_clipping_from_dict(
        {
            "width": 1191,
            "parsing_res_list": [
                {"block_label": "text", "block_bbox": [0, 180, 520, 223]},
                {"block_label": "table", "block_bbox": [0, 534, 1018, 756]},
            ],
        }
    )
    assert left_clip.left_clipped is True
    assert left_clip.right_clipped is False

    fixed, count = repair_clipped_markdown(sample_md, left_clip)
    assert count == 9
    assert "Условия по вышеуказанным" in fixed
    assert "Справедливая стоимость" in fixed
    assert "Описание процессов" in fixed
    assert "<td>Задолженность по НДС</td>" in fixed
    assert "<td>Налог на имущество</td>" in fixed
    assert "<td>Налог на землю</td>" in fixed
    assert "<td>Задолженность перед внебюджетными фондами</td>" in fixed
    assert "<td>Задолженность по НДФЛ</td>" in fixed
    assert "<td>Прочие налоги</td>" in fixed
    # Числа не затронуты
    assert "<td>77 077</td>" in fixed

    # 3. Правый клиппинг -> префиксное восстановление текста без трогания цифр
    right_clip = EdgeClippingInfo(left_clipped=False, right_clipped=True)
    right_md = "<table><tr><td>Денежные средства и их эквивален</td><td>915 937</td></tr></table>"
    fixed_r, count_r = repair_clipped_markdown(right_md, right_clip)
    assert count_r == 1
    assert "<td>Денежные средства и их эквиваленты</td>" in fixed_r
    assert "<td>915 937</td>" in fixed_r


def test_html_row_shift_repair_ocr_routing_and_period_consistency():
    """Проверяет ремонт сдвига строк HTML-таблиц (±1), OCR-роутинг и контроль периода между формами."""
    from bs4 import BeautifulSoup
    from src.text_repair import repair_shifted_html_tables

    # 1. Паттерн A (сдвиг вверх: `Капитал` с числами -> `Итого капитал` пустой, как в INCAB 2022 BS)
    shifted_up = (
        "<table>"
        "<tr><td>Капитал</td><td>24</td><td>10</td><td>10</td></tr>"
        "<tr><td>Уставный капитал</td><td></td><td>145 599</td><td>(243 042)</td></tr>"
        "<tr><td>Нераспределенная прибыль</td><td></td><td>-</td><td>(35 527)</td></tr>"
        "<tr><td>Резерв трансляции</td><td></td><td>9 549</td><td>(25 706)</td></tr>"
        "<tr><td>Доля неконтролирующих акционеров</td><td></td><td>155 158</td><td>(304 265)</td></tr>"
        "<tr><td>Итого капитал</td><td></td><td></td><td></td></tr>"
        "</table>"
    )
    fixed_up, n_up = repair_shifted_html_tables(shifted_up)
    assert n_up == 1
    rows_up = [
        [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        for tr in BeautifulSoup(fixed_up, "html.parser").find_all("tr")
    ]
    assert rows_up[0] == ["Капитал", "", "", ""]
    assert rows_up[1] == ["Уставный капитал", "24", "10", "10"]
    assert rows_up[2] == ["Нераспределенная прибыль", "", "145 599", "(243 042)"]
    assert rows_up[4] == ["Доля неконтролирующих акционеров", "", "9 549", "(25 706)"]
    assert rows_up[5] == ["Итого капитал", "", "155 158", "(304 265)"]

    # 2. Паттерн B (сдвиг вниз: пустой `Итого ...` -> безымянная строка с числами, как в INCAB 6M 2026 BS)
    shifted_down = (
        "<table>"
        "<tr><td>Уставный капитал</td><td>24</td><td>8 000 000</td><td>8 000 000</td></tr>"
        "<tr><td colspan='4'>Итого собственный капитал, приходящийся на акционеров</td></tr>"
        "<tr><td>Неконтролирующие доли участия</td><td>7</td><td>2 613 807</td><td>505 875</td></tr>"
        "<tr><td>Итого собственный капитал</td><td></td><td>95 896</td><td>50 195</td></tr>"
        "<tr><td></td><td></td><td>2 709 703</td><td>556 070</td></tr>"
        "</table>"
    )
    fixed_dn, n_dn = repair_shifted_html_tables(shifted_down)
    assert n_dn == 1
    rows_dn = [
        [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        for tr in BeautifulSoup(fixed_dn, "html.parser").find_all("tr")
    ]
    assert len(rows_dn) == 4
    assert rows_dn[1] == ["Итого собственный капитал, приходящийся на акционеров", "", "2 613 807", "505 875"]
    assert rows_dn[2] == ["Неконтролирующие доли участия", "7", "95 896", "50 195"]
    assert rows_dn[3] == ["Итого собственный капитал", "", "2 709 703", "556 070"]

    # 3. Защита от ложного срабатывания на легитимном безымянном подытоге после заголовка с `:`
    valid_unnamed_subtotal = (
        "<table>"
        "<tr><td colspan='3'>Чистая прибыль, приходящаяся на:</td></tr>"
        "<tr><td>участников материнской компании</td><td>260 680</td><td>244 323</td></tr>"
        "<tr><td>долю неконтролирующих участников</td><td>9 489</td><td>(10 647)</td></tr>"
        "<tr><td></td><td>270 169</td><td>233 676</td></tr>"
        "</table>"
    )
    untouched, n_zero = repair_shifted_html_tables(valid_unnamed_subtotal)
    assert n_zero == 0
    assert untouched == valid_unnamed_subtotal

    # 4. OCR-роутинг: `отчот о финансовом положении` (2 стр.) + отсев Примечания `# **22. ...**`
    pages = [
        ExtractedPage(
            page_idx=5, page_num=6, page_type="scan",
            markdown="Консолидированный промежуточный сокращенный отчот о финансовом положении на 30 июня 2026\n<table><tr><td>Итого активы</td><td>8 581 365</td></tr></table>",
            source="paddleocr_vl", chars=0, images=1, img_coverage=0.9, reason="scan",
        ),
        ExtractedPage(
            page_idx=6, page_num=7, page_type="scan",
            markdown="Консолидированный промежуточный сокращенный отчот о финансовом положении на 30 июня 2026\n<table><tr><td>Итого собственный капитал и обязательства</td><td>8 581 365</td></tr></table>",
            source="paddleocr_vl", chars=0, images=1, img_coverage=0.9, reason="scan",
        ),
        ExtractedPage(
            page_idx=42, page_num=43, page_type="text",
            markdown="# **22. Денежные средства и краткосрочные депозиты**\nДля целей отчета о движении денежных средств:\n|Статья|2025|\n|---|---|\n|Итого|102 571|",
            source="pymupdf4llm", chars=400, images=0, img_coverage=0.0, reason="text",
        ),
    ]
    routed = route_pages(pages)
    assert routed["balance_sheet"] == [5, 6]
    assert routed["cash_flow"] == []

    # 5. Валидатор ловит расхождение `period_end` между формами (если одна форма взяла прошлый год)
    rep = make_report()
    assert rep.income_statement is not None
    rep.income_statement.period_end = "2025-03-31"
    val = validate_report(rep)
    assert val.is_valid is False
    period_errors = [i for i in val.errors if i.rule_id == "cross_period_end_mismatch"]
    assert len(period_errors) == 1
    assert "income_statement" in period_errors[0].affected_statements

    # 6. Валидатор предупреждает о сдвиге компонентов капитала (как в 2022 BS до ремонта)
    rep_eq = make_report()
    assert rep_eq.balance_sheet is not None
    rep_eq.balance_sheet.share_capital = _m(145_599, "Уставный капитал", 8)
    rep_eq.balance_sheet.retained_earnings_and_reserves = _m(9_549, "Резерв трансляции", 8)
    rep_eq.balance_sheet.treasury_shares = None
    rep_eq.balance_sheet.perpetual_bonds = None
    rep_eq.balance_sheet.equity_attributable_to_owners = _m(155_158, "Итого капитал", 8)
    rep_eq.balance_sheet.non_controlling_interest = None
    rep_eq.balance_sheet.total_equity = _m(155_158, "Итого капитал", 8)
    val_eq = validate_report(rep_eq)
    assert any(w.rule_id == "bs_equity_components" for w in val_eq.warnings)


def test_redacted_ifrs_broken_text_layer_and_note_summary_guard():
    """Проверяет детектор битого OCR-слоя, защиту от таблиц дочек в Примечаниях и валидацию закрытых форм № 1102."""
    from src.extractor import is_readable_text
    from src.mapper import has_redaction_markers

    # 1. Детектор битого встроенного текстового слоя (как в IRKT 2025/2024)
    clean_ru = "Консолидированный отчет о финансовом положении на 31 декабря 2025 года в миллионах рублей. " * 6
    garbage_ocr = (
        "Консо,11щ11роваtшыii отче1 о ф11шшсовом щыожею111 за 31 дек~б~~ 2025 г. "
        "Пр11бьшь от олеращ101шоп деятсдыtосл1110сле rосударстщт11ь~х субсидий "
    ) * 4
    assert is_readable_text(clean_ru, has_fullpage_image=True) is True
    assert is_readable_text(garbage_ocr, has_fullpage_image=True) is False

    # 2. Защита роутера от «Обобщенного отчета» по дочерним компаниям внутри примечаний (стр. 30-31)
    pages = [
        ExtractedPage(
            page_idx=7, page_num=8, page_type="scan",
            markdown="Консолидированный отчет о прибылях и убытках за 2025 год\n<table><tr><td>Прибыль за период</td><td>11 400</td></tr></table>",
            source="paddleocr_vl", chars=0, images=1, img_coverage=1.0, reason="scan",
        ),
        ExtractedPage(
            page_idx=15, page_num=16, page_type="scan",
            markdown="Примечания к консолидированной финансовой отчетности за 2025 год",
            source="paddleocr_vl", chars=0, images=1, img_coverage=1.0, reason="scan",
        ),
        ExtractedPage(
            page_idx=16, page_num=17, page_type="scan",
            markdown="Примечания к консолидированной финансовой отчетности за 2025 год",
            source="paddleocr_vl", chars=0, images=1, img_coverage=1.0, reason="scan",
        ),
        ExtractedPage(
            page_idx=29, page_num=30, page_type="scan",
            markdown="Обобщенный отчет о финансовом положении на 31 декабря 2025 года:\n<table><tr><td>Чистые активы</td><td>2 964</td></tr></table>",
            source="paddleocr_vl", chars=0, images=1, img_coverage=1.0, reason="scan",
        ),
    ]
    routed = route_pages(pages)
    assert routed["income_statement"] == [7]
    assert routed["balance_sheet"] == []  # стр. 30 из примечаний НЕ перехватила Баланс!

    # 3. Закрытая отчетность (ПП РФ № 1102): отсутствие скрытых строк -> warning, НЕ error!
    assert has_redaction_markers("Информация не подлежит раскрытию на рынке ценных бумаг") is True
    redacted_rep = ParsedIFRSReport(
        ticker="IRKT",
        period_end="2025-06-30",
        source_file="irkt.pdf",
        file_hash="h_irkt",
        balance_sheet=BalanceSheet(
            period_end="2025-06-30", currency="RUB", scale_multiplier=1e6, is_redacted=True,
            total_current_assets=_m(471_689, "Итого оборотные активы", 7),
            total_non_current_assets=_m(176_212, "Итого внеоборотные активы", 7),
            total_assets=_m(647_901, "Итого активы", 7),
            total_liabilities=_m(539_082, "Итого обязательства", 7),
            total_equity=_m(108_819, "Итого капитал", 7),
            total_liabilities_and_equity=_m(647_901, "Итого капитал и обязательства", 7),
            # cash_and_equivalents скрыт эмитентом -> None
        ),
        income_statement=IncomeStatement(
            period_end="2025-06-30", period_months=6, currency="RUB", scale_multiplier=1e6, is_redacted=True,
            profit_before_tax=_m(1_133, "Прибыль до налогообложения", 5),
            income_tax_expense=_m(1_411, "Доход по налогу на прибыль", 5),
            net_profit=_m(2_544, "Прибыль за период", 5),
            # revenue скрыта эмитентом -> None
        ),
    )
    val_red = validate_report(redacted_rep)
    assert val_red.is_valid is True
    assert any(w.rule_id == "bs_missing_cash_and_equivalents" for w in val_red.warnings)
    assert any(w.rule_id == "is_missing_revenue" for w in val_red.warnings)

    # Но реальная арифметическая ошибка в раскрытых цифрах всё равно остается жесткой ошибкой!
    redacted_rep.balance_sheet.total_assets = _m(999_999, "Сломанный итог", 7)
    val_broken = validate_report(redacted_rep)
    assert val_broken.is_valid is False
    assert any(e.rule_id == "bs_assets_eq_liab_plus_equity" for e in val_broken.errors)


def test_paddleocr_bbox_table_alignment_clipping_and_suspicious_labels():
    """Проверяет геометрическую сборку таблиц из rec_boxes, детекцию клиппинга и защиту от raw_label без текста."""
    from src.extractor import format_paddleocr_boxes_to_markdown
    from src.text_repair import detect_edge_clipping_from_dict

    # 1. 2-колоночная форма (как ДДС IRKT 6M 2026) с пустыми ячейками в разных колонках
    res_2col = {
        "rec_texts": [
            "Убыток до налогообложения", "(5 104)", "1 133",
            "Уплаченный налог на прибыль", "(317)", "(194)",
            "Выплаченные дивиденды НДУ", "(5)",
            "Выкуп НДУ", "(93)",
            "Денежные средства на конец периода", "9", "42 636", "61 074",
        ],
        "rec_boxes": [
            [100, 100, 450, 120], [800, 100, 880, 120], [1000, 100, 1070, 120],
            [100, 140, 450, 160], [800, 140, 880, 160], [1000, 140, 1070, 160],
            [100, 180, 450, 200], [810, 180, 860, 200],
            [100, 220, 450, 240], [1010, 220, 1060, 240],
            [100, 260, 450, 280], [660, 260, 680, 280], [800, 260, 880, 280], [1000, 260, 1080, 280],
        ],
    }
    md_2col = format_paddleocr_boxes_to_markdown(res_2col)
    lines = md_2col.splitlines()
    assert "Выплаченные дивиденды НДУ | (5) | —" in lines
    assert "Выкуп НДУ | — | (93)" in lines
    assert "Денежные средства на конец периода | 9 | 42 636 | 61 074" in lines

    # 2. 3-колоночная таблица (график погашения) НЕ схлопывается в 2 колонки
    res_3col = {
        "rec_texts": [
            "Кредиты банков", "100", "200", "300",
            "Облигации", "50", "150", "200",
            "Итого", "150", "350", "500",
        ],
        "rec_boxes": [
            [100, 100, 300, 120], [600, 100, 660, 120], [800, 100, 860, 120], [1000, 100, 1060, 120],
            [100, 140, 300, 160], [600, 140, 660, 160], [800, 140, 860, 160], [1000, 140, 1060, 160],
            [100, 180, 300, 200], [600, 180, 660, 200], [800, 180, 860, 200], [1000, 180, 1060, 200],
        ],
    }
    md_3col = format_paddleocr_boxes_to_markdown(res_3col)
    assert "Кредиты банков | 100 | 200 | 300" in md_3col

    # 3. Детекция левого клиппинга по `rec_boxes`
    clip = detect_edge_clipping_from_dict(
        {
            "image_width": 1200,
            "rec_boxes": [[1, 100, 300, 120], [2, 140, 300, 160], [0, 180, 300, 200]],
        }
    )
    assert clip.left_clipped is True
    assert clip.right_clipped is False

    # 4. Валидатор ловит числовые raw_label даже на закрытой форме (`is_redacted=True`)
    bad_cf_rep = ParsedIFRSReport(
        ticker="IRKT",
        period_end="2026-06-30",
        source_file="irkt_6m26.pdf",
        file_hash="h_irkt_cf",
        cash_flow=CashFlowStatement(
            period_end="2026-06-30",
            period_months=6,
            currency="RUB",
            scale_multiplier=1e6,
            is_redacted=True,
            operating_cash_flow=_m(42_636, "42 636", 8),
            investing_cash_flow=_m(2_693, "2 693", 8),
        ),
    )
    val_bad = validate_report(bad_cf_rep)
    assert val_bad.is_valid is False
    assert any(e.rule_id == "cf_suspicious_raw_labels" for e in val_bad.errors)


def test_hierarchical_subheadings_canonical_labels_and_db_deduplication(tmp_path: Path):
    """Проверяет разворачивание строчных подзаголовков, канонизацию меток и идемпотентность SQLite."""
    from src.schemas import get_canonical_label, normalize_maturity_bucket_key
    from src.storage import canonicalize_and_deduplicate_db
    from src.text_repair import normalize_raw_label, resolve_hierarchical_table_labels

    # 1. HTML-таблица (INCB 2022 IS): две одинаковые строчные подстроки под разными родителями
    html_incb = (
        "<table>"
        "<tr><td>Чистая прибыль, приходящаяся на:</td></tr>"
        "<tr><td>участников материнской компании</td><td>260 680</td><td>244 323</td></tr>"
        "<tr><td>долю неконтролирующих участников</td><td>9 489</td><td>(10 647)</td></tr>"
        "<tr><td></td><td>270 169</td><td>233 676</td></tr>"
        "<tr><td>Прочий совокупный доход, приходящийся на:</td></tr>"
        "<tr><td>участников материнской компании</td><td>-</td><td>(10 550)</td></tr>"
        "</table>"
    )
    resolved_html, n_html = resolve_hierarchical_table_labels(html_incb)
    assert n_html == 3
    assert "Чистая прибыль, приходящаяся на: участников материнской компании" in resolved_html
    assert "Чистая прибыль, приходящаяся на: долю неконтролирующих участников" in resolved_html
    assert "Прочий совокупный доход, приходящийся на: участников материнской компании" in resolved_html

    # 2. Markdown pipe-таблица (INCB 6M25 CF + GAZP p.17 Debt Note): перенос + Платежи/Сроки погашения
    md_pipe = "\n".join(
        [
            "|Доля в прибыли ассоциированной|(11 476)|464|",
            "|компании|||",
            "|Платежи - всего|(3 134 368)|(4 837 508)|",
            "|процентов по долговым обязательствам|(379 154)|(302 164)|",
            "|За вычетом текущей части|||",
            "|долгосрочной задолженности по кредитам и займам|(1 015 372)|(897 482)|",
            "|**Срок погашения кредитов и займов**|**31 марта**|**31 декабря**|",
            "||**2026 года**|**2025 года**|",
            "|от одного года до двух лет|1 063 367|1 220 415|",
        ]
    )
    resolved_pipe, n_pipe = resolve_hierarchical_table_labels(md_pipe)
    assert n_pipe >= 4
    assert "|Доля в прибыли ассоциированной компании|(11 476)|464|" in resolved_pipe
    assert "|Платежи - всего: процентов по долговым обязательствам|(379 154)|(302 164)|" in resolved_pipe
    assert "|За вычетом текущей части долгосрочной задолженности по кредитам и займам|(1 015 372)|(897 482)|" in resolved_pipe
    assert "|Срок погашения кредитов и займов: от одного года до двух лет|1 063 367|1 220 415|" in resolved_pipe

    # 3. Нормализация OCR-опечаток, регистра, строчных сирот и ключей погашения
    assert normalize_maturity_bucket_key("от 1 до 2 лет") == "1_to_2y"
    assert normalize_maturity_bucket_key("more_than_5_years") == "over_5y"
    assert (
        get_canonical_label("income_statement", "net_profit_attributable_to_owners")
        == "Чистая прибыль, относящаяся к акционерам материнской компании"
    )
    assert (
        normalize_raw_label(
            "участников материинской компании",
            statement_type="income_statement",
            metric_name="net_profit_attributable_to_owners",
            canonical_label=get_canonical_label("income_statement", "net_profit_attributable_to_owners"),
        )
        == "Чистая прибыль, приходящаяся на: участников материнской компании"
    )
    assert normalize_raw_label("ИТОГО АКТИВЫ") == "Итого активы"

    # 4. Идемпотентная защита от дубликатов в save_report_pit + canonical_label в load_panel
    db_path = tmp_path / "pit_canon.sqlite"
    rep = make_report()
    rep.validation_status = "validated"
    n1 = save_report_pit(db_path, rep, publication_date="2026-05-27")
    n2 = save_report_pit(db_path, rep, publication_date="2026-05-27")
    assert n1 > 40
    assert n2 == 0  # повторная вставка того же снимка не плодит дубликаты!

    # Но более поздний рестейтмент (новая дата публикации) продолжает сохраняться append-only
    n3 = save_report_pit(db_path, rep, publication_date="2026-08-15")
    assert n3 == n1

    panel = load_panel(db_path, tickers="GAZP")
    assert "canonical_label" in panel.columns
    assert panel["canonical_label"].isna().sum() == 0

    stats = canonicalize_and_deduplicate_db(db_path)
    assert stats["deleted_duplicates"] == 0




