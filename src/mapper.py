"""Автоматический роутинг страниц МСФО и Structured Outputs маппинг через LLM (OpenAI / Gemini)."""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar, get_args, get_origin

from pydantic import BaseModel

from src.config import Settings
from src.extractor import ExtractedDocument, ExtractedPage
from src.schemas import (
    BalanceSheet,
    CashFlowStatement,
    DebtMaturityBucket,
    DebtNote,
    IncomeStatement,
    MetricItem,
    ParsedIFRSReport,
    StatementType,
)
from src.text_repair import resolve_hierarchical_table_labels

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ============================================================ PAGE ROUTER ===

_TOC_MARKERS = ("оглавление", "содержание", "table of contents")
_DOT_LEADER_RE = re.compile(r"\.{5,}\s*\d+")
_TOC_NUMBERED_LINE_RE = re.compile(r"^\s*\d{1,2}\.\s+.+\s+\d{1,3}\s*$", re.MULTILINE)
_AUDITOR_PAGE_MARKERS = (
    "аудиторское заключение независимого аудитора",
    "заключение по результатам обзорной проверки",
    "мнение аудитора",
    "ответственность аудитора за аудит",
    "independent auditor's report",
)

_PRIMARY_STATEMENT_REGEXES: dict[StatementType, tuple[re.Pattern[str], ...]] = {
    "balance_sheet": (
        re.compile(r"\bбухгалтерск(?:ий|ого)\s+баланс\b", re.IGNORECASE),
        re.compile(r"\bотч[еёо]т\s+о\s+ф[иін]нансовом\s+положени", re.IGNORECASE),
        re.compile(r"\bconsolidated\s+balance\s+sheet\b", re.IGNORECASE),
        re.compile(r"\bstatement\s+of\s+financial\s+position\b", re.IGNORECASE),
    ),
    "income_statement": (
        re.compile(r"\bотч[еёо]т\s+о\s+(?:прочем\s+)?совокупном\s+доходе\b", re.IGNORECASE),
        re.compile(r"\bотч[еёо]т\s+о\s+прибыли\s+или\s+убытке\b", re.IGNORECASE),
        re.compile(r"\bотч[еёо]т\s+о\s+прибылях\s+и\s+убытках\b", re.IGNORECASE),
        re.compile(r"\bотч[еёо]т\s+о\s+ф[иін]нансовых\s+результатах\b", re.IGNORECASE),
        re.compile(r"\bstatement\s+of\s+(?:other\s+)?comprehensive\s+income\b", re.IGNORECASE),
        re.compile(r"\bconsolidated\s+income\s+statement\b", re.IGNORECASE),
    ),
    "cash_flow": (
        re.compile(r"\bотч[еёо]т\s+о\s+дв[иін]жени[ия]\s+ден[еёо]жных\s+средств\b", re.IGNORECASE),
        re.compile(r"\bstatement\s+of\s+cash\s+flows\b", re.IGNORECASE),
        re.compile(r"\bcash\s+flow\s+statement\b", re.IGNORECASE),
    ),
}

_NUMBERED_NOTE_TOP_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:\*{1,2})?\s*(?:примечание\s*)?\d{1,2}\.\s+[А-ЯЁA-Z]",
    re.MULTILINE,
)

_DEBT_NOTE_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:#+\s*)?(?:\*{1,2})?\s*(?:примечание\s*)?\d{1,2}\.?\s+"
    r"(?:долгосрочные\s+кредиты\s+и\s+займы|краткосрочные\s+кредиты\s+и\s+займы|"
    r"кредиты\s+и\s+займы|за[её]мные\s+средства|долговые\s+обязательства|"
    r"long-term\s+borrowings|borrowings|loans\s+and\s+borrowings)",
    re.IGNORECASE,
)

_DEBT_DETAIL_KEYWORDS = (
    "срокам погашения",
    "срок погашения",
    "фиксированной процентной ставк",
    "плавающие процентные ставк",
    "за вычетом текущей части",
    "maturity",
    "fixed interest rate",
    "floating interest rate",
)


def _normalize_text(text: str) -> str:
    clean = re.sub(r"<[^>]+>", " ", text)
    clean = re.sub(r"[*_`#]", " ", clean)
    clean = re.sub(r"\s+", " ", clean)
    return clean.strip().lower()


def _has_table(markdown: str) -> bool:
    """Проверяет, содержит ли страница таблицу (HTML <table> или Markdown/координатную pipe-таблицу)."""
    low = markdown.lower()
    if "<table" in low or "|---" in low or "| ---" in low:
        return True
    # 3-колоночная таблица вида `Статья | 2026 | 2025` содержит 2 разделителя `|` на строку
    pipe_lines = sum(1 for ln in markdown.splitlines() if ln.count("|") >= 2)
    return pipe_lines >= 3


def _is_auditor_page(markdown: str) -> bool:
    low = _normalize_text(markdown[:900])
    return any(m in low for m in _AUDITOR_PAGE_MARKERS)


def _is_toc_page(markdown: str) -> bool:
    """Отсеивает страницу оглавления/содержания (с точками, таблицей или простым списком страниц)."""
    low = _normalize_text(markdown)
    dot_leaders = len(_DOT_LEADER_RE.findall(markdown))
    if dot_leaders >= 4:
        return True

    # Если страница содержит >= 5 пронумерованных пунктов примечаний с номером страницы в конце строки
    if len(_TOC_NUMBERED_LINE_RE.findall(markdown)) >= 5:
        return True

    matched_forms = sum(
        1
        for patterns in _PRIMARY_STATEMENT_REGEXES.values()
        if any(p.search(low) for p in patterns)
    )
    # Если на странице без таблицы упомянуты сразу >= 2 разные основные формы — это оглавление (или аудиторский отчёт)
    if not _has_table(markdown) and matched_forms >= 2:
        return True

    has_toc_heading = any(m in low[:200] for m in _TOC_MARKERS)
    if has_toc_heading and (dot_leaders >= 2 or matched_forms >= 2):
        return True

    return False


def _detect_primary_by_table_content(full_norm: str) -> StatementType | None:
    """Резервное определение основной формы по содержимому таблицы (если заголовок обрезан/искажен OCR)."""
    # Баланс (единая страница ИЛИ многостраничный: отдельно Активы, отдельно Капитал и обязательства)
    has_assets_block = (
        "итого активы" in full_norm
        and ("внеоборотные активы" in full_norm or "оборотные активы" in full_norm)
    )
    has_liab_equity_block = (
        "итого обязательства" in full_norm
        and ("итого капитал" in full_norm or "итого собственный капитал" in full_norm)
        and (
            "итого собственный капитал и обязательства" in full_norm
            or "итого капитал и обязательства" in full_norm
            or "итого обязательства и капитал" in full_norm
        )
    )
    if has_assets_block or has_liab_equity_block:
        return "balance_sheet"
    if (
        "выручка" in full_norm
        and ("прибыль до налогообложения" in full_norm or "убыток)/прибыль до налогообложения" in full_norm)
        and ("налог на прибыль" in full_norm or "валовая прибыль" in full_norm or "операционная прибыль" in full_norm)
    ):
        return "income_statement"
    if (
        "операционная деятельность" in full_norm
        and "инвестиционная деятельность" in full_norm
        and "финансовая деятельность" in full_norm
    ):
        return "cash_flow"
    return None


_REDACTION_MARKERS = (
    "не подлежит раскрытию",
    "не подлежат раскрытию",
    "сведения не раскрываются",
    "информация не раскрывается",
    "доступ к ней ограничен",
    "доступ к которой ограничен",
    "доступ ограничен в соответствии",
    "доступ ограничен",
    "раскрытие указанной информации ограничено",
    "ограничение раскрытия информации",
    "в неполном объеме",
    "в неполном объёме",
    "с изъятиями",
    "ограничен в соответствии с требованиями законодательства",
)

_REDACTION_DECREE_RE = re.compile(
    r"(?:(?:постановлен\w*|пп\s*рф).*?(?:№|n[oоe]?\.?)\s*(?:1102|1587|416|1490))|"
    r"(?:(?:1102|1587|416|1490).*?(?:огранич|не\s+раскрыв|не\s+подлеж|изъят|неполн))",
    re.IGNORECASE,
)


def has_redaction_markers(text: str) -> bool:
    """Определяет, содержит ли страница формы юридическую плашку о скрытии части данных (ПП РФ № 1102/1587/416)."""
    norm = _normalize_text(text)
    if any(m in norm for m in _REDACTION_MARKERS):
        return True
    if _REDACTION_DECREE_RE.search(norm):
        return True
    # Проверка на слитный текст без пробелов или OCR-артефакты
    compact = norm.replace(" ", "")
    return any(
        token in compact
        for token in (
            "неподлежитраскрыт",
            "неподлежатраскрыт",
            "сведениянераскрыв",
            "информациянераскрыв",
            "доступкнейогранич",
            "доступкоторойогранич",
            "раскрытиеуказаннойинформацииогранич",
            "ограничениераскрытияинформации",
            "внеполномобъеме",
            "внеполномобъёме",
        )
    )


def _is_note_page(markdown: str) -> bool:
    head = _normalize_text(markdown[:500])
    if "примечания к " in head or "notes to the " in head:
        return True
    # Страница примечания без верхнего колонтитула (начинается сразу с `# **22. Денежные средства...**`)
    first_nonempty = next((ln for ln in markdown.splitlines() if ln.strip()), "")
    if _NUMBERED_NOTE_TOP_RE.match(first_nonempty):
        return True
    return False


def route_pages(pages: list[ExtractedPage]) -> dict[StatementType, list[int]]:
    """Определяет 0-based индексы страниц для Баланса, ОПУ, ДДС и Примечания по долгу."""
    routed: dict[StatementType, list[int]] = {
        "balance_sheet": [],
        "income_statement": [],
        "cash_flow": [],
        "debt_note": [],
    }

    debt_candidates: list[tuple[int, int]] = []  # (score, page_idx)
    note_pages_seen = 0

    for page in pages:
        md = page.markdown.strip()
        if not md or _is_toc_page(md) or _is_auditor_page(md):
            continue

        head_norm = _normalize_text(md[:700])
        full_norm = _normalize_text(md)
        is_note = _is_note_page(md)
        if is_note:
            note_pages_seen += 1
        # Таблицы «Обобщенный отчет о ...» по дочерним компаниям внутри примечаний (после стр. 15) — это НЕ основные формы!
        is_subsidiary_summary_in_notes = (
            (note_pages_seen >= 2 and page.page_idx >= 14)
            or (page.page_idx >= 14 and ("обобщенный отчет" in head_norm or "обобщённый отчет" in head_norm))
        )
        has_tbl = _has_table(md)

        # 1. Основные формы (Баланс, ОПУ, ДДС) — обязательно на странице не-примечания и с таблицей
        # (или явный заголовок на короткой мок-странице без таблиц в тестах)
        matched_primary = False
        if not is_note and not is_subsidiary_summary_in_notes and (has_tbl or len(md) < 350):
            for stype, patterns in _PRIMARY_STATEMENT_REGEXES.items():
                if any(p.search(head_norm) for p in patterns):
                    routed[stype].append(page.page_idx)
                    matched_primary = True
                    break

            if not matched_primary and has_tbl:
                fallback_stype = _detect_primary_by_table_content(full_norm)
                if fallback_stype is not None:
                    routed[fallback_stype].append(page.page_idx)
                    matched_primary = True

        if matched_primary:
            continue

        # 2. Примечание по долгу / кредитам и займам (требует таблицу на странице или заголовок примечания)
        score = 0
        if _DEBT_NOTE_HEADING_RE.search(md):
            score += 5
        elif "долгосрочные кредиты и займы" in head_norm or "кредиты и займы" in head_norm:
            score += 3

        detail_hits = sum(1 for kw in _DEBT_DETAIL_KEYWORDS if kw in full_norm)
        if score > 0:
            score += detail_hits
        elif (is_note or has_tbl) and detail_hits >= 2 and ("кредит" in full_norm or "займ" in full_norm):
            score += detail_hits

        if has_tbl and score > 0:
            score += 2

        if score >= 3:
            debt_candidates.append((score, page.page_idx))

    if debt_candidates:
        # Берем страницы с достаточным скором в естественном порядке документа
        max_score = max(s for s, _ in debt_candidates)
        threshold = max(3, max_score - 3)
        selected = sorted(idx for s, idx in debt_candidates if s >= threshold)

        # Проверяем, не продолжается ли примечание на следующей странице ("(продолжение)")
        extended = list(selected)
        page_by_idx = {p.page_idx: p for p in pages}
        for idx in selected:
            nxt = page_by_idx.get(idx + 1)
            if nxt and nxt.page_idx not in extended:
                nxt_head = _normalize_text(nxt.markdown[:500])
                if "(продолжение)" in nxt_head and any(
                    kw in nxt_head for kw in ("кредит", "займ", "долг", "заемн")
                ):
                    extended.append(nxt.page_idx)
        routed["debt_note"] = sorted(set(extended))

    logger.info(
        "Роутинг страниц завершен: %s",
        {k: [i + 1 for i in v] for k, v in routed.items()},
    )
    return routed


# ============================================================== LLM CLIENT ==


class LLMClient(Protocol):
    """Унифицированный интерфейс для LLM/VLM со Structured Outputs (поддерживает моки в тестах)."""

    def parse_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T: ...

    def parse_vision_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        images_png: list[bytes],
        response_model: type[T],
    ) -> T: ...


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _is_reasoning_model(model_name: str) -> bool:
    """Определяет reasoning-модели (deepseek-reasoner, o1/o3), которым нельзя передавать temperature."""
    low = model_name.strip().lower()
    return (
        "reasoner" in low
        or low.startswith(("o1", "o3", "o4-mini"))
        or "/o1" in low
        or "/o3" in low
    )


def _example_value_for_annotation(field_name: str, annotation: Any) -> Any:
    """Строит компактный валидный JSON-пример для поля Pydantic v2 (для DeepSeek JSON Mode)."""
    origin = get_origin(annotation)
    args = get_args(annotation)

    # Разворачиваем Optional / Union[..., None]
    if origin is not None and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            annotation = non_none[0]
            origin = get_origin(annotation)
            args = get_args(annotation)

    if annotation is MetricItem:
        return {
            "value": 12345.0,
            "raw_label": "Название строки из таблицы",
            "note_ref": None,
            "page_num": 1,
        }
    if origin is list and args:
        if args[0] is DebtMaturityBucket:
            return [
                {
                    "bucket_key": "1_to_2y",
                    "item": {
                        "value": 1000.0,
                        "raw_label": "от одного года до двух лет",
                        "note_ref": "13",
                        "page_num": 17,
                    },
                }
            ]
        return [_example_value_for_annotation(field_name, args[0])]
    if origin is Literal and args:
        return args[0]
    if annotation is str:
        if field_name == "period_end":
            return "2026-03-31"
        if field_name == "currency":
            return "RUB"
        return "string"
    if annotation is float:
        if field_name == "scale_multiplier":
            return 1000000.0
        return 0.0
    if annotation is int:
        if field_name == "period_months":
            return 3
        return 0
    if annotation is bool:
        return False
    return None


def build_json_example(response_model: type[BaseModel]) -> str:
    """Генерирует валидный JSON-шаблон (EXAMPLE JSON OUTPUT) по Pydantic-модели.

    Согласно документации DeepSeek API (`json_object` mode), модели нужен явный
    JSON-пример ожидаемой структуры, а не сырой Python dict от `model_json_schema()`.
    """
    sample: dict[str, Any] = {}
    for field_name, field_info in response_model.model_fields.items():
        sample[field_name] = _example_value_for_annotation(field_name, field_info.annotation)
    return json.dumps(sample, ensure_ascii=False, indent=2)


@dataclass
class TokenUsageTracker:
    """Учет и вывод в терминал статистики потраченных токенов (вкл. DeepSeek cache hit/miss и reasoning)."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reasoning_tokens: int = 0

    def record_openai_usage(self, model: str, label: str, usage: Any) -> None:
        if usage is None:
            return
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))

        # DeepSeek отдает prompt_cache_hit_tokens / prompt_cache_miss_tokens и reasoning_tokens
        cache_hit = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
        cache_miss = int(getattr(usage, "prompt_cache_miss_tokens", 0) or 0)
        p_details = getattr(usage, "prompt_tokens_details", None)
        if cache_hit == 0 and p_details is not None:
            cache_hit = int(getattr(p_details, "cached_tokens", 0) or 0)
        if cache_hit > 0 and cache_miss == 0 and p_tok >= cache_hit:
            cache_miss = p_tok - cache_hit

        c_details = getattr(usage, "completion_tokens_details", None)
        reasoning = int(getattr(c_details, "reasoning_tokens", 0) or 0) if c_details is not None else 0

        self.requests += 1
        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.total_tokens += t_tok
        self.cache_hit_tokens += cache_hit
        self.cache_miss_tokens += cache_miss
        self.reasoning_tokens += reasoning

        cache_str = (
            f" (cache_hit={cache_hit:,}, cache_miss={cache_miss:,})"
            if (cache_hit or cache_miss)
            else ""
        )
        reason_str = f", reasoning={reasoning:,}" if reasoning else ""
        logger.info(
            "Токены [%s | %s]: prompt=%s%s | completion=%s%s | total=%s",
            model,
            label,
            f"{p_tok:,}",
            cache_str,
            f"{c_tok:,}",
            reason_str,
            f"{t_tok:,}",
        )

    def format_summary(self) -> str:
        cache_part = (
            f" (cache_hit={self.cache_hit_tokens:,}, cache_miss={self.cache_miss_tokens:,})"
            if (self.cache_hit_tokens or self.cache_miss_tokens)
            else ""
        )
        reason_part = f", reasoning={self.reasoning_tokens:,}" if self.reasoning_tokens else ""
        return (
            f"запросов={self.requests} | prompt={self.prompt_tokens:,}{cache_part} | "
            f"completion={self.completion_tokens:,}{reason_part} | total={self.total_tokens:,}"
        )


class OpenAIStructuredClient:
    """Клиент для OpenAI и любых OpenAI-совместимых API (DeepSeek, OpenRouter, vLLM, прокси)."""

    def __init__(
        self,
        api_key: str,
        text_model: str,
        vision_model: str,
        base_url: str | None = None,
        *,
        use_json_object_mode: bool = False,
        max_tokens: int = 8192,
        empty_retries: int = 2,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._text_model = text_model
        self._vision_model = vision_model
        self._base_url = base_url
        self._use_json_object_mode = use_json_object_mode
        self._max_tokens = max_tokens
        self._empty_retries = empty_retries
        self.usage_tracker = TokenUsageTracker()

    def _call_json_object_mode(
        self,
        model: str,
        messages: list[dict],
        response_model: type[T],
    ) -> T:
        """Вызов в режиме `response_format={'type': 'json_object'}` (совместимо с DeepSeek API)."""
        example_json = build_json_example(response_model)
        field_list = ", ".join(response_model.model_fields.keys())

        json_messages = list(messages)
        json_messages[0] = {
            "role": "system",
            "content": (
                f"{messages[0]['content']}\n\n"
                f"ФОРМАТ ОТВЕТА: верни строго один валидный json-объект (без пояснений и markdown).\n"
                f"Обязательные ключи верхнего уровня: {field_list}.\n"
                f"Если строка отсутствует в исходной таблице, ставь `null`.\n\n"
                f"EXAMPLE JSON OUTPUT:\n{example_json}"
            ),
        }

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": json_messages,
            "response_format": {"type": "json_object"},
            "max_tokens": self._max_tokens,
        }
        is_deepseek_host = bool(self._base_url) and "deepseek.com" in self._base_url.lower()
        if _is_reasoning_model(model):
            # Reasoning-модели (deepseek-reasoner, o1/o3) тратят часть лимита на reasoning_content
            kwargs["max_tokens"] = max(self._max_tokens, 16384)
        else:
            kwargs["temperature"] = 0.0
            if is_deepseek_host and "flash" in model.lower():
                # У deepseek-flash режим thinking включен по умолчанию и может съедать весь max_tokens
                # в reasoning_content, оставляя content пустым. Для строгого JSON-извлечения отключаем его.
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        last_err: Exception | None = None
        for attempt in range(1, self._empty_retries + 2):
            completion = self._client.chat.completions.create(**kwargs)
            self.usage_tracker.record_openai_usage(
                model,
                f"{response_model.__name__}#try{attempt}",
                getattr(completion, "usage", None),
            )
            choice = completion.choices[0]
            raw_content = choice.message.content or ""
            content = _strip_json_fences(raw_content)

            # Известная особенность DeepSeek JSON Mode: иногда возвращает пустую строку / пробелы
            if not content:
                last_err = ValueError(
                    f"API вернул пустой ответ в JSON-режиме (finish_reason={choice.finish_reason!r})."
                )
                logger.warning(
                    "Пустой ответ от %s (finish_reason=%s, попытка %d/%d), повторяем запрос...",
                    model,
                    choice.finish_reason,
                    attempt,
                    self._empty_retries + 1,
                )
                continue

            try:
                return response_model.model_validate_json(content)
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Ошибка валидации JSON от %s (попытка %d/%d): %s",
                    model,
                    attempt,
                    self._empty_retries + 1,
                    exc,
                )

        raise RuntimeError(
            f"Не удалось получить валидный JSON по схеме {response_model.__name__} от {model}: {last_err}"
        ) from last_err

    def _call_parse(
        self,
        model: str,
        messages: list[dict],
        response_model: type[T],
    ) -> T:
        if self._use_json_object_mode:
            return self._call_json_object_mode(model, messages, response_model)

        try:
            parse_kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "response_format": response_model,
                "max_tokens": self._max_tokens,
            }
            if not _is_reasoning_model(model):
                parse_kwargs["temperature"] = 0.0

            completion = self._client.beta.chat.completions.parse(**parse_kwargs)
            self.usage_tracker.record_openai_usage(
                model,
                response_model.__name__,
                getattr(completion, "usage", None),
            )
            parsed = completion.choices[0].message.parsed
            if parsed is not None:
                return parsed
            content = _strip_json_fences(completion.choices[0].message.content or "")
            return response_model.model_validate_json(content)
        except Exception as exc:
            logger.warning(
                "beta.chat.completions.parse не сработал (%s), переключаемся на json_object-режим...",
                exc,
            )
            return self._call_json_object_mode(model, messages, response_model)

    def parse_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._call_parse(self._text_model, messages, response_model)

    def parse_vision_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        images_png: list[bytes],
        response_model: type[T],
    ) -> T:
        user_content: list[dict] = [{"type": "text", "text": user_prompt}]
        for png in images_png:
            b64 = base64.b64encode(png).decode("ascii")
            img_payload: dict[str, str] = {"url": f"data:image/png;base64,{b64}"}
            if not self._use_json_object_mode:
                img_payload["detail"] = "high"
            user_content.append({"type": "image_url", "image_url": img_payload})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        return self._call_parse(self._vision_model, messages, response_model)


class GeminiStructuredClient:
    """Клиент для Google Gemini API (`google-genai`) со Structured Outputs."""

    def __init__(
        self,
        api_key: str,
        text_model: str,
        vision_model: str,
    ) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._text_model = text_model
        self._vision_model = vision_model

    def parse_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._text_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=response_model,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, response_model):
            return response.parsed
        return response_model.model_validate_json(response.text or "{}")

    def parse_vision_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        images_png: list[bytes],
        response_model: type[T],
    ) -> T:
        from google.genai import types

        contents: list[object] = [user_prompt]
        for png in images_png:
            contents.append(types.Part.from_bytes(data=png, mime_type="image/png"))

        response = self._client.models.generate_content(
            model=self._vision_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=response_model,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, response_model):
            return response.parsed
        return response_model.model_validate_json(response.text or "{}")


class ClaudeStructuredClient:
    """Клиент для Anthropic Claude Messages API (работает напрямую через HTTP без лишних SDK)."""

    def __init__(
        self,
        api_key: str,
        text_model: str,
        vision_model: str,
        api_url: str = "https://api.anthropic.com/v1/messages",
    ) -> None:
        self._api_key = api_key
        self._text_model = text_model
        self._vision_model = vision_model
        self._api_url = api_url

    def _call_messages(
        self,
        model: str,
        system_prompt: str,
        content_blocks: list[dict],
        response_model: type[T],
    ) -> T:
        import requests

        schema_hint = response_model.model_json_schema()
        full_system = (
            f"{system_prompt}\n\n"
            f"Верни ТОЛЬКО валидный JSON без пояснений и markdown-обертки, "
            f"строго соответствующий JSON Schema:\n{schema_hint}"
        )
        resp = requests.post(
            self._api_url,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 8192,
                "temperature": 0.0,
                "system": full_system,
                "messages": [{"role": "user", "content": content_blocks}],
            },
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        text_parts = [
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        raw_json = _strip_json_fences("\n".join(text_parts))
        return response_model.model_validate_json(raw_json)

    def parse_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        return self._call_messages(
            self._text_model,
            system_prompt,
            [{"type": "text", "text": user_prompt}],
            response_model,
        )

    def parse_vision_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        images_png: list[bytes],
        response_model: type[T],
    ) -> T:
        blocks: list[dict] = []
        for png in images_png:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(png).decode("ascii"),
                    },
                }
            )
        blocks.append({"type": "text", "text": user_prompt})
        return self._call_messages(self._vision_model, system_prompt, blocks, response_model)


def create_llm_client(settings: Settings) -> LLMClient:
    """Создает LLM/VLM клиент по универсальным полям `API_KEY`, `TEXT_MODEL`, `VISION_MODEL`."""
    if not settings.has_llm_credentials():
        raise RuntimeError(
            f"API_KEY для провайдера {settings.llm_provider!r} не задан. "
            f"Запустите `python main.py provider` или укажите API_KEY в .env."
        )

    assert settings.api_key is not None
    provider_low = settings.llm_provider.strip().lower()

    if provider_low == "gemini" and not settings.api_base_url:
        return GeminiStructuredClient(
            api_key=settings.api_key,
            text_model=settings.text_model,
            vision_model=settings.vision_model,
        )

    if provider_low == "claude" and not settings.api_base_url:
        return ClaudeStructuredClient(
            api_key=settings.api_key,
            text_model=settings.text_model,
            vision_model=settings.vision_model,
        )

    base_url = settings.api_base_url
    is_deepseek = provider_low == "deepseek" or (
        bool(base_url) and "deepseek.com" in base_url.lower()
    )
    if provider_low == "deepseek" and not base_url:
        base_url = "https://api.deepseek.com/v1"

    return OpenAIStructuredClient(
        api_key=settings.api_key,
        text_model=settings.text_model,
        vision_model=settings.vision_model,
        base_url=base_url,
        use_json_object_mode=is_deepseek,
    )


# ============================================================ MAPPING =======

STRICT_MAPPING_SYSTEM_PROMPT = """Ты — высокоточный финансовый парсер отчетности МСФО (IFRS).
Твоя единственная задача — перенести числа и названия строк из сырых таблиц (Markdown/HTML) в строго типизированную JSON-схему.

КРИТИЧЕСКИ ВАЖНЫЕ ПРАВИЛА:
1. СТРОГО ЗАПРЕЩЕНО считать суммы, разности, итоги или вычислять недостающие строки самостоятельно! Переноси числа строго 1-в-1 так, как они напечатаны в таблице. Если строка отсутствует в источнике — ставь null.
2. Знаки чисел: значения в круглых скобках, например `(1 200)` или `(2 171 537)`, ВСЕГДА являются отрицательными числами: `-1200.0`, `-2171537.0`. Прочерк `-`, `–`, `—` или пустая ячейка -> `null`.
3. Формат чисел: пробелы — разделители тысяч (`22 957 888` -> `22957888.0`), запятая в дробной части (`13,56` -> `13.56`).
4. Колонка `Прим.` (Примечания): НИКОГДА не путай номер примечания (обычно слева, небольшие числа 1–35 вроде `6`, `8`, `15`, `17`, `18`, `19`) с денежным значением показателя! Номер примечания записывай в `note_ref`, а в `value` — только значение из колонки самого свежего отчетного периода.
5. Выбор колонки периода (КРИТИЧЕСКИ ВАЖНО): в таблице обычно две или более колонок с датами (например, `2024 год` и `2023 год`, либо `30 июня 2026` и `31 декабря 2025`). ВСЕГДА сначала прочитай заголовки столбцов с датами/годами и извлекай ТОЛЬКО колонку с САМОЙ ПОЗДНЕЙ (самой свежей) датой! НЕ бери сравнительный прошлый год и НЕ полагайся вслепую на «первый слева» столбец, если таблица отсортирована хронологически (`2023` слева, `2024` справа). Укажи `period_end` строго в формате ISO `YYYY-MM-DD`, совпадающий с выбранной самой свежей колонкой.
6. Масштаб: `в миллионах российских рублей` -> `currency="RUB"`, `scale_multiplier=1000000.0`; `в тысячах` -> `1000.0`.
7. Для каждого `MetricItem` сохраняй полный оригинальный текст строки в `raw_label` (если строка — подпункт с маленькой буквы под родительским заголовком вроде `Чистая прибыль, приходящаяся на:` или `Платежи - всего:`, ОБЯЗАТЕЛЬНО включай родительский заголовок целиком!) и 1-based номер страницы в `page_num`.
8. Сдвиг строк в OCR-таблицах: если в HTML-таблице заголовок раздела (например, `Капитал` или `Долгосрочные кредиты и займы`) ошибочно содержит числа, а строка `Итого ...` ниже пустая (или наоборот — после `Итого ...` идет безымянная строка с числами), внимательно восстанови соответствие каждой подписи её реальной строке по смыслу и контрольным суммам.
9. Закрытая/сокращенная отчетность (ПП РФ № 1102 / № 1587 / № 416): если блок строк закрыт плашкой «Информация не подлежит раскрытию...» / «Сведения не раскрываются...», для ВСЕХ закрытых строк ОБЯЗАТЕЛЬНО ставь `null` и выставь `is_redacted = true`! КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО подставлять в закрытую строку число из другого столбца (сравнительного прошлого года), из строки «Итого» или из соседней промежуточной строки (например, НЕ записывай «Потоки... до уплаты налога на прибыль и процентов» в `operating_cash_flow`, если итоговый `operating_cash_flow` закрыт!).
10. Прочерк в свежем периоде: если в колонке самого свежего периода стоит прочерк `-` / `—` или пустая ячейка, а число есть ТОЛЬКО в сравнительной колонке прошлого периода (например, `Выплаченные дивиденды | — | (10)`), ставь `null` — НИКОГДА не переноси число из прошлого года!
"""

STATEMENT_SCHEMAS: dict[StatementType, type[BaseModel]] = {
    "balance_sheet": BalanceSheet,
    "income_statement": IncomeStatement,
    "cash_flow": CashFlowStatement,
    "debt_note": DebtNote,
}

STATEMENT_EXTRA_HINTS: dict[StatementType, str] = {
    "balance_sheet": (
        "Извлеки Консолидированный бухгалтерский баланс. "
        "Обрати внимание на безымянные строки подытогов: после оборотных активов идет `total_current_assets`, "
        "после внеоборотных — `total_non_current_assets`, после краткосрочных обязательств — `total_current_liabilities`, "
        "после долгосрочных обязательств — `total_non_current_liabilities`, после капитала акционеров — `equity_attributable_to_owners`."
    ),
    "income_statement": (
        "Извлеки Отчет о прибылях и убытках и Отчет о (прочем) совокупном доходе (ОПУ + ОСД, часто занимают 2 страницы). "
        "Если выделены `Себестоимость` и `Валовая прибыль` — запиши их в `cost_of_sales` и `gross_profit`. "
        "Если ниже процентных расходов отдельно выделены `Прибыль/(убыток) от курсовых разниц, нетто` и `Прочие финансовые доходы/(расходы), нетто` — "
        "запиши курсовые разницы в `fx_gain_loss`, а прочие финансовые доходы/расходы в `other_non_operating_income_expense` (не выбрасывай вторую строку!). "
        "Обязательно перенеси со второй страницы `other_comprehensive_income` и `total_comprehensive_income`. "
        "Расходы в скобках `(2 171 537)` переноси со знаком минус `-2171537.0`. "
        "`basic_eps` (прибыль на акцию) переноси как есть в рублях (например `13.56`)."
    ),
    "cash_flow": (
        "Извлеки Отчет о движении денежных средств (ДДС). "
        "В `starting_profit` запиши первую числовую строку операционной деятельности (обычно 'Прибыль до налогообложения' или 'Прибыль за период') "
        "и укажи `starting_profit_basis` ('profit_before_tax' или 'net_profit'). "
        "ВАЖНО: в `operating_cash_flow` записывай ТОЛЬКО итоговую строку «Чистый денежный поток от/(использованный в) операционной деятельности» ПОСЛЕ уплаты налога на прибыль и процентов! "
        "НИКОГДА не записывай промежуточную строку «Потоки... до уплаты налога на прибыль и процентов» в `operating_cash_flow` — если итоговый `operating_cash_flow` закрыт ПП РФ № 1102, оставь `operating_cash_flow = null`. "
        "Обязательно перенеси (если не скрыты) `operating_cash_flow`, `investing_cash_flow`, `financing_cash_flow`, `net_change_in_cash`, `cash_beginning_of_period` и `cash_end_of_period`."
    ),
    "debt_note": (
        "Извлеки Примечание по кредитам и займам. В отчетности встречаются два формата: "
        "(а) таблица долгосрочного долга с вычетом текущей части («За вычетом текущей части долгосрочной задолженности») — "
        "заполни `total_long_term_debt_gross`, `current_portion_of_long_term_debt` (со знаком минус, как в таблице) и `total_long_term_debt_net`; "
        "(б) отдельные разделы «Долгосрочные кредиты и займы» и «Краткосрочные кредиты и займы» без строки вычета текущей части — "
        "тогда в `total_long_term_debt_gross` и `total_long_term_debt_net` запиши «Итого долгосрочные кредиты и займы» "
        "(НЕ записывай сумму долгосрочных+краткосрочных в `total_long_term_debt_net` и НЕ записывай все краткосрочные кредиты в `current_portion_of_long_term_debt` — оставь `current_portion_of_long_term_debt=null`). "
        "Если в тексте/таблице есть разбивка на `fixed_rate_debt`, `floating_rate_debt` и график погашения `maturity_schedule` (`1_to_2y`, `2_to_5y`, `over_5y`) — также заполни их."
    ),
}


def build_mapping_prompt(
    statement_type: StatementType,
    pages: list[ExtractedPage],
    *,
    is_redacted: bool = False,
) -> str:
    """Формирует пользовательский промпт со склеенным сырым контентом страниц (с развернутыми подзаголовками)."""
    page_blocks = []
    for p in pages:
        resolved_md, _ = resolve_hierarchical_table_labels(p.markdown)
        page_blocks.append(f"=== СТРАНИЦА {p.page_num} (источник: {p.source}) ===\n{resolved_md}")
    joined = "\n\n".join(page_blocks)
    hint = STATEMENT_EXTRA_HINTS[statement_type]
    redacted_notice = (
        "\n⚠️ ВНИМАНИЕ: НА СТРАНИЦЕ ОБНАРУЖЕНЫ МАРКЕРЫ ЗАКРЫТОЙ ОТЧЕТНОСТИ (ПП РФ № 1102 / № 1587)! "
        "Установи `is_redacted = true`. Для всех скрытых строк СТРОГО ставь `null` — НЕ подставляй числа "
        "из сравнительных прошлых лет (2-й/3-й колонки) и НЕ подменяй закрытый итог промежуточной строкой!\n"
        if is_redacted
        else ""
    )
    return (
        f"Форма для извлечения: `{statement_type}`.\n"
        f"{hint}{redacted_notice}\n\n"
        f"Исходные данные страниц отчета:\n\n{joined}"
    )


def map_statement(
    statement_type: StatementType,
    pages: list[ExtractedPage],
    llm_client: LLMClient,
    *,
    is_redacted: bool = False,
) -> BaseModel:
    """Вызывает LLM со Structured Outputs для маппинга сырых таблиц в Pydantic-схему."""
    schema_cls = STATEMENT_SCHEMAS[statement_type]
    user_prompt = build_mapping_prompt(statement_type, pages, is_redacted=is_redacted)
    logger.info(
        "LLM-маппинг формы '%s' со страниц %s (is_redacted=%s)...",
        statement_type,
        [p.page_num for p in pages],
        is_redacted,
    )
    return llm_client.parse_structured(
        system_prompt=STRICT_MAPPING_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=schema_cls,
    )


def map_document(
    extracted_doc: ExtractedDocument,
    ticker: str,
    llm_client: LLMClient,
    routed_pages: dict[StatementType, list[int]] | None = None,
) -> ParsedIFRSReport:
    """Роутит страницы и маппит все найденные формы отчета в `ParsedIFRSReport`."""
    routes = routed_pages if routed_pages is not None else route_pages(extracted_doc.pages)

    # Общедокументный флаг закрытой отчетности (если на основных страницах 1..14 есть плашка ПП РФ № 1102)
    doc_has_redaction = any(
        has_redaction_markers(p.markdown) for p in extracted_doc.pages[:14]
    )

    report = ParsedIFRSReport(
        ticker=ticker.upper(),
        source_file=extracted_doc.pdf_path,
        file_hash=extracted_doc.file_hash,
        routed_pages={k: list(v) for k, v in routes.items()},
        page_orientations={
            p.page_idx: p.orientation_angle
            for p in extracted_doc.pages
            if p.orientation_angle
        },
    )

    for stype in ("balance_sheet", "income_statement", "cash_flow", "debt_note"):
        indices = routes.get(stype, [])  # type: ignore[arg-type]
        if not indices:
            logger.warning("Страницы для формы '%s' не найдены роутером.", stype)
            continue

        selected_pages = [extracted_doc.get_page(i) for i in indices]
        page_redacted = any(has_redaction_markers(p.markdown) for p in selected_pages)
        effective_redacted = page_redacted or doc_has_redaction
        if effective_redacted:
            logger.info(
                "Форма '%s' помечена как закрытая отчетность (ПП РФ № 1102: page=%s, doc=%s) -> передаем инструкцию в LLM и мягкую валидацию пропусков.",
                stype,
                page_redacted,
                doc_has_redaction,
            )
        mapped = map_statement(stype, selected_pages, llm_client, is_redacted=effective_redacted)  # type: ignore[arg-type]
        if effective_redacted:
            mapped.is_redacted = True  # type: ignore[attr-defined]
        setattr(report, stype, mapped)

    report.period_end = report.infer_period_end()
    return report
