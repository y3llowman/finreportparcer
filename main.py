"""CLI-точка входа и интерактивное меню (questionary) для пайплайна парсинга МСФО в Point-in-Time БД."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import date
from pathlib import Path

import questionary
from questionary import Choice, Style

from src.config import PROVIDER_DEFAULTS, Settings, load_settings, save_provider_to_env
from src.edisclosure_parser import (
    DEFAULT_COOKIES_PATH,
    DEFAULT_DOWNLOAD_DIR,
    DEMO_COMPANIES,
    EDisclosureSession,
    ReportRow,
    build_year_download_options,
    extract_pdfs_from_zip,
    group_reports_by_year,
    load_pdf_metadata,
    parse_ru_date_to_iso,
    resolve_company,
)
from src.extractor import (
    compute_file_hash,
    extract_document,
    extract_pdf_metadata_date,
    extract_publication_date_from_document,
)
from src.mapper import create_llm_client, map_document, route_pages
from src.self_healing import validate_and_heal
from src.storage import export_panel, is_report_already_parsed, save_report_pit

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MENU_STYLE = Style(
    [
        ("qmark", "fg:#00bcd4 bold"),
        ("question", "bold"),
        ("answer", "fg:#4caf50 bold"),
        ("pointer", "fg:#00bcd4 bold"),
        ("highlighted", "fg:#00bcd4 bold"),
        ("selected", "fg:#4caf50"),
        ("instruction", "fg:#888888"),
    ]
)


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def _format_provider_badge(settings: Settings) -> str:
    status = "API_KEY задан" if settings.has_llm_credentials() else "API_KEY не задан"
    url_part = f", url={settings.api_base_url}" if settings.api_base_url else ""
    return (
        f"{settings.llm_provider} "
        f"(TEXT_MODEL={settings.text_model}, VISION_MODEL={settings.vision_model}{url_part} | {status})"
    )


def print_startup_banner(settings: Settings) -> None:
    """Короткая шапка при старте скрипта с пояснением доступных команд."""
    demo_names = ", ".join(f"{c.canonical_name} ({c.ticker})" for c in DEMO_COMPANIES)
    print()
    print("=" * 76)
    print("  IFRS Point-in-Time Parser — пайплайн парсинга отчётности")
    print("=" * 76)
    print(f"  Текущий API-провайдер: {_format_provider_badge(settings)}")
    print(f"  База данных (PiT):     {settings.db_path}")
    print(f"  Демо-словарь компаний: {demo_names}")
    print("-" * 76)
    print("  Доступные команды CLI:")
    print("    parse-dir — распарсить папку из reports/ (пропуская уже распарсенные)")
    print("    parse     — распарсить один локальный PDF-отчёт и записать в БД")
    print("    fetch     — просканировать e-disclosure.ru по названию/ИНН и скачать .zip")
    print("    export    — выгрузить панель данных из БД (parquet / csv / json)")
    print("    provider  — выбрать провайдера API (gemini/openai/claude/deepseek/другое)")
    print("    help      — подробная справка по всем командам и примерам запуска")
    print("-" * 76)
    print("  Подсказка: выберите пункт в меню ниже (клавиша [h] — справка)")
    print("             либо запустите `python main.py help`.")
    print()


def print_detailed_help(topic: str | None = None) -> None:
    """Выводит подробные пояснения по всем доступным командам, флагам и примерам."""
    parser = build_parser()
    if topic in ("parse", "parse-dir", "fetch", "export", "provider"):
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction) and topic in action.choices:
                print()
                action.choices[topic].print_help()
                return

    print(
        """
============================================================================
  СПРАВКА ПО КОМАНДАМ (IFRS Point-in-Time Parser)
============================================================================

1) Интерактивный режим (меню на questionary):
   python main.py
   Предлагает выбор:
     • Распарсить папку в `reports/` целиком (уже распарсенные PDF пропускаются,
       даты публикации автоматически извлекаются из `metadata.json` или из PDF)
     • Распарсить один локальный PDF-отчёт с ПК
     • Просканировать e-disclosure.ru по названию компании и скачать `.zip`
     • Настроить провайдера API, экспортировать БД или открыть справку `[h]`

2) Пакетный парсинг папки из `reports/` (со скипом уже распарсенных):
   python main.py parse-dir <путь_к_папке> [--ticker INCAB] [--force]
   Примеры:
     python main.py parse-dir "reports/ПАО ИНКАБ ХОЛДИНГ"
     python main.py parse-dir reports

3) Парсинг одного локального PDF-отчёта:
   python main.py parse <pdf_path> --ticker GAZP [--pub-date YYYY-MM-DD] [опции]
   Если `--pub-date` не задан, дата публикации берётся из `metadata.json`
   (столбец «Дата размещения» e-disclosure.ru) или извлекается напрямую из PDF
   (строка утверждения руководством / аудиторское заключение / метаданные PDF).

4) Поиск и интерактивное скачивание с e-disclosure.ru:
   python main.py fetch [название_или_ИНН] [--section "Бухгалтерская (финансовая)"]

5) Выбор провайдера API (`API_KEY` / `TEXT_MODEL` / `VISION_MODEL`):
   python main.py provider

6) Экспорт Point-in-Time панели из БД:
   python main.py export [--ticker GAZP] [--format parquet|csv|json] [--as-of YYYY-MM-DD] [--wide]

7) Подробная справка:
   python main.py help [parse|parse-dir|fetch|export|provider]
============================================================================
"""
    )


def select_provider_menu(
    settings: Settings,
    *,
    env_path: str | Path = ".env",
    allow_save: bool = True,
) -> Settings | None:
    """Интерактивное меню выбора API-провайдера через questionary==2.1.1."""
    choices = [
        Choice(title="Gemini (Google Gemini API)", value="gemini", shortcut_key="1"),
        Choice(title="OpenAI", value="openai", shortcut_key="2"),
        Choice(title="Claude (Anthropic)", value="claude", shortcut_key="3"),
        Choice(title="DeepSeek", value="deepseek", shortcut_key="4"),
        Choice(title="Другое (указать провайдера и параметры вручную)", value="other", shortcut_key="5"),
        Choice(title="Отмена (оставить текущего провайдера)", value="cancel", shortcut_key="q"),
    ]

    selected = questionary.select(
        "Выберите провайдера API:",
        choices=choices,
        use_shortcuts=True,
        style=MENU_STYLE,
        instruction="(стрелки или клавиши 1-5, q — отмена)",
    ).ask()

    if selected is None or selected == "cancel":
        return None

    if selected == "other":
        custom_name = questionary.text(
            "Введите название провайдера (например, openrouter, vllm, gigachat):",
            default=settings.llm_provider if settings.llm_provider not in PROVIDER_DEFAULTS else "custom",
            validate=lambda v: True if v.strip() else "Название провайдера не может быть пустым",
            style=MENU_STYLE,
        ).ask()
        if custom_name is None:
            return None
        provider = custom_name.strip()
    else:
        provider = selected

    defaults = PROVIDER_DEFAULTS.get(provider.lower(), {})
    is_same_provider = provider.lower() == settings.llm_provider.lower()

    default_base_url = (
        (settings.api_base_url or defaults.get("base_url", ""))
        if is_same_provider
        else defaults.get("base_url", "")
    )
    if selected in ("other", "deepseek"):
        entered_url = questionary.text(
            "API_BASE_URL (базовый URL OpenAI-совместимого API, Enter — оставить пустым):",
            default=default_base_url,
            style=MENU_STYLE,
        ).ask()
        if entered_url is None:
            return None
        api_base_url = entered_url.strip()
    else:
        api_base_url = default_base_url

    default_text_model = (
        settings.text_model if is_same_provider else defaults.get("text_model", settings.text_model)
    )
    default_vision_model = (
        settings.vision_model
        if is_same_provider
        else defaults.get("vision_model", default_text_model)
    )

    text_model = questionary.text(
        "TEXT_MODEL (модель для текстового маппинга):",
        default=default_text_model,
        validate=lambda v: True if v.strip() else "Укажите название модели",
        style=MENU_STYLE,
    ).ask()
    if text_model is None:
        return None

    vision_model = questionary.text(
        "VISION_MODEL (Vision-модель для self-healing PNG):",
        default=default_vision_model,
        validate=lambda v: True if v.strip() else "Укажите название модели",
        style=MENU_STYLE,
    ).ask()
    if vision_model is None:
        return None

    api_key: str | None = None
    ask_key = True
    if settings.has_llm_credentials() and is_same_provider:
        replace_key = questionary.confirm(
            "API_KEY уже задан. Ввести новый API_KEY?",
            default=False,
            style=MENU_STYLE,
        ).ask()
        if replace_key is None:
            return None
        ask_key = bool(replace_key)

    if ask_key:
        entered_key = questionary.password(
            f"Введите API_KEY для {provider} (Enter — оставить без изменений):",
            style=MENU_STYLE,
        ).ask()
        if entered_key is None:
            return None
        if entered_key.strip():
            api_key = entered_key.strip()

    updated = settings.with_provider(
        provider,
        api_key=api_key,
        api_base_url=api_base_url,
        text_model=text_model.strip(),
        vision_model=vision_model.strip(),
    )

    if allow_save:
        should_save = questionary.confirm(
            f"Сохранить настройки в `{env_path}`?",
            default=True,
            style=MENU_STYLE,
        ).ask()
        if should_save:
            saved_path = save_provider_to_env(
                provider,
                env_path=env_path,
                api_key=updated.api_key if api_key is not None else None,
                api_base_url=api_base_url,
                text_model=updated.text_model,
                vision_model=updated.vision_model,
            )
            print(f"Настройки сохранены в {saved_path}")

    print(f"Активный провайдер: {_format_provider_badge(updated)}")
    return updated


def _discover_local_pdfs(
    search_dirs: tuple[Path, ...] = (Path("."), Path("reports"), DEFAULT_DOWNLOAD_DIR),
) -> list[Path]:
    """Ищет локальные PDF-отчёты в текущей директории и папке downloads."""
    found: list[Path] = []
    seen: set[Path] = set()
    for base in search_dirs:
        if not base.exists():
            continue
        pattern = "*.pdf" if base == Path(".") else "**/*.pdf"
        for p in sorted(base.glob(pattern)):
            if not p.is_file():
                continue
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(p)
    return found


def _infer_ticker_for_path(pdf_path: Path, explicit_ticker: str | None = None) -> str:
    """Определяет тикер компании по явному аргументу, metadata.json, имени папки или файла."""
    if explicit_ticker and explicit_ticker.strip():
        return explicit_ticker.strip().upper()

    sidecar = load_pdf_metadata(pdf_path) or {}
    if sidecar.get("ticker"):
        return str(sidecar["ticker"]).strip().upper()

    for candidate in (pdf_path.parent.name, pdf_path.stem):
        comp = resolve_company(candidate)
        if comp is not None:
            return comp.ticker

    raw = pdf_path.parent.name
    if raw.lower() in ("", ".", "reports", "downloads"):
        raw = pdf_path.stem
    cleaned = re.sub(r"[^A-Za-z0-9А-Яа-я]+", "_", raw).strip("_")
    return (cleaned[:16] or "UNKNOWN").upper()


def _interactive_parse_dir_wizard(
    settings: Settings,
    *,
    reports_root: Path = Path("reports"),
) -> int:
    """Интерактивный выбор существующей папки в `reports/` и пакетный парсинг со скипом распарсенных."""
    db_path = settings.db_path
    folder_choices: list[Choice] = []

    if reports_root.exists():
        subdirs = sorted(p for p in reports_root.iterdir() if p.is_dir())
        for sub in subdirs:
            pdfs = sorted(sub.rglob("*.pdf"))
            if not pdfs:
                continue
            already = sum(
                1
                for p in pdfs
                if is_report_already_parsed(
                    db_path,
                    file_hash=compute_file_hash(p),
                    source_file=p.name,
                )
            )
            new_cnt = len(pdfs) - already
            folder_choices.append(
                Choice(
                    title=f"{sub} — PDF: {len(pdfs)} (новых: {new_cnt}, уже в БД: {already})",
                    value=str(sub),
                )
            )

        root_pdfs = sorted(reports_root.glob("*.pdf"))
        if root_pdfs or subdirs:
            all_pdfs = sorted(reports_root.rglob("*.pdf"))
            already_all = sum(
                1
                for p in all_pdfs
                if is_report_already_parsed(
                    db_path,
                    file_hash=compute_file_hash(p),
                    source_file=p.name,
                )
            )
            folder_choices.append(
                Choice(
                    title=f"Вся директория {reports_root}/ целиком — PDF: {len(all_pdfs)} (новых: {len(all_pdfs) - already_all}, в БД: {already_all})",
                    value=str(reports_root),
                )
            )

    folder_choices.append(Choice(title="Указать путь к папке вручную...", value="__custom__"))
    folder_choices.append(Choice(title="Отмена", value="__cancel__"))

    chosen_dir = questionary.select(
        "Выберите папку с отчётами в `reports/` для пакетного парсинга:",
        choices=folder_choices,
        style=MENU_STYLE,
    ).ask()

    if not chosen_dir or chosen_dir == "__cancel__":
        return 0
    if chosen_dir == "__custom__":
        chosen_dir = questionary.path(
            "Путь к директории с PDF-отчётами:",
            only_directories=True,
            style=MENU_STYLE,
        ).ask()
        if not chosen_dir:
            return 0

    target_dir = Path(chosen_dir)
    inferred_comp = resolve_company(target_dir.name)
    default_ticker = inferred_comp.ticker if inferred_comp is not None else ""

    ticker_input = questionary.text(
        "Тикер для папки (Enter — определять автоматически для каждой подпапки):",
        default=default_ticker,
        style=MENU_STYLE,
    ).ask()
    if ticker_input is None:
        return 0

    extract_only = questionary.confirm(
        "Запустить только извлечение и роутинг (--extract-only, без вызова LLM)?",
        default=not settings.has_llm_credentials(),
        style=MENU_STYLE,
    ).ask()
    if extract_only is None:
        return 0

    ns = argparse.Namespace(
        dir_path=str(target_dir),
        ticker=ticker_input.strip().upper() or None,
        db=None,
        cache_dir=None,
        no_cache=False,
        skip_ocr=False,
        extract_only=bool(extract_only),
        force=False,
        provider=None,
    )
    return cmd_parse_dir(ns, settings_override=settings)


def _interactive_parse_wizard(
    settings: Settings,
    *,
    preset_pdf: Path | None = None,
    preset_ticker: str | None = None,
    preset_pub_date: str | None = None,
) -> int:
    """Пошаговый интерактивный мастер для парсинга локального PDF-отчёта."""
    if preset_pdf is not None:
        chosen_pdf: str | None = str(preset_pdf)
    else:
        pdfs = _discover_local_pdfs()
        if pdfs:
            pdf_choices = [Choice(title=str(p), value=str(p)) for p in pdfs[:30]]
            pdf_choices.append(Choice(title="Указать другой путь вручную...", value="__custom__"))
            chosen_pdf = questionary.select(
                "Выберите локальный PDF-отчёт с ПК:",
                choices=pdf_choices,
                style=MENU_STYLE,
            ).ask()
            if chosen_pdf is None:
                return 0
            if chosen_pdf == "__custom__":
                chosen_pdf = questionary.path("Путь к PDF-файлу:", style=MENU_STYLE).ask()
        else:
            chosen_pdf = questionary.path("Путь к PDF-файлу:", style=MENU_STYLE).ask()

    if not chosen_pdf:
        return 0

    pdf_obj = Path(chosen_pdf.strip())
    sidecar_meta = load_pdf_metadata(pdf_obj) or {}
    default_ticker = preset_ticker or _infer_ticker_for_path(pdf_obj)
    default_pub_date = (
        preset_pub_date
        or sidecar_meta.get("publication_date")
        or extract_pdf_metadata_date(pdf_obj)
        or ""
    )
    if sidecar_meta.get("publication_date") and not preset_pub_date:
        print(
            f"Найдена дата размещения с e-disclosure.ru (metadata.json): {sidecar_meta['publication_date']}"
        )
    elif default_pub_date and not preset_pub_date:
        print(f"Предварительная дата из метаданных PDF: {default_pub_date} (можно очистить для автоизвлечения из текста/скана)")

    ticker = questionary.text(
        "Тикер компании (например, GAZP, SBER, VTBR, INCAB):",
        default=default_ticker,
        validate=lambda v: True if v.strip() else "Тикер не может быть пустым",
        style=MENU_STYLE,
    ).ask()
    if ticker is None:
        return 0

    pub_date = questionary.text(
        "Дата публикации (YYYY-MM-DD; Enter — извлечь автоматически из самого PDF):",
        default=default_pub_date,
        validate=lambda v: True if (not v.strip() or _ISO_DATE_RE.match(v.strip())) else "Формат: YYYY-MM-DD или пусто",
        style=MENU_STYLE,
    ).ask()
    if pub_date is None:
        return 0

    extract_only = questionary.confirm(
        "Запустить только извлечение и роутинг (--extract-only, без вызова LLM)?",
        default=not settings.has_llm_credentials(),
        style=MENU_STYLE,
    ).ask()
    if extract_only is None:
        return 0

    ns = argparse.Namespace(
        pdf_path=chosen_pdf.strip(),
        ticker=ticker.strip().upper(),
        pub_date=pub_date.strip() or None,
        db=None,
        cache_dir=None,
        no_cache=False,
        skip_ocr=False,
        extract_only=bool(extract_only),
        skip_existing=False,
        provider=None,
    )
    return cmd_parse(ns, settings_override=settings)


def _interactive_edisclosure_wizard(
    settings: Settings,
    *,
    preset_query: str | None = None,
    preset_section: str | None = None,
    download_dir: Path = DEFAULT_DOWNLOAD_DIR,
    cookies_path: Path = DEFAULT_COOKIES_PATH,
) -> int:
    """Интерактивное сканирование e-disclosure.ru: выбор компании -> выбор года -> выбор комплекта -> скачивание."""
    demo_hint = ", ".join(c.synonyms[0] for c in DEMO_COMPANIES)
    query = preset_query
    if not query:
        query = questionary.text(
            f"Введите название компании (демо: {demo_hint}) или ИНН:",
            validate=lambda v: True if v.strip() else "Введите название компании или ИНН",
            style=MENU_STYLE,
        ).ask()
    if not query:
        return 0

    company = resolve_company(query)
    if company is not None:
        print(f"Распознана компания: {company.canonical_name} | тикер={company.ticker} | ИНН={company.inn}")
        search_value = company.inn
        folder_key = f"{company.ticker}_{company.inn}"
        resolved_ticker = company.ticker
    else:
        print(f"Компания '{query}' не найдена в демо-словаре — ищем на e-disclosure.ru напрямую по запросу '{query}'.")
        search_value = query.strip()
        folder_key = re.sub(r"[^A-Za-z0-9А-Яа-я_-]+", "_", search_value) or "company"
        resolved_ticker = None

    section_title = preset_section
    if not section_title:
        section_title = questionary.select(
            "Какой раздел меню 'Отчетность' просканировать?",
            choices=[
                Choice("Бухгалтерская (финансовая)", value="Бухгалтерская (финансовая)", shortcut_key="1"),
                Choice("Консолидированная (МСФО)", value="Консолидированная", shortcut_key="2"),
            ],
            use_shortcuts=True,
            style=MENU_STYLE,
        ).ask()
    if not section_title:
        return 0

    target_dir = download_dir / folder_key
    print(f"\nСканируем e-disclosure.ru ({section_title}) — файлы пока НЕ скачиваются...")

    downloaded: list[tuple[ReportRow, Path]] = []
    with EDisclosureSession(download_dir=target_dir, cookies_path=cookies_path) as session:
        all_rows = session.fetch_reports(search_value, section_title=section_title)
        grouped = group_reports_by_year(all_rows)
        if not grouped:
            print("Не удалось найти отчёты с указанным годом в таблице.")
            return 1

        # 1. Пользователь выбирает год из реально спарсенных
        year_choices = [
            Choice(
                title=(
                    f"{yr} год — {avail.summary_labels} "
                    f"({'полный комплект' if avail.has_full_set else f'{len(avail.rows)} шт.'})"
                ),
                value=yr,
            )
            for yr, avail in grouped.items()
        ]
        year_choices.append(Choice(title="Отмена (не скачивать)", value=-1))

        chosen_year = questionary.select(
            "Выберите год отчётности:",
            choices=year_choices,
            style=MENU_STYLE,
        ).ask()
        if chosen_year is None or chosen_year == -1:
            print("Скачивание отменено.")
            return 0

        avail = grouped[chosen_year]
        print(f"\nДоступные отчёты за {chosen_year} год ({len(avail.rows)} шт.):")
        for r in avail.rows:
            print(f"  - #{r.row_num} | {r.period} | {r.doc_type} | разм. {r.pub_date} | {r.file_label}")
        print()

        # 2. Предлагаем варианты скачивания по правилам полноты комплекта
        options = build_year_download_options(avail)
        dl_choices = [
            Choice(title=label, value=idx)
            for idx, (label, _) in enumerate(options)
        ]
        dl_choices.append(Choice(title="Отмена (ничего не скачивать)", value=-1))

        if avail.mode == "full_set":
            prompt_msg = f"За {chosen_year} год найден полный комплект (3 мес, 6 мес, 9 мес и годовой). Что скачать?"
        elif avail.mode == "partial_with_annual":
            prompt_msg = f"За {chosen_year} год доступны не все периоды, но есть годовой отчёт. Что скачать?"
        else:
            prompt_msg = f"Годового отчёта за {chosen_year} год нет. Выберите конкретный отчёт или скачайте все:"

        chosen_opt_idx = questionary.select(
            prompt_msg,
            choices=dl_choices,
            style=MENU_STYLE,
        ).ask()
        if chosen_opt_idx is None or chosen_opt_idx == -1:
            print("Скачивание отменено.")
            return 0

        selected_rows = options[chosen_opt_idx][1]
        print(f"\nНачинаем скачивание выбранных архивов ({len(selected_rows)} шт.) в {target_dir}...")
        downloaded = session.download_rows(selected_rows)

    # 3. Распаковка PDF из скачанных .zip с сохранением metadata.json (дата размещения с сайта)
    extracted_items: list[tuple[ReportRow, Path]] = []
    for row_meta, zip_path in downloaded:
        pdfs = extract_pdfs_from_zip(
            zip_path,
            row_meta=row_meta,
            ticker=resolved_ticker,
            company_name=company.canonical_name if company is not None else None,
            inn=company.inn if company is not None else None,
        )
        print(
            f"  Скачан архив: {zip_path} (дата размещения: {row_meta.pub_date}) -> PDF: {len(pdfs)}"
        )
        for pdf in pdfs:
            extracted_items.append((row_meta, pdf))

    if extracted_items:
        run_now = questionary.confirm(
            "Перейти к парсингу одного из скачанных PDF-отчётов прямо сейчас?",
            default=False,
            style=MENU_STYLE,
        ).ask()
        if run_now:
            if len(extracted_items) == 1:
                chosen_meta, chosen_pdf = extracted_items[0]
            else:
                pdf_pick = questionary.select(
                    "Выберите PDF для парсинга:",
                    choices=[
                        Choice(title=f"{pdf.name} ({meta.period}, разм. {meta.pub_date})", value=i)
                        for i, (meta, pdf) in enumerate(extracted_items)
                    ],
                    style=MENU_STYLE,
                ).ask()
                if pdf_pick is None:
                    return 0
                chosen_meta, chosen_pdf = extracted_items[pdf_pick]

            iso_pub = parse_ru_date_to_iso(chosen_meta.pub_date)
            return _interactive_parse_wizard(
                settings,
                preset_pdf=chosen_pdf,
                preset_ticker=resolved_ticker,
                preset_pub_date=iso_pub,
            )

    return 0


def _interactive_export_wizard(settings: Settings) -> int:
    """Пошаговый интерактивный мастер для команды `export`."""
    ticker = questionary.text(
        "Тикер для фильтрации (оставьте пустым для всех тикеров):",
        default="",
        style=MENU_STYLE,
    ).ask()
    if ticker is None:
        return 0

    fmt = questionary.select(
        "Формат экспорта:",
        choices=[
            Choice("Parquet (рекомендуется для pandas/аналитики)", value="parquet", shortcut_key="1"),
            Choice("CSV (UTF-8 BOM для Excel)", value="csv", shortcut_key="2"),
            Choice("JSON", value="json", shortcut_key="3"),
        ],
        use_shortcuts=True,
        style=MENU_STYLE,
    ).ask()
    if fmt is None:
        return 0

    as_of = questionary.text(
        "Point-in-Time дата среза YYYY-MM-DD (опционально, Enter — все даты):",
        default="",
        validate=lambda v: True if (not v.strip() or _ISO_DATE_RE.match(v.strip())) else "Формат: YYYY-MM-DD",
        style=MENU_STYLE,
    ).ask()
    if as_of is None:
        return 0

    wide = questionary.confirm(
        "Выгрузить в широком формате (столбцы = statement_type.metric_name)?",
        default=False,
        style=MENU_STYLE,
    ).ask()
    if wide is None:
        return 0

    ns = argparse.Namespace(
        ticker=ticker.strip().upper() or None,
        format=fmt,
        output=None,
        as_of=as_of.strip() or None,
        wide=bool(wide),
        db=None,
    )
    return cmd_export(ns, settings_override=settings)


def run_interactive_menu() -> int:
    """Главное интерактивное меню при запуске `python main.py` без аргументов."""
    settings = load_settings()
    print_startup_banner(settings)

    while True:
        action = questionary.select(
            "Что вы хотите сделать?",
            choices=[
                Choice(
                    title="Распарсить папку из reports/ (пропуская уже распарсенные PDF)",
                    value="parse_dir",
                    shortcut_key="1",
                ),
                Choice(
                    title="Распарсить один локальный отчёт с ПК (parse)",
                    value="parse",
                    shortcut_key="2",
                ),
                Choice(
                    title="Просканировать e-disclosure.ru по названию компании и скачать .zip",
                    value="fetch",
                    shortcut_key="3",
                ),
                Choice(
                    title=f"Выбрать провайдера API (сейчас: {settings.llm_provider})",
                    value="provider",
                    shortcut_key="4",
                ),
                Choice(
                    title="Выгрузить Point-in-Time панель из БД (export)",
                    value="export",
                    shortcut_key="5",
                ),
                Choice(
                    title="Справка по всем доступным командам и флагам (help)",
                    value="help",
                    shortcut_key="h",
                ),
                Choice(
                    title="Выход",
                    value="exit",
                    shortcut_key="q",
                ),
            ],
            use_shortcuts=True,
            style=MENU_STYLE,
            instruction="(стрелки или клавиши 1/2/3/4/5/h/q)",
        ).ask()

        if action is None or action == "exit":
            print("Выход.")
            return 0
        if action == "help":
            print_detailed_help()
        elif action == "provider":
            updated = select_provider_menu(settings)
            if updated is not None:
                settings = updated
        elif action == "parse_dir":
            try:
                _interactive_parse_dir_wizard(settings)
            except Exception as exc:
                logging.getLogger("cli.menu").error("Ошибка пакетного парсинга: %s", exc)
        elif action == "parse":
            try:
                _interactive_parse_wizard(settings)
            except Exception as exc:
                logging.getLogger("cli.menu").error("Ошибка при парсинге: %s", exc)
        elif action == "fetch":
            try:
                _interactive_edisclosure_wizard(settings)
            except Exception as exc:
                logging.getLogger("cli.menu").error("Ошибка при работе с e-disclosure.ru: %s", exc)
        elif action == "export":
            try:
                _interactive_export_wizard(settings)
            except Exception as exc:
                logging.getLogger("cli.menu").error("Ошибка при экспорте: %s", exc)


def cmd_fetch(args: argparse.Namespace) -> int:
    settings = load_settings()
    return _interactive_edisclosure_wizard(
        settings,
        preset_query=args.query,
        preset_section=args.section,
        download_dir=args.download_dir,
        cookies_path=args.cookies,
    )


def cmd_provider(args: argparse.Namespace) -> int:
    settings = load_settings()
    print(f"Текущий провайдер: {_format_provider_badge(settings)}")
    select_provider_menu(settings, env_path=args.env_file, allow_save=not args.no_save)
    return 0


def cmd_help(args: argparse.Namespace) -> int:
    print_detailed_help(topic=args.topic)
    return 0


def cmd_parse(
    args: argparse.Namespace,
    *,
    settings_override: Settings | None = None,
) -> int:
    logger = logging.getLogger("cli.parse")
    settings = settings_override if settings_override is not None else load_settings()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        logger.error("PDF-файл не найден: %s", pdf_path)
        return 2

    db_path = Path(args.db) if args.db else settings.db_path
    cache_dir = Path(args.cache_dir) if args.cache_dir else settings.cache_dir
    ticker = _infer_ticker_for_path(pdf_path, explicit_ticker=args.ticker)

    # Проверка дубликатов ДО тяжёлого GPU OCR и LLM-вызовов
    if getattr(args, "skip_existing", False):
        fhash = compute_file_hash(pdf_path)
        if is_report_already_parsed(db_path, file_hash=fhash, source_file=pdf_path.name, ticker=ticker):
            logger.info("SKIP (уже распарсен в БД %s): %s [%s]", db_path, pdf_path.name, ticker)
            return 0

    explicit_pub_date = args.pub_date
    if explicit_pub_date and not _ISO_DATE_RE.match(explicit_pub_date):
        logger.error("Некорректный формат --pub-date: %r (ожидается YYYY-MM-DD).", explicit_pub_date)
        return 2

    req_provider = getattr(args, "provider", None)
    if req_provider == "ask":
        chosen = select_provider_menu(settings)
        if chosen is None:
            logger.info("Операция отменена пользователем.")
            return 0
        settings = chosen
    elif req_provider:
        settings = settings.with_provider(req_provider)

    # Шаг 1. Извлечение текста и сканов (с кэшем по SHA-256 и быстрым предфильтром таблиц)
    logger.info("=== Шаг 1/4: Извлечение PDF (%s) ===", pdf_path.name)
    extracted = extract_document(
        pdf_path=pdf_path,
        cache_dir=cache_dir,
        force_reextract=args.no_cache,
        skip_ocr=args.skip_ocr,
        ocr_tables_only=not getattr(args, "ocr_all_pages", False),
    )

    # Шаг 2. Автоматический роутинг страниц
    logger.info("=== Шаг 2/4: Роутинг страниц форм и примечаний ===")
    routed = route_pages(extracted.pages)
    for stype, indices in routed.items():
        logger.info("  %-18s -> стр. %s", stype, [i + 1 for i in indices] or "не найдено")

    if args.extract_only:
        detected_dt, dt_src = extract_publication_date_from_document(extracted, pdf_path)
        logger.info("Определенная из PDF дата публикации: %s (%s)", detected_dt, dt_src)
        logger.info("Режим --extract-only: извлечение и роутинг завершены.")
        return 0

    if not settings.has_llm_credentials() and sys.stdin.isatty():
        logger.warning(
            "API_KEY для провайдера %r не задан. Открываем меню настройки провайдера...",
            settings.llm_provider,
        )
        chosen = select_provider_menu(settings)
        if chosen is not None:
            settings = chosen

    # Шаг 3. Маппинг в Pydantic-схемы через Structured Outputs LLM
    logger.info(
        "=== Шаг 3/4: LLM-маппинг (провайдер=%s, модель=%s) ===",
        settings.llm_provider,
        settings.text_model,
    )
    llm_client = create_llm_client(settings)
    report = map_document(
        extracted_doc=extracted,
        ticker=ticker,
        llm_client=llm_client,
        routed_pages=routed,
    )

    # Шаг 4. Детерминированная валидация + Vision LLM self-healing
    logger.info("=== Шаг 4/4: Валидация и Vision Self-Healing ===")
    outcome = validate_and_heal(
        report=report,
        pdf_path=pdf_path,
        llm_client=llm_client,
        max_attempts=settings.max_heal_attempts,
        dpi=settings.ocr_dpi,
        tolerance=settings.validation_tolerance,
        review_queue_dir=settings.review_queue_dir,
    )

    # Определяем publication_date: 1) --pub-date -> 2) metadata.json -> 3) извлечение из самого PDF
    pub_date = explicit_pub_date
    pub_source = "cli:--pub-date"
    if not pub_date:
        sidecar = load_pdf_metadata(pdf_path) or {}
        if sidecar.get("publication_date"):
            pub_date = str(sidecar["publication_date"])
            pub_source = "metadata.json(e-disclosure)"
    if not pub_date:
        inferred_period = outcome.report.infer_period_end()
        pub_date, pub_source = extract_publication_date_from_document(
            extracted,
            pdf_path,
            period_end=inferred_period if inferred_period != "unknown" else None,
        )
    if not pub_date:
        pub_date = date.today().isoformat()
        pub_source = "fallback:today"

    logger.info("Дата публикации (Point-in-Time): %s (источник: %s)", pub_date, pub_source)

    if outcome.validation.errors:
        logger.warning(
            "Нерешённые ошибки валидации после %d попыток healing (%s):",
            outcome.attempts_used,
            pdf_path.name,
        )
        for err in outcome.validation.errors:
            logger.warning("  [%s / %s] %s", err.scope, err.rule_id, err.message)

    inserted = save_report_pit(
        db_path=db_path,
        report=outcome.report,
        publication_date=pub_date,
        skip_failed_statements=bool(getattr(args, "skip_failed_statements", False)),
    )

    tracker = getattr(llm_client, "usage_tracker", None)
    if tracker is not None and tracker.requests > 0:
        logger.info("Итого токенов LLM за отчёт (%s): %s", pdf_path.name, tracker.format_summary())

    logger.info(
        "Готово! Статус=%s | Записано метрик=%d | Попыток healing=%d | БД=%s",
        outcome.report.validation_status,
        inserted,
        outcome.attempts_used,
        db_path,
    )
    if outcome.review_file:
        logger.warning("Требуется ручная проверка: %s", outcome.review_file)
    return 0


def cmd_parse_dir(
    args: argparse.Namespace,
    *,
    settings_override: Settings | None = None,
) -> int:
    """Пакетно парсит все PDF в указанной папке (`reports/...`), пропуская уже распарсенные."""
    logger = logging.getLogger("cli.parse_dir")
    settings = settings_override if settings_override is not None else load_settings()

    target_dir = Path(args.dir_path)
    if not target_dir.exists() or not target_dir.is_dir():
        logger.error("Папка не найдена: %s", target_dir)
        return 2

    db_path = Path(args.db) if args.db else settings.db_path
    pdfs = sorted(p for p in target_dir.rglob("*.pdf") if p.is_file())
    if not pdfs:
        logger.warning("В папке %s не найдено PDF-файлов.", target_dir)
        return 0

    logger.info("Найдено %d PDF-файлов в %s (БД=%s).", len(pdfs), target_dir, db_path)

    parsed_cnt = 0
    skipped_cnt = 0
    error_cnt = 0

    for idx, pdf in enumerate(pdfs, start=1):
        ticker = _infer_ticker_for_path(pdf, explicit_ticker=args.ticker)
        fhash = compute_file_hash(pdf)

        if not args.force and is_report_already_parsed(
            db_path, file_hash=fhash, source_file=pdf.name, ticker=ticker
        ):
            logger.info(
                "[%d/%d] SKIP (уже распарсен в БД): %s [%s]",
                idx,
                len(pdfs),
                pdf.name,
                ticker,
            )
            skipped_cnt += 1
            continue

        logger.info("[%d/%d] Обработка: %s [тикер=%s]", idx, len(pdfs), pdf, ticker)
        single_args = argparse.Namespace(
            pdf_path=str(pdf),
            ticker=ticker,
            pub_date=None,
            db=str(db_path),
            cache_dir=args.cache_dir,
            no_cache=args.no_cache,
            skip_ocr=args.skip_ocr,
            ocr_all_pages=getattr(args, "ocr_all_pages", False),
            extract_only=args.extract_only,
            skip_existing=False,
            skip_failed_statements=bool(getattr(args, "skip_failed_statements", False)),
            provider=args.provider,
        )
        try:
            rc = cmd_parse(single_args, settings_override=settings)
            if rc == 0:
                parsed_cnt += 1
            else:
                error_cnt += 1
        except Exception as exc:
            logger.error("Ошибка при обработке %s: %s", pdf.name, exc)
            error_cnt += 1

    logger.info(
        "Пакетный парсинг завершён | Всего PDF: %d | Распарсено: %d | Пропущено (уже в БД): %d | Ошибок: %d",
        len(pdfs),
        parsed_cnt,
        skipped_cnt,
        error_cnt,
    )
    return 0 if error_cnt == 0 else 1


def cmd_export(
    args: argparse.Namespace,
    *,
    settings_override: Settings | None = None,
) -> int:
    logger = logging.getLogger("cli.export")
    settings = settings_override if settings_override is not None else load_settings()
    db_path = Path(args.db) if args.db else settings.db_path

    if args.output:
        output_path = Path(args.output)
    else:
        name = args.ticker.upper() if args.ticker else "all_tickers"
        suffix = f"_asof_{args.as_of}" if args.as_of else ""
        output_path = Path("exports") / f"{name}{suffix}.{args.format}"

    export_panel(
        db_path=db_path,
        output_path=output_path,
        tickers=args.ticker,
        as_of=args.as_of,
        fmt=args.format,
        wide=args.wide,
    )
    logger.info("Экспорт завершен: %s", output_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ifrs-pipeline",
        description=(
            "Продакшн-пайплайн парсинга МСФО-отчетов в Point-in-Time SQLite БД.\n"
            "Запуск без аргументов открывает интерактивное меню (questionary)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Подробный вывод (DEBUG).")
    sub = parser.add_subparsers(dest="command", required=False)

    p_parse = sub.add_parser("parse", help="Распарсить локальный PDF-отчет МСФО и сохранить в Point-in-Time БД.")
    p_parse.add_argument("pdf_path", help="Путь к PDF-файлу отчета МСФО.")
    p_parse.add_argument("--ticker", required=False, default=None, help="Тикер компании (автоопределение, если не указан).")
    p_parse.add_argument(
        "--pub-date",
        required=False,
        default=None,
        help="Дата публикации/размещения (YYYY-MM-DD). Если не задана, берется из metadata.json или из самого PDF.",
    )
    p_parse.add_argument(
        "--provider",
        default=None,
        help="Переопределить провайдера (gemini, openai, claude, deepseek, любой свой или 'ask' для меню).",
    )
    p_parse.add_argument("--db", default=None, help="Путь к SQLite БД (по умолчанию из .env).")
    p_parse.add_argument("--cache-dir", default=None, help="Папка кэша (по умолчанию из .env).")
    p_parse.add_argument("--no-cache", action="store_true", help="Игнорировать кэш и перепарсить PDF.")
    p_parse.add_argument(
        "--skip-existing",
        action="store_true",
        help="Пропустить файл, если он уже распарсен в SQLite БД.",
    )
    p_parse.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Не запускать GPU OCR на сканах (для быстрой отладки текстовых страниц).",
    )
    p_parse.add_argument(
        "--ocr-all-pages",
        action="store_true",
        help="Распознавать все скан-страницы подряд (по умолчанию страницы без таблиц пропускаются предфильтром PP-DocLayoutV3).",
    )
    p_parse.add_argument(
        "--extract-only",
        action="store_true",
        help="Выполнить только извлечение и роутинг страниц без вызова LLM.",
    )
    p_parse.add_argument(
        "--skip-failed-statements",
        action="store_true",
        help="Не записывать в SQLite формы со статусом needs_review (защита БД от непроверенных чисел).",
    )
    p_parse.set_defaults(func=cmd_parse)

    p_parse_dir = sub.add_parser(
        "parse-dir",
        help="Пакетно распарсить папку из reports/ (пропуская уже распарсенные в БД PDF).",
    )
    p_parse_dir.add_argument(
        "dir_path",
        nargs="?",
        default="reports",
        help="Путь к папке с PDF-отчётами (например, 'reports/ПАО ИНКАБ ХОЛДИНГ' или 'reports').",
    )
    p_parse_dir.add_argument(
        "--ticker",
        default=None,
        help="Общий тикер для папки (если не указан — определяется автоматически по имени подпапки/metadata.json).",
    )
    p_parse_dir.add_argument(
        "--force",
        action="store_true",
        help="Парсить повторно даже те PDF, которые уже есть в БД.",
    )
    p_parse_dir.add_argument(
        "--provider",
        default=None,
        help="Переопределить провайдера LLM (gemini, openai, claude, deepseek, любой свой или 'ask').",
    )
    p_parse_dir.add_argument("--db", default=None, help="Путь к SQLite БД (по умолчанию из .env).")
    p_parse_dir.add_argument("--cache-dir", default=None, help="Папка кэша (по умолчанию из .env).")
    p_parse_dir.add_argument("--no-cache", action="store_true", help="Игнорировать кэш OCR и перепарсить PDF.")
    p_parse_dir.add_argument("--skip-ocr", action="store_true", help="Не запускать GPU OCR на сканах.")
    p_parse_dir.add_argument(
        "--ocr-all-pages",
        action="store_true",
        help="Распознавать все скан-страницы подряд (без пропуска страниц без таблиц).",
    )
    p_parse_dir.add_argument(
        "--extract-only",
        action="store_true",
        help="Выполнить только извлечение, роутинг и определение даты без вызова LLM.",
    )
    p_parse_dir.add_argument(
        "--skip-failed-statements",
        action="store_true",
        help="Не записывать в SQLite формы со статусом needs_review (защита БД от непроверенных чисел).",
    )
    p_parse_dir.set_defaults(func=cmd_parse_dir)

    p_fetch = sub.add_parser(
        "fetch",
        help="Просканировать e-disclosure.ru по названию компании/ИНН, выбрать год и скачать нужные .zip.",
    )
    p_fetch.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Название компании (например 'сбер', 'газпром', 'втб', 'лукойл', 'роснефть') или ИНН.",
    )
    p_fetch.add_argument(
        "--section",
        default=None,
        help="Раздел меню 'Отчетность' ('Бухгалтерская (финансовая)' или 'Консолидированная').",
    )
    p_fetch.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    p_fetch.add_argument("--cookies", type=Path, default=DEFAULT_COOKIES_PATH)
    p_fetch.set_defaults(func=cmd_fetch)

    p_export = sub.add_parser("export", help="Выгрузить Point-in-Time панель из SQLite.")
    p_export.add_argument("--ticker", default=None, help="Тикер для фильтрации (например, GAZP).")
    p_export.add_argument(
        "--format",
        choices=("parquet", "csv", "json"),
        default="parquet",
        help="Формат выгрузки (по умолчанию parquet).",
    )
    p_export.add_argument("--output", default=None, help="Путь к выходному файлу.")
    p_export.add_argument(
        "--as-of",
        default=None,
        help="Point-in-Time дата среза YYYY-MM-DD (исключает более поздние публикации).",
    )
    p_export.add_argument(
        "--wide",
        action="store_true",
        help="Выгрузить в широком формате (столбцы = statement_type.metric_name).",
    )
    p_export.add_argument("--db", default=None, help="Путь к SQLite БД (по умолчанию из .env).")
    p_export.set_defaults(func=cmd_export)

    p_provider = sub.add_parser(
        "provider",
        help="Открыть интерактивное меню выбора провайдера API (gemini / openai / claude / deepseek / другое).",
    )
    p_provider.add_argument(
        "--env-file",
        default=".env",
        help="Путь к .env файлу для сохранения (по умолчанию .env).",
    )
    p_provider.add_argument(
        "--no-save",
        action="store_true",
        help="Не предлагать сохранение в .env.",
    )
    p_provider.set_defaults(func=cmd_provider)

    p_help = sub.add_parser(
        "help",
        help="Показать подробную справку по всем доступным командам и примерам запуска.",
    )
    p_help.add_argument(
        "topic",
        nargs="?",
        choices=("parse", "parse-dir", "fetch", "export", "provider"),
        default=None,
        help="Конкретная команда для детальной справки (опционально).",
    )
    p_help.set_defaults(func=cmd_help)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(verbose=args.verbose)

    if not args.command:
        if sys.stdin.isatty():
            return run_interactive_menu()
        settings = load_settings()
        print_startup_banner(settings)
        print_detailed_help()
        return 0

    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
