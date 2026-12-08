"""Загрузчик бухгалтерской/консолидированной отчетности с e-disclosure.ru на базе Selenium 4.

Особенности реализации:
- Словарь синонимов для 5 демо-компаний (Сбербанк, Газпром, ВТБ, Лукойл, Роснефть) +
  поддержка прямого ввода ИНН или произвольного названия компании.
- Работает в видимом окне Chrome с сохранением и повторной загрузкой cookie (`cookies.json`).
- Использует вежливые паузы между действиями и плавное наведение курсора через `ActionChains`
  (требуется для раскрытия выпадающего CSS-меню `Отчетность`).
- НЕ обходит и НЕ решает капчу автоматически: при появлении капчи скрипт ставится на паузу
  для ручного прохождения в открытом окне браузера, сохраняет cookie и продолжает работу.
- Двухэтапная интерактивная загрузка: сначала парсится список доступных отчетов и годов
  без скачивания, затем пользователь выбирает год и нужные архивы (полный комплект / годовой /
  конкретный отчёт), после чего скачиваются только выбранные `.zip`.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

logger = logging.getLogger(__name__)

SEARCH_URL = "https://www.e-disclosure.ru/poisk-po-kompaniyam"
BASE_DOMAIN_URL = "https://www.e-disclosure.ru/"

DEFAULT_COOKIES_PATH = Path("data/edisclosure_cookies.json")
DEFAULT_DOWNLOAD_DIR = Path("downloads")

PeriodKind = Literal["3m", "6m", "9m", "annual", "other"]
YearMode = Literal["full_set", "partial_with_annual", "no_annual"]

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_RU_DATE_RE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})$")

_CAPTCHA_MARKERS: tuple[str, ...] = (
    "captcha",
    "капча",
    "подтвердите, что вы не робот",
    "verify you are human",
    "я не робот",
    "smartcaptcha",
    "recaptcha",
    "hcaptcha",
    "turnstile",
)


# ======================================================== DEMO COMPANIES ====


@dataclass(frozen=True)
class CompanyInfo:
    """Справочная запись компании для поиска на e-disclosure.ru."""

    ticker: str
    canonical_name: str
    inn: str
    synonyms: tuple[str, ...]


DEMO_COMPANIES: tuple[CompanyInfo, ...] = (
    CompanyInfo(
        ticker="SBER",
        canonical_name="ПАО Сбербанк",
        inn="7707083893",
        synonyms=(
            "сбер",
            "сбербанк",
            "пао сбербанк",
            "сбербанк россии",
            "пао сбербанк россии",
            "sber",
            "sberbank",
        ),
    ),
    CompanyInfo(
        ticker="GAZP",
        canonical_name="ПАО «Газпром»",
        inn="7736050003",
        synonyms=(
            "газпром",
            "пао газпром",
            "газ",
            "gazp",
            "gazprom",
        ),
    ),
    CompanyInfo(
        ticker="VTBR",
        canonical_name="Банк ВТБ (ПАО)",
        inn="7702070139",
        synonyms=(
            "втб",
            "банк втб",
            "пао втб",
            "банк втб пао",
            "vtbr",
            "vtb",
        ),
    ),
    CompanyInfo(
        ticker="LKOH",
        canonical_name="ПАО «ЛУКОЙЛ»",
        inn="7708004767",
        synonyms=(
            "лукойл",
            "пао лукойл",
            "нк лукойл",
            "lkoh",
            "lukoil",
        ),
    ),
    CompanyInfo(
        ticker="ROSN",
        canonical_name="ПАО «НК «Роснефть»",
        inn="7706107510",
        synonyms=(
            "роснефть",
            "нк роснефть",
            "пао роснефть",
            "пао нк роснефть",
            "rosn",
            "rosneft",
        ),
    ),
    CompanyInfo(
        ticker="INCAB",
        canonical_name="ПАО «Инкаб Холдинг»",
        inn="5948073993",
        synonyms=(
            "инкаб",
            "инкаб холдинг",
            "пао инкаб холдинг",
            "ао инкаб холдинг",
            "incab",
        ),
    ),
)


def _norm_company_query(text: str) -> str:
    cleaned = re.sub(r"[«»\"'().,]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def resolve_company(query: str) -> CompanyInfo | None:
    """Находит компанию в словаре демо-компаний по синониму, тикеру или ИНН."""
    raw = query.strip()
    if not raw:
        return None

    digits_only = re.sub(r"\D", "", raw)
    if len(digits_only) in (10, 12):
        for comp in DEMO_COMPANIES:
            if comp.inn == digits_only:
                return comp

    norm = _norm_company_query(raw)
    # 1. Точное совпадение по тикеру, каноническому имени или синониму
    for comp in DEMO_COMPANIES:
        if norm == comp.ticker.lower() or norm == _norm_company_query(comp.canonical_name):
            return comp
        if any(norm == _norm_company_query(s) for s in comp.synonyms):
            return comp

    # 2. Частичное вхождение (например, "сбербанк пао" или "газпр")
    if len(norm) >= 3:
        for comp in DEMO_COMPANIES:
            all_forms = [_norm_company_query(comp.canonical_name)] + [
                _norm_company_query(s) for s in comp.synonyms
            ]
            if any(norm in form or form in norm for form in all_forms if len(form) >= 3):
                return comp

    return None


# ===================================================== REPORT METADATA ======


@dataclass
class ReportRow:
    """Строка таблицы отчетов на странице e-disclosure.ru."""

    row_num: str
    doc_type: str
    period: str
    basis_date: str
    pub_date: str
    file_label: str
    file_id: str | None
    href: str


@dataclass
class YearAvailability:
    """Сводка доступных отчетов за конкретный год."""

    year: int
    rows: list[ReportRow]
    annual_rows: list[ReportRow]
    present_kinds: set[PeriodKind]
    has_full_set: bool
    has_annual: bool
    mode: YearMode

    @property
    def summary_labels(self) -> str:
        order: list[tuple[PeriodKind, str]] = [
            ("3m", "3 мес"),
            ("6m", "6 мес"),
            ("9m", "9 мес"),
            ("annual", "годовой"),
            ("other", "прочее"),
        ]
        found = [label for kind, label in order if kind in self.present_kinds]
        return ", ".join(found) if found else "нет данных"


def extract_year_from_period(period: str) -> int | None:
    """Извлекает год (например 2026) из строки столбца 'Отчетный период'."""
    m = _YEAR_RE.search(period or "")
    return int(m.group(1)) if m else None


def classify_period_kind(row: ReportRow) -> PeriodKind:
    """Классифицирует строку таблицы как 3m / 6m / 9m / annual / other."""
    period_low = (row.period or "").lower().strip()
    doc_low = (row.doc_type or "").lower().strip()

    if re.search(r"\b3\s*мес|\b1\s*кв|\bi\s*кв", period_low):
        return "3m"
    if re.search(r"\b6\s*мес|полугод|\b2\s*кв|\bii\s*кв", period_low):
        return "6m"
    if re.search(r"\b9\s*мес|\b3\s*кв|\biii\s*кв", period_low):
        return "9m"
    if "годов" in doc_low or "годов" in period_low:
        return "annual"
    year = extract_year_from_period(period_low)
    if year is not None and period_low == str(year):
        return "annual"
    return "other"


def group_reports_by_year(rows: Iterable[ReportRow]) -> dict[int, YearAvailability]:
    """Группирует реально спарсенные строки таблицы по годам (от нового к старому)."""
    by_year: dict[int, list[ReportRow]] = {}
    for row in rows:
        year = extract_year_from_period(row.period)
        if year is None:
            continue
        by_year.setdefault(year, []).append(row)

    result: dict[int, YearAvailability] = {}
    for year in sorted(by_year.keys(), reverse=True):
        y_rows = by_year[year]
        kinds: set[PeriodKind] = set()
        annual_rows: list[ReportRow] = []
        for r in y_rows:
            k = classify_period_kind(r)
            kinds.add(k)
            if k == "annual":
                annual_rows.append(r)

        has_annual = len(annual_rows) > 0
        has_full_set = has_annual and {"3m", "6m", "9m"}.issubset(kinds)

        if has_full_set:
            mode: YearMode = "full_set"
        elif has_annual:
            mode = "partial_with_annual"
        else:
            mode = "no_annual"

        result[year] = YearAvailability(
            year=year,
            rows=y_rows,
            annual_rows=annual_rows,
            present_kinds=kinds,
            has_full_set=has_full_set,
            has_annual=has_annual,
            mode=mode,
        )

    return result


def build_year_download_options(
    avail: YearAvailability,
) -> list[tuple[str, list[ReportRow]]]:
    """Формирует варианты скачивания за выбранный год согласно правилам полноты комплекта:

    - `full_set` (3 мес, 6 мес, 9 мес + годовой): скачать все отчёты за год ИЛИ только годовой.
    - `partial_with_annual` (есть годовой, но не все кварталы): скачать всё, что есть, ИЛИ только годовой.
    - `no_annual` (годового нет): скачать все доступные ИЛИ выбрать любой конкретный отчёт.
    """
    options: list[tuple[str, list[ReportRow]]] = []

    if avail.mode == "full_set":
        options.append(
            (
                f"Скачать все отчёты за {avail.year} год ({len(avail.rows)} шт.: {avail.summary_labels})",
                list(avail.rows),
            )
        )
        options.append(
            (
                f"Скачать только годовой отчёт за {avail.year} год ({avail.annual_rows[0].file_label})",
                [avail.annual_rows[0]],
            )
        )
    elif avail.mode == "partial_with_annual":
        options.append(
            (
                f"Скачать все доступные отчёты за {avail.year} год ({len(avail.rows)} шт.: {avail.summary_labels})",
                list(avail.rows),
            )
        )
        options.append(
            (
                f"Скачать только годовой отчёт за {avail.year} год ({avail.annual_rows[0].file_label})",
                [avail.annual_rows[0]],
            )
        )
    else:
        # Годового нет — предлагаем либо скачать все доступные, либо конкретный отчёт
        if len(avail.rows) > 1:
            options.append(
                (
                    f"Скачать все доступные отчёты за {avail.year} год ({len(avail.rows)} шт.: {avail.summary_labels})",
                    list(avail.rows),
                )
            )
        for r in avail.rows:
            options.append(
                (
                    f"Скачать: {r.period} — {r.doc_type} (разм. {r.pub_date}, {r.file_label})",
                    [r],
                )
            )

    return options


def parse_ru_date_to_iso(date_str: str) -> str | None:
    """Преобразует дату '30.10.2026' в ISO '2026-10-30'."""
    m = _RU_DATE_RE.match((date_str or "").strip())
    if not m:
        return None
    day, month, year = m.groups()
    return f"{year}-{month}-{day}"


def save_download_metadata(
    target_dir: Path,
    row: ReportRow,
    *,
    ticker: str | None = None,
    company_name: str | None = None,
    inn: str | None = None,
    zip_path: Path | None = None,
) -> Path:
    """Сохраняет метаданные отчёта (вкл. `publication_date` из последнего `td.date-cell`) рядом с PDF."""
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_path = target_dir / "metadata.json"
    iso_pub_date = parse_ru_date_to_iso(row.pub_date)
    payload = {
        "ticker": ticker,
        "company_name": company_name,
        "inn": inn,
        "doc_type": row.doc_type,
        "period": row.period,
        "basis_date": row.basis_date,
        "publication_date": iso_pub_date,
        "publication_date_raw": row.pub_date,
        "file_id": row.file_id,
        "source_url": row.href,
        "zip_file": zip_path.name if zip_path is not None else None,
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def load_pdf_metadata(pdf_path: str | Path) -> dict | None:
    """Ищет sidecar `metadata.json` рядом с PDF (или в родительской папке загрузки)."""
    pdf = Path(pdf_path)
    for candidate in (pdf.parent / "metadata.json", pdf.parent.parent / "metadata.json"):
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def extract_pdfs_from_zip(
    zip_path: Path,
    extract_dir: Path | None = None,
    *,
    row_meta: ReportRow | None = None,
    ticker: str | None = None,
    company_name: str | None = None,
    inn: str | None = None,
) -> list[Path]:
    """Распаковывает PDF-файлы из скачанного `.zip` архива и сохраняет `metadata.json` с датой размещения."""
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        return [zip_path] if zip_path.suffix.lower() == ".pdf" else []

    out_dir = extract_dir if extract_dir is not None else zip_path.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted_pdfs: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename
            # Исправление кодировки CP437 -> CP866 для русских имен файлов в старых zip-архивах
            if not (info.flag_bits & 0x800):
                try:
                    raw_name = raw_name.encode("cp437").decode("cp866")
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass

            safe_name = Path(raw_name).name
            if not safe_name.lower().endswith(".pdf"):
                continue

            dest = out_dir / safe_name
            with zf.open(info) as src, open(dest, "wb") as dst:
                dst.write(src.read())
            extracted_pdfs.append(dest)

    if row_meta is not None:
        save_download_metadata(
            out_dir,
            row_meta,
            ticker=ticker,
            company_name=company_name,
            inn=inn,
            zip_path=zip_path,
        )

    return sorted(extracted_pdfs)


# ============================================================ DRIVER/COOKIES


def polite_pause(min_sec: float = 0.8, max_sec: float = 2.0) -> None:
    """Вежливая пауза между шагами взаимодействия со страницей."""
    time.sleep(random.uniform(min_sec, max_sec))


def create_chrome_driver(download_dir: Path) -> webdriver.Chrome:
    """Создает видимый экземпляр Chrome с настроенной папкой загрузок."""
    download_dir.mkdir(parents=True, exist_ok=True)
    abs_download_dir = str(download_dir.resolve())

    options = Options()
    options.add_argument("--start-maximized")
    options.add_experimental_option(
        "prefs",
        {
            "download.default_directory": abs_download_dir,
            "download.prompt_for_download": False,
            "download.directory_upgrade": True,
            "safebrowsing.enabled": True,
        },
    )
    return webdriver.Chrome(options=options)


def save_cookies(driver: webdriver.Chrome, cookies_path: Path) -> None:
    """Сохраняет текущие cookie браузера в JSON-файл."""
    cookies_path.parent.mkdir(parents=True, exist_ok=True)
    cookies = driver.get_cookies()
    cookies_path.write_text(
        json.dumps(cookies, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Сохранено %d cookie -> %s", len(cookies), cookies_path)


def load_cookies(driver: webdriver.Chrome, cookies_path: Path) -> int:
    """Загружает ранее сохраненные cookie в открытую сессию домена e-disclosure.ru."""
    if not cookies_path.exists():
        logger.info("Файл cookie %s пока не создан — начинаем новую сессию.", cookies_path)
        return 0

    try:
        cookies = json.loads(cookies_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Не удалось прочитать %s (%s) — игнорируем.", cookies_path, exc)
        return 0

    loaded = 0
    for cookie in cookies:
        if not isinstance(cookie, dict) or "name" not in cookie or "value" not in cookie:
            continue
        clean = {
            k: v
            for k, v in cookie.items()
            if k in ("name", "value", "path", "domain", "secure", "httpOnly", "expiry", "sameSite")
        }
        if clean.get("sameSite") not in ("Strict", "Lax", "None"):
            clean.pop("sameSite", None)
        try:
            driver.add_cookie(clean)
            loaded += 1
        except Exception:
            continue

    logger.info("Загружено %d cookie из %s", loaded, cookies_path)
    return loaded


# ============================================================ INTERACTION ===


def detect_captcha(driver: webdriver.Chrome) -> bool:
    """Определяет, отображается ли на странице форма проверки/капчи."""
    try:
        page_text = (driver.find_element(By.TAG_NAME, "body").text or "").lower()
    except Exception:
        page_text = ""

    if any(marker in page_text for marker in _CAPTCHA_MARKERS):
        return True

    captcha_selectors = (
        "iframe[src*='captcha']",
        "iframe[src*='recaptcha']",
        "iframe[src*='hcaptcha']",
        "iframe[src*='turnstile']",
        "div.g-recaptcha",
        "div.smart-captcha",
    )
    for sel in captcha_selectors:
        if driver.find_elements(By.CSS_SELECTOR, sel):
            return True
    return False


def wait_for_manual_captcha(driver: webdriver.Chrome, cookies_path: Path) -> None:
    """Если появилась капча — ставит скрипт на паузу для ручного прохождения пользователем."""
    if not detect_captcha(driver):
        return

    logger.warning(
        "Обнаружена капча / проверка на странице! Пройдите её вручную в открытом окне браузера."
    )
    input(">>> После прохождения капчи в окне Chrome нажмите Enter для продолжения...")
    polite_pause(1.0, 1.8)
    save_cookies(driver, cookies_path)


def smooth_move_to_element(
    driver: webdriver.Chrome,
    element: WebElement,
    *,
    steps: int = 8,
) -> None:
    """Прокручивает элемент в область видимости и плавно подводит к нему курсор через ActionChains."""
    driver.execute_script(
        "arguments[0].scrollIntoView({block: 'center', inline: 'center'});",
        element,
    )
    polite_pause(0.25, 0.5)

    actions = ActionChains(driver)
    rect = element.rect
    max_jitter_x = max(2, min(15, int(rect.get("width", 20) // 4)))
    max_jitter_y = max(2, min(8, int(rect.get("height", 20) // 4)))

    for step in range(steps):
        frac = 1.0 - (step + 1) / steps
        offset_x = int(random.uniform(-max_jitter_x, max_jitter_x) * frac)
        offset_y = int(random.uniform(-max_jitter_y, max_jitter_y) * frac)
        actions.move_to_element_with_offset(element, offset_x, offset_y)
        actions.pause(random.uniform(0.03, 0.08))

    actions.move_to_element(element)
    actions.perform()


def human_type(element: WebElement, text: str) -> None:
    """Посимвольный ввод текста с небольшой паузой между нажатиями."""
    element.clear()
    for ch in text:
        element.send_keys(ch)
        time.sleep(random.uniform(0.05, 0.14))


def dismiss_cookie_banner(driver: webdriver.Chrome) -> None:
    """Закрывает нижний баннер согласия на cookie ('ОК'), если он отображается."""
    candidates = driver.find_elements(
        By.XPATH,
        "//button[normalize-space(.)='ОК' or normalize-space(.)='OK']"
        " | //a[normalize-space(.)='ОК' or normalize-space(.)='OK']"
        " | //input[@value='ОК' or @value='OK']",
    )
    for btn in candidates:
        if btn.is_displayed():
            try:
                smooth_move_to_element(driver, btn, steps=4)
                polite_pause(0.2, 0.5)
                btn.click()
                polite_pause(0.4, 0.8)
                logger.info("Закрыт баннер согласия на использование cookie.")
                return
            except Exception:
                continue


# ============================================================ NAVIGATION ====


def search_company_by_inn(
    driver: webdriver.Chrome,
    inn: str,
    *,
    cookies_path: Path,
    timeout: int = 20,
) -> None:
    """Открывает страницу поиска, вводит ИНН/запрос в `#textfield`, нажимает 'Искать' и переходит в карточку."""
    wait = WebDriverWait(driver, timeout)

    driver.get(BASE_DOMAIN_URL)
    polite_pause(0.8, 1.5)
    if load_cookies(driver, cookies_path) > 0:
        driver.refresh()
        polite_pause(0.8, 1.5)

    logger.info("Переход на %s", SEARCH_URL)
    driver.get(SEARCH_URL)
    polite_pause(1.0, 2.0)
    wait_for_manual_captcha(driver, cookies_path)
    dismiss_cookie_banner(driver)

    textfield = wait.until(EC.element_to_be_clickable((By.ID, "textfield")))
    smooth_move_to_element(driver, textfield)
    polite_pause(0.3, 0.7)
    textfield.click()
    polite_pause(0.2, 0.5)
    human_type(textfield, inn.strip())
    logger.info("Введен запрос '%s' в поле #textfield.", inn.strip())
    polite_pause(0.6, 1.2)

    search_btn = wait.until(
        EC.element_to_be_clickable(
            (
                By.XPATH,
                "//form[@id='searchCompanyForm']//input[@type='submit' or @type='button' or @value='Искать']"
                " | //form[@id='searchCompanyForm']//button[contains(normalize-space(.), 'Искать')]",
            )
        )
    )
    smooth_move_to_element(driver, search_btn)
    polite_pause(0.4, 0.9)
    search_btn.click()
    logger.info("Нажата кнопка 'Искать'.")
    polite_pause(1.2, 2.5)
    wait_for_manual_captcha(driver, cookies_path)

    if not driver.find_elements(By.ID, "cssmenu"):
        company_link = wait.until(
            EC.element_to_be_clickable(
                (
                    By.XPATH,
                    '//*[@id="cont_wrap"]/table/tbody/tr[2]/td[1]/a',
                )
            )
        )
        logger.info("Переход в карточку компании: %s", company_link.text.strip())
        smooth_move_to_element(driver, company_link)
        polite_pause(0.4, 0.9)
        company_link.click()
        polite_pause(1.2, 2.2)
        wait_for_manual_captcha(driver, cookies_path)

    wait.until(EC.presence_of_element_located((By.ID, "cssmenu")))
    save_cookies(driver, cookies_path)
    logger.info("Открыта карточка компании: %s", driver.current_url)


def open_reporting_section(
    driver: webdriver.Chrome,
    *,
    section_title: str = "Консолидированная",
    cookies_path: Path,
    timeout: int = 20,
) -> None:
    """Наводит курсор на пункт 'Отчетность' в `#cssmenu` и кликает нужный подраздел."""
    wait = WebDriverWait(driver, timeout)

    otchetnost_menu = wait.until(
        EC.visibility_of_element_located(
            (
                By.XPATH,
                "//ul[@id='cssmenu']//a[contains(@class, 'drop') and contains(normalize-space(.), 'Отчетность')]"
                " | //ul[@id='cssmenu']//a[contains(normalize-space(.), 'Отчетность')]",
            )
        )
    )
    logger.info("Наведение курсора на меню 'Отчетность'...")
    smooth_move_to_element(driver, otchetnost_menu)
    polite_pause(0.6, 1.2)

    sub_item = wait.until(
        EC.visibility_of_element_located(
            (
                By.XPATH,
                f"//ul[@id='cssmenu']//ul//a[contains(normalize-space(.), '{section_title}')]",
            )
        )
    )
    logger.info("Выбор подраздела '%s'...", section_title)
    smooth_move_to_element(driver, sub_item, steps=6)
    polite_pause(0.4, 0.9)
    sub_item.click()
    polite_pause(1.2, 2.5)
    wait_for_manual_captcha(driver, cookies_path)

    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table.files-table")))
    save_cookies(driver, cookies_path)
    logger.info("Таблица отчетности загружена: %s", driver.current_url)


def parse_reports_table(driver: webdriver.Chrome) -> list[tuple[ReportRow, WebElement]]:
    """Парсит строки таблицы `table.files-table` и возвращает пары `(ReportRow, link_element)`."""
    table = driver.find_element(By.CSS_SELECTOR, "table.files-table")
    rows = table.find_elements(By.CSS_SELECTOR, "tbody tr")
    results: list[tuple[ReportRow, WebElement]] = []

    for tr in rows:
        links = tr.find_elements(By.CSS_SELECTOR, "td.file-cell a.file-link")
        if not links:
            continue
        link = links[0]

        def _text_or_empty(selector: str) -> str:
            try:
                return tr.find_element(By.CSS_SELECTOR, selector).text.strip()
            except NoSuchElementException:
                return ""

        tds = tr.find_elements(By.TAG_NAME, "td")
        date_cells = tr.find_elements(By.CSS_SELECTOR, "td.date-cell")
        period_text = tds[2].text.strip() if len(tds) > 2 else ""

        # Дата размещения на e-disclosure.ru — всегда последний `td.date-cell` в строке
        pub_date_text = date_cells[-1].text.strip() if date_cells else ""
        basis_date_text = date_cells[0].text.strip() if len(date_cells) > 1 else ""

        entry = ReportRow(
            row_num=_text_or_empty("td.row-number-cell"),
            doc_type=_text_or_empty("td.type-cell"),
            period=period_text,
            basis_date=basis_date_text,
            pub_date=pub_date_text,
            file_label=link.text.strip(),
            file_id=link.get_attribute("data-fileid"),
            href=link.get_attribute("href") or "",
        )
        results.append((entry, link))

    return results


def select_report_row(
    entries: Iterable[tuple[ReportRow, WebElement]],
    *,
    period_contains: str | None = None,
    doc_type_contains: str | None = None,
    row_index: int = 0,
) -> tuple[ReportRow, WebElement]:
    """Выбирает нужную строку отчета по фильтру периода/типа документа или индексу."""
    items = list(entries)
    if not items:
        raise RuntimeError("В таблице `table.files-table` не найдено ни одного файла для скачивания.")

    filtered = items
    if period_contains:
        needle = period_contains.strip().lower()
        filtered = [(r, el) for r, el in filtered if needle in r.period.lower()]
    if doc_type_contains:
        needle = doc_type_contains.strip().lower()
        filtered = [(r, el) for r, el in filtered if needle in r.doc_type.lower()]

    if not filtered:
        available = [f"{r.row_num}: {r.doc_type} | {r.period}" for r, _ in items[:10]]
        raise ValueError(
            f"Отчет по фильтру (period={period_contains!r}, doc_type={doc_type_contains!r}) не найден. "
            f"Доступные верхние строки: {available}"
        )

    idx = max(0, min(row_index, len(filtered) - 1))
    return filtered[idx]


def wait_for_download_complete(
    download_dir: Path,
    before_files: set[str],
    *,
    timeout: int = 90,
) -> Path:
    """Ожидает появления нового завершенного файла (без `.crdownload` / `.tmp`) в папке загрузок."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        current = {p.name for p in download_dir.iterdir() if p.is_file()}
        in_progress = [n for n in current if n.endswith((".crdownload", ".tmp", ".part"))]
        completed_new = sorted(
            n for n in (current - before_files) if not n.endswith((".crdownload", ".tmp", ".part"))
        )
        if completed_new and not in_progress:
            return download_dir / completed_new[-1]
        time.sleep(0.5)

    raise TimeoutError(f"Загрузка файла в {download_dir} не завершилась за {timeout} сек.")


# ============================================================ SESSION API ===


class EDisclosureSession:
    """Управляемая браузерная сессия: сначала сканирует список отчетов, затем скачивает выбранные."""

    def __init__(
        self,
        download_dir: Path,
        cookies_path: Path = DEFAULT_COOKIES_PATH,
    ) -> None:
        self.download_dir = download_dir
        self.cookies_path = cookies_path
        self.driver: webdriver.Chrome | None = None

    def __enter__(self) -> EDisclosureSession:
        self.driver = create_chrome_driver(self.download_dir)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.driver is not None:
            polite_pause(0.4, 0.8)
            self.driver.quit()
            self.driver = None

    def fetch_reports(
        self,
        search_value: str,
        *,
        section_title: str = "Бухгалтерская (финансовая)",
    ) -> list[ReportRow]:
        """Открывает карточку компании и парсит таблицу отчетов БЕЗ скачивания файлов."""
        assert self.driver is not None
        search_company_by_inn(self.driver, inn=search_value, cookies_path=self.cookies_path)
        open_reporting_section(
            self.driver,
            section_title=section_title,
            cookies_path=self.cookies_path,
        )
        rows = [row for row, _ in parse_reports_table(self.driver)]
        logger.info("Найдено %d отчетов в разделе '%s' (файлы пока не скачивались).", len(rows), section_title)
        return rows

    def _find_link_for_row(self, row: ReportRow) -> WebElement:
        assert self.driver is not None
        if row.file_id:
            matches = self.driver.find_elements(
                By.CSS_SELECTOR, f"a.file-link[data-fileid='{row.file_id}']"
            )
            if matches:
                return matches[0]
        for parsed_row, link_el in parse_reports_table(self.driver):
            if parsed_row.href == row.href and parsed_row.period == row.period:
                return link_el
        raise NoSuchElementException(f"Не найдена ссылка для скачивания отчета {row.period} (fileid={row.file_id}).")

    def download_rows(self, rows: Iterable[ReportRow]) -> list[tuple[ReportRow, Path]]:
        """Последовательно скачивает выбранные пользователем строки таблицы `.zip`."""
        assert self.driver is not None
        downloaded: list[tuple[ReportRow, Path]] = []

        for entry in rows:
            link_el = self._find_link_for_row(entry)
            logger.info(
                "Скачивание: #%s | %s | %s | %s (fileid=%s)",
                entry.row_num,
                entry.period,
                entry.doc_type,
                entry.file_label,
                entry.file_id,
            )
            before = {p.name for p in self.download_dir.iterdir() if p.is_file()}
            smooth_move_to_element(self.driver, link_el)
            polite_pause(0.5, 1.1)
            link_el.click()
            polite_pause(1.0, 1.8)
            wait_for_manual_captcha(self.driver, self.cookies_path)

            zip_path = wait_for_download_complete(self.download_dir, before)
            downloaded.append((entry, zip_path))
            logger.info("Архив скачан -> %s", zip_path)
            polite_pause(0.8, 1.5)

        save_cookies(self.driver, self.cookies_path)
        return downloaded


def download_report_zip(
    inn: str,
    *,
    section_title: str = "Бухгалтерская (финансовая)",
    period_contains: str | None = None,
    doc_type_contains: str | None = None,
    row_index: int = 0,
    download_dir: Path = DEFAULT_DOWNLOAD_DIR,
    cookies_path: Path = DEFAULT_COOKIES_PATH,
) -> tuple[ReportRow, Path]:
    """Неинтерактивный сценарий скачивания одного `.zip` архива по ИНН и фильтрам."""
    target_dir = download_dir / inn.strip()
    with EDisclosureSession(download_dir=target_dir, cookies_path=cookies_path) as session:
        rows = session.fetch_reports(inn, section_title=section_title)
        chosen, _ = select_report_row(
            [(r, None) for r in rows],  # type: ignore[arg-type]
            period_contains=period_contains,
            doc_type_contains=doc_type_contains,
            row_index=row_index,
        )
        results = session.download_rows([chosen])
        return results[0]


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Загрузчик архивов отчетности с e-disclosure.ru по ИНН или названию компании (Selenium 4)."
    )
    p.add_argument(
        "--query",
        "--inn",
        dest="query",
        required=True,
        help="Название компании (например 'сбер', 'газпром', 'втб', 'лукойл', 'роснефть') или ИНН.",
    )
    p.add_argument(
        "--section",
        default="Бухгалтерская (финансовая)",
        help="Подраздел меню 'Отчетность' (по умолчанию 'Бухгалтерская (финансовая)', также 'Консолидированная').",
    )
    p.add_argument("--period", default=None, help="Фильтр по столбцу 'Отчетный период' (например '2025').")
    p.add_argument("--doc-type", default=None, help="Фильтр по типу документа ('Годовая' / 'Промежуточная').")
    p.add_argument("--row-index", type=int, default=0, help="Индекс строки среди подходящих (0 — самая свежая).")
    p.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    p.add_argument("--cookies", type=Path, default=DEFAULT_COOKIES_PATH)
    return p


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _build_cli().parse_args()
    comp = resolve_company(args.query)
    search_val = comp.inn if comp else args.query
    report_meta, zip_path = download_report_zip(
        inn=search_val,
        section_title=args.section,
        period_contains=args.period,
        doc_type_contains=args.doc_type,
        row_index=args.row_index,
        download_dir=args.download_dir,
        cookies_path=args.cookies,
    )
    print(f"Готово: {zip_path} (период={report_meta.period}, дата размещения={report_meta.pub_date})")
