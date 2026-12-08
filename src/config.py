"""Загрузка и сохранение универсальной конфигурации и API-ключа из `.env`."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv, set_key

# Рекомендуемые значения по умолчанию для популярных провайдеров (пользователь может указать любые свои)
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "",
        "text_model": "gemini-2.5-flash",
        "vision_model": "gemini-2.5-pro",
    },
    "openai": {
        "base_url": "",
        "text_model": "gpt-4o-mini",
        "vision_model": "gpt-4o",
    },
    "claude": {
        "base_url": "",
        "text_model": "claude-3-7-sonnet-latest",
        "vision_model": "claude-3-7-sonnet-latest",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "text_model": "deepseek-chat",
        "vision_model": "deepseek-flash",
    },
}


@dataclass(frozen=True)
class Settings:
    """Универсальная конфигурация пайплайна без жесткой привязки к конкретному провайдеру."""

    llm_provider: str = "openai"
    api_key: str | None = None
    api_base_url: str | None = None
    text_model: str = "gpt-4o-mini"
    vision_model: str = "gpt-4o"

    cache_dir: Path = Path("cache")
    db_path: Path = Path("data/ifrs_pit.sqlite")
    review_queue_dir: Path = Path("review_queue")

    ocr_dpi: int = 220
    max_heal_attempts: int = 2
    validation_tolerance: float = 2.0

    def has_llm_credentials(self) -> bool:
        key = self.api_key
        return bool(key and key.strip() and not key.startswith("your_"))

    def with_provider(
        self,
        provider: str,
        *,
        api_key: str | None = None,
        api_base_url: str | None = None,
        text_model: str | None = None,
        vision_model: str | None = None,
    ) -> Settings:
        """Возвращает копию Settings с обновленным провайдером и универсальными полями."""
        clean_provider = provider.strip() or self.llm_provider
        updates: dict[str, object] = {"llm_provider": clean_provider}
        if api_key is not None:
            updates["api_key"] = api_key.strip() or None
        if api_base_url is not None:
            updates["api_base_url"] = api_base_url.strip() or None
        if text_model is not None:
            updates["text_model"] = text_model.strip()
        if vision_model is not None:
            updates["vision_model"] = vision_model.strip()
        return replace(self, **updates)  # type: ignore[arg-type]


def load_settings(
    env_path: str | Path | None = None,
    *,
    override_env: bool = False,
) -> Settings:
    """Загружает настройки из `.env` и переменных окружения (без ограничений на имя провайдера)."""
    load_dotenv(dotenv_path=env_path, override=override_env)

    provider = os.getenv("LLM_PROVIDER", "openai").strip() or "openai"
    defaults = PROVIDER_DEFAULTS.get(provider.lower(), {})

    api_key = (
        os.getenv("API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or None
    )
    api_base_url = (
        os.getenv("API_BASE_URL", "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
        or defaults.get("base_url", "")
        or None
    )
    text_model = (
        os.getenv("TEXT_MODEL", "").strip()
        or defaults.get("text_model", "gpt-4o-mini")
    )
    vision_model = (
        os.getenv("VISION_MODEL", "").strip()
        or defaults.get("vision_model", text_model)
    )

    return Settings(
        llm_provider=provider,
        api_key=api_key,
        api_base_url=api_base_url,
        text_model=text_model,
        vision_model=vision_model,
        cache_dir=Path(os.getenv("CACHE_DIR", "cache")),
        db_path=Path(os.getenv("DB_PATH", "data/ifrs_pit.sqlite")),
        review_queue_dir=Path(os.getenv("REVIEW_QUEUE_DIR", "review_queue")),
        ocr_dpi=int(os.getenv("OCR_DPI", "220")),
        max_heal_attempts=int(os.getenv("MAX_HEAL_ATTEMPTS", "2")),
        validation_tolerance=float(os.getenv("VALIDATION_TOLERANCE", "2.0")),
    )


def save_provider_to_env(
    provider: str,
    *,
    env_path: str | Path = ".env",
    example_path: str | Path = ".env.example",
    api_key: str | None = None,
    api_base_url: str | None = None,
    text_model: str | None = None,
    vision_model: str | None = None,
) -> Path:
    """Сохраняет провайдера и универсальные поля API_KEY / TEXT_MODEL / VISION_MODEL в `.env`."""
    target = Path(env_path)
    example = Path(example_path)
    if not target.exists():
        if example.exists():
            shutil.copyfile(example, target)
        else:
            target.write_text("", encoding="utf-8")

    env_str = str(target)
    clean_provider = provider.strip()
    set_key(env_str, "LLM_PROVIDER", clean_provider, quote_mode="never")
    os.environ["LLM_PROVIDER"] = clean_provider

    if api_key is not None:
        set_key(env_str, "API_KEY", api_key, quote_mode="never")
        os.environ["API_KEY"] = api_key
    if api_base_url is not None:
        set_key(env_str, "API_BASE_URL", api_base_url, quote_mode="never")
        os.environ["API_BASE_URL"] = api_base_url
    if text_model is not None:
        set_key(env_str, "TEXT_MODEL", text_model, quote_mode="never")
        os.environ["TEXT_MODEL"] = text_model
    if vision_model is not None:
        set_key(env_str, "VISION_MODEL", vision_model, quote_mode="never")
        os.environ["VISION_MODEL"] = vision_model

    return target
