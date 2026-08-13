"""
Конфигурация Twitch Music Bot
Загружает настройки из переменных окружения / .env файла
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Загружаем .env файл
load_dotenv()


class Config:
    """Конфигурация бота, загружаемая из переменных окружения."""

    # Twitch
    TWITCH_BOT_NICK: str = os.getenv("TWITCH_BOT_NICK", "")
    TWITCH_OAUTH_TOKEN: str = os.getenv("TWITCH_OAUTH_TOKEN", "")
    TWITCH_OAUTH_TOKEN_BOT: str = os.getenv("TWITCH_OAUTH_TOKEN_BOT", "")
    TWITCH_CLIENT_ID: str = os.getenv("TWITCH_CLIENT_ID", "")
    TWITCH_CLIENT_ID_BOT: str = os.getenv("TWITCH_CLIENT_ID_BOT", "")
    TWITCH_CLIENT_SECRET: str = os.getenv("TWITCH_CLIENT_SECRET", "")
    TWITCH_CHANNEL: str = os.getenv("TWITCH_CHANNEL", "")
    TWITCH_CHANNEL_ID: str = os.getenv("TWITCH_CHANNEL_ID", "")
    TWITCH_REWARD_ID: str = os.getenv("TWITCH_REWARD_ID", "")
    TWITCH_REFRESH_TOKEN: str = os.getenv("TWITCH_REFRESH_TOKEN", "")
    TWITCH_REFRESH_TOKEN_BOT: str = os.getenv("TWITCH_REFRESH_TOKEN_BOT", "")
    TWITCH_BOT_ID: str = os.getenv("TWITCH_BOT_ID", "")

    # OBS
    OBS_HOST: str = os.getenv("OBS_HOST", "127.0.0.1")
    OBS_PORT: int = int(os.getenv("OBS_PORT", "4455"))
    OBS_PASSWORD: str = os.getenv("OBS_PASSWORD", "")
    OBS_MUSIC_SCENE: str = os.getenv("OBS_MUSIC_SCENE", "Music")
    # Автопереключение сцены OBS при старте трека. ВЫКЛ по умолчанию:
    # включайте только если Browser Source находится в сцене OBS_MUSIC_SCENE,
    # иначе переключение спрячет источник и оверлей перестанет играть.
    OBS_AUTO_SWITCH_SCENE: bool = os.getenv("OBS_AUTO_SWITCH_SCENE", "false").strip().lower() in ("1", "true", "yes", "on")

    # Music Player (YouTube embed — без скачивания)
    MAX_SONG_DURATION: int = int(os.getenv("MAX_SONG_DURATION", "600"))
    MAX_QUEUE_SIZE: int = int(os.getenv("MAX_QUEUE_SIZE", "30"))
    DEFAULT_VOLUME: int = int(os.getenv("DEFAULT_VOLUME", "80"))

    # Overlay Server
    OVERLAY_WS_PORT: int = int(os.getenv("OVERLAY_WS_PORT", "8765"))
    OVERLAY_HTTP_PORT: int = int(os.getenv("OVERLAY_HTTP_PORT", "8766"))

    # AI Agent (OpenRouter) — опционально, без ключа команда !ai выключена
    NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")

    NVIDIA_MODEL: str = os.getenv("NVIDIA_MODEL", "")

    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    # Модель для ответов на !ai (умнее/дороже)
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4.5")
    # Модель для досье зрителей (меньше/дешевле)
    OPENROUTER_SUMMARY_MODEL: str = os.getenv("OPENROUTER_SUMMARY_MODEL", "anthropic/claude-haiku-4.5")
    # Кулдаун !ai на пользователя, сек (600 = 10 минут)
    AI_COOLDOWN_SECONDS: int = int(os.getenv("AI_COOLDOWN_SECONDS", "600"))
    # Интервал обновления досье зрителей, сек (2700 = 45 минут)
    AI_SUMMARY_INTERVAL: int = int(os.getenv("AI_SUMMARY_INTERVAL", "2700"))
    # Размер сырого лога чата в памяти агента (50-100 сообщений)
    AI_RAW_LOG_SIZE: int = int(os.getenv("AI_RAW_LOG_SIZE", "75"))

    # DonationAlerts — AI-ответы на донаты (опционально)
    # Токен: либо DA_ACCESS_TOKEN в .env, либо файл da_tokens.json (см. da_token.ps1)
    DA_ACCESS_TOKEN: str = os.getenv("DA_ACCESS_TOKEN", "")
    DA_TOKENS_FILE: str = os.getenv("DA_TOKENS_FILE", "da_tokens.json")
    # Задержка перед ответом в чат, сек (чтобы алерт успел проиграться на стриме)
    DA_RESPONSE_DELAY: int = int(os.getenv("DA_RESPONSE_DELAY", "15"))
    # How long the AI donation response stays visible in the OBS overlay.
    DA_OVERLAY_DURATION: int = int(os.getenv("DA_OVERLAY_DURATION", "8"))

    # Computed
    TWITCH_CHANNELS: list[str] = [TWITCH_CHANNEL] if TWITCH_CHANNEL else []

    @classmethod
    def validate(cls) -> list[str]:
        """Проверяет конфигурацию и возвращает список ошибок."""
        errors = []
        if not cls.TWITCH_BOT_NICK:
            errors.append("TWITCH_BOT_NICK не указан")
        if not cls.TWITCH_OAUTH_TOKEN:
            errors.append("TWITCH_OAUTH_TOKEN не указан")
        if not cls.TWITCH_CLIENT_ID:
            errors.append("TWITCH_CLIENT_ID не указан")
        if not cls.TWITCH_CHANNEL:
            errors.append("TWITCH_CHANNEL не указан")
        if not cls.TWITCH_CHANNEL_ID:
            errors.append("TWITCH_CHANNEL_ID не указан")
        if not cls.TWITCH_REWARD_ID:
            errors.append("TWITCH_REWARD_ID не указан")
        return errors

    @classmethod
    def ensure_temp_dir(cls) -> None:
        """Создаёт временную директорию, если не существует (для yt-dlp cache и т.д.)."""
        temp = Path(os.getenv("TEMP_DIR", "/tmp/twitch-music-bot"))
        temp.mkdir(parents=True, exist_ok=True)


config = Config()
