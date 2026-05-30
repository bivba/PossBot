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
    TWITCH_CLIENT_ID: str = os.getenv("TWITCH_CLIENT_ID", "")
    TWITCH_CLIENT_SECRET: str = os.getenv("TWITCH_CLIENT_SECRET", "")
    TWITCH_CHANNEL: str = os.getenv("TWITCH_CHANNEL", "")
    TWITCH_CHANNEL_ID: str = os.getenv("TWITCH_CHANNEL_ID", "")
    TWITCH_REWARD_ID: str = os.getenv("TWITCH_REWARD_ID", "")
    TWITCH_REFRESH_TOKEN: str = os.getenv("TWITCH_REFRESH_TOKEN", "")
    TWITCH_BOT_ID: str = os.getenv("TWITCH_BOT_ID", "")

    # OBS
    OBS_HOST: str = os.getenv("OBS_HOST", "localhost")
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
