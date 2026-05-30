"""
Музыкальный плеер — YouTube embed через OBS Browser Source
НЕ скачивает файлы. Отправляет YouTube URL в overlay через WebSocket.
Оверлей (HTML5 + YouTube IFrame API) воспроизводит видео прямо в OBS.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import TYPE_CHECKING, Any

from config import config
from queue_manager import Track

if TYPE_CHECKING:
    from queue_manager import QueueManager

logger = logging.getLogger("music-bot.player")


class MusicPlayer:
    """Плеер, управляющий воспроизведением YouTube видео через overlay в OBS."""

    def __init__(self, queue_manager: QueueManager) -> None:
        self._queue = queue_manager
        self._volume: int = config.DEFAULT_VOLUME
        self._paused: bool = False
        self._stop_flag: bool = False
        self._player_task: asyncio.Task | None = None

        self._ws_clients: set | None = None

        # СВЕТОФОР: заставляет цикл ждать окончания трека
        self._track_ended_event = asyncio.Event()

    @property
    def volume(self) -> int:
        return self._volume

    @property
    def is_paused(self) -> bool:
        return self._paused

    def set_ws_clients(self, clients: set) -> None:
        self._ws_clients = clients

    async def start(self) -> None:
        logger.info("Плеер запущен (режим YouTube embed)")
        self._player_task = asyncio.create_task(self._play_loop())

    async def stop(self) -> None:
        self._stop_flag = True
        self._track_ended_event.set() # Будим цикл, чтобы он мог завершиться
        await self._send_to_overlay({"type": "stop"})
        if self._player_task and not self._player_task.done():
            self._player_task.cancel()
            try:
                await self._player_task
            except asyncio.CancelledError:
                pass
        logger.info("Плеер остановлен")

    async def skip(self) -> str:
        if not self._queue.is_playing:
            return "❌ Сейчас ничего не играет"

        self._paused = False
        await self._send_to_overlay({"type": "skip"})
        res = await self._queue.skip()

        # Даем зеленый свет _play_loop, чтобы он взял следующий трек
        self._track_ended_event.set()
        return res

    async def pause(self) -> str:
        if not self._queue.is_playing:
            return "❌ Сейчас ничего не играет"

        self._paused = not self._paused
        if self._paused:
            await self._send_to_overlay({"type": "pause"})
            return "⏸️ Пауза"
        else:
            await self._send_to_overlay({"type": "resume"})
            return "▶️ Продолжение воспроизведения"

    async def set_volume(self, volume: int) -> str:
        self._volume = max(0, min(100, volume))
        await self._send_to_overlay({"type": "volume", "value": self._volume})
        return f"🔊 Громкость: {self._volume}%"

    # --- Основной цикл воспроизведения ---

    async def _play_loop(self) -> None:
        while not self._stop_flag:
            try:
                track = await self._queue.next_track()
                if track is None:
                    await asyncio.sleep(1)
                    continue

                video_id = self._extract_video_id(track.url)
                if not video_id:
                    logger.error("Не удалось извлечь YouTube video ID из: %s", track.url)
                    await self._queue.mark_current_ended()
                    continue

                logger.info("Отправляю в overlay: %s (ID: %s)", track.display_name, video_id)

                # Включаем красный свет (сбрасываем флаг ожидания)
                self._track_ended_event.clear()

                await self._send_to_overlay({
                    "type": "play",
                    "video_id": video_id,
                    "track": track.to_dict(),
                    "volume": self._volume,
                })

                # ЖДЕМ: Цикл замирает здесь, пока оверлей не скажет "видео кончилось"
                await self._track_ended_event.wait()

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Ошибка в цикле воспроизведения")
                await asyncio.sleep(2)

    # --- Обработка событий от overlay ---

    async def handle_overlay_message(self, data: dict) -> None:
        msg_type = data.get("type")

        if msg_type == "video_ended":
            logger.info("Видео в overlay закончилось")
            try:
                # Если в этой функции есть ошибка, бот зависал. Теперь не будет!
                await self._queue.mark_current_ended()
            except Exception as e:
                logger.exception("❌ Ошибка при попытке завершить трек в QueueManager: %s", e)
            finally:
                # БРОНЯ: Что бы ни случилось, даем зеленый свет для следующего трека
                self._track_ended_event.set()

        elif msg_type == "video_error":
            logger.error("Ошибка воспроизведения в overlay: %s", data.get("error", "unknown"))
            try:
                await self._queue.mark_current_ended()
            except Exception:
                pass
            finally:
                # Пропускаем сломанный трек и идем дальше
                self._track_ended_event.set()

        elif msg_type == "player_ready":
            logger.info("YouTube player в overlay готов")

            # ЗАЩИТА ОТ ЗАВИСАНИЯ: Если OBS обновил страницу (F5) во время трека,
            # бот останется вечно ждать окончания песни. Сбрасываем это ожидание!
            if not self._track_ended_event.is_set():
                logger.warning("⚠️ Оверлей в OBS был перезагружен во время игры! Запускаю следующий трек...")
                try:
                    await self._queue.mark_current_ended()
                except Exception:
                    pass
                self._track_ended_event.set()

    # --- Отправка команд в overlay ---

    async def _send_to_overlay(self, message: dict) -> None:
        if not self._ws_clients:
            logger.warning("Нет подключённых overlay клиентов")
            return

        text = json.dumps(message)
        disconnected = set()
        for client in self._ws_clients:
            try:
                await client.send(text)
            except Exception:
                disconnected.add(client)

        if disconnected and self._ws_clients:
            self._ws_clients -= disconnected

    # --- Утилиты ---

    @staticmethod
    def _extract_video_id(url: str) -> str | None:
        if not url:
            return None
        match = re.search(r"(?:v=|/v/|youtu\.be/|/embed/)([a-zA-Z0-9_-]{11})", url)
        if match:
            return match.group(1)
        match = re.search(r"youtu\.be/([a-zA-Z0-9_-]{11})", url)
        if match:
            return match.group(1)
        if re.match(r"^[a-zA-Z0-9_-]{11}$", url):
            return url
        return None


# --- Утилиты для поиска музыки ---

async def search_youtube(query: str) -> Track | None:
    query = query.strip()

    # Проверяем, является ли запрос ссылкой
    if query.startswith("http://") or query.startswith("https://"):
        # Если это прямая ссылка, yt-dlp должен получить её без приставки
        target = query
    else:
        # Если это текст, ищем первое видео на YouTube
        target = f"ytsearch1:{query}"

    cmd = [
        "yt-dlp",
        "--format", "bestaudio/best",
        "--dump-json",
        "--no-playlist",  # Игнорируем плейлисты, берем только одно видео
        "--no-warnings",
        "--quiet",
        target,  # Передаем правильную цель
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)

        if proc.returncode != 0:
            logger.error("yt-dlp search error: %s", stderr.decode(errors="replace"))
            return None

        data = json.loads(stdout.decode(errors="replace"))

        duration = data.get("duration", 0) or 0
        title = data.get("title", query)
        artist = data.get("artist") or data.get("uploader", "")
        thumbnail = data.get("thumbnail", "")
        url = data.get("webpage_url") or data.get("url", "")
        video_id = data.get("id", "")

        # Очистка имени автора для YouTube Music
        if artist.endswith(" - Topic"):
            artist = artist[:-8]

        return Track(
            title=title,
            url=url,
            requester="",
            duration=int(duration),
            thumbnail=thumbnail,
            artist=artist,
            video_id=video_id,
        )
    except asyncio.TimeoutError:
        logger.error("Таймаут поиска: %s", query)
        return None
    except Exception:
        logger.exception("Ошибка поиска: %s", query)
        return None

def is_url(text: str) -> bool:
    url_patterns =[
        r"https?://(www\.)?youtube\.com/watch",
        r"https?://youtu\.be/",
        r"https?://(www\.)?soundcloud\.com/",
        r"https?://(open\.)?spotify\.com/",
        r"https?://music\.yandex\.",
        r"https?://(www\.)?vk\.com/audio",
    ]
    return any(re.match(p, text) for p in url_patterns)