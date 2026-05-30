"""
Менеджер очереди треков
Управляет порядком воспроизведения, добавлением и удалением треков
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Coroutine, Any
from collections import deque

from config import config

logger = logging.getLogger("music-bot.queue")


@dataclass
class Track:
    """Модель музыкального трека."""

    title: str
    url: str
    requester: str
    duration: int = 0  # в секундах
    thumbnail: str = ""
    artist: str = ""
    video_id: str = ""  # YouTube video ID
    id: int = field(default_factory=lambda: id(object()))

    @property
    def display_name(self) -> str:
        """Отображаемое название трека."""
        if self.artist:
            return f"{self.artist} — {self.title}"
        return self.title

    @property
    def duration_str(self) -> str:
        """Длительность в формате MM:SS."""
        if self.duration <= 0:
            return "??:??"
        minutes, seconds = divmod(self.duration, 60)
        return f"{minutes:02d}:{seconds:02d}"

    def to_dict(self) -> dict:
        """Сериализация в словарь для отправки через WebSocket."""
        return {
            "title": self.title,
            "artist": self.artist,
            "display_name": self.display_name,
            "url": self.url,
            "video_id": self.video_id,
            "requester": self.requester,
            "duration": self.duration,
            "duration_str": self.duration_str,
            "thumbnail": self.thumbnail,
        }


class QueueManager:
    """Управляет очередью воспроизведения музыки."""

    def __init__(self) -> None:
        self._queue: deque[Track] = deque()
        self._current: Track | None = None
        self._is_playing: bool = False
        self._lock = asyncio.Lock()

        # Callbacks — вызываются при изменении состояния
        self._on_track_start: list[Callable[[Track], Coroutine[Any, Any, None]]] = []
        self._on_track_end: list[Callable[[Track], Coroutine[Any, Any, None]]] = []
        self._on_queue_update: list[Callable[[], Coroutine[Any, Any, None]]] = []

    def on_track_start(self, callback: Callable[[Track], Coroutine[Any, Any, None]]) -> None:
        """Регистрирует callback при начале воспроизведения трека."""
        self._on_track_start.append(callback)

    def on_track_end(self, callback: Callable[[Track], Coroutine[Any, Any, None]]) -> None:
        """Регистрирует callback при окончании воспроизведения трека."""
        self._on_track_end.append(callback)

    def on_queue_update(self, callback: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """Регистрирует callback при изменении очереди."""
        self._on_queue_update.append(callback)

    @property
    def current(self) -> Track | None:
        """Текущий играющий трек."""
        return self._current

    @property
    def is_playing(self) -> bool:
        """Играет ли сейчас музыка."""
        return self._is_playing

    @property
    def queue(self) -> list[Track]:
        """Список треков в очереди."""
        return list(self._queue)

    @property
    def queue_length(self) -> int:
        """Количество треков в очереди."""
        return len(self._queue)

    async def add_track(self, track: Track) -> str:
        """
        Добавляет трек в очередь.
        Возвращает сообщение о результате.
        """
        async with self._lock:
            if len(self._queue) >= config.MAX_QUEUE_SIZE:
                return f"❌ Очередь полная (макс. {config.MAX_QUEUE_SIZE} треков)"

            if track.duration > config.MAX_SONG_DURATION and config.MAX_SONG_DURATION > 0:
                return (
                    f"❌ Трек слишком длинный ({track.duration_str}). "
                    f"Максимум — {config.MAX_SONG_DURATION // 60}:{config.MAX_SONG_DURATION % 60:02d}"
                )

            self._queue.append(track)
            position = len(self._queue)
            logger.info(
                "Добавлен трек: %s (от %s, позиция %d)",
                track.display_name,
                track.requester,
                position,
            )

            await self._notify_queue_update()

            return f"🎵 {track.display_name} добавлен в очередь (позиция {position})"

    async def add_track_front(self, track: Track) -> str:
        """Добавляет трек в начало очереди (приоритет)."""
        async with self._lock:
            if len(self._queue) >= config.MAX_QUEUE_SIZE:
                return f"❌ Очередь полная (макс. {config.MAX_QUEUE_SIZE} треков)"

            if track.duration > config.MAX_SONG_DURATION and config.MAX_SONG_DURATION > 0:
                return (
                    f"❌ Трек слишком длинный ({track.duration_str}). "
                    f"Максимум — {config.MAX_SONG_DURATION // 60}:{config.MAX_SONG_DURATION % 60:02d}"
                )

            self._queue.appendleft(track)
            logger.info(
                "Добавлен приоритетный трек: %s (от %s)",
                track.display_name,
                track.requester,
            )

            await self._notify_queue_update()

            return f"🎵 {track.display_name} добавлен в начало очереди"

    async def skip(self) -> str:
        """Пропускает текущий трек."""
        async with self._lock:
            if not self._current:
                return "❌ Сейчас ничего не играет"

            old_track = self._current
            self._is_playing = False
            self._current = None

            logger.info("Пропущен трек: %s", old_track.display_name)
            await self._notify_track_end(old_track)

            return f"⏭️ Пропущено: {old_track.display_name}"

    async def next_track(self) -> Track | None:
        """Возвращает следующий трек из очереди и начинает воспроизведение."""
        async with self._lock:
            if self._current:
                old_track = self._current
                self._current = None
                self._is_playing = False
                await self._notify_track_end(old_track)

            if not self._queue:
                return None

            track = self._queue.popleft()
            self._current = track
            self._is_playing = True

            logger.info("Начинаю воспроизведение: %s", track.display_name)
            await self._notify_track_start(track)
            await self._notify_queue_update()

            return track

    async def remove_track(self, position: int) -> str:
        """Удаляет трек из очереди по позиции (начиная с 1)."""
        async with self._lock:
            if position < 1 or position > len(self._queue):
                return f"❌ Неверная позиция. Очередь содержит {len(self._queue)} треков"

            # Преобразуем deque в список для удаления по индексу
            queue_list = list(self._queue)
            removed = queue_list.pop(position - 1)
            self._queue = deque(queue_list)

            logger.info("Удалён трек: %s (позиция %d)", removed.display_name, position)
            await self._notify_queue_update()

            return f"🗑️ Удалено: {removed.display_name} (позиция {position})"

    async def clear_queue(self) -> str:
        """Очищает очередь."""
        async with self._lock:
            count = len(self._queue)
            self._queue.clear()

            logger.info("Очередь очищена (%d треков удалено)", count)
            await self._notify_queue_update()

            return f"🗑️ Очередь очищена ({count} треков удалено)"

    async def set_current_playing(self, track: Track | None) -> None:
        """Устанавливает текущий играющий трек (вызывается плеером)."""
        self._current = track
        self._is_playing = track is not None

    async def mark_current_ended(self) -> None:
        """Отмечает, что текущий трек закончился."""
        if self._current:
            old = self._current
            self._current = None
            self._is_playing = False
            await self._notify_track_end(old)

    def find_track_position(self, query: str, video_id: str = "") -> int:
        """
        Ищет трек в очереди по названию, URL или video_id.
        Возвращает позицию (начиная с 1) или 0 если не найден.
        """
        query_lower = query.lower().strip()

        for i, track in enumerate(self._queue):
            # По video_id (самый точный способ)
            if video_id and track.video_id == video_id:
                return i + 1
            # По URL
            if query_lower in track.url.lower():
                return i + 1
            # По названию (частичное совпадение)
            if query_lower in track.title.lower() or query_lower in track.display_name.lower():
                return i + 1
            # По video_id в URL (если query — это ссылка YouTube)
            if track.video_id and track.video_id in query:
                return i + 1

        return 0

    def get_queue_text(self, max_items: int = 5) -> str:
        """Возвращает текстовое представление очереди для чата."""
        if not self._queue:
            return "📋 Очередь пуста"

        lines = [f"📋 Очередь ({len(self._queue)} треков):"]
        # for i, track in enumerate(list(self._queue)[:max_items], 1):
        #     lines.append(f"  {i}. {track.display_name} [{track.duration_str}] — @{track.requester}")
        #
        # if len(self._queue) > max_items:
        #     lines.append(f"  ... и ещё {len(self._queue) - max_items} треков")

        return "\n".join(lines)

    def get_now_playing_text(self) -> str:
        """Возвращает текст текущего трека для чата."""
        if not self._current:
            return "Сейчас ничего не играет  🔇 "
        track = self._current
        return f"sanniDance Сейчас играет: {track.display_name} [{track.duration_str}] — заказ от @{track.requester}"

    def get_state_dict(self) -> dict:
        """Возвращает полное состояние для overlay."""
        return {
            "current": self._current.to_dict() if self._current else None,
            "is_playing": self._is_playing,
            "queue": [t.to_dict() for t in list(self._queue)[:10]],
            "queue_length": len(self._queue),
        }

    # --- Внутренние методы для уведомлений ---

    async def _notify_track_start(self, track: Track) -> None:
        for callback in self._on_track_start:
            try:
                await callback(track)
            except Exception:
                logger.exception("Ошибка в callback on_track_start")

    async def _notify_track_end(self, track: Track) -> None:
        for callback in self._on_track_end:
            try:
                await callback(track)
            except Exception:
                logger.exception("Ошибка в callback on_track_end")

    async def _notify_queue_update(self) -> None:
        for callback in self._on_queue_update:
            try:
                await callback()
            except Exception:
                logger.exception("Ошибка в callback on_queue_update")
