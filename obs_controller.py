"""
Контроллер OBS через WebSocket
Управляет сценами — автоматически переключает на Music при воспроизведении
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from config import config

logger = logging.getLogger("music-bot.obs")


class OBSController:
    """Управление OBS через obs-websocket-py (протокол v5, OBS 28+)."""

    def __init__(self) -> None:
        self._ws = None
        self._connected = False
        self._reconnect_task: asyncio.Task | None = None
        self._previous_scene: str | None = None

    async def connect(self) -> None:
        """Подключается к OBS WebSocket."""
        try:
            from obswebsocketpy import obsws

            self._ws = obsws(
                host=config.OBS_HOST,
                port=config.OBS_PORT,
                password=config.OBS_PASSWORD,
            )
            self._ws.connect()
            self._connected = True
            logger.info(
                "Подключено к OBS WebSocket: %s:%d",
                config.OBS_HOST,
                config.OBS_PORT,
            )
        except ImportError:
            logger.warning(
                "obs-websocket-py не установлен. Управление OBS недоступно. "
                "Установите: pip install obs-websocket-py"
            )
            self._connected = False
        except Exception:
            logger.exception("Не удалось подключиться к OBS WebSocket")
            self._connected = False
            self._reconnect_task = asyncio.create_task(self._reconnect_loop())

    async def disconnect(self) -> None:
        """Отключается от OBS WebSocket."""
        if self._reconnect_task and not self._reconnect_task.done():
            self._reconnect_task.cancel()
        if self._ws and self._connected:
            try:
                self._ws.disconnect()
            except Exception:
                pass
            self._connected = False
            logger.info("Отключено от OBS WebSocket")

    async def _reconnect_loop(self) -> None:
        """Периодически пытается переподключиться к OBS."""
        while True:
            await asyncio.sleep(10)
            if self._connected:
                continue
            try:
                if self._ws:
                    self._ws.connect()
                    self._connected = True
                    logger.info("Переподключено к OBS WebSocket")
            except Exception:
                logger.debug("Переподключение к OBS не удалось")

    def _call(self, request_type: str, **kwargs) -> Any:
        """Вызывает OBS WebSocket запрос."""
        if not self._ws or not self._connected:
            return None
        try:
            result = self._ws.call(self._ws.request(request_type, kwargs))
            return result
        except Exception:
            logger.debug("OBS запрос failed: %s", request_type)
            self._connected = False
            return None

    # --- Управление сценами ---

    async def get_current_scene(self) -> str | None:
        """Возвращает имя текущей сцены."""
        result = self._call("GetCurrentProgramScene")
        if result and hasattr(result, "data"):
            return result.data.get("currentProgramSceneName")
        return None

    async def switch_to_music_scene(self) -> bool:
        """Переключает OBS на музыкальную сцену, сохраняя предыдущую."""
        current = await self.get_current_scene()
        if current and current != config.OBS_MUSIC_SCENE:
            self._previous_scene = current

        result = self._call("SetCurrentProgramScene", sceneName=config.OBS_MUSIC_SCENE)
        if result is not None:
            logger.info("Переключено на сцену: %s", config.OBS_MUSIC_SCENE)
            return True
        return False

    async def restore_previous_scene(self) -> bool:
        """Восстанавливает предыдущую сцену."""
        if not self._previous_scene:
            return False

        result = self._call(
            "SetCurrentProgramScene", sceneName=self._previous_scene
        )
        if result is not None:
            logger.info("Восстановлена сцена: %s", self._previous_scene)
            self._previous_scene = None
            return True
        return False

    # --- Высокоуровневые callback ---

    async def on_track_start(self, track: Any) -> None:
        """Вызывается при начале воспроизведения — переключает на Music сцену."""
        await self.switch_to_music_scene()

    async def on_track_end(self, track: Any) -> None:
        """Вызывается при окончании трека — можно вернуть предыдущую сцену."""
        # Раскомментируйте, если хотите автоматически возвращать предыдущую сцену:
        # await self.restore_previous_scene()
        pass
