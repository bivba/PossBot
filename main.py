"""
Twitch Music Bot — Main Entry Point
Оркестрирует все компоненты: Twitch бот, YouTube embed плеер, OBS, overlay, GUI
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
import threading

from config import config
from queue_manager import QueueManager
from music_player import MusicPlayer
from obs_controller import OBSController
from overlay_server import OverlayServer, serve_overlay_http
from twitch_bot import TwitchMusicBot
from gui import MusicBotGUI

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("music-bot")


async def main() -> None:
    """Главная функция — запуск и координация всех компонентов."""

    print(r"""
    ╔══════════════════════════════════════════════╗
    ║       🎵 Twitch Music Bot v2.1 🎵           ║
    ║   Channel Points → YouTube → OBS Overlay    ║
    ║   + GUI + !when command                      ║
    ╚══════════════════════════════════════════════╝
    """)

    # Валидация конфигурации
    errors = config.validate()
    if errors:
        logger.error("Ошибки конфигурации:")
        for err in errors:
            logger.error("  ❌ %s", err)
        logger.error("")
        logger.error("Заполните .env файл по шаблону .env.example")
        sys.exit(1)

    logger.info("Конфигурация загружена. Канал: %s", config.TWITCH_CHANNEL)
    config.ensure_temp_dir()

    # --- Инициализация компонентов ---

    # 1. Менеджер очереди
    queue_manager = QueueManager()
    logger.info("✅ Queue Manager инициализирован")

    # 2. Музыкальный плеер (YouTube embed — без скачивания)
    music_player = MusicPlayer(queue_manager)
    logger.info("✅ Music Player инициализирован (YouTube embed режим)")

    # 3. OBS контроллер (опционально — для переключения сцен)
    obs_controller = OBSController()
    await obs_controller.connect()
    obs_connected = obs_controller._connected
    if obs_connected:
        logger.info("✅ OBS Controller подключён")
        if config.OBS_AUTO_SWITCH_SCENE:
            queue_manager.on_track_start(obs_controller.on_track_start)
            queue_manager.on_track_end(obs_controller.on_track_end)
            logger.info("🎬 Автопереключение сцены OBS включено (сцена: %s)", config.OBS_MUSIC_SCENE)
        else:
            logger.info("🎬 Автопереключение сцены OBS выключено (OBS_AUTO_SWITCH_SCENE=false)")
    else:
        logger.warning("⚠️  OBS Controller не подключён — работаем без OBS")

    # 4. Overlay сервер (WebSocket + HTTP)
    overlay_server = OverlayServer(queue_manager, music_player)
    await overlay_server.start()
    logger.info(
        "✅ Overlay Server запущен (WS: %d, HTTP: %d)",
        config.OVERLAY_WS_PORT,
        config.OVERLAY_HTTP_PORT,
    )

    # Запускаем HTTP сервер в фоне
    asyncio.create_task(serve_overlay_http())

    # 5. Запускаем плеер
    await music_player.start()
    logger.info("✅ Music Player запущен")

    # Событие завершения (создаём заранее, чтобы GUI мог его триггерить при закрытии окна)
    loop = asyncio.get_event_loop()
    shutdown_event = asyncio.Event()

    def request_shutdown() -> None:
        """Потокобезопасно просим основной цикл завершиться (из GUI потока)."""
        loop.call_soon_threadsafe(shutdown_event.set)

    # 6. GUI
    gui = MusicBotGUI(queue_manager, music_player, loop, on_shutdown=request_shutdown)
    gui.set_obs_status(obs_connected)
    gui.start_in_thread()  # GUI работает в отдельном потоке
    logger.info("✅ GUI запущен")

    # 7. Twitch бот
    bot = TwitchMusicBot(
        queue_manager=queue_manager,
        music_player=music_player,
        obs_controller=obs_controller,
    )
    logger.info("✅ Twitch Bot инициализирован (bot_id=%s, prefix=!)", config.TWITCH_CHANNEL_ID)

    # --- Обработка завершения ---

    def signal_handler(sig, frame) -> None:
        logger.info("Получен сигнал завершения: %s", sig)
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, signal_handler, sig, None)
        except NotImplementedError:
            pass

    # --- Запуск ---

    logger.info("")
    logger.info("🚀 Запуск бота...")
    logger.info("")
    logger.info("📌 Для OBS добавьте Browser Source: http://localhost:%d", config.OVERLAY_HTTP_PORT)
    logger.info("   (Это страница с YouTube плеером — видео воспроизводится прямо в OBS)")
    logger.info("")

    bot_task = asyncio.create_task(
        bot.start(token=config.TWITCH_OAUTH_TOKEN or None)
    )

    # Обновляем статус GUI когда бот подключится
    async def wait_and_update_gui() -> None:
        """Ждёт подключения бота и обновляет GUI."""
        await bot.wait_until_ready()
        gui.set_twitch_status(True)
        logger.info("GUI: Twitch статус обновлён")

    gui_update_task = asyncio.create_task(wait_and_update_gui())

    # Периодически обновляем статусы overlay и OBS в GUI
    async def update_live_statuses() -> None:
        """Периодически обновляет статусы overlay и OBS в GUI (отражает (пере)подключения)."""
        while True:
            await asyncio.sleep(3)
            gui.set_overlay_status(len(overlay_server._clients) > 0)
            gui.set_obs_status(obs_controller._connected)

    asyncio.create_task(update_live_statuses())

    try:
        await shutdown_event.wait()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt получен")

    # --- Корректное завершение ---

    logger.info("Завершение работы...")

    await music_player.stop()
    await obs_controller.disconnect()
    await overlay_server.stop()

    bot_task.cancel()
    gui_update_task.cancel()
    try:
        await bot_task
    except (asyncio.CancelledError, Exception):
        pass

    logger.info("Бот остановлен. До встречи! 🎵")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Пока!")
