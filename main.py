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
from ai_agent import AIAgent
from donation_alerts import DonationAlertsListener
from donation_responses import DonationCoordinator
from tts_provider import DonationTTS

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
    http_task = asyncio.create_task(serve_overlay_http(overlay_server.donation_delivery))

    # 5. Запускаем плеер
    await music_player.start()
    logger.info("✅ Music Player запущен")

    # 5.5. AI агент (общий для GUI и Twitch-бота)
    ai_agent = AIAgent(provider='NanoGPT')
    logger.info(
        "✅ AI Agent инициализирован (%s)",
        "активен" if ai_agent.available() else "выключен — нет OPENROUTER_API_KEY",
    )

    # Событие завершения (создаём заранее, чтобы GUI мог его триггерить при закрытии окна)
    loop = asyncio.get_event_loop()
    shutdown_event = asyncio.Event()

    def request_shutdown() -> None:
        """Потокобезопасно просим основной цикл завершиться (из GUI потока)."""
        loop.call_soon_threadsafe(shutdown_event.set)

    # 6. GUI
    gui = MusicBotGUI(
        queue_manager, music_player, loop,
        on_shutdown=request_shutdown,
        ai_agent=ai_agent,
    )
    gui.set_obs_status(obs_connected)
    gui.start_in_thread()  # GUI работает в отдельном потоке
    logger.info("✅ GUI запущен")

    # 7. Twitch бот
    bot = TwitchMusicBot(
        queue_manager=queue_manager,
        music_player=music_player,
        obs_controller=obs_controller,
        ai_agent=ai_agent,
    )
    logger.info("✅ Twitch Bot инициализирован (bot_id=%s, prefix=!)", config.TWITCH_CHANNEL_ID)

    # Prepare replies immediately; OBS delivery owns timing and playback order.
    donation_responses = DonationCoordinator(
        ai_agent,
        DonationTTS(config.DA_TTS_ENABLED, config.DA_TTS_VOICE, config.DA_TTS_DEVICE),
        overlay_server.donation_delivery,
        delay=config.DA_RESPONSE_DELAY,
        text_duration=config.DA_OVERLAY_DURATION,
    )
    donation_responses.start()

    async def on_donation(d: dict) -> None:
        donation_responses.submit(d)

    donations = DonationAlertsListener(on_donation)
    donations.start()
    if donations.available():
        logger.info("✅ DonationAlerts listener запущен (минимальная задержка показа: %s сек)", config.DA_RESPONSE_DELAY)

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
    logger.info("📌 Для OBS добавьте Browser Source: http://127.0.0.1:%d", config.OVERLAY_HTTP_PORT)
    logger.info("   (используйте 127.0.0.1, а не localhost — на Windows localhost может уходить в нерабочий IPv6)")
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
        """Периодически обновляет статусы overlay, OBS и AI в GUI (отражает (пере)подключения)."""
        while True:
            await asyncio.sleep(3)
            gui.set_overlay_status(len(overlay_server._clients) > 0)
            gui.set_obs_status(obs_controller._connected)
            gui.set_ai_status(ai_agent.is_working())

    asyncio.create_task(update_live_statuses())

    try:
        await shutdown_event.wait()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt получен")

    # --- Корректное завершение ---

    logger.info("Завершение работы...")

    await bot.stop_autonomous_loop()
    await music_player.stop()
    await obs_controller.disconnect()
    await donations.stop()
    await donation_responses.stop()
    await overlay_server.stop()
    http_task.cancel()
    await asyncio.gather(http_task, return_exceptions=True)

    # Агент-хранитель переносит события сессии в вики (если стрим не оффлайнился раньше)
    try:
        logger.info("AI: обновление вики канала по логу сессии...")
        await asyncio.wait_for(ai_agent.update_wiki("закрытие приложения"), timeout=180)
    except asyncio.TimeoutError:
        logger.warning("AI: обновление вики не уложилось в 180 сек — прервано")
    except Exception:
        logger.exception("AI: ошибка обновления вики при завершении")

    await ai_agent.stop()  # останавливает суммаризацию и сохраняет ai_memory.json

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
