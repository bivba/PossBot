"""
WebSocket + HTTP сервер для OBS overlay
- WebSocket: рассылает команды play/skip/pause/stop + состояние очереди
- HTTP: раздаёт overlay страницы (player.html — видео, index.html — now playing)
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from uuid import uuid4
from typing import TYPE_CHECKING

import websockets

from config import config
from donation_responses import DonationDelivery

if TYPE_CHECKING:
    from queue_manager import QueueManager
    from music_player import MusicPlayer

logger = logging.getLogger("music-bot.overlay")

OVERLAY_DIR = Path(__file__).parent / "overlay"


class OverlayServer:
    """WebSocket сервер для управления OBS overlay (YouTube плеер + now playing)."""

    def __init__(self, queue_manager: QueueManager, music_player: MusicPlayer | None = None) -> None:
        self._queue = queue_manager
        self._player = music_player
        self._clients: set = set()
        self._server = None
        self.donation_delivery = DonationDelivery()

        # Передаём ссылку на клиентов в плеер
        if self._player:
            self._player.set_ws_clients(self._clients)

    async def start(self) -> None:
        """Запускает WebSocket сервер."""
        self._server = await websockets.serve(
            self._handler,
            "0.0.0.0",
            config.OVERLAY_WS_PORT,
        )
        logger.info(
            "Overlay WebSocket сервер запущен на порту %d",
            config.OVERLAY_WS_PORT,
        )

        # Регистрируем callback для обновлений очереди
        self._queue.on_queue_update(self._broadcast_state)
        self._queue.on_track_start(self._on_track_start)
        self._queue.on_track_end(self._on_track_end)

    async def stop(self) -> None:
        """Останавливает сервер."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        logger.info("Overlay сервер остановлен")

    async def _handler(self, websocket) -> None:
        """Обрабатывает подключение клиента (OBS Browser Source)."""
        self._clients.add(websocket)
        logger.info("Overlay клиент подключён. Всего: %d", len(self._clients))

        # Отправляем текущее состояние при подключении
        try:
            state = self._queue.get_state_dict()
            await websocket.send(json.dumps({"type": "state", "data": state}))

            # Если сейчас что-то играет — отправляем команду play
            current = self._queue.current
            if current and self._queue.is_playing:
                from music_player import MusicPlayer
                video_id = current.video_id or MusicPlayer._extract_video_id(current.url)
                if video_id:
                    await websocket.send(json.dumps({
                        "type": "play",
                        "video_id": video_id,
                        "track": current.to_dict(),
                        "volume": self._player.volume if self._player else 80,
                    }))

        except Exception:
            pass

        try:
            async for message in websocket:
                try:
                    data = json.loads(message)
                    if not isinstance(data, dict):
                        continue
                    if data.get("type") == "donation_register":
                        self.donation_delivery.register(websocket, data)
                        continue
                    if data.get("type") == "donation_status":
                        self.donation_delivery.update_status(websocket, data)
                        continue
                    if data.get("type") in {"donation_started", "donation_finished", "donation_failed"}:
                        self.donation_delivery.acknowledge(websocket, data)
                        continue
                    # Перенаправляем сообщения от overlay к плееру
                    if self._player:
                        await self._player.handle_overlay_message(data)
                except json.JSONDecodeError:
                    pass
        except websockets.ConnectionClosed:
            pass
        finally:
            self.donation_delivery.disconnect(websocket)
            self._clients.discard(websocket)
            logger.info("Overlay клиент отключён. Всего: %d", len(self._clients))

    # --- Broadcast методы ---

    async def show_donation_response(
        self,
        username: str,
        amount: str | int | float,
        currency: str,
        reply: str,
        *,
        response_id: str | None = None,
        audio_url: str | None = None,
        audio_duration_ms: int = 0,
    ) -> None:
        """Deliver a reply to the selected donation source and await completion."""
        await self.donation_delivery.deliver({
                "response_id": response_id or uuid4().hex,
                "audio_url": audio_url,
                "audio_duration_ms": audio_duration_ms,
                "username": str(username),
                "amount": str(amount),
                "currency": str(currency),
                "reply": str(reply),
                "duration_ms": max(3000, config.DA_OVERLAY_DURATION * 1000),
        })


    async def _broadcast(self, message: dict) -> None:
        """Рассылает сообщение всем подключённым overlay клиентам."""
        if not self._clients:
            return

        text = json.dumps(message)
        disconnected = set()
        for client in self._clients:
            try:
                await client.send(text)
            except Exception:
                disconnected.add(client)

        self._clients -= disconnected

    async def _broadcast_state(self) -> None:
        """Рассылает текущее состояние очереди."""
        state = self._queue.get_state_dict()
        await self._broadcast({"type": "state", "data": state})

    async def _on_track_start(self, track) -> None:
        """Callback при начале трека — отправляет команду play в overlay."""
        from music_player import MusicPlayer
        video_id = track.video_id or MusicPlayer._extract_video_id(track.url)
        if video_id:
            await self._broadcast({
                "type": "play",
                "video_id": video_id,
                "track": track.to_dict(),
                "volume": self._player.volume if self._player else 80,
            })

    async def _on_track_end(self, track) -> None:
        """Callback при окончании трека."""
        await self._broadcast({"type": "track_end", "data": track.to_dict()})


def create_overlay_app(delivery: DonationDelivery | None = None):
    """
    HTTP сервер для раздачи overlay файлов.
    Маршруты:
      /           — player.html (YouTube видео плеер — основная страница для OBS)
      /nowplaying — index.html (только now playing бар, без видео)
      /ws-config  — конфигурация WebSocket
    """
    from aiohttp import web

    async def handle_audio(request):
        response_id = request.match_info["response_id"]
        path = delivery.audio_files.get(response_id) if delivery else None
        if path is None or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "no-store"})

    async def handle_preview_audio(request):
        path = OVERLAY_DIR.parent / "gen_voices" / "neco_gen.wav"
        if not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def handle_player(request: web.Request) -> web.Response:
        """Отдаёт страницу с YouTube плеером (для OBS Browser Source — сцена Music)."""
        try:
            content = (OVERLAY_DIR / "player.html").read_text("utf-8")
            return web.Response(text=content, content_type="text/html")
        except FileNotFoundError:
            return web.Response(text="player.html not found", status=404)

    async def handle_nowplaying(request: web.Request) -> web.Response:
        """Отдаёт страницу с now playing баром (для другого Browser Source)."""
        try:
            content = (OVERLAY_DIR / "index.html").read_text("utf-8")
            return web.Response(text=content, content_type="text/html")
        except FileNotFoundError:
            return web.Response(text="index.html not found", status=404)

    async def handle_ws_config(request: web.Request) -> web.Response:
        """Возвращает конфигурацию WebSocket для overlay."""
        return web.Response(
            text=json.dumps({"ws_port": config.OVERLAY_WS_PORT}),
            content_type="application/json",
        )

    async def handle_donation(request: web.Request) -> web.Response:
        """Serve the transparent AI donation response scene for OBS."""
        try:
            content = (OVERLAY_DIR / "donation_scene.html").read_text("utf-8")
            return web.Response(
                text=content,
                content_type="text/html",
                headers={"Cache-Control": "no-store"},
            )
        except FileNotFoundError:
            return web.Response(text="donation.html not found", status=404)

    async def handle_donation_css(request: web.Request) -> web.FileResponse:
        return web.FileResponse(OVERLAY_DIR / "donation.css")

    async def handle_donation_js(request: web.Request) -> web.FileResponse:
        return web.FileResponse(
            OVERLAY_DIR / "donation_scene.js",
            headers={"Cache-Control": "no-store"},
        )


    app = web.Application()
    app.router.add_get("/", handle_player)
    app.router.add_get("/nowplaying", handle_nowplaying)
    app.router.add_get("/ws-config", handle_ws_config)
    app.router.add_get("/donation-preview.wav", handle_preview_audio)
    app.router.add_get("/donation-audio/{response_id:[0-9a-f]{32}}.wav", handle_audio)

    app.router.add_get("/donation", handle_donation)
    app.router.add_get("/donation.css", handle_donation_css)
    app.router.add_get("/donation.js", handle_donation_js)
    app.router.add_get("/donation_scene.js", handle_donation_js)
    app.router.add_static("/assets/", OVERLAY_DIR / "assets")
    return app


async def serve_overlay_http(delivery: DonationDelivery | None = None) -> None:
    from aiohttp import web

    app = create_overlay_app(delivery)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", config.OVERLAY_HTTP_PORT)
    await site.start()
    logger.info(
        "Overlay HTTP сервер запущен на порту %d",
        config.OVERLAY_HTTP_PORT,
    )
    try:
        await asyncio.Future()
    finally:
        await runner.cleanup()
