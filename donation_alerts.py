"""
DonationAlerts — слушатель донатов в реальном времени через Centrifugo WebSocket

Протокол (https://www.donationalerts.com/apidoc):
  1. GET /api/v1/user/oauth (Bearer) → id пользователя + socket_connection_token
  2. Подключение к wss://centrifugo.donationalerts.com/connection/websocket,
     фрейм {"params": {"token": socket_connection_token}, "id": 1} → client id (UUID)
  3. POST /api/v1/centrifuge/subscribe {"channels": ["$alerts:donation_<id>"], "client": <uuid>}
     (Bearer) → токен подписки на приватный канал
  4. Фрейм {"params": {"channel": ..., "token": ...}, "method": 1, "id": 2}
  5. Донаты приходят как публикации БЕЗ поля id:
     {"result": {"channel": ..., "data": {"seq": N, "data": {username, amount, currency, message, ...}}}}

Токен берётся из DA_ACCESS_TOKEN (.env) или из da_tokens.json (создаётся da_token.ps1).
Требуемые scope: oauth-user-show, oauth-donation-subscribe.
"""

from __future__ import annotations

import asyncio
from uuid import uuid4
import json
import logging
from collections import deque
from pathlib import Path
from typing import Awaitable, Callable

import aiohttp
import websockets

from config import config

logger = logging.getLogger("music-bot.donations")

DA_API = "https://www.donationalerts.com/api/v1"
DA_WSS = "wss://centrifugo.donationalerts.com/connection/websocket"


def _load_access_token() -> str:
    """DA_ACCESS_TOKEN из .env или access_token из da_tokens.json."""
    if config.DA_ACCESS_TOKEN:
        return config.DA_ACCESS_TOKEN
    path = Path(config.DA_TOKENS_FILE)
    if path.exists():
        try:
            # utf-8-sig: PowerShell 5.1 пишет UTF-8 с BOM
            with open(path, "r", encoding="utf-8-sig") as f:
                return str(json.load(f).get("access_token") or "")
        except Exception:
            logger.exception("DonationAlerts: не удалось прочитать %s", path)
    return ""


class DonationAlertsListener:
    """Держит соединение с Centrifugo и вызывает async-callback на каждый донат.

    Callback получает dict: {"username": str, "amount": float, "currency": str, "message": str}
    """

    def __init__(self, on_donation: Callable[[dict], Awaitable[None]]) -> None:
        self._on_donation = on_donation
        self._token = _load_access_token()
        self._task: asyncio.Task | None = None
        self._seen_ids: deque = deque(maxlen=200)  # защита от дублей при реконнектах
        self.connected = False

    def available(self) -> bool:
        return bool(self._token)

    def start(self) -> None:
        if not self.available():
            logger.warning(
                "DonationAlerts: токен не найден (DA_ACCESS_TOKEN / %s) — ответы на донаты выключены",
                config.DA_TOKENS_FILE,
            )
            return
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        self.connected = False

    # ---------- соединение ----------

    async def _run_loop(self) -> None:
        """Вечный цикл с реконнектом и экспоненциальным backoff."""
        backoff = 5
        while True:
            try:
                await self._connect_and_listen()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("DonationAlerts: соединение оборвалось (%s)", e)
            # Если успели подписаться — сбрасываем backoff
            backoff = 5 if self.connected else min(backoff * 2, 60)
            self.connected = False
            logger.info("DonationAlerts: реконнект через %d сек", backoff)
            await asyncio.sleep(backoff)

    async def _connect_and_listen(self) -> None:
        headers = {"Authorization": f"Bearer {self._token}"}
        timeout = aiohttp.ClientTimeout(total=30)
        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
            # 1. Профиль: user id + токен для сокета
            async with session.get(f"{DA_API}/user/oauth") as resp:
                if resp.status == 401:
                    raise RuntimeError(
                        "токен DonationAlerts недействителен (401) — перевыпустите его через da_token.ps1"
                    )
                resp.raise_for_status()
                profile = (await resp.json())["data"]
            user_id = profile["id"]
            socket_token = profile["socket_connection_token"]

            async with websockets.connect(DA_WSS) as ws:
                # 2. Авторизация соединения
                await ws.send(json.dumps({"params": {"token": socket_token}, "id": 1}))
                reply = json.loads(await ws.recv())
                client_id = (reply.get("result") or {}).get("client")
                if not client_id:
                    raise RuntimeError(f"Centrifugo не вернул client id: {reply}")

                # 3. Токен подписки на приватный канал донатов
                channel = f"$alerts:donation_{user_id}"
                async with session.post(
                    f"{DA_API}/centrifuge/subscribe",
                    json={"channels": [channel], "client": client_id},
                ) as resp:
                    resp.raise_for_status()
                    sub = await resp.json()
                sub_token = sub["channels"][0]["token"]

                # 4. Подписываемся
                await ws.send(json.dumps(
                    {"params": {"channel": channel, "token": sub_token}, "method": 1, "id": 2}
                ))

                self.connected = True
                logger.info("✅ DonationAlerts: слушаем донаты (%s)", channel)

                # 5. Публикации (протокольные ping/pong websockets обрабатывает сам)
                async for raw in ws:
                    self._handle_frame(raw)

    # ---------- обработка фреймов ----------

    def _handle_frame(self, raw) -> None:
        try:
            frame = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return
        if not isinstance(frame, dict):
            return
        # Ответы на наши запросы приходят с id (1, 2) — публикации без id
        if frame.get("id") is not None:
            return

        donation = (((frame.get("result") or {}).get("data") or {}).get("data")) or {}
        if not isinstance(donation, dict) or "amount" not in donation:
            return

        don_id = donation.get("id")
        if don_id is not None:
            if don_id in self._seen_ids:
                return
            self._seen_ids.append(don_id)

        username = str(donation.get("username") or donation.get("name") or "").strip() or "Аноним"
        try:
            amount = float(donation.get("amount") or 0)
        except (TypeError, ValueError):
            amount = 0.0
        info = {
            "id": str(don_id) if don_id is not None else uuid4().hex,
            "username": username,
            "amount": amount,
            "currency": str(donation.get("currency") or "RUB"),
            "message": str(donation.get("message") or "").strip(),
        }
        logger.info(
            "💰 Донат: %s — %.2f %s: %s",
            info["username"], info["amount"], info["currency"], info["message"] or "(без текста)",
        )
        asyncio.create_task(self._safe_callback(info))

    async def _safe_callback(self, info: dict) -> None:
        try:
            await self._on_donation(info)
        except Exception:
            logger.exception("DonationAlerts: ошибка обработчика доната")
