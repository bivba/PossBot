"""Ordered donation preparation and acknowledged delivery to one OBS source."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger("music-bot.donation.responses")
AUDIO_DIR = Path(__file__).parent / ".donation_audio"


class DonationDelivery:
    def __init__(self, wait_seconds=300):
        self.clients = []
        self.client_states = {}
        self.available = asyncio.Event()
        self.wait_seconds = wait_seconds
        self.current = None
        self.audio_files: dict[str, Path] = {}

    def register(self, client, data=None):
        if client not in self.clients:
            self.clients.append(client)
        self.update_status(client, data or {})

    def update_status(self, client, data):
        if client not in self.clients:
            return
        self.client_states[client] = {
            "obs": data.get("obs") is True,
            "visible": data.get("visible", True) is True,
            "active": data.get("active"),
        }
        self._update_available()
        logger.info("stage=scene event=status client=%s obs=%s visible=%s active=%s connected=%d eligible=%d",
                    id(client), *self.client_states[client].values(), len(self.clients), len(self._eligible()))

    def _eligible(self):
        # Once OBS is connected, browser tabs must not steal its queued replies.
        obs = [client for client in self.clients if self.client_states[client]["obs"]]
        candidates = [client for client in (obs or self.clients)
                      if self.client_states[client]["visible"]
                      and self.client_states[client]["active"] is not False]
        # Prefer an explicit program-active signal over initial visibility.
        return sorted(candidates, key=lambda client: self.client_states[client]["active"] is not True)

    def _update_available(self):
        if self._eligible():
            self.available.set()
        else:
            self.available.clear()

    def disconnect(self, client):
        if client in self.clients:
            self.clients.remove(client)
        self.client_states.pop(client, None)
        self._update_available()
        if self.current and self.current[0] is client:
            # Never replay an ambiguously delivered utterance after disconnect.
            self.current[2].set()

    def acknowledge(self, client, data):
        if not self.current or self.current[:2] != (client, data.get("response_id")):
            return
        kind = data.get("type")
        logger.info("response_id=%s stage=overlay event=%s text_fallback=%s",
                    data.get("response_id"), kind, data.get("text_fallback", False))
        if kind in {"donation_finished", "donation_failed"}:
            self.current[2].set()

    async def deliver(self, data):
        response_id = data["response_id"]
        logger.info("response_id=%s stage=waiting_scene connected=%d eligible=%d",
                    response_id, len(self.clients), len(self._eligible()))
        deadline = time.monotonic() + self.wait_seconds
        try:
            while not self._eligible():
                await asyncio.wait_for(self.available.wait(), max(0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            logger.warning("response_id=%s stage=waiting_scene event=expired connected=%d eligible=%d; "
                           "open /donation in the current OBS scene",
                           response_id, len(self.clients), len(self._eligible()))
            return
        client = self._eligible()[0]
        done = asyncio.Event()
        self.current = (client, response_id, done)
        try:
            await asyncio.wait_for(client.send(json.dumps({"type": "donation_ai_response", "data": data})), 5)
            logger.info("response_id=%s stage=delivery event=sent client=%s", response_id, id(client))
            timeout = data.get("audio_duration_ms", 0) / 1000 + data["duration_ms"] / 1000 + 30
            await asyncio.wait_for(done.wait(), timeout)
        except asyncio.TimeoutError:
            logger.warning("response_id=%s stage=playback event=timeout", response_id)
            try:
                await asyncio.wait_for(client.send(json.dumps({"type": "donation_cancel", "response_id": response_id})), 2)
            except Exception:
                self.disconnect(client)
        except asyncio.CancelledError:
            try:
                await asyncio.wait_for(client.send(json.dumps({"type": "donation_cancel", "response_id": response_id})), 2)
            except Exception:
                pass
            raise
        except Exception:
            logger.exception("response_id=%s stage=delivery event=failed", response_id)
            self.disconnect(client)
        finally:
            self.current = None


class DonationCoordinator:
    def __init__(self, agent, tts, delivery, *, delay=3.5, text_duration=8, audio_dir=AUDIO_DIR):
        self.agent, self.tts, self.delivery = agent, tts, delivery
        self.delay, self.text_duration = delay, text_duration
        self.audio_dir = Path(audio_dir)
        self.incoming = asyncio.Queue()
        self.ready = asyncio.Queue()
        self.tasks = []
        self.accepting = False
        self.files = set()

    def start(self):
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        # Only this directory's UUID audio files belong to this service.
        for path in self.audio_dir.glob("*.wav"):
            if len(path.stem) == 32 and all(c in "0123456789abcdef" for c in path.stem):
                path.unlink(missing_ok=True)
        self.accepting = True
        self.tts.start()
        self.tasks = [asyncio.create_task(self._prepare()), asyncio.create_task(self._play())]

    def submit(self, donation):
        if not self.accepting:
            return
        item = dict(donation)
        item.setdefault("id", uuid4().hex)
        item["received_at"] = time.monotonic()
        self.agent.note_donation(item["username"], item["amount"], item["currency"], item["message"])
        if self.agent.is_working():
            self.incoming.put_nowait(item)
            logger.info("donation_id=%s stage=received", item["id"])

    async def _prepare(self):
        while True:
            donation = await self.incoming.get()
            path = None
            try:
                logger.info("donation_id=%s stage=generation", donation["id"])
                response = await self.agent.respond_donation(
                    donation["username"], donation["amount"], donation["currency"], donation["message"],
                )
                if not response or not response.text.strip():
                    logger.info("donation_id=%s stage=generation event=empty", donation["id"])
                    continue
                # UUID for URLs; keep the agent's invocation ID separately in logs.
                response_id = uuid4().hex
                logger.info("donation_id=%s response_id=%s invocation_id=%s stage=synthesis",
                            donation["id"], response_id, response.invocation_id)
                path = self.audio_dir / f"{response_id}.wav"
                self.files.add(path)
                duration = None
                try:
                    duration = await self.tts.synthesize(response.text, path)
                except Exception:
                    logger.exception("response_id=%s stage=synthesis event=failed", response_id)
                if duration is None:
                    path.unlink(missing_ok=True)
                    logger.warning("response_id=%s stage=text_fallback", response_id)
                else:
                    self.delivery.audio_files[response_id] = path
                data = {
                    "response_id": response_id, "donation_id": donation["id"],
                    "username": donation["username"], "amount": str(donation["amount"]),
                    "currency": donation["currency"], "reply": response.text,
                    "duration_ms": max(3000, self.text_duration * 1000),
                    "audio_url": f"/donation-audio/{response_id}.wav" if duration else None,
                    "audio_duration_ms": round(duration * 1000) if duration else 0,
                }
                await self.ready.put((data, donation["received_at"] + self.delay, path))
                logger.info("response_id=%s stage=ready", response_id)
            except Exception:
                logger.exception("donation_id=%s stage=preparation event=failed", donation["id"])
                if path:
                    path.unlink(missing_ok=True)
            finally:
                self.incoming.task_done()

    async def _play(self):
        while True:
            data, not_before, path = await self.ready.get()
            try:
                # Windows timers can wake a little early; enforce the minimum.
                while (remaining := not_before - time.monotonic()) > 0:
                    await asyncio.sleep(remaining)
                await self.delivery.deliver(data)
            except Exception:
                logger.exception("response_id=%s stage=playback event=failed", data["response_id"])
            finally:
                self.delivery.audio_files.pop(data["response_id"], None)
                path.unlink(missing_ok=True)
                self.files.discard(path)
                self.ready.task_done()

    async def stop(self):
        self.accepting = False
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.tts.stop()
        self.delivery.audio_files.clear()
        for path in self.files:
            path.unlink(missing_ok=True)
        self.files.clear()
