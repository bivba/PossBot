"""
Twitch Bot — IRC чат + EventSub WebSocket для Channel Points
Обрабатывает команды чата и награды за заказ музыки

Совместимость: twitchio >= 3.0 (EventSub через WebSocket)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import hashlib
import aiohttp
from pathlib import Path
from typing import TYPE_CHECKING

from twitchio import Chatter
from twitchio.ext import commands
from twitchio.eventsub import (
    ChannelPointsRedeemAddSubscription,
    ChatMessageSubscription,
    StreamOfflineSubscription,
)

from config import config
from queue_manager import Track
from music_player import MusicPlayer, search_youtube, is_url
from ai_agent import AIAgent
import os
import numpy as np
import random
from datetime import date

if TYPE_CHECKING:
    from queue_manager import QueueManager
    from obs_controller import OBSController

logger = logging.getLogger("music-bot.twitch")


def is_banned(query_or_url: str) -> bool:
    """Проверяет, есть ли запрос в черном списке."""
    if not os.path.exists("blacklist.txt"):
        return False

    with open("blacklist.txt", "r", encoding="utf-8") as f:
        banned_items = [line.strip().lower() for line in f if line.strip()]

    query = query_or_url.lower()
    for item in banned_items:
        if item in query:
            return True

    return False

TOUHOU_CHARACTERS = {
    "Рейму":    " FumoBounce ",   # жрица храма Хакурей
    "Мариса":   "🌟",   # обычная волшебница "дазе~"
    "Сакуя":    "⏰",   # горничная, останавливает время
    "Ремилия":  "🦇",   # вампирша, "уу-уу!"
    "Фландр":   "💎",   # младшая Скарлет
    "Сырно":    "cirnoYes ",   # она же ⑨ / Бака — ледяная фея-дурашка
    "Юкари":    "🌌",   # фанатское прозвище: "Бабка"
    "Ююко":     "👻",   # вечно голодный призрак
    "Мьён":     "⚔️",   # она же Ёму — полупризрак с двумя мечами
    "Мукю":     "📚",   # она же Пачули — книжная магичка
    "Алиса":    "🎎",   # кукольница-одиночка
    "Суйка":    "🍶",   # пьяная они
    "Ая":       "📰",   # тэнгу-папарацци
    "Санаэ":    "🐍",   # жрица храма Мория
    "Удонге":   "🐰",   # она же Рейсен — лунный кролик
    "Теви":     "🥕",   # хитрая крольчиха
    "Мокотан":  "🔥",   # она же Мокоу — бессмертная "феникс"
    "Кагуя":    "🌙",   # NEET-принцесса с Луны
    "Эйрин":    "💊",   # "мозг Луны", доктор
    "Комачи":   "🛶",   # ленивая перевозчица душ
    "Юка":      "🌻",   # садистка-цветочница
    "Нитори":   "🥒",   # она же Нитори — каппа-инженер
    "Момидзи":  "🐺",   # белая волчица-тэнгу
    "Керо":     "🐸",   # она же Сувако — богиня-лягушка
    "Канако":   "🌪️",   # богиня ветра
    "Хина":     "🎭",   # куколка несчастий
    "Лили":     "🌸",   # "ВЕСНА ПРИШЛА!"
    "Дай":      "🧚",   # она же Дайёсей — великая фея
    "Румия":    "🌑",   # ёкай тьмы
    "Койси":    "💭",   # читает подсознание
    "Сэнни": "sannih1Malytka " # любит фумос
}

touhou_dict = {
    "Жрица (Хакурей)": "Жрица храма Хакурей снова ленится? 🍵",
    "Магия": "Её магия света ярче, чем у остальных. 🌟",
    "Бессознательное": "Её действия продиктованы бессознательным. 😵‍💫",
    "Разрушение": "Её сила — чистое разрушение всего сущего. 💥",
    "Время": "Она управляет временем, словно игрушкой. 🕰️",
    "Вампир": "Этот вампир боится солнечного света. 🦇",
    "Меч": "Её меч разрезает даже духов. 🗡️",
    "Чтение мыслей": "Чтение мыслей — её проклятие и дар. 👁️‍🗨️",
    "Бессмертие": "Бессмертие — её бремя и наказание. 🔥",
    "Лёд": "Лёд в её руках — грозное оружие. ❄️",
    "Журналистика": "Журналистика — её призвание и страсть. 📸",
    "Призрак": "Призрак с грустной историей и нежным сердцем. 🌸",
    "Жрица (Мория)": "Современная жрица с амбициями. 🌀",
    "Куклы": "Её куклы — искусные помощницы в бою. 🧸",
    "Луна": "Луна — её родина и источник силы. 🌙",
    "Границы": "Она управляет границами между мирами. 🚪🌌",
    "Привратник": "Ленивый, но верный привратник особняка. 🥱",
    "Знания": "Её знания — глубокие, как океан. 📚",
    "Тьма": "Тьма — её стихия и убежище. 🌑",
    "Маска": "Каждая маска — отдельная личность. 🎭",
    "Небеса": "Небеса — её обитель, но она сходит на землю. 🍑",
    "Зонт": "Зонт-цукумогами с добрым сердцем. ☂️",
    "Богиня": "Древняя богиня, играющая в прятки. 👑🙈",
    "Суд": "Она вершит суд над душами умерших. ⚖️",
    "Вечность": "Вечность — её игра и наказание. ♾️",
    "Чистота": "Её чистота — сила против нечисти. 🤍",
    "Инженерия": "Инженерия каппа — чудо техники. 🔧",
    "Волк": "Волк-страж горы ёкаев. 🐺",
    "Голова": "Летающая голова — её уникальная черта. 😲",
    "Справедливость": "Своими методами она вершит справедливость. 👊"
}


# =========================================
# ROULETTE STATS
# =========================================
_ROULETTE_STATS_FILE = Path("roulette_stats.json")

with open('.tio.tokens.json') as f:
    data = json.load(f)
    token = data[config.TWITCH_BOT_ID]['token']


def _stats_load() -> dict:
    if not _ROULETTE_STATS_FILE.exists():
        return {}
    try:
        with open(_ROULETTE_STATS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        logger.exception("Failed to load roulette stats")
        return {}


def _stats_save(data: dict) -> None:
    try:
        with open(_ROULETTE_STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        logger.exception("Failed to save roulette stats")


def _stats_record(username: str, won: bool) -> None:
    data = _stats_load()
    key = username.lower()
    if key not in data:
        data[key] = {"uses": 0, "wins": 0, "losses": 0, "current_losestreak": 0, "max_losestreak": 0}
    u = data[key]
    u["uses"] += 1
    if won:
        u["wins"] += 1
        u["current_losestreak"] = 0
    else:
        u["losses"] += 1
        u["current_losestreak"] += 1
        if u["current_losestreak"] > u["max_losestreak"]:
            u["max_losestreak"] = u["current_losestreak"]
    _stats_save(data)


# =========================================
# DUEL STATS / HISTORY
# =========================================
_DUEL_STATS_FILE = Path("duel_stats.json")


def _duel_stats_load() -> dict:
    if not _DUEL_STATS_FILE.exists():
        return {}
    try:
        with open(_DUEL_STATS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        logger.exception("Failed to load duel stats")
        return {}


def _duel_stats_save(data: dict) -> None:
    try:
        with open(_DUEL_STATS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        logger.exception("Failed to save duel stats")


def _duel_entry(data: dict, username: str) -> dict:
    key = username.lower()
    if key not in data:
        data[key] = {
            "uses": 0,
            "wins": 0,
            "losses": 0,
            "current_winstreak": 0,
            "current_losestreak": 0,
            "max_winstreak": 0,
            "max_losestreak": 0,
        }
    return data[key]


def _duel_record(winner: str, loser: str) -> None:
    """Записывает результат дуэли: победа winner, поражение loser."""
    data = _duel_stats_load()

    w = _duel_entry(data, winner)
    w["uses"] += 1
    w["wins"] += 1
    w["current_winstreak"] += 1
    w["current_losestreak"] = 0
    if w["current_winstreak"] > w["max_winstreak"]:
        w["max_winstreak"] = w["current_winstreak"]

    l = _duel_entry(data, loser)
    l["uses"] += 1
    l["losses"] += 1
    l["current_losestreak"] += 1
    l["current_winstreak"] = 0
    if l["current_losestreak"] > l["max_losestreak"]:
        l["max_losestreak"] = l["current_losestreak"]

    _duel_stats_save(data)


def _duel_record_tie(player_a: str, player_b: str) -> None:
    """Записывает ничью: засчитываем дуэль обоим, серии сбрасываются."""
    data = _duel_stats_load()
    for name in (player_a, player_b):
        u = _duel_entry(data, name)
        u["uses"] += 1
        u["current_winstreak"] = 0
        u["current_losestreak"] = 0
    _duel_stats_save(data)


# =========================================
# DUEL STATE
# =========================================
_DUEL_EXPIRE_SECONDS = 60
# key: target username (lowercase) → pending duel info (вызов на конкретного игрока)
_pending_duels: dict[str, dict] = {}
# key: challenger username (lowercase) → open duel info (вызов без тега, принять может любой)
_open_duels: dict[str, dict] = {}


def _take_open_duel(acceptor_lower: str) -> dict | None:
    """Берёт самый старый активный открытый вызов (не от самого acceptor) и удаляет его."""
    now = time.time()
    for challenger_lower in [c for c, d in _open_duels.items() if now > d["expires_at"]]:
        del _open_duels[challenger_lower]
    candidates = [(c, d) for c, d in _open_duels.items() if c != acceptor_lower]
    if not candidates:
        return None
    challenger_lower, duel = min(candidates, key=lambda x: x[1]["expires_at"])
    del _open_duels[challenger_lower]
    return duel


# =========================================
# КОМПОНЕНТ ДЛЯ ЧАТ-КОМАНД (TwitchIO v3)
# =========================================
class MusicCommands(commands.Component):
    """Компонент (Cog) для обработки всех чат-команд."""

    def __init__(self, bot: TwitchMusicBot) -> None:
        self.bot = bot
        self._queue = bot._queue
        self._player = bot._player
        self._emojis = ["🐸", "🌵", "🦆", "🍄", "👾", "🎲", "🦀", "🌀"]
        self._bins = [-np.inf, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, np.inf]
        self._emote_cache: list[str] = []
        self._emote_cache_at: float = 0.0


    def _is_privileged(self, ctx: commands.Context) -> bool:
        """Перенаправляем проверку прав в основной класс бота."""
        return self.bot._is_privileged(ctx)

    def _get_badges(self, ctx: commands.Context) -> list[str]:
        """Значки (set_id) автора сообщения: broadcaster, moderator, vip, subscriber и т.д."""
        badges: list[str] = []
        try:
            msg = ctx.message
            if msg and hasattr(msg, "badges") and msg.badges:
                for badge in msg.badges:
                    set_id = None
                    if hasattr(badge, "set_id"):
                        set_id = badge.set_id
                    elif isinstance(badge, dict):
                        set_id = badge.get("set_id")
                    if set_id and set_id not in badges:
                        badges.append(str(set_id))
        except Exception:
            logger.exception("Не удалось получить значки @%s", ctx.author.name if ctx.author else "?")
        return badges

    async def fetch_7tv_emotes(self, twitch_channel_id: str) -> list[str]:
        """Активный набор 7TV-смайлов канала с TTL-кэшем и безопасным fallback."""
        now = time.monotonic()
        if self._emote_cache and now - self._emote_cache_at < 600:
            return list(self._emote_cache)
        url = f"https://7tv.io/v3/users/twitch/{twitch_channel_id}"
        try:
            timeout = aiohttp.ClientTimeout(total=5)
            async with aiohttp.ClientSession(timeout=timeout) as s:
                async with s.get(url) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
            self._emote_cache = [str(e["name"]) for e in data["emote_set"]["emotes"]]
            self._emote_cache_at = now
        except Exception:
            logger.warning("7TV: не удалось обновить список смайлов", exc_info=True)
        return list(self._emote_cache)

    async def _reply(self, ctx: commands.Context, text: str) -> None:
        await ctx.channel.send_message(
            sender=self.bot.bot_id,
            message=text,
        )

    async def _send_and_pim(self, ctx: commands.Context, text: str):
        sent = await ctx.channel.send_message(
            sender=self.bot.bot_id,
            message=text
        )
        print(token, self.bot.bot_id)
        url = (
            "https://api.twitch.tv/helix/chat/pins"
            f"?broadcaster_id={config.TWITCH_CHANNEL_ID}"
            f"&moderator_id={self.bot.bot_id}"
            f"&message_id={sent.id}"
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Client-Id": config.TWITCH_CLIENT_ID,
        }
        async with aiohttp.ClientSession() as session:
            async with session.put(url, headers=headers) as resp:
                if resp.status not in (200, 204):
                    logger.error("Не удалось закрепить сообщение: %s %s", resp.status, await resp.text())



    def _sample_emoji(self) -> str:
        """Сэмплирует одно значение из N(0,1) и возвращает соответствующий смайл."""
        value = random.gauss(0, 1)
        bin_index = np.digitize(value, self._bins[1:-1])  # 0..7
        return self._emojis[bin_index]

    def _spin(self, username: str) -> (bool, str):
        """Крутит три барабана и формирует сообщение для чата."""
        slots = [self._sample_emoji() for _ in range(3)]
        result = " | ".join(slots)
        win = len(set(slots)) == 1

        return win, result

    def _roll_number(self) -> float:
        roll = random.random()

        if roll < 0.6:
            return random.randint(0, 100)
        elif roll < 0.8:
            return random.randint(1000, 10000)
        elif roll < 0.9:
            return random.randint(-99999, -1)
        else:
            return random.choice([
                0, 1, 7, 42, 52, 67, 69, 322, 420, 777, 1337
            ])


    # @commands.command(name="songrequest", aliases=["sr", "req"])
    # async def cmd_songrequest(self, ctx: commands.Context, *, query: str = "") -> None:
    #     """Заказать песню: !sr <название или URL>"""
    #     if not query:
    #         await self._reply(ctx,f"@{ctx.author.name} — укажите название или ссылку: !sr <песня>")
    #         return
    #     await self.bot._process_song_request(query, ctx.author.name)

    @commands.command(name='barsik', aliases=['барсик'])
    async def barsik(self, ctx: commands.Context) -> None:
        await self._send_and_pim(ctx, "https://www.youtube.com/watch?v=nzkg6HpI22Q&t=9s")

    @commands.command(name='опоссум', aliases=['possum'])
    async def possum(self, ctx: commands.Context) -> None:
        num = self._roll_number()
        await self._reply(ctx, f'@{ctx.author.name} ты посс на {num}%! Taa ')

    @commands.command(name='рулетка', aliases=['ruletka'])
    async def roulette(self, ctx: commands.Context) -> None:
        username = ctx.author.name
        win, result = self._spin(username)
        _stats_record(username, win)
        if win:
            await self._reply(ctx,f"@{username}: GAMBA [ {result} ] — победа! 🎉")
        else:
            await self._reply(ctx,f"pypyvtPistol @{username}: GAMBA [ {result} ] — не повезло")
            try:
                await ctx.chatter.timeout(
                    moderator=config.TWITCH_BOT_ID,
                    duration=10
                )
            except Exception as e:
                logger.exception(e)
                await self._reply(ctx,f'@{username} PoroSad ')

    @commands.command(name='stats', aliases=['статистика', 'стат'])
    async def cmd_stats(self, ctx: commands.Context, *, target: str = "") -> None:
        target = target.strip().lstrip("@").lower()
        print(target)

        if target:
            data = _stats_load()
            u = data.get(target)
            if not u:
                await self._reply(ctx,f"@{ctx.author.name} — нет статистики для @{target}")
                return
            winrate = round(u["wins"] / u["uses"] * 100) if u["uses"] else 0
            await self._reply(ctx,
                f"GAMBA  @{target}: {u['uses']} игр | "
                f"{u['wins']} побед ({winrate}%) | "
                f"{u['losses']} поражений | "
                f"рекорд неудач: {u['max_losestreak']} подряд"
            )
            return

        data = _stats_load()
        if not data:
            await self._reply(ctx,"📊 Статистика рулетки пуста — никто ещё не играл!")
            return

        top5 = sorted(data.items(), key=lambda x: x[1]["uses"], reverse=True)[:5]
        top5_str = "  ".join(
            f"{i + 1}) @{name} -- ({d['uses']})" for i, (name, d) in enumerate(top5)
        )
        most_wins = max(data.items(), key=lambda x: x[1]["wins"])
        most_losses = max(data.items(), key=lambda x: x[1]["losses"])
        most_streak = max(data.items(), key=lambda x: x[1]["max_losestreak"])

        stat = f"""
        GAMBA Топ-5 по играм: {top5_str}
        \n
        ================================
        BridgetFeet Больше всего побед: @{most_wins[0]} ({most_wins[1]['wins']})  
        \n
        \n
        SanniAgony Больше всего поражений: @{most_losses[0]} ({most_losses[1]['losses']})  
        ================================
        PoroSad Рекорд неудач: @{most_streak[0]} ({most_streak[1]['max_losestreak']})
        """
        await self._reply(ctx,stat)

    @commands.command(name='duel', aliases=['дуэль'])
    async def cmd_duel(self, ctx: commands.Context, *, target: str = "") -> None:
        challenger = ctx.author.name
        challenger_lower = challenger.lower()
        target = target.strip().lstrip("@")

        if not target:
            _open_duels[challenger_lower] = {
                "challenger": challenger,
                "challenger_chatter": ctx.chatter,
                "challenger_privileged": self._is_privileged(ctx),
                "expires_at": time.time() + _DUEL_EXPIRE_SECONDS,
            }
            await self._reply(ctx,
                f"RAAH @{challenger} вызывает чат на дуэль! "
                f"Любой может написать !принять в течение {_DUEL_EXPIRE_SECONDS} секунд."
            )
            return

        target_lower = target.lower()

        if target_lower == challenger_lower:
            await self._reply(ctx,f"@{challenger}, нельзя вызвать самого себя на дуэль!")
            return

        existing = _pending_duels.get(target_lower)
        if existing and time.time() < existing["expires_at"]:
            await self._reply(ctx,f"@{challenger}, у @{target} уже есть активный вызов на дуэль!")
            return

        _pending_duels[target_lower] = {
            "challenger": challenger,
            "challenger_chatter": ctx.chatter,
            "challenger_privileged": self._is_privileged(ctx),
            "expires_at": time.time() + _DUEL_EXPIRE_SECONDS,
        }

        await self._reply(ctx,
            f"RAAH @{target}, @{challenger} вызывает вас на дуэль! "
            f"Напишите !принять в течение {_DUEL_EXPIRE_SECONDS} секунд."
        )

    @commands.command(name='принять', aliases=['accept'])
    async def cmd_accept_duel(self, ctx: commands.Context) -> None:
        acceptor = ctx.author.name
        acceptor_lower = acceptor.lower()

        # 1) Персональный вызов (через !duel @ник) имеет приоритет.
        duel = _pending_duels.pop(acceptor_lower, None)
        if duel and time.time() > duel["expires_at"]:
            duel = None  # просрочен — пробуем открытый вызов ниже

        # 2) Открытый вызов (через !duel без тега) — принять может любой.
        if duel is None:
            duel = _take_open_duel(acceptor_lower)

        if duel is None:
            await self._reply(ctx,f"@{acceptor}, у вас нет активных вызовов на дуэль.")
            return

        challenger = duel["challenger"]
        challenger_chatter = duel["challenger_chatter"]
        challenger_privileged = duel["challenger_privileged"]
        acceptor_privileged = self._is_privileged(ctx)

        roll_challenger = random.randint(1, 6)
        if acceptor_privileged:
            roll_acceptor = random.randint(roll_challenger, 6)
        else:
            roll_acceptor = random.randint(1, 6)
        if challenger_privileged:
            roll_challenger = random.randint(roll_acceptor, 6)

        # await self._reply(ctx,
        #     f"⚔️ Дуэль! @{challenger} бросает кубик — {roll_challenger}! "
        #     f"@{acceptor} бросает кубик — {roll_acceptor}!"
        # )

        # Equal rolls → always a tie, privilege doesn't matter
        if roll_challenger == roll_acceptor:
            _duel_record_tie(challenger, acceptor)
            res = f"""
            {challenger}: {roll_challenger} - {roll_acceptor} : {acceptor} - Ничья!
            """
            await self._reply(ctx,res)
            return

        # Determine winner by dice, then override if loser is privileged
        challenger_wins = roll_challenger > roll_acceptor
        if challenger_privileged and not acceptor_privileged:
            challenger_wins = True
        elif acceptor_privileged and not challenger_privileged:
            challenger_wins = False
        elif challenger_privileged and acceptor_privileged:
            # Both protected — announce winner by roll, no timeout
            winner = challenger if roll_challenger > roll_acceptor else acceptor
            loser = acceptor if roll_challenger > roll_acceptor else challenger
            _duel_record(winner, loser)
            res = f"""
            {challenger}: {roll_challenger} - {roll_acceptor} :{acceptor}
            @{winner} победил!.
            """
            await self._reply(ctx,res)
            return

        if challenger_wins:
            winner, loser = challenger, acceptor
            loser_chatter = ctx.chatter
        else:
            winner, loser = acceptor, challenger
            loser_chatter = challenger_chatter
        _duel_record(winner, loser)
        res = f"""
            {challenger}: {roll_challenger} - {roll_acceptor} :{acceptor}
            {winner} победил!    
            """

        await self._reply(ctx,res)

        try:
            await loser_chatter.timeout(moderator=config.TWITCH_BOT_ID, duration=20)
        except Exception as e:
            logger.exception("Не удалось выдать таймаут в дуэли: %s", e)

    @commands.command(name='top', aliases=['топ'])
    async def cmd_top(self, ctx: commands.Context, *, target: str = "") -> None:
        """Статистика дуэлей: !top (топ-5) или !top @ник (по игроку)."""
        target = target.strip().lstrip("@").lower()
        data = _duel_stats_load()

        # --- Статистика по конкретному игроку ---
        if target:
            u = data.get(target)
            if not u:
                await self._reply(ctx,f"@{ctx.author.name} — нет статистики дуэлей для @{target}")
                return

            if u["current_winstreak"] > 0:
                streak = f"серия побед: {u['current_winstreak']}"
            elif u["current_losestreak"] > 0:
                streak = f"серия поражений: {u['current_losestreak']}"
            else:
                streak = "нет активной серии"

            await self._reply(ctx,
                f"⚔️ @{target}: {u['uses']} дуэлей ({u['losses']}:{u['wins']}) | {streak}"
            )
            return

        # --- Общий топ ---
        if not data:
            await self._reply(ctx,"RAAH Статистика дуэлей пуста — никто ещё не дрался!")
            return

        top5 = sorted(data.items(), key=lambda x: x[1]["uses"], reverse=True)[:5]
        top5_str = "  ".join(
            f"{i + 1}) @{name} {d['uses']} ({d['wins']}:{d['losses']})"
            for i, (name, d) in enumerate(top5)
        )
        most_wins = max(data.items(), key=lambda x: x[1]["wins"])
        most_streak = max(data.items(), key=lambda x: x[1]["current_losestreak"])

        await self._reply(ctx,
            f"RAAH Топ-5 (дуэли, победы:поражения): {top5_str}"
            f" ┃ zeldaPls Больше всего побед: @{most_wins[0]} ({most_wins[1]['wins']})"
            f" ┃ SanniAgony Самая длинная серия поражений: "
            f"@{most_streak[0]} ({most_streak[1]['current_losestreak']})"
        )

    @commands.command(name='фумо', aliases=['fumo'])
    async def fumo_command(self, ctx: commands.Context) -> None:
        today = str(date.today())
        fumo_salt = ctx.author.name + today
        fumo_hash = int(hashlib.sha1(fumo_salt.encode()).hexdigest(), 16)
        rng = np.random.default_rng(fumo_hash)
        name, emoji = rng.choice(list(TOUHOU_CHARACTERS.items()))
        await self._reply(ctx, f"@{ctx.author.name} сегодня ты фумо {name} {emoji}!")

    @commands.command(name='фумодня', aliases=['dailyfumo'])
    async def daily_fumo_command(self, ctx: commands.Context) -> None:
        today_seed = date.today().toordinal()
        rng = np.random.default_rng(today_seed)
        word, phrase = rng.choice(list(touhou_dict.items()))
        await self._reply(ctx, f"Сегодняшнее фумо-слово дня: {word}! {phrase}")

    @commands.command(name='ai', aliases=['ии', 'аи'])
    async def cmd_ai(self, ctx: commands.Context, *, question: str = "") -> None:
        """Спросить AI-агента: !ai <вопрос>. Кулдаун 10 минут на пользователя."""
        agent = self.bot._ai
        username = ctx.author.name

        if not agent.available():
            await self._reply(ctx, f"@{username} — малютка спит 🤖")
            return

        if not agent.enabled:
            await self._reply(ctx, f"@{username} — малютка спит")
            return

        if not question.strip():
            await self._reply(ctx, f"@{username} — напиши вопрос: !ai <текст>")
            return

        # Кулдаун 10 минут (стример и модеры — без кулдауна)
        if not self._is_privileged(ctx):
            remaining = agent.cooldown_remaining(username)
            if remaining > 0:
                minutes = int(remaining // 60) + 1
                await self._reply(ctx, f"@{username} — малютка остывает, подожди ещё ~{minutes} мин ⏳")
                return

        badges = self._get_badges(ctx)
        emotes = await self.fetch_7tv_emotes(config.TWITCH_CHANNEL_ID)
        response = await agent.respond(username, question, emotes, badges)

        if response is None:
            await self._reply(ctx, f"@{username} — малютка сейчас недоступна, попробуй позже PoroSad")
            return

        agent.mark_used(username)
        logger.info(
            "AI response invocation_id=%s stage=twitch_delivery event=started reply_length=%d",
            response.invocation_id,
            len(response.text),
        )
        try:
            await self._reply(ctx, f"@{username} {response.text}")
        except Exception:
            logger.error(
                "AI response invocation_id=%s stage=twitch_delivery event=failed",
                response.invocation_id,
            )
            raise
        logger.info(
            "AI response invocation_id=%s stage=twitch_delivery event=completed",
            response.invocation_id,
        )
        agent.mark_response_sent(response)

        if response.moderation is not None:
            logger.info(
                "AI response invocation_id=%s stage=twitch_timeout event=started duration=%d",
                response.invocation_id,
                response.moderation.duration,
            )
            try:
                await ctx.chatter.timeout(
                    moderator=config.TWITCH_BOT_ID,
                    duration=response.moderation.duration,
                )
            except Exception:
                logger.error(
                    "AI response invocation_id=%s stage=twitch_timeout event=failed",
                    response.invocation_id,
                )
            else:
                logger.info(
                    "AI response invocation_id=%s stage=twitch_timeout event=completed",
                    response.invocation_id,
                )
        else:
            logger.info(
                "AI response invocation_id=%s stage=twitch_timeout event=skipped",
                response.invocation_id,
            )

    @commands.command(name='батарея')
    async def battery_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx, 'как же порой хочется просыпаться присобаченным к батарее, '
                       'просыпаться от грубого пинка в живот. Поднимать глаза и видеть '
                       'полное отвращения лицо Сэнни. Стоять перед ней на коленях и '
                       'чувствовать ее пинки, ощущать ее толстый хуй в своем заде, '
                       'ощущать ее надругателства над своим телом. Наслаждаться тем, '
                       'как она заставляет вылизывать ее пресс и ботинки. '
                       'Смотреть за тем как она стримит сидя под ее столом и вылизывая ее ступни. '
                       'Наблюдать за тем как она наслаждается избиениями меня')

    @commands.command(name='краник')
    async def kranic_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'Когда я смотрю стримы @SanniHitoyama, мой краник мнгновенно набухает, '
                       'и знаете...я ничего не могу с этим поделать. Из него начинает литься иногда жижка, '
                       'и так только по время её стримов. Что мне делать? Без стрима уже не набухает...Как мне быть? '
                       'Черемша тоже не помогает....')

    @commands.command(name='вечер')
    async def vecher_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'блее вечер такой кайф, фумочка на писюличке, бакуганы ф попачке, стрим сенни на маниторе - ну тупа разъёп')

    @commands.command(name='сквидвард')
    async def skvidvard_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'Привет, сквидвард hi . Это я, твой единственный спонжбоб. На протяжении '
                       'полугода я включал ебейшие мэшапы из 10 треков, пока ты траешь играть на кларнете . '
                       'Удобный тайминг накинуть ещё пару треков пока ты ахуеваешь . '
                       'Сейчас я спущу ещё звуки доты и напишу в чат с этим сообщением со всех аккаунтов.')

    @commands.command(name='научное')
    async def nauch_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'28 Научных работ ! Ты выкладывал их наверняка, да? Это была музыка гладиаторов? Клоунов? '
                       'Он играл на 15 инструментах, умолял о просмотре гайда каков трек на самом деле , '
                       'но ты снова и снова называл трек гладиаторстим! Я знаю — ты Центурион. Почему ты не признаёшь?! '
                       'Почему? Произнеси: „Я имею 28 научных работ“. Это что, так сложно? Признайся, что публиковал! Признайся!')

    @commands.command(name='ушел')
    async def leave_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'БЛRТЬ ГДЕ ОНА?77? АХАХАХАХхаа она что со стрима ушла?!? Аахаха лять у вас стримерша ушла со стрима?! '
                       'Просто встала и ушла??? ХАХаххахаха Стул стримит чи шо?! АУУУ! Может она там подавилась водой или об угол '
                       'споткнулась и без сознания валяется!! АХАХА Ну ладно, я тогда тоже возьму и уйду и не буду ниче писать '
                       'пока не придёт.')

    @commands.command(name='blago', aliases=['благо'])
    async def blago_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'jupijej У меня лимонад, у меня лимонад Оу, е Blago белый, как будто сперма, е Я знаю, что они '
                       'не хотят узнать про правда Но если надо, мой братик Рустам он навалит У-у-у, мои братья даги У-у, '
                       'они в Дербент... Стане Они танцуют во лезгинки, е Blago белый, я курю на pinky, будто brain, но мы '
                       'не крысы Не люблю крысы, потому что... Ну ты знаешь про это, кто любит эти мыши Как Микки Маус, но '
                       'это был клё-клёвый мультик jupijej')

    @commands.command(name='союз', aliases=['ссср'])
    async def sssr_command(self, ctx: commands.Context) -> None:
        rnd = random.randint(0, 1)
        if rnd == 0:
            await self._reply(ctx,'В советском союзе, поссов не было, была только поссюрга, дед как придет с работы скажет, '
                           'смотрите кого поймал, да все бегут гладить его жили поссюрги тихо, не шурша, '
                           'не спеша вместе с советскими людьми')
        else:
            await self._reply(ctx,'Никакой Сэнни хитоямы в советском союзе не было, у детейсбыл лишь проигрыватель, да пластинка '
                           'с песней народной 209рр тучка тучка, придут дети со школы установят пластинку, да слушают как '
                           'музыка играет, не спеша, размеренно')

    @commands.command(name='ктоона')
    async def who_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'Я конечно извиняюсь, но меня одного дико привлекает мцжс ником @SanniHitoyama ? блин сразу такая атмосфера '
                       'загадочности вокруг... кто она?.. как ее зовут???? как она выглядит?.. пошленькая?????? блин...')

    @commands.command(name='зайка')
    async def zaika_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'Давай! давай давай давай давай давай🥹❤️ ты сможешь🫵🏻🤗верь в себя🙏зайка🥺верь💘давай '
                       'давай!!поднажми))☝🏼еще чуть-чуть...прошу тебя😕не cдавайся😘поднажми😉ты все сможешь🩷🩷 ')

    @commands.command(name='пасты')
    async def pastas_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,'доступные пасты: !ушел !научное !сквидвард !вечер !краник !батарея !blago !союз !ктоона !зайка')

    @commands.command(name='tg', aliases=['telegram', 'тг'])
    async def tg_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,"https://t.me/Gromptown")

    @commands.command(name='ds', aliases=['discord', 'дс'])
    async def ds_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,"https://discord.gg/QVzvTm9a8T")

    @commands.command(name='yt', aliases=['youtube'])
    async def yt_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,"https://www.youtube.com/@SanniHitoyama")

    @commands.command(name='tt', aliases=['tiktok'])
    async def tt_command(self, ctx: commands.Context) -> None:
        await self._reply(ctx,"https://www.tiktok.com/@sannihitoyama")

    @commands.command(name='закреп', aliases=['pin'])
    async def pin(self, ctx: commands.Context) -> None:
        await self._send_and_pim(ctx, "!tg !ds !tt !yt !фумо !фумодня !опоссум !duel !рулетка !пасты")

    @commands.command(name='ban', aliases=['бантрек', 'bansong'])
    async def ban_command(self, ctx: commands.Context, *, text: str) -> None:
        if not self._is_privileged(ctx):
            await self._reply(ctx,f"@{ctx.author.name}, у вас нет прав для этой команды. ❌")
            return

        if not text:
            await self._reply(ctx,"Укажите ссылку или название для бана. Пример: !ban_song https://youtube...")
            return

        with open("banlist.txt", "a", encoding="utf-8") as f:
            f.write(f"\n{text.strip()}\n")

        await self._reply(ctx,f"✅ '{text}' успешно добавлено в черный список!")

    @commands.command(name="skip", aliases=["sk"])
    async def cmd_skip(self, ctx: commands.Context) -> None:
        """Пропустить текущий трек (стример/модератор)."""
        if not self._is_privileged(ctx):
            await self._reply(ctx,f"@{ctx.author.name} — только стример и модераторы могут пропускать треки")
            return
        result = await self._player.skip()
        await self._reply(ctx,f"@{ctx.author.name} — {result}")

    @commands.command(name="forceskip", aliases=["fs"])
    async def cmd_forceskip(self, ctx: commands.Context) -> None:
        """Принудительно пропустить трек (стример/модератор)."""
        if not self._is_privileged(ctx):
            return
        result = await self._player.skip()
        await self._reply(ctx,f"@{ctx.author.name} — {result}")

    @commands.command(name="queue", aliases=["q", "list"])
    async def cmd_queue(self, ctx: commands.Context) -> None:
        """Показать очередь воспроизведения."""
        text = self._queue.get_queue_text(max_items=5)
        for line in text.split("\n"):
            if line.strip():
                await self._reply(ctx,line)

    @commands.command(name="nowplaying", aliases=["np", "song"])
    async def cmd_nowplaying(self, ctx: commands.Context) -> None:
        """Показать текущий трек."""
        text = self._queue.get_now_playing_text()
        await self._reply(ctx,text)

    @commands.command(name="add", aliases=["play"])
    async def cmd_add(self, ctx: commands.Context, *, query: str = "") -> None:
        """Добавить трек в начало очереди (стример/модератор)."""
        if not self._is_privileged(ctx):
            await self._reply(ctx,f"@{ctx.author.name} — только стример/модераторы могут использовать эту команду")
            return
        if not query:
            await self._reply(ctx,f"@{ctx.author.name} — укажите название или ссылку: !add <песня>")
            return

        track = await search_youtube(query)
        if track is None:
            await self._reply(ctx,f"@{ctx.author.name} — не удалось найти: {query}")
            return

        track.requester = ctx.author.name
        result = await self._queue.add_track_front(track)
        await self._reply(ctx,f"@{ctx.author.name} — {result}")

    @commands.command(name="remove", aliases=["rm", "delete"])
    async def cmd_remove(self, ctx: commands.Context, position: str = "0") -> None:
        """Удалить трек из очереди (стример/модератор)."""
        if not self._is_privileged(ctx):
            await self._reply(ctx,f"@{ctx.author.name} — только стример/модераторы")
            return
        try:
            pos = int(position)
        except ValueError:
            await self._reply(ctx,f"@{ctx.author.name} — укажите номер позиции: !remove <номер>")
            return
        result = await self._queue.remove_track(pos)
        await self._reply(ctx,f"@{ctx.author.name} — {result}")

    @commands.command(name="clearqueue", aliases=["clear", "cq"])
    async def cmd_clearqueue(self, ctx: commands.Context) -> None:
        """Очистить очередь (стример/модератор)."""
        if not self._is_privileged(ctx):
            await self._reply(ctx,f"@{ctx.author.name} — только стример/модераторы")
            return
        result = await self._queue.clear_queue()
        await self._reply(ctx,f"@{ctx.author.name} — {result}")

    @commands.command(name="volume", aliases=["vol"])
    async def cmd_volume(self, ctx: commands.Context, level: str = "") -> None:
        """Изменить громкость (стример/модератор): !volume <0-100>"""
        if not self._is_privileged(ctx):
            await self._reply(ctx,f"@{ctx.author.name} — только стример/модераторы")
            return
        if not level:
            await self._reply(ctx,f"@{ctx.author.name} — текущая громкость: {self._player.volume}%")
            return
        try:
            vol = int(level)
        except ValueError:
            await self._reply(ctx,f"@{ctx.author.name} — укажите число от 0 до 100: !volume <0-100>")
            return
        result = await self._player.set_volume(vol)
        await self._reply(ctx,f"@{ctx.author.name} — {result}")

    @commands.command(name="pause", aliases=["p"])
    async def cmd_pause(self, ctx: commands.Context) -> None:
        """Пауза/продолжение (стример/модератор)."""
        if not self._is_privileged(ctx):
            return
        result = await self._player.pause()
        await self._reply(ctx,f"@{ctx.author.name} — {result}")

    @commands.command(name="when", aliases=["w", "position", "pos"])
    async def cmd_when(self, ctx: commands.Context, *, query: str = "") -> None:
        """Узнать когда будет играть трек."""
        if not query:
            await self._reply(ctx,f"@{ctx.author.name} — укажите название: !when <песня>")
            return

        current = self._queue.current
        if current:
            if is_url(query):
                info = await search_youtube(query)
                if info and current.video_id and info.video_id == current.video_id:
                    await self._reply(ctx,f"@{ctx.author.name} — Этот трек играет прямо сейчас! zeldaPls ")
                    return
            elif query.lower().strip() in current.title.lower() or query.lower().strip() in current.display_name.lower():
                await self._reply(ctx,f"@{ctx.author.name} — Этот трек играет прямо сейчас! zeldaPls ")
                return

        video_id = ""
        if is_url(query):
            info = await search_youtube(query)
            if info:
                video_id = info.video_id
                pos = self._queue.find_track_position(query, video_id)
                if pos > 0:
                    track = self._queue.queue[pos - 1]
                    await self._reply(ctx,f"@{ctx.author.name} — 🎵 {track.display_name} на позиции {pos} в очереди")
                    return
            else:
                pos = self._queue.find_track_position(query)
        else:
            pos = self._queue.find_track_position(query)

        if pos > 0:
            track = self._queue.queue[pos - 1]
            await self._reply(ctx,f"@{ctx.author.name} — 🎵 {track.display_name} на позиции {pos} в очереди")
        else:
            await self._reply(ctx,f"@{ctx.author.name} — ❌ Трек не найден в очереди")

    # @commands.command(name="help", aliases=["commands", "cmds"])
    # async def cmd_help(self, ctx: commands.Context) -> None:
    #     """Показать список команд."""
    #     is_mod = self._is_privileged(ctx)
    #     lines =[
    #         "  !sr <песня> — заказать песню",
    #         "  !np — что сейчас играет",
    #         "  !queue — очередь воспроизведения",
    #         "  !when <песня> — когда будет играть трек",
    #     ]
    #     if is_mod:
    #         lines.extend([
    #             "  Модераторские:",
    #             "  !skip — пропустить трек",
    #             "  !add <песня> — добавить в начало очереди",
    #             "  !remove <номер> — удалить из очереди",
    #             "  !clear — очистить очередь",
    #             "  !volume <0-100> — громкость",
    #             "  !pause — пауза/продолжение",
    #         ])
    #     for line in lines:
    #         await self._reply(ctx,line)


# =========================================
# ОСНОВНОЙ БОТ (Подключение и логика)
# =========================================
class TwitchMusicBot(commands.Bot):
    """Twitch бот для заказа музыки через Channel Points и чат-команды."""

    def __init__(
        self,
        queue_manager: QueueManager,
        music_player: MusicPlayer,
        obs_controller: OBSController | None = None,
        ai_agent: AIAgent | None = None,
    ) -> None:
        super().__init__(
            client_id=config.TWITCH_CLIENT_ID,
            client_secret=config.TWITCH_CLIENT_SECRET,
            bot_id=config.TWITCH_BOT_ID,
            prefix="!",
        )

        self._queue = queue_manager
        self._player = music_player
        self._obs = obs_controller
        self._broadcaster_id = config.TWITCH_CHANNEL_ID
        # Общий экземпляр агента (его же видит GUI); если не передали — свой
        self._ai = ai_agent or AIAgent()
        # Ссылка на фоновую задачу обновления вики (чтобы её не собрал GC)
        self._wiki_task: asyncio.Task | None = None
        self._autonomous_task: asyncio.Task | None = None

    async def setup_hook(self) -> None:
        """Вызывается при инициализации бота."""

        # 1. ЗАГРУЖАЕМ КОМПОНЕНТ С КОМАНДАМИ
        await self.add_component(MusicCommands(self))
        logger.info("✅ Компонент MusicCommands успешно загружен")

        # AI агент (фоновая суммаризация досье зрителей)
        self._ai.start()

        # 2. АВТОРИЗАЦИЯ И ПОДПИСКИ (EventSub)
        # if config.TWITCH_OAUTH_TOKEN_BOT:
        #     try:
        #         result = await self.add_token(
        #             token=config.TWITCH_OAUTH_TOKEN_BOT,
        #             refresh=config.TWITCH_REFRESH_TOKEN_BOT,
        #         )
        #         logger.info(
        #             "✅ User Token добавлен (client_id=%s, user_id=%s)",
        #             result.client_id,
        #             result.user_id,
        #         )
        #     except Exception:
        #         logger.exception("❌ Ошибка при добавлении User Token")
        # else:
        #     logger.warning("⚠️  TWITCH_OAUTH_TOKEN не указан!")

        try:
            chat_sub = ChatMessageSubscription(
                broadcaster_user_id=self._broadcaster_id,
                user_id=config.TWITCH_BOT_ID,
            )
            result = await self.subscribe_websocket(chat_sub)
            logger.info("✅ Подписка на чат (EventSub) создана: %s", result)
        except Exception:
            logger.exception("❌ Не удалось создать подписку на чат")

        # Конец стрима -> агент-хранитель переносит события из лога чата в вики
        try:
            offline_sub = StreamOfflineSubscription(broadcaster_user_id=self._broadcaster_id)
            result = await self.subscribe_websocket(offline_sub)
            logger.info("✅ Подписка на конец стрима (stream.offline) создана: %s", result)
        except Exception:
            logger.exception("❌ Не удалось создать подписку на stream.offline")

        if self._autonomous_task is None or self._autonomous_task.done():
            self._autonomous_task = asyncio.create_task(self._autonomous_chat_loop())

        # try:
        #     reward_sub = ChannelPointsRedeemAddSubscription(
        #         broadcaster_user_id=self._broadcaster_id,
        #         reward_id=config.TWITCH_REWARD_ID,
        #         user_id=config.TWITCH_BOT_ID
        #     )
        #     result = await self.subscribe_websocket(reward_sub)
        #     logger.info("✅ Подписка на Channel Points создана: %s", result)
        # except Exception:
        #     logger.exception("❌ Не удалось создать подписку на Channel Points")

    async def event_stream_offline(self, payload) -> None:
        """Стрим завершился — запускаем обновление вики по накопленному логу чата."""
        logger.info("📴 Стрим завершён — запускаю агента-хранителя вики")
        self._wiki_task = asyncio.create_task(self._ai.update_wiki("конец стрима"))

    async def event_message(self, payload) -> None:
        """Обрабатывает все сообщения в чате (EventSub)."""
        # if payload.chatter and payload.chatter.id == self.bot_id:
        #     return

        # if payload.source_broadcaster is not None:
        #     return

        # 1. ПРОВЕРЯЕМ, ЕСТЬ ЛИ У СООБЩЕНИЯ ЯРЛЫК НАГРАДЫ ЗА БАЛЛЫ
        # В TwitchIO v3 ID награды лежит в атрибуте channel_points_custom_reward_id
        logger.debug(
            "Twitch chat event received chatter=%s message_length=%d",
            payload.chatter.name if payload.chatter else "?",
            len(payload.text or ""),
        )

        reward_id = payload.channel_points_id

        # Если атрибута нет, пробуем старое название (на всякий случай)
        if not reward_id:
            reward_id = getattr(payload, 'channel_points_animation_id', None)

        logger.debug(
            "Twitch reward marker reward_id=%s message_length=%d",
            reward_id or "none",
            len(payload.text or ""),
        )

        #2. ЕСЛИ СООБЩЕНИЕ ОТПРАВЛЕНО ЗА БАЛЛЫ
        # if reward_id:
        #     # Проверяем, совпадает ли ID награды с нашим в конфиге
        #     # (Если в конфиге пока пусто "", реагируем на любую награду)
        #     if reward_id == config.TWITCH_REWARD_ID:
        #         user_name = payload.chatter.name if payload.chatter else "Unknown"
        #         await self._process_song_request(payload.text, user_name, payload.chatter)
        #         return

        logger.debug(
            "[%s] %s: %s",
            payload.broadcaster.name if payload.broadcaster else "?",
            payload.chatter.name if payload.chatter else "?",
            payload.text,
        )

        # Пишем сообщение в сырой лог памяти AI-агента
        try:
            if payload.chatter and payload.chatter.name and payload.text:
                chatter_id = str(getattr(payload.chatter, "id", "") or "")
                chatter_name = str(payload.chatter.name)
                is_bot = bool(
                    (chatter_id and chatter_id == str(self.bot_id))
                    or chatter_name.casefold() == config.TWITCH_BOT_NICK.casefold()
                )
                self._ai.record_message(chatter_name, payload.text, is_bot=is_bot)
        except Exception:
            logger.exception("AI: не удалось записать сообщение в память")

        # Передаем обычные сообщения во встроенный обработчик команд (!np, !queue и т.д.)
        await self.process_commands(payload)

    async def event_custom_redemption_add(self, redemption) -> None:
        """Вызывается при активации награды Channel Points."""
        try:
            reward_id = str(redemption.reward.id)

            if reward_id != config.TWITCH_REWARD_ID:
                return

            user_input = redemption.user_input or ""
            user_name = redemption.user.name

            logger.info(
                "Channel Points награда от %s: %s, reward_id: %s",
                user_name,
                user_input,
                reward_id
            )

            await self._process_song_request(user_input, user_name, redemption.user.id)

        except Exception:
            logger.exception("Ошибка обработки Channel Points награды")

    async def _process_song_request(self, query: str, requester: str, chatter: Chatter) -> None:
        """Ищет трек и добавляет в очередь."""
        if not query.strip():
            return

        logger.info("Заказ музыки от %s: %s", requester, query)

        track = await search_youtube(query)

        if is_banned(query):
            await self._send_chat(f"Трек {track} забанен sannijke ")
            try:
                # if requester == 'minazukiayaya':
                #     await self.ban_user(
                #         token=config.TWITCH_OUATH_TOKEN,
                #         broadcaster_id=self._broadcaster_id,
                #         moderator_id=config.TWITCH_BOT_ID,
                #         user_id=requester_id,
                #         duration=600
                #     )
                # else:
                    await chatter.timeout(
                        moderator=config.TWITCH_BOT_ID,
                        duration=20
                    )
            except Exception as e:
                logger.error(f"Не удалось выдать таймаут: {e}")
            return

        if track is None:
            await self._send_chat(f"❌ @{requester} — не удалось найти: {query}")
            return
        track.requester = requester

        result = await self._queue.add_track(track)
        #await self._send_chat(f"@{requester} — {result}")

    async def _autonomous_chat_loop(self) -> None:
        logger.info(
            "AI autonomous stage=loop event=started poll_min=%.1f poll_max=%.1f",
            config.AI_AUTONOMOUS_POLL_MIN_SECONDS,
            config.AI_AUTONOMOUS_POLL_MAX_SECONDS,
        )
        try:
            await self.wait_until_ready()
            while True:
                await asyncio.sleep(
                    random.uniform(
                        config.AI_AUTONOMOUS_POLL_MIN_SECONDS,
                        config.AI_AUTONOMOUS_POLL_MAX_SECONDS,
                    )
                )
                if not self._ai.autonomous_enabled:
                    continue
                response_state = await self._ai.consider_autonomous_intervention()
                if response_state is None:
                    continue
                response = await self._ai.respond_autonomous(response_state)
                if response is None:
                    continue
                if not self._ai.can_deliver_autonomous(response):
                    logger.info(
                        "AI response invocation_id=%s stage=autonomous_delivery "
                        "event=suppressed reason=stale_or_disabled",
                        response.invocation_id,
                    )
                    self._ai.discard_autonomous_response(response)
                    continue
                logger.info(
                    "AI response invocation_id=%s stage=autonomous_delivery "
                    "event=started reply_length=%d",
                    response.invocation_id,
                    len(response.text),
                )
                if await self._send_chat(response.text):
                    self._ai.mark_response_sent(response)
                    logger.info(
                        "AI response invocation_id=%s stage=autonomous_delivery "
                        "event=completed",
                        response.invocation_id,
                    )
                else:
                    self._ai.discard_autonomous_response(response)
                    logger.error(
                        "AI response invocation_id=%s stage=autonomous_delivery event=failed",
                        response.invocation_id,
                    )
        except asyncio.CancelledError:
            logger.info("AI autonomous stage=loop event=stopped")
            raise
        except Exception:
            logger.exception("AI autonomous stage=loop event=failed")

    async def stop_autonomous_loop(self) -> None:
        self._ai.autonomous_enabled = False
        if self._autonomous_task is None:
            return
        self._autonomous_task.cancel()
        try:
            await self._autonomous_task
        except (asyncio.CancelledError, Exception):
            pass
        self._autonomous_task = None

    async def _send_chat(self, message: str) -> bool:
        """Отправляет сообщение в чат канала."""
        try:
            broadcaster = self.create_partialuser(user_id=self._broadcaster_id)
            await broadcaster.send_message(
                message=message,
                sender=self.bot_id,
                token_for=self.bot_id
            )
            return True
        except Exception:
            logger.exception("Ошибка отправки сообщения в чат (length=%d)", len(message))
            return False

    def _is_privileged(self, ctx: commands.Context) -> bool:
        """Проверяет, является ли пользователь стримером или модератором."""
        if not ctx.author:
            return False

        if ctx.author.name and ctx.author.name.lower() == config.TWITCH_CHANNEL.lower():
            return True

        try:
            msg = ctx.message
            if msg and hasattr(msg, "badges") and msg.badges:
                for badge in msg.badges:
                    if hasattr(badge, "set_id"):
                        if badge.set_id in ("moderator", "broadcaster"):
                            return True
                    elif isinstance(badge, dict):
                        if badge.get("set_id") in ("moderator", "broadcaster"):
                            return True
        except Exception:
            pass

        if ctx.author.id == self._broadcaster_id:
            return True

        return False
