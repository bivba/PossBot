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
from pathlib import Path
from typing import TYPE_CHECKING

from twitchio import Chatter
from twitchio.ext import commands
from twitchio.eventsub import (
    ChannelPointsRedeemAddSubscription,
    ChatMessageSubscription,
)

from config import config
from queue_manager import Track
from music_player import MusicPlayer, search_youtube, is_url
import os
import numpy as np
import random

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
    "Рейму":    "⛩️",   # жрица храма Хакурей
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


# =========================================
# ROULETTE STATS
# =========================================
_ROULETTE_STATS_FILE = Path("roulette_stats.json")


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
# key: target username (lowercase) → pending duel info
_pending_duels: dict[str, dict] = {}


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


    def _is_privileged(self, ctx: commands.Context) -> bool:
        """Перенаправляем проверку прав в основной класс бота."""
        return self.bot._is_privileged(ctx)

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


    # @commands.command(name="songrequest", aliases=["sr", "req"])
    # async def cmd_songrequest(self, ctx: commands.Context, *, query: str = "") -> None:
    #     """Заказать песню: !sr <название или URL>"""
    #     if not query:
    #         await ctx.send(f"@{ctx.author.name} — укажите название или ссылку: !sr <песня>")
    #         return
    #     await self.bot._process_song_request(query, ctx.author.name)

    @commands.command(name='рулетка', aliases=['ruletka'])
    async def roulette(self, ctx: commands.Context) -> None:
        username = ctx.author.name
        win, result = self._spin(username)
        _stats_record(username, win)
        if win:
            await ctx.send(f"@{username}: GAMBA [ {result} ] — победа! 🎉")
        else:
            await ctx.send(f"pypyvtPistol @{username}: GAMBA [ {result} ] — не повезло")
            try:
                await ctx.chatter.timeout(
                    moderator=config.TWITCH_BOT_ID,
                    duration=10
                )
            except Exception as e:
                logger.exception(e)
                await ctx.send(f'@{username} PoroSad ')

    @commands.command(name='stats', aliases=['статистика', 'стат'])
    async def cmd_stats(self, ctx: commands.Context, *, target: str = "") -> None:
        target = target.strip().lstrip("@").lower()
        print(target)

        if target:
            data = _stats_load()
            u = data.get(target)
            if not u:
                await ctx.send(f"@{ctx.author.name} — нет статистики для @{target}")
                return
            winrate = round(u["wins"] / u["uses"] * 100) if u["uses"] else 0
            await ctx.send(
                f"GAMBA  @{target}: {u['uses']} игр | "
                f"{u['wins']} побед ({winrate}%) | "
                f"{u['losses']} поражений | "
                f"рекорд неудач: {u['max_losestreak']} подряд"
            )
            return

        data = _stats_load()
        if not data:
            await ctx.send("📊 Статистика рулетки пуста — никто ещё не играл!")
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
        await ctx.send(stat)

    @commands.command(name='duel', aliases=['дуэль'])
    async def cmd_duel(self, ctx: commands.Context, *, target: str = "") -> None:
        challenger = ctx.author.name
        target = target.strip().lstrip("@")

        if not target:
            await ctx.send(f"RAAH @{challenger} вызывает чат на дуэль!")
            return

        target_lower = target.lower()
        challenger_lower = challenger.lower()

        if target_lower == challenger_lower:
            await ctx.send(f"@{challenger}, нельзя вызвать самого себя на дуэль!")
            return

        existing = _pending_duels.get(target_lower)
        if existing and time.time() < existing["expires_at"]:
            await ctx.send(f"@{challenger}, у @{target} уже есть активный вызов на дуэль!")
            return

        _pending_duels[target_lower] = {
            "challenger": challenger,
            "challenger_chatter": ctx.chatter,
            "challenger_privileged": self._is_privileged(ctx),
            "expires_at": time.time() + _DUEL_EXPIRE_SECONDS,
        }

        await ctx.send(
            f"RAAH @{target}, @{challenger} вызывает вас на дуэль! "
            f"Напишите !принять в течение {_DUEL_EXPIRE_SECONDS} секунд."
        )

    @commands.command(name='принять', aliases=['accept'])
    async def cmd_accept_duel(self, ctx: commands.Context) -> None:
        acceptor = ctx.author.name
        acceptor_lower = acceptor.lower()

        duel = _pending_duels.get(acceptor_lower)
        if not duel:
            await ctx.send(f"@{acceptor}, у вас нет активных вызовов на дуэль.")
            return

        if time.time() > duel["expires_at"]:
            del _pending_duels[acceptor_lower]
            await ctx.send(f"@{acceptor}, время для принятия дуэли истекло.")
            return

        del _pending_duels[acceptor_lower]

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

        # await ctx.send(
        #     f"⚔️ Дуэль! @{challenger} бросает кубик — {roll_challenger}! "
        #     f"@{acceptor} бросает кубик — {roll_acceptor}!"
        # )

        # Equal rolls → always a tie, privilege doesn't matter
        if roll_challenger == roll_acceptor:
            _duel_record_tie(challenger, acceptor)
            res = f"""
            {challenger}: {roll_challenger} - {roll_acceptor} : {acceptor} - Ничья!
            """
            await ctx.send(res)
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
            await ctx.send(res)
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

        await ctx.send(res)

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
                await ctx.send(f"@{ctx.author.name} — нет статистики дуэлей для @{target}")
                return

            if u["current_winstreak"] > 0:
                streak = f"серия побед: {u['current_winstreak']}"
            elif u["current_losestreak"] > 0:
                streak = f"серия поражений: {u['current_losestreak']}"
            else:
                streak = "нет активной серии"

            await ctx.send(
                f"⚔️ @{target}: {u['uses']} дуэлей ({u['losses']}:{u['wins']}) | {streak}"
            )
            return

        # --- Общий топ ---
        if not data:
            await ctx.send("RAAH Статистика дуэлей пуста — никто ещё не дрался!")
            return

        top5 = sorted(data.items(), key=lambda x: x[1]["uses"], reverse=True)[:5]
        top5_str = "  ".join(
            f"{i + 1}) @{name} {d['uses']} ({d['wins']}:{d['losses']})"
            for i, (name, d) in enumerate(top5)
        )
        most_wins = max(data.items(), key=lambda x: x[1]["wins"])
        most_streak = max(data.items(), key=lambda x: x[1]["current_losestreak"])

        await ctx.send(
            f"RAAH Топ-5 (дуэли, победы:поражения): {top5_str}"
            f" ┃ zeldaPls Больше всего побед: @{most_wins[0]} ({most_wins[1]['wins']})"
            f" ┃ SanniAgony Самая длинная серия поражений: "
            f"@{most_streak[0]} ({most_streak[1]['current_losestreak']})"
        )

    @commands.command(name='фумо')
    async def fumo_command(self, ctx: commands.Context) -> None:
        name, emoji = random.choice(list(TOUHOU_CHARACTERS.items()))
        if ctx.author.name == 'sha1lysha1':
            name, emoji = ('бимбо', '💅')
        await ctx.send(f"@{ctx.author.name} сегодня ты фумо {name} {emoji}!")

    @commands.command(name='tg', aliases=['telegram', 'тг'])
    async def tg_command(self, ctx: commands.Context) -> None:
        await ctx.send("https://t.me/Gromptown")

    @commands.command(name='ds', aliases=['discord', 'дс'])
    async def ds_command(self, ctx: commands.Context) -> None:
        await ctx.send("https://discord.gg/QVzvTm9a8T")

    @commands.command(name='yt', aliases=['youtube'])
    async def yt_command(self, ctx: commands.Context) -> None:
        await ctx.send("https://www.youtube.com/@SanniHitoyama")

    @commands.command(name='tt', aliases=['tiktok'])
    async def tt_command(self, ctx: commands.Context) -> None:
        await ctx.send("https://www.tiktok.com/@sannihitoyama")

    @commands.command(name='ban', aliases=['бантрек', 'bansong'])
    async def ban_command(self, ctx: commands.Context, *, text: str) -> None:
        if not self._is_privileged(ctx):
            await ctx.send(f"@{ctx.author.name}, у вас нет прав для этой команды. ❌")
            return

        if not text:
            await ctx.send("Укажите ссылку или название для бана. Пример: !ban_song https://youtube...")
            return

        with open("banlist.txt", "a", encoding="utf-8") as f:
            f.write(f"\n{text.strip()}\n")

        await ctx.send(f"✅ '{text}' успешно добавлено в черный список!")

    @commands.command(name="skip", aliases=["sk"])
    async def cmd_skip(self, ctx: commands.Context) -> None:
        """Пропустить текущий трек (стример/модератор)."""
        if not self._is_privileged(ctx):
            await ctx.send(f"@{ctx.author.name} — только стример и модераторы могут пропускать треки")
            return
        result = await self._player.skip()
        await ctx.send(f"@{ctx.author.name} — {result}")

    @commands.command(name="forceskip", aliases=["fs"])
    async def cmd_forceskip(self, ctx: commands.Context) -> None:
        """Принудительно пропустить трек (стример/модератор)."""
        if not self._is_privileged(ctx):
            return
        result = await self._player.skip()
        await ctx.send(f"@{ctx.author.name} — {result}")

    @commands.command(name="queue", aliases=["q", "list"])
    async def cmd_queue(self, ctx: commands.Context) -> None:
        """Показать очередь воспроизведения."""
        text = self._queue.get_queue_text(max_items=5)
        for line in text.split("\n"):
            if line.strip():
                await ctx.send(line)

    @commands.command(name="nowplaying", aliases=["np", "song"])
    async def cmd_nowplaying(self, ctx: commands.Context) -> None:
        """Показать текущий трек."""
        text = self._queue.get_now_playing_text()
        await ctx.send(text)

    @commands.command(name="add", aliases=["play"])
    async def cmd_add(self, ctx: commands.Context, *, query: str = "") -> None:
        """Добавить трек в начало очереди (стример/модератор)."""
        if not self._is_privileged(ctx):
            await ctx.send(f"@{ctx.author.name} — только стример/модераторы могут использовать эту команду")
            return
        if not query:
            await ctx.send(f"@{ctx.author.name} — укажите название или ссылку: !add <песня>")
            return

        track = await search_youtube(query)
        if track is None:
            await ctx.send(f"@{ctx.author.name} — не удалось найти: {query}")
            return

        track.requester = ctx.author.name
        result = await self._queue.add_track_front(track)
        await ctx.send(f"@{ctx.author.name} — {result}")

    @commands.command(name="remove", aliases=["rm", "delete"])
    async def cmd_remove(self, ctx: commands.Context, position: str = "0") -> None:
        """Удалить трек из очереди (стример/модератор)."""
        if not self._is_privileged(ctx):
            await ctx.send(f"@{ctx.author.name} — только стример/модераторы")
            return
        try:
            pos = int(position)
        except ValueError:
            await ctx.send(f"@{ctx.author.name} — укажите номер позиции: !remove <номер>")
            return
        result = await self._queue.remove_track(pos)
        await ctx.send(f"@{ctx.author.name} — {result}")

    @commands.command(name="clearqueue", aliases=["clear", "cq"])
    async def cmd_clearqueue(self, ctx: commands.Context) -> None:
        """Очистить очередь (стример/модератор)."""
        if not self._is_privileged(ctx):
            await ctx.send(f"@{ctx.author.name} — только стример/модераторы")
            return
        result = await self._queue.clear_queue()
        await ctx.send(f"@{ctx.author.name} — {result}")

    @commands.command(name="volume", aliases=["vol"])
    async def cmd_volume(self, ctx: commands.Context, level: str = "") -> None:
        """Изменить громкость (стример/модератор): !volume <0-100>"""
        if not self._is_privileged(ctx):
            await ctx.send(f"@{ctx.author.name} — только стример/модераторы")
            return
        if not level:
            await ctx.send(f"@{ctx.author.name} — текущая громкость: {self._player.volume}%")
            return
        try:
            vol = int(level)
        except ValueError:
            await ctx.send(f"@{ctx.author.name} — укажите число от 0 до 100: !volume <0-100>")
            return
        result = await self._player.set_volume(vol)
        await ctx.send(f"@{ctx.author.name} — {result}")

    @commands.command(name="pause", aliases=["p"])
    async def cmd_pause(self, ctx: commands.Context) -> None:
        """Пауза/продолжение (стример/модератор)."""
        if not self._is_privileged(ctx):
            return
        result = await self._player.pause()
        await ctx.send(f"@{ctx.author.name} — {result}")

    @commands.command(name="when", aliases=["w", "position", "pos"])
    async def cmd_when(self, ctx: commands.Context, *, query: str = "") -> None:
        """Узнать когда будет играть трек."""
        if not query:
            await ctx.send(f"@{ctx.author.name} — укажите название: !when <песня>")
            return

        current = self._queue.current
        if current:
            if is_url(query):
                info = await search_youtube(query)
                if info and current.video_id and info.video_id == current.video_id:
                    await ctx.send(f"@{ctx.author.name} — Этот трек играет прямо сейчас! zeldaPls ")
                    return
            elif query.lower().strip() in current.title.lower() or query.lower().strip() in current.display_name.lower():
                await ctx.send(f"@{ctx.author.name} — Этот трек играет прямо сейчас! zeldaPls ")
                return

        video_id = ""
        if is_url(query):
            info = await search_youtube(query)
            if info:
                video_id = info.video_id
                pos = self._queue.find_track_position(query, video_id)
                if pos > 0:
                    track = self._queue.queue[pos - 1]
                    await ctx.send(f"@{ctx.author.name} — 🎵 {track.display_name} на позиции {pos} в очереди")
                    return
            else:
                pos = self._queue.find_track_position(query)
        else:
            pos = self._queue.find_track_position(query)

        if pos > 0:
            track = self._queue.queue[pos - 1]
            await ctx.send(f"@{ctx.author.name} — 🎵 {track.display_name} на позиции {pos} в очереди")
        else:
            await ctx.send(f"@{ctx.author.name} — ❌ Трек не найден в очереди")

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
    #         await ctx.send(line)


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

    async def setup_hook(self) -> None:
        """Вызывается при инициализации бота."""

        # 1. ЗАГРУЖАЕМ КОМПОНЕНТ С КОМАНДАМИ
        await self.add_component(MusicCommands(self))
        logger.info("✅ Компонент MusicCommands успешно загружен")

        # 2. АВТОРИЗАЦИЯ И ПОДПИСКИ (EventSub)
        if config.TWITCH_OAUTH_TOKEN:
            try:
                result = await self.add_token(
                    token=config.TWITCH_OAUTH_TOKEN,
                    refresh=config.TWITCH_REFRESH_TOKEN,
                )
                logger.info(
                    "✅ User Token добавлен (client_id=%s, user_id=%s)",
                    result.client_id,
                    result.user_id,
                )
            except Exception:
                logger.exception("❌ Ошибка при добавлении User Token")
        else:
            logger.warning("⚠️  TWITCH_OAUTH_TOKEN не указан!")

        try:
            chat_sub = ChatMessageSubscription(
                broadcaster_user_id=self._broadcaster_id,
                user_id=config.TWITCH_BOT_ID,
            )
            result = await self.subscribe_websocket(chat_sub)
            logger.info("✅ Подписка на чат (EventSub) создана: %s", result)
        except Exception:
            logger.exception("❌ Не удалось создать подписку на чат")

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

    async def event_message(self, payload) -> None:
        """Обрабатывает все сообщения в чате (EventSub)."""
        # if payload.chatter and payload.chatter.id == self.bot_id:
        #     return

        # if payload.source_broadcaster is not None:
        #     return

        # 1. ПРОВЕРЯЕМ, ЕСТЬ ЛИ У СООБЩЕНИЯ ЯРЛЫК НАГРАДЫ ЗА БАЛЛЫ
        # В TwitchIO v3 ID награды лежит в атрибуте channel_points_custom_reward_id
        logger.info(f"сообщение: {payload}")

        reward_id = payload.channel_points_id

        # Если атрибута нет, пробуем старое название (на всякий случай)
        if not reward_id:
            reward_id = getattr(payload, 'channel_points_animation_id', None)

        logger.info(f"🚨 АКТИВИРОВАНА НАГРАДА! ID: {reward_id} | Текст: {payload.text}")

        # 2. ЕСЛИ СООБЩЕНИЕ ОТПРАВЛЕНО ЗА БАЛЛЫ
        # if reward_id:
        #     # Проверяем, совпадает ли ID награды с нашим в конфиге
        #     # (Если в конфиге пока пусто "", реагируем на любую награду)
        #     if reward_id == config.TWITCH_REWARD_ID:
        #         user_name = payload.chatter.name if payload.chatter else "Unknown"
        #         await self._process_song_request(payload.text, user_name, payload.chatter)
        #         return  # Прерываем, чтобы не обрабатывать текст как обычную команду (!sr)

        logger.debug(
            "[%s] %s: %s",
            payload.broadcaster.name if payload.broadcaster else "?",
            payload.chatter.name if payload.chatter else "?",
            payload.text,
        )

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

    async def _send_chat(self, message: str) -> None:
        """Отправляет сообщение в чат канала."""
        try:
            broadcaster = self.create_partialuser(user_id=self._broadcaster_id)
            await broadcaster.send_message(
                message=message,
                sender=self.bot_id,
            )
        except Exception:
            logger.exception("Ошибка отправки сообщения в чат: %s", message)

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