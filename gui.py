"""
GUI приложение для Twitch Music Bot
Современный интерфейс на CustomTkinter: статус подключения, текущий трек,
очередь, кнопки управления и громкость.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Callable

# --- CustomTkinter с авто-установкой при отсутствии ---------------------------
try:
    import customtkinter as ctk
except ImportError:  # pragma: no cover - выполняется только при первом запуске
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "customtkinter"],
            check=True,
        )
        import customtkinter as ctk
    except Exception:  # noqa: BLE001 - не валим бота, если GUI не поднялся
        ctk = None  # type: ignore[assignment]

import tkinter as tk

if TYPE_CHECKING:
    from queue_manager import QueueManager, Track
    from music_player import MusicPlayer
    from ai_agent import AIAgent

logger = logging.getLogger("music-bot.gui")


# =========================================
# ПАЛИТРА: тёплый графит, кремовый текст, песочный акцент
# =========================================
BG = "#191715"
CARD = "#24211E"
CARD_2 = "#302B26"
STROKE = "#443C34"
ACCENT = "#D9B58C"
ACCENT_HOVER = "#E8C9A5"
TEXT = "#F3EBE1"
MUTED = "#B8AA9B"
GREEN = "#A8BE98"
ORANGE = "#D9B58C"
RED = "#DB9C8E"


class MusicBotGUI:
    """Современный CustomTkinter GUI для управления Twitch Music Bot."""

    def __init__(
        self,
        queue_manager: QueueManager,
        music_player: MusicPlayer,
        loop: asyncio.AbstractEventLoop,
        on_shutdown: Callable[[], None] | None = None,
        ai_agent: "AIAgent | None" = None,
    ) -> None:
        self._queue = queue_manager
        self._player = music_player
        self._loop = loop  # asyncio event loop (работает в другом потоке)
        self._on_shutdown = on_shutdown
        self._ai_agent = ai_agent

        # Флаги подключения
        self._twitch_connected = False
        self._obs_connected = False
        self._overlay_connected = False
        self._ai_working = ai_agent.is_working() if ai_agent else False

        # Регистрируем callbacks очереди
        self._queue.on_track_start(self._on_track_start)
        self._queue.on_track_end(self._on_track_end)
        self._queue.on_queue_update(self._on_queue_update)

        self._root: "ctk.CTk | None" = None
        self._thread: threading.Thread | None = None

        # Для борьбы с лишними перерисовками / гонкой ползунка громкости
        self._last_queue_sig: tuple | None = None
        self._queue_rows: list = []
        self._last_user_vol_ts = 0.0
        self._closing = False

    # --- Управление жизненным циклом ---

    def run(self) -> None:
        """Запускает GUI в текущем потоке (блокирующий вызов)."""
        if ctk is None:
            logger.error(
                "customtkinter недоступен — GUI не запущен. "
                "Установите его: pip install customtkinter"
            )
            return

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self._root = ctk.CTk()
        self._root.title("Twitch Music Bot")
        self._root.geometry("560x860")
        self._root.minsize(480, 740)
        self._root.configure(fg_color=BG)

        self._build_ui()

        # Периодическое обновление статуса
        self._tick_update()

        self._root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._root.mainloop()

    def start_in_thread(self) -> None:
        """Запускает GUI в отдельном потоке (неблокирующий)."""
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def _on_close(self) -> None:
        """Закрытие окна → корректное завершение всей программы."""
        if self._closing:
            return
        self._closing = True

        # 1. Просим основной поток (asyncio) завершиться
        if self._on_shutdown is not None:
            try:
                self._on_shutdown()
            except Exception:
                logger.exception("Ошибка при вызове on_shutdown")

        # 2. Страховка: если корректное завершение зависнет — добиваем процесс

        # The main asyncio loop now completes graceful shutdown and caps wiki
        # persistence in main.py. It must not be terminated from the GUI thread.

        # 3. Закрываем окно
        try:
            if self._root:
                self._root.destroy()
        except Exception:
            pass

    # --- Построение UI ---

    def _build_ui(self) -> None:
        """Компактный пульт: воспроизведение, очередь, настройки агента."""
        root = self._root
        assert root is not None
        self._f_h1 = ctk.CTkFont(family="Segoe UI", size=26, weight="bold")
        self._f_h2 = ctk.CTkFont(family="Segoe UI", size=16, weight="bold")
        self._f_big = ctk.CTkFont(family="Segoe UI", size=23, weight="bold")
        self._f_norm = ctk.CTkFont(family="Segoe UI", size=14)
        self._f_small = ctk.CTkFont(family="Segoe UI", size=12)
        self._f_label = ctk.CTkFont(family="Segoe UI", size=12, weight="bold")
        self._f_btn = ctk.CTkFont(family="Segoe UI", size=14, weight="bold")
        self._f_mono = ctk.CTkFont(family="Consolas", size=12)

        header = ctk.CTkFrame(root, fg_color="transparent")
        header.pack(fill=tk.X, padx=28, pady=(24, 16))
        ctk.CTkLabel(header, text="Twitch Music Bot", font=self._f_h1,
                     text_color=TEXT).pack(anchor=tk.W)
        ctk.CTkLabel(header, text="Музыка твоего эфира", font=self._f_norm,
                     text_color=MUTED).pack(anchor=tk.W)
        connections = ctk.CTkFrame(header, fg_color="transparent")
        connections.pack(fill=tk.X, pady=(12, 0))
        self._status_twitch = self._make_pill(connections, "Twitch")
        self._status_obs = self._make_pill(connections, "OBS")
        self._status_overlay = self._make_pill(connections, "Overlay")
        self._status_ai = self._make_pill(connections, "AI")

        # Нижняя панель закреплена, очередь занимает оставшееся пространство.
        settings = ctk.CTkFrame(root, fg_color="transparent")
        settings.pack(side=tk.BOTTOM, fill=tk.X, padx=28, pady=(12, 20))
        ctk.CTkFrame(settings, height=1, fg_color=STROKE).pack(fill=tk.X, pady=(0, 12))
        ctk.CTkLabel(settings, text="Чат-агент", font=self._f_h2,
                     text_color=TEXT).pack(anchor=tk.W, pady=(0, 10))
        switch_style = dict(
            font=self._f_small, text_color=TEXT, text_color_disabled=MUTED,
            fg_color=STROKE, progress_color=ACCENT,
            button_color=TEXT, button_hover_color=ACCENT_HOVER,
            switch_width=34, switch_height=18,
        )
        self._ai_switch = ctk.CTkSwitch(
            settings, text="AI-ответы (!ai)", command=self._on_ai_toggle, **switch_style,
        )
        if self._ai_agent is not None and self._ai_agent.available():
            if self._ai_agent.enabled:
                self._ai_switch.select()
        else:
            self._ai_switch.configure(state="disabled", text="AI-ответы (нет API-ключа)")
        self._ai_switch.pack(anchor=tk.W, pady=(0, 10))
        self._autonomous_switch = ctk.CTkSwitch(
            settings, text="Автономные ответы (нет API-ключа)",
            command=self._on_autonomous_toggle, state="disabled", **switch_style,
        )
        self._autonomous_switch.pack(anchor=tk.W)

        player = ctk.CTkFrame(root, fg_color=CARD, corner_radius=16)
        player.pack(fill=tk.X, padx=24)
        heading = ctk.CTkFrame(player, fg_color="transparent")
        heading.pack(fill=tk.X, padx=20, pady=(16, 8))
        ctk.CTkLabel(heading, text="Сейчас играет", font=self._f_norm,
                     text_color=MUTED).pack(side=tk.LEFT)
        self._playback_state = ctk.CTkLabel(
            heading, text="Ожидание", font=self._f_small, text_color=ACCENT,
        )
        self._playback_state.pack(side=tk.RIGHT)
        self._np_title = ctk.CTkLabel(
            player, text="Музыка на подходе", font=self._f_big, text_color=TEXT,
            anchor=tk.W, justify=tk.LEFT, wraplength=440,
        )
        self._np_title.pack(fill=tk.X, padx=20)
        self._np_info = ctk.CTkLabel(
            player, text="Зрители могут заказать трек за баллы канала",
            font=self._f_small, text_color=MUTED, anchor=tk.W, wraplength=440,
            justify=tk.LEFT,
        )
        self._np_info.pack(fill=tk.X, padx=20, pady=(4, 16))
        ctrl = ctk.CTkFrame(player, fg_color="transparent")
        ctrl.pack(fill=tk.X, padx=20)
        ctrl.columnconfigure((0, 1), weight=1, uniform="controls")
        self._btn_pause = ctk.CTkButton(
            ctrl, text="Пауза", font=self._f_btn, height=42, corner_radius=8,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color=BG,
            text_color_disabled=STROKE, command=self._on_pause_click,
        )
        self._btn_pause.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._btn_skip = ctk.CTkButton(
            ctrl, text="Пропустить", font=self._f_btn, height=42, corner_radius=8,
            fg_color=CARD_2, hover_color=STROKE, text_color=TEXT,
            text_color_disabled=MUTED, command=self._on_skip_click,
        )
        self._btn_skip.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        volume = ctk.CTkFrame(player, fg_color="transparent")
        volume.pack(fill=tk.X, padx=20, pady=(16, 18))
        ctk.CTkLabel(volume, text="Громкость", font=self._f_small,
                     text_color=MUTED).pack(side=tk.LEFT, padx=(0, 14))
        self._volume_label = ctk.CTkLabel(
            volume, text=f"{self._player.volume}%", width=42,
            font=self._f_mono, text_color=TEXT,
        )
        self._volume_label.pack(side=tk.RIGHT, padx=(12, 0))
        self._volume_slider = ctk.CTkSlider(
            volume, from_=0, to=100, number_of_steps=100, height=16,
            fg_color=STROKE, progress_color=ACCENT, button_color=ACCENT,
            button_hover_color=ACCENT_HOVER, command=self._on_volume_slider,
        )
        self._volume_slider.set(self._player.volume)
        self._volume_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        upcoming = ctk.CTkFrame(root, fg_color="transparent")
        upcoming.pack(fill=tk.X, padx=28, pady=(18, 8))
        ctk.CTkLabel(upcoming, text="Далее", font=self._f_small,
                     text_color=MUTED).pack(anchor=tk.W)
        self._next_title = ctk.CTkLabel(
            upcoming, text="Пока нет заявок", font=self._f_norm, text_color=TEXT,
            anchor=tk.W, justify=tk.LEFT, wraplength=460,
        )
        self._next_title.pack(fill=tk.X)
        self._next_info = ctk.CTkLabel(
            upcoming, text="", font=self._f_small, text_color=MUTED, anchor=tk.W,
        )
        self._next_info.pack(fill=tk.X)
        q_head = ctk.CTkFrame(root, fg_color="transparent")
        q_head.pack(fill=tk.X, padx=28, pady=(8, 8))
        ctk.CTkLabel(q_head, text="Очередь", font=self._f_h2,
                     text_color=TEXT).pack(side=tk.LEFT)
        self._queue_label = ctk.CTkLabel(
            q_head, text="0 треков", font=self._f_small, text_color=MUTED,
        )
        self._queue_label.pack(side=tk.RIGHT)
        self._queue_list = ctk.CTkScrollableFrame(
            root, fg_color=BG, corner_radius=0, height=100,
            scrollbar_button_color=STROKE, scrollbar_button_hover_color=MUTED,
        )
        self._queue_list.pack(fill=tk.BOTH, expand=True, padx=22)
        root.bind("<Configure>", self._on_resize)

    def _on_resize(self, event) -> None:
        """Перенос текста следует ширине окна, включая масштабирование DPI."""
        if event.widget is not self._root:
            return
        width = int(event.width / self._np_title._get_widget_scaling())
        if width == getattr(self, "_last_layout_width", None):
            return
        self._last_layout_width = width
        self._np_title.configure(wraplength=max(280, width - 88))
        self._np_info.configure(wraplength=max(280, width - 88))
        self._next_title.configure(wraplength=max(280, width - 56))

    def _make_pill(self, parent, name: str) -> dict:
        """Сдержанный индикатор подключения с названием сервиса."""
        pill = ctk.CTkFrame(parent, fg_color="transparent")
        pill.pack(side=tk.LEFT, padx=(0, 16))
        dot = ctk.CTkLabel(pill, text="", width=6, height=6,
                           corner_radius=3, fg_color=MUTED)
        dot.pack(side=tk.LEFT, padx=(0, 6))
        label = ctk.CTkLabel(pill, text=name, font=self._f_small, text_color=MUTED)
        label.pack(side=tk.LEFT)
        return {"dot": dot, "label": label, "name": name}

    # --- Обработчики кнопок ---

    def _on_pause_click(self) -> None:
        asyncio.run_coroutine_threadsafe(self._player.pause(), self._loop)

    def _on_skip_click(self) -> None:
        asyncio.run_coroutine_threadsafe(self._player.skip(), self._loop)

    def _on_volume_slider(self, value: float) -> None:
        vol = int(round(value))
        self._last_user_vol_ts = time.time()
        self._volume_label.configure(text=f"{vol}%")
        if vol != self._player.volume:
            asyncio.run_coroutine_threadsafe(self._player.set_volume(vol), self._loop)

    def _on_ai_toggle(self) -> None:
        """Переключатель AI-ответов: включает/выключает обработку !ai."""
        if self._ai_agent is None:
            return
        self._ai_agent.enabled = bool(self._ai_switch.get())
        self._ai_working = self._ai_agent.is_working()
        logger.info("AI-ответы %s из GUI", "включены" if self._ai_agent.enabled else "выключены")
        self._schedule_ui_update()

    def _on_autonomous_toggle(self) -> None:
        """Независимый, неперсистентный переключатель самостоятельных ответов."""
        if self._ai_agent is None:
            return
        enabled = bool(self._autonomous_switch.get())
        if enabled and not self._ai_agent.autonomous_available():
            self._autonomous_switch.deselect()
            enabled = False
        self._ai_agent.autonomous_enabled = enabled
        logger.info(
            "AI автономные ответы %s из GUI",
            "включены" if enabled else "выключены",
        )
        self._schedule_ui_update()

    # --- Обновление статусов (thread-safe) ---

    def set_twitch_status(self, connected: bool) -> None:
        self._twitch_connected = connected
        self._schedule_ui_update()

    def set_obs_status(self, connected: bool) -> None:
        self._obs_connected = connected
        self._schedule_ui_update()

    def set_overlay_status(self, connected: bool) -> None:
        self._overlay_connected = connected
        self._schedule_ui_update()

    def set_ai_status(self, working: bool) -> None:
        self._ai_working = working
        self._schedule_ui_update()

    # --- Callbacks от QueueManager ---

    async def _on_track_start(self, track: Track) -> None:
        self._schedule_ui_update()

    async def _on_track_end(self, track: Track) -> None:
        self._schedule_ui_update()

    async def _on_queue_update(self) -> None:
        self._schedule_ui_update()

    # --- Планирование обновления UI в главном потоке ---

    def _schedule_ui_update(self) -> None:
        if self._root and not self._closing:
            try:
                self._root.after(0, self._update_ui)
            except Exception:
                pass

    def _tick_update(self) -> None:
        self._update_ui()
        if self._root and not self._closing:
            self._root.after(2000, self._tick_update)

    def _update_ui(self) -> None:
        if not self._root or self._closing:
            return
        try:
            self._update_statuses()
            self._update_now_playing()
            self._update_next_track()
            self._update_queue()
            self._update_controls()
        except Exception as e:
            logger.exception("Ошибка при обновлении UI: %s", e)

    def _update_statuses(self) -> None:
        def paint(pill: dict, connected: bool, ok_text: str, off_text: str,
                  off_color: str) -> None:
            color = GREEN if connected else off_color
            pill["dot"].configure(fg_color=color)
            pill["label"].configure(text=ok_text if connected else off_text)

        paint(self._status_twitch, self._twitch_connected, "Twitch", "Twitch", RED)
        paint(self._status_obs, self._obs_connected, "OBS", "OBS", ORANGE)
        paint(self._status_overlay, self._overlay_connected, "Overlay", "Overlay", ORANGE)
        paint(self._status_ai, self._ai_working, "AI", "AI", RED)
        if self._ai_agent is not None:
            available = self._ai_agent.autonomous_available()
            if available:
                self._autonomous_switch.configure(
                    state="normal",
                    text="Автономные ответы",
                )
            else:
                if self._autonomous_switch.get():
                    self._autonomous_switch.deselect()
                    self._ai_agent.autonomous_enabled = False
                suffix = (
                    "нет API-ключа"
                    if not self._ai_agent.available()
                    else "модель загружается"
                )
                self._autonomous_switch.configure(
                    state="disabled",
                    text=f"Автономные ответы ({suffix})",
                )

    def _update_now_playing(self) -> None:
        current = self._queue.current
        if current:
            self._np_title.configure(text=current.display_name)
            info_parts = []
            if current.duration > 0:
                info_parts.append(current.duration_str)
            info_parts.append(f"заказ от @{current.requester}")
            self._np_info.configure(text="   •   ".join(info_parts))
            self._playback_state.configure(text="На паузе" if self._player.is_paused else "Воспроизведение")
        else:
            self._np_title.configure(text="Музыка на подходе")
            self._np_info.configure(text="Зрители могут заказать трек за баллы канала")
            self._playback_state.configure(text="Ожидание")

    def _update_next_track(self) -> None:
        queue = self._queue.queue
        if queue:
            next_t = queue[0]
            self._next_title.configure(text=next_t.display_name)
            info_parts = []
            if next_t.duration > 0:
                info_parts.append(next_t.duration_str)
            info_parts.append(f"@{next_t.requester}")
            self._next_info.configure(text="   •   ".join(info_parts))
        else:
            self._next_title.configure(text="Пока нет заявок")
            self._next_info.configure(text="")

    def _update_queue(self) -> None:
        queue = self._queue.queue
        length = self._queue.queue_length

        if length % 10 == 1 and length % 100 != 11:
            word = "трек"
        elif 2 <= length % 10 <= 4 and not 12 <= length % 100 <= 14:
            word = "трека"
        else:
            word = "треков"
        self._queue_label.configure(text=f"{length} {word}")

        # Перерисовываем список только если он изменился (избегаем мерцания)
        sig = tuple((t.display_name, t.requester, t.duration) for t in queue)
        if sig == self._last_queue_sig:
            return
        self._last_queue_sig = sig

        for w in self._queue_rows:
            w.destroy()
        self._queue_rows.clear()

        if not queue:
            self._queue_empty = ctk.CTkLabel(
                self._queue_list, text="Здесь появятся заявки зрителей", font=self._f_small, text_color=MUTED
            )
            self._queue_empty.pack(pady=16)
            self._queue_rows.append(self._queue_empty)
            return

        for i, track in enumerate(queue, 1):
            row = ctk.CTkFrame(
                self._queue_list, fg_color="transparent", corner_radius=0
            )
            row.pack(fill=tk.X, padx=2, pady=2)

            ctk.CTkLabel(
                row, text=f"{i:02d}", font=self._f_mono, text_color=MUTED, width=26
            ).pack(side=tk.LEFT, padx=(8, 6), pady=6)

            text = track.display_name
            dur = track.duration_str if track.duration > 0 else "—"
            ctk.CTkLabel(row, text=dur, font=self._f_mono, text_color=MUTED,
                         width=48).pack(side=tk.RIGHT, padx=(8, 4))
            info = ctk.CTkFrame(row, fg_color="transparent")
            info.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=4)
            title = ctk.CTkLabel(
                info, text=text, font=self._f_norm, text_color=TEXT,
                anchor=tk.W, justify=tk.LEFT, wraplength=280,
            )
            title.pack(anchor=tk.W, fill=tk.X)
            info.bind("<Configure>", lambda event, label=title: label.configure(
                wraplength=max(120, int(event.width / label._get_widget_scaling()) - 8)
            ))
            ctk.CTkLabel(
                info, text=f"@{track.requester}", font=self._f_small, text_color=MUTED,
                anchor=tk.W,
            ).pack(anchor=tk.W, fill=tk.X)
            self._queue_rows.append(row)

    def _update_controls(self) -> None:
        is_playing = self._queue.is_playing
        is_paused = self._player.is_paused

        if is_paused:
            self._btn_pause.configure(text="Продолжить")
        else:
            self._btn_pause.configure(text="Пауза")

        self._btn_pause.configure(state="normal" if is_playing else "disabled")
        self._btn_skip.configure(state="normal" if is_playing else "disabled")

        # Синхронизируем ползунок громкости (но не мешаем пользователю тащить его)
        if time.time() - self._last_user_vol_ts > 1.5:
            vol = self._player.volume
            if int(round(self._volume_slider.get())) != vol:
                self._volume_slider.set(vol)
            self._volume_label.configure(text=f"{vol}%")
