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

from config import config

if TYPE_CHECKING:
    from queue_manager import QueueManager, Track
    from music_player import MusicPlayer
    from ai_agent import AIAgent

logger = logging.getLogger("music-bot.gui")


# =========================================
# ПАЛИТРА (тёмная тема в стиле Twitch)
# =========================================
BG = "#0e0e10"
CARD = "#18181b"
CARD_2 = "#1f1f23"
STROKE = "#2a2a30"
ACCENT = "#9147ff"
ACCENT_HOVER = "#772ce8"
TEXT = "#efeff1"
MUTED = "#adadb8"
GREEN = "#00c389"
ORANGE = "#f5a623"
RED = "#ec4245"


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
        self._root.title("🎵 Twitch Music Bot")
        self._root.geometry("480x820")
        self._root.minsize(440, 640)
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
        """Создаёт все элементы интерфейса."""
        root = self._root
        assert root is not None

        # Шрифты (создаём после появления root)
        self._f_h1 = ctk.CTkFont(family="Segoe UI", size=20, weight="bold")
        self._f_h2 = ctk.CTkFont(family="Segoe UI", size=15, weight="bold")
        self._f_big = ctk.CTkFont(family="Segoe UI", size=16, weight="bold")
        self._f_norm = ctk.CTkFont(family="Segoe UI", size=13)
        self._f_small = ctk.CTkFont(family="Segoe UI", size=12)
        self._f_label = ctk.CTkFont(family="Segoe UI", size=11, weight="bold")
        self._f_btn = ctk.CTkFont(family="Segoe UI", size=14, weight="bold")
        self._f_mono = ctk.CTkFont(family="Consolas", size=12)

        # --- Шапка ---
        header = ctk.CTkFrame(root, fg_color="transparent")
        header.pack(fill=tk.X, padx=18, pady=(16, 6))
        ctk.CTkLabel(
            header, text="🎵  Twitch Music Bot", font=self._f_h1, text_color=TEXT
        ).pack(anchor=tk.W)
        ctk.CTkLabel(
            header,
            text="Channel Points → YouTube → OBS",
            font=self._f_small,
            text_color=MUTED,
        ).pack(anchor=tk.W)

        # --- Статус подключения ---
        status_card = self._card(root)
        status_card.pack(fill=tk.X, padx=18, pady=6)
        self._section_label(status_card, "СТАТУС ПОДКЛЮЧЕНИЯ")

        pills = ctk.CTkFrame(status_card, fg_color="transparent")
        pills.pack(fill=tk.X, padx=12, pady=(0, 6))
        self._status_twitch = self._make_pill(pills, "Twitch")
        self._status_obs = self._make_pill(pills, "OBS")
        self._status_overlay = self._make_pill(pills, "Overlay")
        self._status_ai = self._make_pill(pills, "AI")

        # Переключатель AI-ответов (!ai)
        ai_row = ctk.CTkFrame(status_card, fg_color="transparent")
        ai_row.pack(fill=tk.X, padx=12, pady=(0, 12))
        self._ai_switch = ctk.CTkSwitch(
            ai_row, text="AI-ответы (!ai)", font=self._f_small, text_color=TEXT,
            progress_color=GREEN, command=self._on_ai_toggle,
        )
        if self._ai_agent is not None and self._ai_agent.available():
            if self._ai_agent.enabled:
                self._ai_switch.select()
        else:
            # Нет ключа OPENROUTER_API_KEY — включать нечего
            self._ai_switch.configure(state="disabled", text="AI-ответы (нет API-ключа)")
        self._ai_switch.pack(side=tk.LEFT)

        # --- Сейчас играет ---
        now_card = self._card(root)
        now_card.pack(fill=tk.X, padx=18, pady=6)
        self._section_label(now_card, "СЕЙЧАС ИГРАЕТ")

        np_body = ctk.CTkFrame(now_card, fg_color="transparent")
        np_body.pack(fill=tk.X, padx=12, pady=(0, 12))
        # Акцентная полоса слева
        np_row = ctk.CTkFrame(np_body, fg_color="transparent")
        np_row.pack(fill=tk.X)
        self._np_accent = ctk.CTkFrame(np_row, width=4, height=46, corner_radius=2, fg_color=ACCENT)
        self._np_accent.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        np_text = ctk.CTkFrame(np_row, fg_color="transparent")
        np_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self._np_title = ctk.CTkLabel(
            np_text, text="—", font=self._f_big, text_color=TEXT,
            anchor=tk.W, justify=tk.LEFT, wraplength=380,
        )
        self._np_title.pack(anchor=tk.W, fill=tk.X)
        self._np_info = ctk.CTkLabel(
            np_text, text="ничего не играет", font=self._f_small,
            text_color=MUTED, anchor=tk.W, justify=tk.LEFT,
        )
        self._np_info.pack(anchor=tk.W, fill=tk.X)

        # --- Кнопки управления ---
        ctrl = ctk.CTkFrame(root, fg_color="transparent")
        ctrl.pack(fill=tk.X, padx=18, pady=6)
        ctrl.columnconfigure(0, weight=1)
        ctrl.columnconfigure(1, weight=1)

        self._btn_pause = ctk.CTkButton(
            ctrl, text="⏸  Пауза", font=self._f_btn, height=42, corner_radius=10,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, command=self._on_pause_click,
        )
        self._btn_pause.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        self._btn_skip = ctk.CTkButton(
            ctrl, text="⏭  Пропустить", font=self._f_btn, height=42, corner_radius=10,
            fg_color=CARD_2, hover_color=STROKE, border_width=1, border_color=STROKE,
            text_color=TEXT, command=self._on_skip_click,
        )
        self._btn_skip.grid(row=0, column=1, sticky="ew", padx=(5, 0))

        # --- Громкость ---
        vol_card = self._card(root)
        vol_card.pack(fill=tk.X, padx=18, pady=6)
        vol_head = ctk.CTkFrame(vol_card, fg_color="transparent")
        vol_head.pack(fill=tk.X, padx=12, pady=(10, 0))
        ctk.CTkLabel(vol_head, text="🔊  ГРОМКОСТЬ", font=self._f_label, text_color=MUTED).pack(side=tk.LEFT)
        self._volume_label = ctk.CTkLabel(
            vol_head, text=f"{self._player.volume}%", font=self._f_h2, text_color=ACCENT
        )
        self._volume_label.pack(side=tk.RIGHT)

        self._volume_slider = ctk.CTkSlider(
            vol_card, from_=0, to=100, number_of_steps=100,
            progress_color=ACCENT, button_color=ACCENT, button_hover_color=ACCENT_HOVER,
            command=self._on_volume_slider,
        )
        self._volume_slider.set(self._player.volume)
        self._volume_slider.pack(fill=tk.X, padx=12, pady=(8, 14))

        # --- Следующий трек ---
        next_card = self._card(root)
        next_card.pack(fill=tk.X, padx=18, pady=6)
        self._section_label(next_card, "СЛЕДУЮЩИЙ ТРЕК")
        self._next_title = ctk.CTkLabel(
            next_card, text="—", font=self._f_norm, text_color=TEXT,
            anchor=tk.W, justify=tk.LEFT, wraplength=400,
        )
        self._next_title.pack(anchor=tk.W, fill=tk.X, padx=12)
        self._next_info = ctk.CTkLabel(
            next_card, text="очередь пуста", font=self._f_small,
            text_color=MUTED, anchor=tk.W,
        )
        self._next_info.pack(anchor=tk.W, fill=tk.X, padx=12, pady=(0, 12))

        # --- Очередь ---
        queue_card = self._card(root)
        queue_card.pack(fill=tk.BOTH, expand=True, padx=18, pady=(6, 16))

        q_head = ctk.CTkFrame(queue_card, fg_color="transparent")
        q_head.pack(fill=tk.X, padx=12, pady=(10, 4))
        ctk.CTkLabel(q_head, text="ОЧЕРЕДЬ", font=self._f_label, text_color=MUTED).pack(side=tk.LEFT)
        self._queue_label = ctk.CTkLabel(
            q_head, text="0 треков", font=self._f_small, text_color=MUTED
        )
        self._queue_label.pack(side=tk.RIGHT)

        self._queue_list = ctk.CTkScrollableFrame(
            queue_card, fg_color=BG, corner_radius=8, height=170
        )
        self._queue_list.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self._queue_empty = ctk.CTkLabel(
            self._queue_list, text="Очередь пуста", font=self._f_small, text_color=MUTED
        )
        self._queue_empty.pack(pady=16)
        # Чтобы первая перерисовка очереди убрала этот placeholder
        self._queue_rows.append(self._queue_empty)

    # --- Хелперы построения ---

    def _card(self, parent) -> "ctk.CTkFrame":
        return ctk.CTkFrame(parent, fg_color=CARD, corner_radius=14, border_width=1, border_color=STROKE)

    def _section_label(self, parent, text: str) -> None:
        ctk.CTkLabel(parent, text=text, font=self._f_label, text_color=MUTED).pack(
            anchor=tk.W, padx=12, pady=(10, 4)
        )

    def _make_pill(self, parent, name: str) -> dict:
        """Создаёт индикатор подключения (точка + текст) и возвращает ссылки."""
        pill = ctk.CTkFrame(parent, fg_color=CARD_2, corner_radius=20)
        pill.pack(side=tk.LEFT, padx=(0, 8), pady=2)
        dot = ctk.CTkLabel(pill, text="●", font=self._f_small, text_color=MUTED)
        dot.pack(side=tk.LEFT, padx=(10, 4), pady=4)
        label = ctk.CTkLabel(pill, text=name, font=self._f_small, text_color=TEXT)
        label.pack(side=tk.LEFT, padx=(0, 12), pady=4)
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
            pill["dot"].configure(text_color=color)
            pill["label"].configure(text=ok_text if connected else off_text)

        paint(self._status_twitch, self._twitch_connected, "Twitch", "Twitch", RED)
        paint(self._status_obs, self._obs_connected, "OBS", "OBS", ORANGE)
        paint(self._status_overlay, self._overlay_connected, "Overlay", "Overlay", ORANGE)
        paint(self._status_ai, self._ai_working, "AI", "AI", RED)

    def _update_now_playing(self) -> None:
        current = self._queue.current
        if current:
            self._np_title.configure(text=current.display_name)
            info_parts = []
            if current.duration > 0:
                info_parts.append(current.duration_str)
            info_parts.append(f"заказ от @{current.requester}")
            self._np_info.configure(text="   •   ".join(info_parts))
            self._np_accent.configure(fg_color=ACCENT)
        else:
            self._np_title.configure(text="—")
            self._np_info.configure(text="ничего не играет")
            self._np_accent.configure(fg_color=STROKE)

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
            self._next_title.configure(text="—")
            self._next_info.configure(text="очередь пуста")

    def _update_queue(self) -> None:
        queue = self._queue.queue
        length = self._queue.queue_length

        if length == 1:
            word = "трек"
        elif 2 <= length <= 4:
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
                self._queue_list, text="Очередь пуста", font=self._f_small, text_color=MUTED
            )
            self._queue_empty.pack(pady=16)
            self._queue_rows.append(self._queue_empty)
            return

        for i, track in enumerate(queue, 1):
            row = ctk.CTkFrame(
                self._queue_list, fg_color=CARD if i % 2 else CARD_2, corner_radius=8
            )
            row.pack(fill=tk.X, padx=2, pady=2)

            ctk.CTkLabel(
                row, text=str(i), font=self._f_label, text_color=ACCENT, width=22
            ).pack(side=tk.LEFT, padx=(8, 6), pady=6)

            text = track.display_name
            dur = f"  [{track.duration_str}]" if track.duration > 0 else ""
            info = ctk.CTkFrame(row, fg_color="transparent")
            info.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=4)
            ctk.CTkLabel(
                info, text=text + dur, font=self._f_small, text_color=TEXT,
                anchor=tk.W, justify=tk.LEFT,
            ).pack(anchor=tk.W, fill=tk.X)
            ctk.CTkLabel(
                info, text=f"@{track.requester}", font=self._f_small, text_color=MUTED,
                anchor=tk.W,
            ).pack(anchor=tk.W, fill=tk.X)
            self._queue_rows.append(row)

    def _update_controls(self) -> None:
        is_playing = self._queue.is_playing
        is_paused = self._player.is_paused

        if is_paused:
            self._btn_pause.configure(text="▶  Продолжить")
        else:
            self._btn_pause.configure(text="⏸  Пауза")

        self._btn_pause.configure(state="normal" if is_playing else "disabled")
        self._btn_skip.configure(state="normal" if is_playing else "disabled")

        # Синхронизируем ползунок громкости (но не мешаем пользователю тащить его)
        if time.time() - self._last_user_vol_ts > 1.5:
            vol = self._player.volume
            if int(round(self._volume_slider.get())) != vol:
                self._volume_slider.set(vol)
            self._volume_label.configure(text=f"{vol}%")
