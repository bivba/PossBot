"""
GUI приложение для Twitch Music Bot
Показывает статус подключения, текущий трек, очередь, кнопки управления
"""

from __future__ import annotations

import asyncio
import logging
import threading
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from config import config

if TYPE_CHECKING:
    from queue_manager import QueueManager, Track
    from music_player import MusicPlayer

logger = logging.getLogger("music-bot.gui")


class MusicBotGUI:
    """Tkinter GUI для управления Twitch Music Bot."""

    def __init__(
        self,
        queue_manager: QueueManager,
        music_player: MusicPlayer,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._queue = queue_manager
        self._player = music_player
        self._loop = loop  # asyncio event loop (работает в другом потоке)

        # Флаги подключения
        self._twitch_connected = False
        self._obs_connected = False
        self._overlay_connected = False

        # Регистрируем callbacks очереди
        self._queue.on_track_start(self._on_track_start)
        self._queue.on_track_end(self._on_track_end)
        self._queue.on_queue_update(self._on_queue_update)

        # Создаём окно в main thread
        self._root: tk.Tk | None = None
        self._thread: threading.Thread | None = None

    # --- Управление жизненным циклом ---

    def run(self) -> None:
        """Запускает GUI в текущем потоке (блокирующий вызов)."""
        self._root = tk.Tk()
        self._root.title("🎵 Twitch Music Bot")
        self._root.geometry("440x560")
        self._root.resizable(True, True)
        self._root.minsize(380, 480)

        self._build_ui()
        self._setup_styles()

        # Периодическое обновление статуса
        self._tick_update()

        self._root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._root.mainloop()

    def start_in_thread(self) -> None:
        """Запускает GUI в отдельном потоке (неблокирующий)."""
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def _on_close(self) -> None:
        """Обработчик закрытия окна."""
        if self._root:
            self._root.destroy()

    # --- Построение UI ---

    def _setup_styles(self) -> None:
        """Настройка стилей ttk."""
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Status.TLabel", font=("Segoe UI", 9))
        style.configure("Title.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Sub.TLabel", font=("Segoe UI", 9), foreground="#888")
        style.configure("Big.TLabel", font=("Segoe UI", 13, "bold"))
        style.configure("Control.TButton", font=("Segoe UI", 10), padding=6)

    def _build_ui(self) -> None:
        """Создаёт все элементы интерфейса."""
        root = self._root
        assert root is not None

        # --- Статус подключения ---
        status_frame = ttk.LabelFrame(root, text="  Статус подключения  ", padding=10)
        status_frame.pack(fill=tk.X, padx=10, pady=(10, 5))

        self._status_twitch = ttk.Label(status_frame, text="⬤ Twitch: подключение...", style="Status.TLabel")
        self._status_twitch.pack(anchor=tk.W, pady=1)

        self._status_obs = ttk.Label(status_frame, text="⬤ OBS: подключение...", style="Status.TLabel")
        self._status_obs.pack(anchor=tk.W, pady=1)

        self._status_overlay = ttk.Label(status_frame, text="⬤ Overlay: подключение...", style="Status.TLabel")
        self._status_overlay.pack(anchor=tk.W, pady=1)

        # --- Текущий трек ---
        now_frame = ttk.LabelFrame(root, text="  Сейчас играет  ", padding=10)
        now_frame.pack(fill=tk.X, padx=10, pady=5)

        self._np_title = ttk.Label(now_frame, text="—", style="Big.TLabel", wraplength=380)
        self._np_title.pack(anchor=tk.W)

        self._np_artist = ttk.Label(now_frame, text="", style="Sub.TLabel")
        self._np_artist.pack(anchor=tk.W)

        self._np_info = ttk.Label(now_frame, text="", style="Sub.TLabel")
        self._np_info.pack(anchor=tk.W, pady=(4, 0))

        # --- Кнопки управления ---
        ctrl_frame = ttk.Frame(root, padding=(10, 5))
        ctrl_frame.pack(fill=tk.X)

        self._btn_pause = ttk.Button(
            ctrl_frame, text="⏸ Пауза", style="Control.TButton",
            command=self._on_pause_click,
        )
        self._btn_pause.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        self._btn_skip = ttk.Button(
            ctrl_frame, text="⏭ Пропустить", style="Control.TButton",
            command=self._on_skip_click,
        )
        self._btn_skip.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        self._btn_vol_down = ttk.Button(
            ctrl_frame, text="🔈", width=3,
            command=self._on_vol_down,
        )
        self._btn_vol_down.pack(side=tk.LEFT, padx=(4, 0))

        self._volume_var = tk.IntVar(value=self._player.volume)
        self._volume_label = ttk.Label(ctrl_frame, text=f"{self._player.volume}%", width=4)
        self._volume_label.pack(side=tk.LEFT)

        self._btn_vol_up = ttk.Button(
            ctrl_frame, text="🔊", width=3,
            command=self._on_vol_up,
        )
        self._btn_vol_up.pack(side=tk.LEFT, padx=(0, 2))

        # --- Следующий трек ---
        next_frame = ttk.LabelFrame(root, text="  Следующий трек  ", padding=10)
        next_frame.pack(fill=tk.X, padx=10, pady=5)

        self._next_title = ttk.Label(next_frame, text="—", style="Title.TLabel", wraplength=380)
        self._next_title.pack(anchor=tk.W)

        self._next_info = ttk.Label(next_frame, text="", style="Sub.TLabel")
        self._next_info.pack(anchor=tk.W)

        # --- Очередь ---
        queue_frame = ttk.LabelFrame(root, text="  Очередь  ", padding=10)
        queue_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 10))

        self._queue_label = ttk.Label(queue_frame, text="0 треков", style="Sub.TLabel")
        self._queue_label.pack(anchor=tk.W)

        # Список очереди с прокруткой
        list_frame = ttk.Frame(queue_frame)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        self._queue_list = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            font=("Segoe UI", 9),
            selectmode=tk.SINGLE,
            activestyle="none",
            relief=tk.FLAT,
            bg="#fafafa",
            highlightthickness=0,
        )
        scrollbar.config(command=self._queue_list.yview)
        self._queue_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # --- Обработчики кнопок ---

    def _on_pause_click(self) -> None:
        """Кнопка Пауза/Продолжить."""
        asyncio.run_coroutine_threadsafe(self._player.pause(), self._loop)

    def _on_skip_click(self) -> None:
        """Кнопка Пропустить."""
        asyncio.run_coroutine_threadsafe(self._player.skip(), self._loop)

    def _on_vol_down(self) -> None:
        """Уменьшить громкость на 10."""
        new_vol = max(0, self._player.volume - 10)
        asyncio.run_coroutine_threadsafe(self._player.set_volume(new_vol), self._loop)
        self._volume_var.set(new_vol)
        self._volume_label.config(text=f"{new_vol}%")

    def _on_vol_up(self) -> None:
        """Увеличить громкость на 10."""
        new_vol = min(100, self._player.volume + 10)
        asyncio.run_coroutine_threadsafe(self._player.set_volume(new_vol), self._loop)
        self._volume_var.set(new_vol)
        self._volume_label.config(text=f"{new_vol}%")

    # --- Обновление статусов ---

    def set_twitch_status(self, connected: bool) -> None:
        """Обновляет статус подключения к Twitch (thread-safe)."""
        self._twitch_connected = connected
        self._schedule_ui_update()

    def set_obs_status(self, connected: bool) -> None:
        """Обновляет статус подключения к OBS (thread-safe)."""
        self._obs_connected = connected
        self._schedule_ui_update()

    def set_overlay_status(self, connected: bool) -> None:
        """Обновляет статус overlay (thread-safe)."""
        self._overlay_connected = connected
        self._schedule_ui_update()

    # --- Callbacks от QueueManager ---

    async def _on_track_start(self, track: Track) -> None:
        """Callback при начале трека — обновляем UI."""
        self._schedule_ui_update()

    async def _on_track_end(self, track: Track) -> None:
        """Callback при окончании трека — обновляем UI."""
        self._schedule_ui_update()

    async def _on_queue_update(self) -> None:
        """Callback при изменении очереди — обновляем UI."""
        self._schedule_ui_update()

    # --- Планирование обновления UI в главном потоке ---

    def _schedule_ui_update(self) -> None:
        """Планирует обновление UI в главном потоке tkinter."""
        if self._root:
            try:
                self._root.after(0, self._update_ui)
            except Exception:
                pass

    def _tick_update(self) -> None:
        """Периодическое обновление UI (каждые 2 секунды)."""
        self._update_ui()
        if self._root:
            self._root.after(2000, self._tick_update)

    def _update_ui(self) -> None:
        """Обновляет все элементы UI на основе текущего состояния."""
        if not self._root:
            return

        try:
            self._update_statuses()
            self._update_now_playing()
            self._update_next_track()
            self._update_queue()
            self._update_controls()
        except Exception as e:
            # ТЕПЕРЬ ОШИБКА БУДЕТ ВИДНА В КОНСОЛИ
            logger.exception("Ошибка при обновлении UI: %s", e)

    def _update_statuses(self) -> None:
        """Обновляет индикаторы подключения."""
        # Twitch
        if self._twitch_connected:
            self._status_twitch.config(text="🟢 Twitch: подключён", foreground="#2e7d32")
        else:
            self._status_twitch.config(text="🔴 Twitch: не подключён", foreground="#c62828")

        # OBS
        if self._obs_connected:
            self._status_obs.config(text="🟢 OBS: подключён", foreground="#2e7d32")
        else:
            self._status_obs.config(text="🟡 OBS: не подключён", foreground="#e65100")

        # Overlay
        if self._overlay_connected:
            self._status_overlay.config(text="🟢 Overlay: подключён", foreground="#2e7d32")
        else:
            self._status_overlay.config(text="🟡 Overlay: ожидание", foreground="#e65100")

    def _update_now_playing(self) -> None:
        """Обновляет блок «Сейчас играет»."""
        current = self._queue.current
        if current:
            self._np_title.config(text=current.title)
            artist_text = current.artist if current.artist else ""
            self._np_artist.config(text=artist_text)
            info_parts = []
            if current.duration > 0:
                info_parts.append(current.duration_str)
            info_parts.append(f"заказ от @{current.requester}")
            self._np_info.config(text="  •  ".join(info_parts))
        else:
            self._np_title.config(text="—")
            self._np_artist.config(text="")
            self._np_info.config(text="ничего не играет")

    def _update_next_track(self) -> None:
        """Обновляет блок «Следующий трек»."""
        queue = self._queue.queue
        if queue:
            next_t = queue[0]
            self._next_title.config(text=next_t.display_name)
            info_parts = []
            if next_t.duration > 0:
                info_parts.append(next_t.duration_str)
            info_parts.append(f"@{next_t.requester}")
            self._next_info.config(text="  •  ".join(info_parts))
        else:
            self._next_title.config(text="—")
            self._next_info.config(text="очередь пуста")

    def _update_queue(self) -> None:
        """Обновляет список очереди."""
        queue = self._queue.queue
        length = self._queue.queue_length
        self._queue_label.config(text=f"{length} {'трек' if length == 1 else 'трека' if 2 <= length <= 4 else 'треков'} в очереди")

        # Обновляем Listbox
        self._queue_list.delete(0, tk.END)
        for i, track in enumerate(queue, 1):
            line = f"{i}. {track.display_name}"
            if track.duration > 0:
                line += f" [{track.duration_str}]"
            line += f"  — @{track.requester}"
            self._queue_list.insert(tk.END, line)

    def _update_controls(self) -> None:
        """Обновляет состояние кнопок."""
        is_playing = self._queue.is_playing
        is_paused = self._player.is_paused

        if is_paused:
            self._btn_pause.config(text="▶ Продолжить")
        else:
            self._btn_pause.config(text="⏸ Пауза")

        self._btn_pause.state(["!disabled"] if is_playing else ["disabled"])
        self._btn_skip.state(["!disabled"] if is_playing else ["disabled"])

        # Громкость
        self._volume_var.set(self._player.volume)
        self._volume_label.config(text=f"{self._player.volume}%")
