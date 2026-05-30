/**
 * Twitch Music Bot — Overlay Client
 * Подключается к WebSocket серверу и обновляет UI
 */

class MusicOverlay {
    constructor() {
        this.ws = null;
        this.reconnectDelay = 1000;
        this.maxReconnectDelay = 30000;
        this.state = {
            current: null,
            is_playing: false,
            queue: [],
            queue_length: 0,
        };

        // DOM элементы
        this.overlay = document.getElementById('overlay');
        this.trackTitle = document.getElementById('track-title');
        this.trackRequester = document.getElementById('track-requester');
        this.queueList = document.getElementById('queue-list');
        this.queuePreview = document.getElementById('queue-preview');
        this.barsContainer = document.querySelector('.music-icon');

        this.connect();
    }

    // --- WebSocket ---

    connect() {
        // Определяем порт WebSocket
        const wsPort = this.getWsPort();
        const wsUrl = `ws://localhost:${wsPort}`;

        console.log(`[Overlay] Подключение к ${wsUrl}...`);

        try {
            this.ws = new WebSocket(wsUrl);
        } catch (e) {
            console.error('[Overlay] Ошибка создания WebSocket:', e);
            this.scheduleReconnect();
            return;
        }

        this.ws.onopen = () => {
            console.log('[Overlay] WebSocket подключён');
            this.reconnectDelay = 1000;
        };

        this.ws.onmessage = (event) => {
            try {
                const msg = JSON.parse(event.data);
                this.handleMessage(msg);
            } catch (e) {
                console.error('[Overlay] Ошибка парсинга сообщения:', e);
            }
        };

        this.ws.onclose = () => {
            console.log('[Overlay] WebSocket отключён');
            this.scheduleReconnect();
        };

        this.ws.onerror = (err) => {
            console.error('[Overlay] WebSocket ошибка:', err);
        };
    }

    getWsPort() {
        // Пытаемся получить порт из конфига
        const params = new URLSearchParams(window.location.search);
        return params.get('wsPort') || '8765';
    }

    scheduleReconnect() {
        setTimeout(() => {
            this.reconnectDelay = Math.min(this.reconnectDelay * 2, this.maxReconnectDelay);
            this.connect();
        }, this.reconnectDelay);
    }

    handleMessage(msg) {
        switch (msg.type) {
            case 'state':
                this.updateState(msg.data);
                break;
            case 'track_start':
                this.onTrackStart(msg.data);
                break;
            case 'track_end':
                this.onTrackEnd(msg.data);
                break;
        }
    }

    // --- UI Updates ---

    updateState(state) {
        this.state = state;

        if (state.current && state.is_playing) {
            this.showNowPlaying(state.current);
        } else {
            this.hideNowPlaying();
        }

        this.updateQueue(state.queue, state.queue_length);
    }

    onTrackStart(track) {
        this.showNowPlaying(track, true);
    }

    onTrackEnd(track) {
        this.hideNowPlaying(true);
    }

    showNowPlaying(track, animate = false) {
        this.trackTitle.textContent = track.display_name || track.title;
        this.trackRequester.textContent = track.requester
            ? `заказ от ${track.requester}`
            : '';

        // Анимация эквалайзера
        this.barsContainer.classList.add('playing');
        this.barsContainer.classList.remove('paused');

        // Показываем overlay
        this.overlay.classList.remove('hidden');
        this.overlay.classList.add('visible');

        // Анимация появления
        if (animate) {
            const np = this.overlay.querySelector('.now-playing');
            np.classList.remove('track-enter', 'track-exit');
            // Force reflow
            void np.offsetWidth;
            np.classList.add('track-enter');
        }

        // Скролл длинных названий
        this.checkScrollNeeded();
    }

    hideNowPlaying(animate = false) {
        if (animate) {
            const np = this.overlay.querySelector('.now-playing');
            np.classList.remove('track-enter');
            np.classList.add('track-exit');

            setTimeout(() => {
                this.overlay.classList.remove('visible');
                this.overlay.classList.add('hidden');
                this.barsContainer.classList.remove('playing');
                this.barsContainer.classList.add('paused');
            }, 300);
        } else {
            this.overlay.classList.remove('visible');
            this.overlay.classList.add('hidden');
            this.barsContainer.classList.remove('playing');
            this.barsContainer.classList.add('paused');
        }
    }

    updateQueue(queue, totalLength) {
        if (!queue || queue.length === 0) {
            this.queuePreview.style.display = 'none';
            return;
        }

        this.queuePreview.style.display = 'block';
        this.queueList.innerHTML = '';

        const maxShow = 3;
        const showItems = queue.slice(0, maxShow);

        showItems.forEach((item, i) => {
            const div = document.createElement('div');
            div.className = 'queue-item';
            div.innerHTML = `
                <span class="queue-position">${i + 1}</span>
                <span class="queue-title">${this.escapeHtml(item.display_name || item.title)}</span>
                <span class="queue-requester">@${this.escapeHtml(item.requester || '?')}</span>
            `;
            this.queueList.appendChild(div);
        });

        if (totalLength > maxShow) {
            const more = document.createElement('div');
            more.className = 'queue-more';
            more.textContent = `+ ещё ${totalLength - maxShow} в очереди`;
            this.queueList.appendChild(more);
        }
    }

    checkScrollNeeded() {
        // Проверяем, нужно ли скроллить название трека
        requestAnimationFrame(() => {
            const titleEl = this.trackTitle;
            if (titleEl.scrollWidth > titleEl.clientWidth) {
                // Дублируем текст для бесшовного скролла
                const text = titleEl.textContent;
                titleEl.textContent = `${text}  •  ${text}`;
                titleEl.classList.add('scrolling');
            } else {
                titleEl.classList.remove('scrolling');
            }
        });
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
}

// Инициализация при загрузке
document.addEventListener('DOMContentLoaded', () => {
    new MusicOverlay();
});
