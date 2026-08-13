class DonationScene {
    constructor() {
        this.scene = document.getElementById('donation-scene');
        this.name = document.getElementById('donor-name');
        this.amount = document.getElementById('donation-amount');
        this.reply = document.getElementById('ai-reply');
        this.connectionState = document.getElementById('connection-state');
        document.querySelector('.eyebrow').textContent = 'AI \u043e\u0442\u0432\u0435\u0447\u0430\u0435\u0442 \u043d\u0430 \u0434\u043e\u043d\u0430\u0442';
        this.queue = [];
        this.playing = false;
        this.ws = null;
        this.reconnectDelay = 1000;
        this.hideConnectionTimer = null;

        this.connect();
        this.maybeShowPreview();
    }

    connect() {
        const params = new URLSearchParams(window.location.search);
        const port = params.get('wsPort') || '8765';
        let host = window.location.hostname;
        if (!host || host === 'localhost' || host === '::1') host = '127.0.0.1';

        this.showConnection('Подключение:');
        this.showConnection('\u041f\u043e\u0434\u043a\u043b\u044e\u0447\u0435\u043d\u0438\u0435\u2026');

        try {
            this.ws = new WebSocket('ws://' + host + ':' + port);
        } catch (error) {
            this.scheduleReconnect();
            return;
        }

        this.ws.onopen = () => {
            this.reconnectDelay = 1000;
            this.showConnection('Подключено', 1600);
            this.showConnection('\u041f\u043e\u0434\u043a\u043b\u044e\u0447\u0435\u043d\u043e', 1600);
        };

        this.ws.onmessage = (event) => {
            try {
                const message = JSON.parse(event.data);
                if (message.type === 'donation_ai_response' && message.data) {
                    this.enqueue(message.data);
                }
            } catch (error) {
                console.error('[Donation overlay] Invalid WebSocket message', error);
            }
        };

        this.ws.onclose = () => {
            this.showConnection('Нет связи с ботом');
            this.showConnection('\u041d\u0435\u0442 \u0441\u0432\u044f\u0437\u0438 \u0441 \u0431\u043e\u0442\u043e\u043c');
            this.scheduleReconnect();
        };
    }

    scheduleReconnect() {
        window.setTimeout(() => this.connect(), this.reconnectDelay);
        this.reconnectDelay = Math.min(this.reconnectDelay * 2, 15000);
    }

    showConnection(text, hideAfter = 0) {
        window.clearTimeout(this.hideConnectionTimer);
        this.connectionState.textContent = text;
        this.connectionState.classList.add('is-visible');
        if (hideAfter) {
            this.hideConnectionTimer = window.setTimeout(() => {
                this.connectionState.classList.remove('is-visible');
            }, hideAfter);
        }
    }

    enqueue(data) {
        this.queue.push({
            username: String(data.username || 'Аноним'),
            username: String(data.username || '\u0410\u043d\u043e\u043d\u0438\u043c'),
            amount: String(data.amount || ''),
            currency: String(data.currency || ''),
            reply: String(data.reply || ''),
            durationMs: Math.max(3000, Number(data.duration_ms) || 8000),
        });
        this.playNext();
    }

    async playNext() {
        if (this.playing || this.queue.length === 0) return;
        this.playing = true;

        const item = this.queue.shift();
        this.name.textContent = item.username;
        this.amount.textContent = [item.amount, item.currency].filter(Boolean).join(' ');
        this.reply.textContent = item.reply;

        this.scene.classList.remove('is-hidden', 'is-active', 'is-exiting');
        this.scene.setAttribute('aria-hidden', 'false');
        void this.scene.offsetWidth;
        this.scene.classList.add('is-active');

        await this.wait(item.durationMs);
        this.scene.classList.remove('is-active');
        this.scene.classList.add('is-exiting');
        await this.wait(600);

        this.scene.classList.add('is-hidden');
        this.scene.classList.remove('is-exiting');
        this.scene.setAttribute('aria-hidden', 'true');
        this.playing = false;
        this.playNext();
    }

    wait(ms) {
        return new Promise((resolve) => window.setTimeout(resolve, ms));
    }

    maybeShowPreview() {
        const params = new URLSearchParams(window.location.search);
        if (params.get('preview') !== '1') return;
        window.setTimeout(() => this.enqueue({
            username: 'Тестовый донатер',
            amount: '500',
            currency: 'RUB',
            reply: 'Спасибо за донат! Искусственный интеллект одобряет этот великолепный финансовый манёвр.',
            username: '\u0422\u0435\u0441\u0442\u043e\u0432\u044b\u0439 \u0434\u043e\u043d\u0430\u0442\u0435\u0440',
            reply: '\u0421\u043f\u0430\u0441\u0438\u0431\u043e \u0437\u0430 \u0434\u043e\u043d\u0430\u0442! \u0418\u0441\u043a\u0443\u0441\u0441\u0442\u0432\u0435\u043d\u043d\u044b\u0439 \u0438\u043d\u0442\u0435\u043b\u043b\u0435\u043a\u0442 \u043e\u0434\u043e\u0431\u0440\u044f\u0435\u0442 \u044d\u0442\u043e\u0442 \u0432\u0435\u043b\u0438\u043a\u043e\u043b\u0435\u043f\u043d\u044b\u0439 \u0444\u0438\u043d\u0430\u043d\u0441\u043e\u0432\u044b\u0439 \u043c\u0430\u043d\u0451\u0432\u0440.',
            duration_ms: 12000,
        }), 350);
    }
}

document.addEventListener('DOMContentLoaded', () => new DonationScene());
