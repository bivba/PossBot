class MouthEnvelope {
    constructor() { this.open = false; this.quietSince = null; }
    update(rms, now, running = true) {
        if (!running) { this.open = false; this.quietSince = null; }
        else if (rms >= 0.025) { this.open = true; this.quietSince = null; }
        else if (rms < 0.015) {
            this.quietSince ??= now;
            if (now - this.quietSince >= 120) this.open = false;
        } else { this.quietSince = null; }
        return this.open;
    }
}

class DonationScene {
    constructor() {
        this.scene = document.getElementById('donation-scene');
        this.name = document.getElementById('donor-name');
        this.amount = document.getElementById('donation-amount');
        this.reply = document.getElementById('ai-reply');
        this.connectionState = document.getElementById('connection-state');
        this.muted = document.getElementById('mascot-muted');
        this.speaking = document.getElementById('mascot-speak');
        this.current = null;
        this.ws = null;
        this.context = null;
        this.reconnectDelay = 1000;
        this.completed = new Set();
        this.imagesReady = Promise.all([this.muted, this.speaking].map(image => image.decode()));
        // Handle preload failure immediately, even before a donation arrives.
        this.imagesReady.catch(error => console.error('[Donation] Image preload failed', error));
        const params = new URLSearchParams(location.search);
        this.preview = params.get('preview') === '1';
        if (this.preview) {
            this.showConnection('Предпросмотр — нажмите для воспроизведения');
            const start = () => {
                this.showConnection('Предпросмотр', 1500);
                this.play({response_id: 'preview-' + Date.now(), username: 'Тестовый донатер',
                    amount: '500', currency: 'RUB', reply: 'Проверка голоса и движения рта персонажа.',
                    audio_url: '/donation-preview.wav', duration_ms: 8000});
            };
            document.addEventListener('click', start);
            // OBS permits autoplay; a normal browser may require the click above.
            start();
        } else {
            this.watchVisibility();
            this.connect();
        }
    }

    watchVisibility() {
        this.inOBS = Boolean(window.obsstudio);
        // OBS provides no initial active-state getter. Page visibility is the
        // initial fallback; subsequent OBS events distinguish program/preview.
        this.sourceVisible = !document.hidden;
        this.sourceActive = null;
        document.addEventListener('visibilitychange', () => {
            this.sourceVisible = !document.hidden;
            this.sendStatus();
        });
        window.addEventListener('obsSourceVisibleChanged', event => {
            this.sourceVisible = event.detail.visible;
            this.sendStatus();
        });
        window.addEventListener('obsSourceActiveChanged', event => {
            this.sourceActive = event.detail.active;
            this.sendStatus();
        });
    }

    sendStatus(type = 'donation_status') {
        if (this.ws?.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify({type, obs: this.inOBS,
                visible: this.sourceVisible, active: this.sourceActive}));
        }
    }

    async connect() {
        let port = new URLSearchParams(location.search).get('wsPort');
        if (!port) {
            try { port = (await (await fetch('/ws-config')).json()).ws_port; }
            catch { port = 8765; }
        }
        const host = !location.hostname || ['localhost', '::1'].includes(location.hostname)
            ? '127.0.0.1' : location.hostname;
        this.showConnection('Подключение…');
        const ws = this.ws = new WebSocket('ws://' + host + ':' + port);
        ws.onopen = () => {
            this.reconnectDelay = 1000;
            this.sendStatus('donation_register');
            this.showConnection('Подключено', 1600);
        };
        ws.onmessage = event => {
            try {
                const message = JSON.parse(event.data);
                if (message.type === 'donation_ai_response' && message.data) this.play(message.data);
                if (message.type === 'donation_cancel' && this.current?.id === message.response_id) this.cancel();
            } catch (error) { console.error('[Donation] Invalid message', error); }
        };
        ws.onclose = () => {
            this.cancel();
            this.showConnection('Нет связи с ботом');
            setTimeout(() => this.connect(), this.reconnectDelay);
            this.reconnectDelay = Math.min(this.reconnectDelay * 2, 15000);
        };
        ws.onerror = () => ws.close();
    }

    showConnection(text, hideAfter = 0) {
        clearTimeout(this.connectionTimer);
        this.connectionState.textContent = text;
        this.connectionState.classList.add('is-visible');
        if (hideAfter) this.connectionTimer = setTimeout(() =>
            this.connectionState.classList.remove('is-visible'), hideAfter);
    }

    acknowledge(type, id, extra = {}) {
        if (!this.preview && this.ws?.readyState === WebSocket.OPEN)
            this.ws.send(JSON.stringify({type, response_id: id, ...extra}));
    }

    mouth(open) {
        this.muted.style.visibility = open ? 'hidden' : 'visible';
        this.speaking.style.visibility = open ? 'visible' : 'hidden';
    }

    hide() {
        this.mouth(false);
        this.scene.classList.add('is-hidden');
        this.scene.classList.remove('is-active', 'is-exiting');
        this.scene.setAttribute('aria-hidden', 'true');
    }

    cancel() {
        const item = this.current;
        if (!item) return;
        item.cancelled = true;
        item.abort.abort();
        item.finishAudio?.();
        this.stopAudio(item);
        this.current = null;
        this.hide();
    }

    stopAudio(item) {
        cancelAnimationFrame(item.frame);
        clearTimeout(item.watchdog);
        if (item.source) {
            item.source.onended = null;
            try { item.source.stop(); } catch {}
            item.source.disconnect();
            item.source = null;
        }
        item.analyser?.disconnect();
        if (this.current === item) this.mouth(false);
    }

    async audio(item, url) {
        this.context ||= new AudioContext();
        const context = this.context;
        let timer;
        try {
            await Promise.race([
                (async () => {
                    await context.resume();
                    const response = await fetch(url, {signal: item.abort.signal});
                    if (!response.ok) throw new Error('Audio HTTP ' + response.status);
                    item.buffer = await context.decodeAudioData(await response.arrayBuffer());
                })(),
                new Promise((_, reject) => { timer = setTimeout(() => {
                    item.abort.abort(); reject(new Error('Audio loading timeout'));
                }, 15000); }),
            ]);
        } finally { clearTimeout(timer); }
        if (item.cancelled) return;
        const source = item.source = context.createBufferSource();
        const analyser = item.analyser = context.createAnalyser();
        analyser.fftSize = 2048;
        source.buffer = item.buffer;
        source.connect(analyser);
        analyser.connect(context.destination);
        const samples = new Float32Array(analyser.fftSize);
        const envelope = new MouthEnvelope();
        const animate = now => {
            if (item.cancelled || !item.source) return;
            analyser.getFloatTimeDomainData(samples);
            const rms = Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length);
            this.mouth(envelope.update(rms, now, context.state === 'running'));
            item.frame = requestAnimationFrame(animate);
        };
        await new Promise((resolve, reject) => {
            item.finishAudio = resolve;
            source.onended = resolve;
            item.watchdog = setTimeout(() => reject(new Error('Audio playback timeout')),
                (item.buffer.duration + 5) * 1000);
            source.start();
            item.frame = requestAnimationFrame(animate);
        });
    }

    async play(data) {
        const id = String(data.response_id || '');
        if (!id) return;
        if (this.completed.has(id)) { this.acknowledge('donation_finished', id); return; }
        if (this.current) {
            if (this.current.id !== id) this.acknowledge('donation_failed', id, {reason: 'busy'});
            return;
        }
        const item = this.current = {id, abort: new AbortController(), cancelled: false};
        let fallback = !data.audio_url;
        try {
            await this.imagesReady.catch(() => {});
            if (item.cancelled) return;
            this.name.textContent = String(data.username || 'Аноним');
            this.amount.textContent = [data.amount, data.currency].filter(Boolean).join(' ');
            this.reply.textContent = String(data.reply || '');
            this.reply.classList.toggle('is-long', this.reply.textContent.length > 180);
            this.reply.classList.toggle('is-very-long', this.reply.textContent.length > 300);
            this.mouth(false);
            this.scene.classList.remove('is-hidden', 'is-active', 'is-exiting');
            this.scene.setAttribute('aria-hidden', 'false');
            void this.scene.offsetWidth;
            this.scene.classList.add('is-active');
            this.acknowledge('donation_started', id);
            if (data.audio_url) {
                try { await this.audio(item, data.audio_url); }
                catch (error) {
                    fallback = true;
                    console.error('[Donation] Text fallback', error);
                } finally { this.stopAudio(item); }
            }
            if (item.cancelled) return;
            if (fallback) await new Promise(resolve => setTimeout(resolve, Math.max(3000, Number(data.duration_ms) || 8000)));
            if (item.cancelled) return;
            this.scene.classList.remove('is-active');
            this.scene.classList.add('is-exiting');
            await new Promise(resolve => setTimeout(resolve, 600));
            if (item.cancelled) return;
            this.hide();
            this.completed.add(id);
            if (this.completed.size > 200) this.completed.delete(this.completed.values().next().value);
            this.acknowledge('donation_finished', id, {text_fallback: fallback});
        } catch (error) {
            console.error('[Donation] Playback failed', error);
            this.acknowledge('donation_failed', id);
        } finally {
            if (this.current === item) {
                this.stopAudio(item);
                this.hide();
                this.current = null;
            }
        }
    }
}

document.addEventListener('DOMContentLoaded', () => { window.donationScene = new DonationScene(); });
