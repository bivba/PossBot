from __future__ import annotations

import pathlib
import os
import asyncio
import logging
import wave
from concurrent.futures import ThreadPoolExecutor


def _configure_ffmpeg_dll_directory():
    """Expose shared FFmpeg libraries to the Windows DLL loader."""
    if os.name != "nt":
        return None

    candidates = [pathlib.Path(p) for p in os.get_exec_path() if p]
    # A running IDE may still have the PATH from before WinGet installation.
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        packages = pathlib.Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        candidates.extend(sorted(
            packages.glob("Gyan.FFmpeg.Shared_*/ffmpeg-*-shared/bin"),
            reverse=True,
        ))

    for folder in candidates:
        if folder.is_dir() and any(folder.glob("avcodec-*.dll")):
            return os.add_dll_directory(str(folder.resolve()))
    return None


# Keep the handle alive, and register before importing TTS/TorchCodec.
_ffmpeg_dll_directory = _configure_ffmpeg_dll_directory()


class TTSProvider:
    def __init__(self, tts, voice_path):
        self.tts = tts
        self.voices_dir = voice_path

    def get_voice_files(
            self,
            voice: str,
    ) -> list[str]:
        folder = self.voices_dir / voice

        if not folder.exists():
            raise ValueError(
                f"Voice '{voice}' not found"
            )

        files = [
            str(p)
            for p in folder.glob("*.wav")
        ]

        if not files:
            raise ValueError(
                f"No WAV files for voice '{voice}'"
            )

        return files

    def synthesize(
        self,
        text: str,
        speaker_wav: str,
    ):
        import numpy as np
        print("Synthesizing...")
        samples = self.tts.tts(
            text=text,
            speaker_wav=speaker_wav,
            language="ru",
        )

        return np.asarray(samples, dtype=np.float32)

    def synthesize_to_file(self,
                           text: str,
                           speaker_wav: str,
                           output_filepath: str,
                           ) -> None:
        print("Synthesizing...")
        self.tts.tts_to_file(
            text=text,
            speaker_wav=self.get_voice_files(speaker_wav),
            language="ru",
            file_path=output_filepath,
            split_sentences=True,
        )

class DonationTTS:
    """One warm XTTS instance, accessed only by its dedicated worker thread."""

    def __init__(self, enabled=True, voice="neco-arc", device="cuda"):
        self.enabled, self.voice, self.device = enabled, voice, device
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="donation-tts")
        self.provider = None
        self.failed = False
        self.warmup = None
        self.log = logging.getLogger("music-bot.donation.tts")

    def _load(self):
        if self.provider is None and not self.failed:
            try:
                from TTS.api import TTS
                provider = TTSProvider(
                    TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device),
                    pathlib.Path(__file__).parent / "voices",
                )
                provider.get_voice_files(self.voice)
                self.provider = provider
                self.log.info("TTS stage=warmup event=completed voice=%s", self.voice)
            except Exception:
                self.failed = True
                self.log.exception("TTS stage=warmup event=failed; text fallback enabled")

    def start(self):
        if self.enabled:
            self.warmup = asyncio.get_running_loop().run_in_executor(self.executor, self._load)

    def _synthesize(self, text, path):
        self._load()
        if self.failed:
            return None
        self.provider.synthesize_to_file(text, self.voice, str(path))
        with wave.open(str(path), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        if duration <= 0:
            raise ValueError("TTS returned empty audio")
        return duration

    async def synthesize(self, text, path):
        if not self.enabled:
            return None
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self._synthesize, text, path,
        )

    async def stop(self):
        # Cancellation of an asyncio Future cannot stop CUDA work. Join the
        # worker before deleting its output files.
        await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=True)


if __name__ == "__main__":
    from TTS.api import TTS
    print('loading TTS...')
    tts = TTS(
        "tts_models/multilingual/multi-dataset/xtts_v2"
    ).to("cuda")
    print('Loaded!')

    voice_path = pathlib.Path('voices')
    ttsProvider = TTSProvider(tts, voice_path)

    ttsProvider.synthesize_to_file(text='@smetanyaa ты че, модератор, а считалки не осилил? 12.5 — это уже точка невозврата, она сейчас в голове раскладывает муравьёв по цветам радуги. Ещё минут 15 — и поедет за сгущёнкой к Лакомке, нюхать ашкуди в морозилку. Считай сама, долбоёб.',
                                   speaker_wav='neco-arc', output_filepath='./gen_voices/neco_gen.wav')
    # sd.play(ttsProvider.synthesize('@smetanyaa ты че, модератор, а считалки не осилил? 12.5 — это уже точка невозврата, она сейчас в голове раскладывает муравьёв по цветам радуги. Ещё минут 15 — и поедет за сгущёнкой к Лакомке, нюхать ашкуди в морозилку. Считай сама, долбоёб.',
    #                                speaker_wav='neco-arc'), samplerate=24000)
