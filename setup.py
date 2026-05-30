#!/usr/bin/env python3
"""
Установочный скрипт для Twitch Music Bot
Проверяет зависимости и устанавливает необходимые пакеты
"""

import subprocess
import sys
import os


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """Выполняет команду и выводит результат."""
    print(f"  → {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        print(f"  ❌ Ошибка: {result.stderr}")
        sys.exit(1)
    return result


def check_command(name: str) -> bool:
    """Проверяет, доступна ли команда в системе."""
    result = subprocess.run(["which", name], capture_output=True)
    return result.returncode == 0


def main() -> None:
    print("🎵 Twitch Music Bot — Установка\n")

    # 1. Проверяем Python
    print("1. Проверка Python...")
    result = run(["python3", "--version"], check=False)
    if result.returncode != 0:
        print("  ❌ Python 3 не найден. Установите Python 3.10+")
        sys.exit(1)
    print(f"  ✅ {result.stdout.strip()}")

    # 2. Проверяем ffmpeg/ffplay
    print("\n2. Проверка FFmpeg...")
    if check_command("ffmpeg"):
        result = run(["ffmpeg", "-version"], check=False)
        version = result.stdout.split('\n')[0] if result.stdout else "ffmpeg найден"
        print(f"  ✅ {version}")
    else:
        print("  ⚠️  FFmpeg не найден. Установите: sudo apt install ffmpeg")

    if check_command("ffplay"):
        print("  ✅ ffplay найден")
    else:
        print("  ⚠️  ffplay не найден. Установите: sudo apt install ffmpeg")

    # 3. Проверяем yt-dlp
    print("\n3. Проверка yt-dlp...")
    if check_command("yt-dlp"):
        result = run(["yt-dlp", "--version"], check=False)
        print(f"  ✅ yt-dlp {result.stdout.strip()}")
    else:
        print("  ⚠️  yt-dlp не найден. Установите: pip install yt-dlp или sudo curl -L https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp -o /usr/local/bin/yt-dlp && sudo chmod a+rx /usr/local/bin/yt-dlp")

    # 4. Устанавливаем Python пакеты
    print("\n4. Установка Python пакетов...")
    req_file = os.path.join(os.path.dirname(__file__), "requirements.txt")
    if os.path.exists(req_file):
        run([sys.executable, "-m", "pip", "install", "-r", req_file])
        print("  ✅ Пакеты установлены")
    else:
        print("  ❌ requirements.txt не найден")

    # 5. Проверяем .env файл
    print("\n5. Проверка конфигурации...")
    env_file = os.path.join(os.path.dirname(__file__), ".env")
    env_example = os.path.join(os.path.dirname(__file__), ".env.example")

    if os.path.exists(env_file):
        print("  ✅ .env файл найден")
    else:
        if os.path.exists(env_example):
            print("  ⚠️  .env файл не найден!")
            print(f"     Скопируйте .env.example в .env и заполните настройки:")
            print(f"     cp {env_example} {env_file}")
        else:
            print("  ⚠️  .env.example не найден")

    print("\n" + "=" * 50)
    print("Установка завершена!")
    print("")
    print("Для запуска бота:")
    print("  1. Скопируйте и заполните .env:  cp .env.example .env")
    print("  2. Запустите бота:               python3 main.py")
    print("")
    print("Для overlay в OBS:")
    print(f"  Добавьте Browser Source: http://localhost:{8766}")
    print("=" * 50)


if __name__ == "__main__":
    main()
