#!/bin/bash
# Запуск Twitch Music Bot

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Проверяем .env
if [ ! -f .env ]; then
    echo "❌ Файл .env не найден!"
    echo "   Скопируйте .env.example в .env и заполните настройки:"
    echo "   cp .env.example .env"
    exit 1
fi

# Активируем виртуальное окружение
if [ -d .venv ]; then
    source .venv/bin/activate
else
    echo "⚠️  Виртуальное окружение не найдено. Создаю..."
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
fi

# Запускаем бота
echo "🎵 Запуск Twitch Music Bot..."
python3 main.py
