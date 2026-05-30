@echo off
chcp 65001 >nul 2>&1
title Twitch Music Bot — Установка

REM ============================================
REM  Twitch Music Bot — Первый запуск / Установка
REM ============================================

cd /d "%~dp0"

echo.
echo  Установка 
echo.

REM 1. Проверяем Python
echo   [1/5] Проверка Python...
set "PYTHON_CMD=python"
where python >nul 2>&1
if %errorlevel% equ 0 goto python_found

REM Если python не найден в PATH, ищем его в стандартной папке (вдруг не добавлен в PATH)
if exist "%USERPROFILE%\AppData\Local\Programs\Python\Python3.11\python.exe" (
    set "PYTHON_CMD=%USERPROFILE%\AppData\Local\Programs\Python\Python3.11\python.exe"
    goto python_found
)
if exist "%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe" (
    set "PYTHON_CMD=%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe"
    goto python_found
)

REM Если вообще нет Python на ПК, скачиваем и устанавливаем
echo     ⚠️  Python не найден на ПК!
echo     [+] Скачиваю установщик Python 3.11 (это безопасная версия с оф. сайта)...
curl -# -o python_installer.exe https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
if %errorlevel% neq 0 (
    echo     ❌ Ошибка при скачивании Python! 
    echo     Пожалуйста, скачайте и установите его вручную с https://www.python.org/downloads/
    pause
    exit /b 1
)

echo     [+] Выполняется тихая установка Python (подождите 1-2 минуты)...
REM Запуск тихой установки (без галочек), для текущего пользователя, с добавлением в PATH
start /wait "" python_installer.exe /quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_doc=0 Include_pip=1
del python_installer.exe

REM Проверяем, появился ли Python после автоматической установки
if exist "%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe" (
    set "PYTHON_CMD=%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe"
    echo     ✅ Python успешно установлен!
) else (
    echo     ⚠️ Установка завершена, но скрипт не смог автоматически подхватить путь.
    echo     Пожалуйста, просто закройте это окно и запустите этот файл заново!
    pause
    exit /b 0
)

:python_found
for /f "tokens=*" %%v in ('"%PYTHON_CMD%" --version') do echo     ✅ %%v

REM 2. Проверяем pip
echo.
echo[2/5] Проверка pip...
"%PYTHON_CMD%" -m pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo     ❌ pip не найден!
    echo     Переустановите Python с опцией pip.
    pause
    exit /b 1
)
echo     ✅ pip найден

REM 3. Создаём виртуальное окружение
echo.
echo[3/5] Виртуальное окружение...
if exist .venv (
    echo     ✅ Виртуальное окружение уже существует
) else (
    "%PYTHON_CMD%" -m venv .venv
    if %errorlevel% neq 0 (
        echo     ❌ Ошибка создания виртуального окружения!
        pause
        exit /b 1
    )
    echo     ✅ Виртуальное окружение создано
)

REM 4. Устанавливаем зависимости
echo.
echo   [4/5] Установка Python-пакетов...
call .venv\Scripts\activate.bat
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo     ❌ Ошибка установки зависимостей!
    pause
    exit /b 1
)
echo     ✅ Пакеты установлены

REM Проверяем yt-dlp отдельно
where yt-dlp >nul 2>&1
if %errorlevel% neq 0 (
    echo     ⚠️  yt-dlp не найден, устанавливаю...
    pip install yt-dlp
)

REM 5. Проверяем .env файл
echo.
echo   [5/5] Проверка конфигурации...
if exist .env (
    echo     ✅ .env файл найден
) else (
    if exist .env.example (
        echo     ⚠️  .env файл не найден!
        echo     Копирую .env.example → .env ...
        copy .env.example .env >nul
        echo     ✅ Файл .env создан из шаблона
        echo.
        echo     ⚠️  ВАЖНО: Отредактируйте .env и заполните настройки!
        echo     Откройте файл .env в любом текстовом редакторе и укажите:
        echo       - TWITCH_BOT_NICK
        echo       - TWITCH_OAUTH_TOKEN
        echo       - TWITCH_CLIENT_ID
        echo       - TWITCH_CLIENT_SECRET
        echo       - TWITCH_CHANNEL
        echo       - TWITCH_CHANNEL_ID
        echo       - TWITCH_REWARD_ID
    ) else (
        echo     ❌ .env.example не найден!
    )
)

echo.
echo   ════════════════════════════════════════════════
echo.
echo   ✅ Установка завершена!
echo.
echo   Следующие шаги:
echo.
echo   1. Отредактируйте .env файл с вашими настройками Twitch/OBS
echo.
echo   2. В OBS добавьте Browser Source:
echo      URL: http://localhost:8766
echo      (Это страница с YouTube плеером для стрима)
echo.
echo   3. Запустите бота:
echo      run.bat
echo.
echo   ════════════════════════════════════════════════
echo.
pause