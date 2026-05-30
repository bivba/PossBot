@echo off
chcp 65001 >nul 2>&1
title Twitch Bot

REM ============================================
REM  Twitch Bot — Запуск на Windows
REM ============================================


REM ============================================
REM ПРОВЕРКА ОБНОВЛЕНИЙ
REM ============================================
where git >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Git не найден. Автообновление невозможно.
    goto run_bot
)

echo [1/2] Проверка обновлений...

REM Получаем информацию из GitHub (тихо)
git fetch origin master >nul 2>&1

REM Получаем ID последнего локального коммита
for /f "usebackq tokens=*" %%a in (`git rev-parse HEAD`) do set "LOCAL_HASH=%%a"

REM Получаем ID последнего коммита в облаке (origin/main)
for /f "usebackq tokens=*" %%b in (`git rev-parse origin/master`) do set "REMOTE_HASH=%%b"

REM Сравниваем хеши
if "%LOCAL_HASH%"=="%REMOTE_HASH%" (
    echo [OK] У вас установлена последняя версия кода.
    goto run_bot
) else (
    echo [!] Найдено обновление! Устанавливаю...

    REM Принудительно обновляем файлы до состояния облака
    REM Это удалит локальные правки в коде, но сохранит файлы из .gitignore (.env, blacklist)
    git reset --hard origin/master >nul 2>&1

    echo.
    echo ==================================================
    echo   КОД ОБНОВЛЕН! Перезапуск установщика...
    echo ==================================================
    echo.

    REM Магия: запускаем этот же файл в новом процессе и убиваем текущий
    start "" "%~f0"
    exit
)

cd /d "%~dp0"

REM Проверяем .env
if not exist .env (
    echo.
    echo   Файл .env не найден!
    echo.
    echo   Скопируйте .env.example в .env и заполните настройки:
    echo.
    echo     copy .env.example .env
    echo.
    echo   Затем отредактируйте .env и укажите ваши данные Twitch/OBS.
    echo.
    pause
    exit /b 1
)

REM Проверяем Python
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo    Python не найден!
    echo.
    echo   Установите Python 3.10+ с https://www.python.org/downloads/
    echo   При установке отметьте "Add Python to PATH"
    echo.
    pause
    exit /b 1
)

echo.
echo   Проверка Python...
python --version

REM Виртуальное окружение
if not exist .venv (
    echo.
    echo     Виртуальное окружение не найдено. Создаю...
    echo.
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo.
        echo    Ошибка создания виртуального окружения!
        echo   Попробуйте: python -m venv .venv
        echo.
        pause
        exit /b 1
    )
    echo    Виртуальное окружение создано
    echo.
    echo   Установка зависимостей...
    call .venv\Scripts\activate.bat
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo.
        echo    Ошибка установки зависимостей!
        echo.
        pause
        exit /b 1
    )
    echo    Зависимости установлены
) else (
    call .venv\Scripts\activate.bat
)

REM Проверяем yt-dlp
where yt-dlp >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo     yt-dlp не найден в PATH. Устанавливаю...
    pip install yt-dlp
)

:run_bot
echo.
echo   Запуск Twitch Bot...
echo.

if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat

python main.py

if %errorlevel% neq 0 (
    echo.
    echo    Бот завершился с ошибкой!
    echo.
)

echo.
pause