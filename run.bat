@echo off
chcp 65001 >nul 2>&1
title Twitch Bot

cd /d "%~dp0"

REM ============================================
REM  Twitch Bot — Запуск на Windows
REM ============================================


REM ============================================
REM ПРОВЕРКА ОБНОВЛЕНИЙ
REM ============================================
where git >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Git не найден. Автообновление невозможно.
    goto check_environment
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
    goto check_environment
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

:check_environment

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

:run_bot
echo.
echo   Запуск Twitch Bot...
echo.

if not exist ".venv\Scripts\python.exe" (
    echo   Virtual environment was not found.
    echo   Run setup.bat first.
    echo.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

".venv\Scripts\python.exe" main.py

if %errorlevel% neq 0 (
    echo.
    echo    Бот завершился с ошибкой!
    echo.
)

echo.
pause
