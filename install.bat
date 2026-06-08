@echo off
chcp 65001 > nul
echo ===================================================
echo Встановлення системи аналізу тональності (Windows)
echo ===================================================

echo [1/5] Перевірка наявності Python...
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo Помилка: Python не знайдено! Будь ласка, встановіть Python 3.8+ та додайте його до PATH.
    pause
    exit /b
)

echo [2/5] Створення віртуального середовища (venv)...
python -m venv venv
call venv\Scripts\activate.bat

echo [3/5] Оновлення pip та встановлення залежностей...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [4/5] Завантаження мовної моделі spaCy (uk_core_news_sm)...
python -m spacy download uk_core_news_sm

echo [5/5] Тренування моделі машинного навчання...
echo Це може зайняти декілька хвилин...
python train_pipeline.py

echo ===================================================
echo Встановлення успішно завершено!
echo ===================================================
echo Щоб запустити систему, відкрийте два термінали:
echo.
echo Термінал 1 (Бекенд API):
echo   call venv\Scripts\activate.bat
echo   uvicorn main_api:app --reload
echo.
echo Термінал 2 (Фронтенд Інтерфейс):
echo   call venv\Scripts\activate.bat
echo   streamlit run frontend\app.py
echo ===================================================
pause
