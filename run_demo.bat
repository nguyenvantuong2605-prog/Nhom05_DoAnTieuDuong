@echo off
cd /d "%~dp0"
title MediLife ML V2 - Du Doan Nguy Co Tieu Duong
echo --------------------------------------------------------
echo   KHOI DONG MEDILIFE ML V2 - DU DOAN NGUY CO TIEU DUONG
echo --------------------------------------------------------
echo.

if exist .venv\Scripts\python.exe goto USE_LOCAL_VENV
if exist "..\Do An Cuoi Ky\.venv\Scripts\python.exe" goto USE_SIBLING_ASCII
for %%I in ("..\*\.venv\Scripts\python.exe") do (
    set "PY_EXE=%%~fI"
    goto USE_FOUND_VENV
)
goto USE_SYSTEM

:USE_LOCAL_VENV
echo [INFO] Dang su dung moi truong ao cuc bo .venv
.\.venv\Scripts\python.exe -m streamlit run app.py
goto AFTER_RUN

:USE_SIBLING_ASCII
echo [INFO] Dang su dung moi truong ao chia se
"..\Do An Cuoi Ky\.venv\Scripts\python.exe" -m streamlit run app.py
goto AFTER_RUN

:USE_FOUND_VENV
echo [INFO] Dang su dung moi truong ao tim thay: %PY_EXE%
"%PY_EXE%" -m streamlit run app.py
goto AFTER_RUN

:USE_SYSTEM
echo [INFO] Dang su dung Python he thong
python -m streamlit run app.py
goto AFTER_RUN

:AFTER_RUN
if errorlevel 1 (
    echo.
    echo [LOI] Khong the khoi dong Streamlit. Vui long kiem tra lai Python / requirements.txt.
    echo.
)
pause
