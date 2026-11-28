
@echo off
title Face Expression Detection
cd /d "%~dp0"

echo Starting Face Expression Detection...
python -m streamlit run app.py

pause
