@echo off
chcp 65001 >nul
title CampusAgent FastAPI Server
cd /d "%~dp0"
echo Starting http://127.0.0.1:8000/docs ...
python app.py
pause