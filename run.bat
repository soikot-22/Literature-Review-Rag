@echo off
cd /d D:\Development\rag-demo
start "" http://127.0.0.1:8000/
venv_312\Scripts\uvicorn.exe api:app --reload --reload-exclude venv --reload-exclude venv_312 --reload-exclude chroma_db
pause