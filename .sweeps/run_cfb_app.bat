@echo off
rem Starts CFB Scholar on port 8601 for a side-by-side UI comparison (2026-10-23). Read-only use of that app.
cd /d "C:\New folder\CFBScholar"
python -m streamlit run app.py --server.headless true --server.port 8601
