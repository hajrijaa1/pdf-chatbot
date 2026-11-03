@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python retrieval_eksperiment.py --pdf pdf_korpus --pitanja pitanja_150.xlsx
echo.
echo GOTOVO - matrica je zavrsena. Mozes zatvoriti.
powershell -NoProfile -Command "1..5 | ForEach-Object { [console]::Beep(900,400); 
Start-Sleep -Milliseconds 200 }"
pause