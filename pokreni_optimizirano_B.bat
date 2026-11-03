@echo off
rem pokreni_test.bat - pokretanje testa DVOKLIKOM, bez VS Codea i bez kucanja komande.
rem Za svaki novi model samo promijeni ova DVA reda (otvori fajl u Notepadu, pa Save):
set MODEL=phi-3-mini-128k-instruct
set GB=2.39

cd /d "%~dp0"
call .venv\Scripts\activate.bat
python pokreni_test.py --model "%MODEL%" --pdf pdf_korpus --pitanja pitanja_150.xlsx --gpu-offload "0" --model-gb %GB% --pretraga hibridna --chunk 800 --overlap 200 --top-k 3 --emb intfloat/multilingual-e5-small
echo.
echo =============================================
echo   GOTOVO - test je zavrsen. Mozes zatvoriti.
echo =============================================
powershell -NoProfile -Command "1..5 | ForEach-Object { [console]::Beep(900,400); Start-Sleep -Milliseconds 200 }"
pause
