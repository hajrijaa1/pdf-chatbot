@echo off
rem pokreni_test.bat - pokretanje testa DVOKLIKOM, bez VS Codea i bez kucanja komande.
rem Za svaki novi model samo promijeni ova DVA reda (otvori fajl u Notepadu, pa Save):
set MODEL=meta-llama-3-8b-instruct
set GB=4.92

cd /d "%~dp0"
call .venv\Scripts\activate.bat
python pokreni_test.py --model "%MODEL%" --pdf pdf_korpus --pitanja pitanja_150.xlsx --gpu-offload "0" --model-gb %GB% --pretraga hibridna --chunk 400 --overlap 100 --top-k 5 --emb intfloat/multilingual-e5-small --podskup 20 --ponavljanja 5 --zagrijavanje-pitanja 2 --pauza-s 20
echo.
echo =============================================
echo   GOTOVO - test je zavrsen. Mozes zatvoriti.
echo =============================================
powershell -NoProfile -Command "1..5 | ForEach-Object { [console]::Beep(900,400); Start-Sleep -Milliseconds 200 }"
pause
