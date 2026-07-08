@echo off
echo Preparando la tinta (mejorando contraste y borrando fondo)...
.\venv\Scripts\python src/pipeline/preprocess.py -i data/processed -o data/processed

echo Recortando cada letra con el cerebro matematico...
.\venv\Scripts\python src/pipeline/segmentation.py -i data/processed -o data/glyphs
pause
