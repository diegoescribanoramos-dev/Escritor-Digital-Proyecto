@echo off
echo Borrando las carpetas i, j, t, ñ para volver a clasificarlas...
rd /s /q data\glyphs\classified\i 2>nul
rd /s /q data\glyphs\classified\j 2>nul
rd /s /q data\glyphs\classified\t 2>nul
rd /s /q data\glyphs\classified\n 2>nul

echo Vaciando la carpeta unlabled temporal...
rd /s /q data\glyphs\unlabeled 2>nul
mkdir data\glyphs\unlabeled 2>nul

echo ¡Listo! Ahora ejecuta 1_extraer_letras.bat
pause
