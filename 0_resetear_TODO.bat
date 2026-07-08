@echo off
echo ATENCION: Esto borrara TODA tu clasificacion anterior.
echo Limpiando todo para empezar desde cero con la nueva IA...

rd /s /q data\glyphs\classified 2>nul
mkdir data\glyphs\classified 2>nul

rd /s /q data\glyphs\unlabeled 2>nul
mkdir data\glyphs\unlabeled 2>nul

rd /s /q data\glyphs\anomalies 2>nul
mkdir data\glyphs\anomalies 2>nul

echo ¡Limpieza completa! 
echo.
echo Ahora estas listo para extraer las letras con el nuevo cerebro.
echo Ejecuta: 1_extraer_letras.bat
pause
