@echo off
setlocal
copy /b /y "%~dp0parts\bs2-portable-win64.zip.001"+"%~dp0parts\bs2-portable-win64.zip.002"+"%~dp0parts\bs2-portable-win64.zip.003"+"%~dp0parts\bs2-portable-win64.zip.004"+"%~dp0parts\bs2-portable-win64.zip.005"+"%~dp0parts\bs2-portable-win64.zip.006"+"%~dp0parts\bs2-portable-win64.zip.007"+"%~dp0parts\bs2-portable-win64.zip.008"+"%~dp0parts\bs2-portable-win64.zip.009"+"%~dp0parts\bs2-portable-win64.zip.010"+"%~dp0parts\bs2-portable-win64.zip.011"+"%~dp0parts\bs2-portable-win64.zip.012"+"%~dp0parts\bs2-portable-win64.zip.013"+"%~dp0parts\bs2-portable-win64.zip.014" "%~dp0bs2-portable-win64.zip"
if errorlevel 1 (
 echo Failed. Download and extract the entire repository ZIP first.
 pause
 exit /b 1
)
echo Restored bs2-portable-win64.zip. Extract it, then run start.cmd.
echo Expected SHA256: 55031b087c7b2bb51fafb7180cba561ef53cc885b72ea759ff26ae2115fbfc0e
certutil -hashfile "%~dp0bs2-portable-win64.zip" SHA256
pause
