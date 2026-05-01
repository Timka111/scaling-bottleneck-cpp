@echo off
REM ============================================================
REM  build.bat  — компиляция под Windows (требует MinGW / GCC)
REM ============================================================

set CC=gcc
set CFLAGS=-O2 -Wall -std=c99 -Isrc
set SRC=src\bmp.c src\model.c

echo [build] Compiling train.exe ...
%CC% %CFLAGS% -o train.exe %SRC% src\train.c -lm
if errorlevel 1 ( echo FAILED & exit /b 1 )

echo [build] Compiling compress.exe ...
%CC% %CFLAGS% -o compress.exe %SRC% src\compress.c -lm
if errorlevel 1 ( echo FAILED & exit /b 1 )

echo [build] Compiling decompress.exe ...
%CC% %CFLAGS% -o decompress.exe %SRC% src\decompress.c -lm
if errorlevel 1 ( echo FAILED & exit /b 1 )

echo.
echo [build] Done!
echo.
echo Порядок использования:
echo   1. train.exe                          -- обучить модель (один раз)
echo   2. compress.exe   photo.bmp codes.bin -- сжать изображение
echo   3. decompress.exe codes.bin out.bmp   -- восстановить изображение
