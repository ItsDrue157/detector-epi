@echo off
rem Recompila o VigiaEPI.exe (na raiz do projeto) com o compilador C# que já vem no Windows.
cd /d "%~dp0"
"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /optimize+ /codepage:65001 ^
  /win32icon:icone.ico /reference:System.Windows.Forms.dll /out:..\..\VigiaEPI.exe VigiaEPI.cs
if errorlevel 1 (echo Falhou. & pause) else echo VigiaEPI.exe gerado na raiz do projeto.
