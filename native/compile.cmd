@echo off
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" exit /b 3
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT exit /b 3
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 4
pushd "%~1" || exit /b 5
cl.exe /nologo /std:c++17 /EHsc /W4 /O2 /MT /LD /utf-8 /Brepro "%~dp0reduce.cpp" /link /Brepro /OUT:reducer_local.dll
if errorlevel 1 exit /b 6
cl.exe /nologo /std:c++17 /EHsc /W4 /O2 /MT /LD /utf-8 /Brepro "%~dp0mesh_stats.cpp" /link /Brepro /OUT:stats.dll
if errorlevel 1 exit /b 7
popd
