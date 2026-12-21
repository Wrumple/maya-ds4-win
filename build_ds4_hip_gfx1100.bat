@echo off
setlocal EnableDelayedExpansion
set "SRC=%~dp0"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"
if "%GPU_ARCH%"=="" set "GPU_ARCH=gfx1100"
if "%ROCM_VENV%"=="" (
  if exist "%SRC%\.rocm-win\Scripts\rocm-sdk.exe" (
    set "ROCM_VENV=%SRC%\.rocm-win"
  ) else if exist "%SRC%\..\.rocm-win\Scripts\rocm-sdk.exe" (
    set "ROCM_VENV=%SRC%\..\.rocm-win"
  ) else (
    echo Set ROCM_VENV to your AMD TheRock ROCm venv folder with Scripts\rocm-sdk.exe
    exit /b 1
  )
)
set "BUILD_DIR=%SRC%\build-hip-%GPU_ARCH%"
if "%JOBS%"=="" set "JOBS=8"
set "TARGETS=%*"
if "%TARGETS%"=="" set "TARGETS=ds4_iq512_rows_test ds4_lane_bench maya-ds4"

for /f "delims=" %%R in ('"%ROCM_VENV%\Scripts\rocm-sdk.exe" path --root') do set "ROCM=%%R"
if not exist "%ROCM%\lib\llvm\bin\clang++.exe" (echo ROCm has no compiler in "%ROCM%" & exit /b 1)
set "ROCM_F=%ROCM:\=/%"
set "BITCODE=%ROCM_F%/lib/llvm/amdgcn/bitcode"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS="
for /f "delims=" %%V in ('"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VS=%%V"
if not defined VS (echo Visual Studio Build Tools with C++ workload are needed & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"

if not exist "%BUILD_DIR%\build.ninja" (
  cmake -G Ninja -S "%SRC%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release ^
    -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON ^
    -DMAYA_NATIVE_EXPERTS=ON -DMAYA_PORTABLE=OFF -DMAYA_BUILD_TESTS=OFF ^
    "-DCMAKE_HIP_ARCHITECTURES=%GPU_ARCH%" ^
    "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
    "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
    "-DCMAKE_ASM_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
    "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^
    "-DCMAKE_PREFIX_PATH=%ROCM_F%" ^
    "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%BITCODE%" || exit /b 1
)
cmake --build "%BUILD_DIR%" -j %JOBS% --target %TARGETS%
echo BUILD-EXIT %errorlevel%
endlocal
