$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv312\Scripts\python.exe"
$entryPoint = Join-Path $projectRoot "main.py"
$runtimeHook = Join-Path $projectRoot "pyinstaller_runtime_hook.py"
$alarm = Join-Path $projectRoot "alarm.wav"
$config = Join-Path $projectRoot "config.json"
$mediapipeRoot = Join-Path $projectRoot ".venv312\Lib\site-packages\mediapipe"
$mediapipeModules = Join-Path $mediapipeRoot "modules"
$mediapipeOpenCv = Join-Path $mediapipeRoot "python\opencv_world3410.dll"
$msvcRuntimeRoot = Join-Path $projectRoot ".venv312\Scripts"
$msvcRuntimeDlls = @(
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140_threads.dll"
) | ForEach-Object { Join-Path $msvcRuntimeRoot $_ }

Set-Location $projectRoot

if (-not (Test-Path -LiteralPath $python)) {
    throw "No se encontró .venv312. Cree primero el entorno virtual del proyecto."
}

foreach ($requiredPath in @($alarm, $config, $runtimeHook, $mediapipeModules, $mediapipeOpenCv) + $msvcRuntimeDlls) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "No se encontró el recurso requerido: $requiredPath"
    }
}

& $python -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --windowed `
    --name DriverDrowsiness `
    --distpath (Join-Path $projectRoot "dist") `
    --workpath (Join-Path $projectRoot "build") `
    --specpath (Join-Path $projectRoot "build") `
    --add-data "$mediapipeModules;mediapipe\modules" `
    --add-binary "$mediapipeOpenCv;mediapipe\python" `
    --runtime-hook $runtimeHook `
    --hidden-import "mediapipe.python.solutions.face_mesh" `
    --hidden-import "mediapipe.python.solutions.pose" `
    --hidden-import "mediapipe.python._framework_bindings" `
    --collect-submodules "google.protobuf" `
    --exclude-module jax `
    --exclude-module jaxlib `
    --exclude-module scipy `
    --exclude-module torch `
    --exclude-module tensorflow `
    --exclude-module tkinter `
    $entryPoint

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller terminó con código $LASTEXITCODE."
}

$packageDir = Join-Path $projectRoot "dist\DriverDrowsiness"
Copy-Item -LiteralPath $alarm -Destination (Join-Path $packageDir "alarm.wav") -Force
Copy-Item -LiteralPath $config -Destination (Join-Path $packageDir "config.json") -Force
foreach ($runtimeDll in $msvcRuntimeDlls) {
    Copy-Item -LiteralPath $runtimeDll -Destination $packageDir -Force
}

Write-Host "Ejecutable generado en: $(Join-Path $packageDir 'DriverDrowsiness.exe')"
