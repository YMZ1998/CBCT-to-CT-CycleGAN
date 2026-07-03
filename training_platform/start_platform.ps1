param(
    [int]$Port = 8501,
    [string]$CondaEnv = "MIR",
    [switch]$InstallDeps,
    [switch]$KillPort
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")
$AppPath = Join-Path $ScriptDir "app.py"
$RequirementsPath = Join-Path $ScriptDir "requirements.txt"

Set-Location $ScriptDir
$env:PYTHONPATH = "$ProjectRoot;$ScriptDir;$env:PYTHONPATH"

function Find-EnvPython {
    param([string]$EnvName)

    $candidates = @(
        (Join-Path $env:USERPROFILE ".conda\envs\$EnvName\python.exe"),
        "C:\ProgramData\anaconda3\envs\$EnvName\python.exe",
        "C:\ProgramData\miniconda3\envs\$EnvName\python.exe"
    )

    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return (Resolve-Path $candidate).Path
        }
    }

    return $null
}

$EnvPython = Find-EnvPython $CondaEnv
if (-not $EnvPython) {
    $condaPath = Get-Command conda -ErrorAction SilentlyContinue
    if (-not $condaPath) {
        throw "Cannot find MIR python.exe or conda. Expected: $env:USERPROFILE\.conda\envs\$CondaEnv\python.exe"
    }
}

Write-Host "Project root: $ProjectRoot"
Write-Host "Platform dir: $ScriptDir"
Write-Host "Conda env:    $CondaEnv"
Write-Host "Port:         $Port"
if ($EnvPython) {
    Write-Host "Python:       $EnvPython"
} else {
    Write-Host "Python:       conda run -n $CondaEnv python"
}

$portUsers = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique
if ($portUsers) {
    if ($KillPort) {
        foreach ($procId in $portUsers) {
            Write-Host "Stopping existing process on port ${Port}: PID $procId"
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 2
    } else {
        Write-Host ""
        Write-Host "Port $Port is already in use by PID(s): $($portUsers -join ', ')" -ForegroundColor Yellow
        Write-Host "Open http://localhost:$Port if it is already the platform."
        Write-Host "Or restart with: training_platform\start_platform.bat -KillPort"
        exit 0
    }
}

$PythonExe = if ($EnvPython) { $EnvPython } else { "conda" }
$PythonBaseArgs = if ($EnvPython) { @() } else { @("run", "-n", $CondaEnv, "python") }

$streamlitCheck = & $PythonExe @PythonBaseArgs -c "import streamlit; print(streamlit.__version__)" 2>$null
if ($LASTEXITCODE -ne 0 -or $InstallDeps) {
    Write-Host "Installing Streamlit dependency..."
    & $PythonExe @PythonBaseArgs -m pip install -r $RequirementsPath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install training_platform requirements."
    }
} else {
    Write-Host "Streamlit:    $streamlitCheck"
}

Write-Host ""
Write-Host "Open: http://localhost:$Port"
Write-Host "Press Ctrl+C to stop."

& $PythonExe @PythonBaseArgs -m streamlit run $AppPath --server.headless true --server.port $Port --browser.gatherUsageStats false
