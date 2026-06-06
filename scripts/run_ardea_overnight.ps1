# =====================================================================
# run_ardea_overnight.ps1 — one-click unattended launcher for Ardea
# =====================================================================
# Runs the BERT-small training pipeline unattended via autorun_ardea.py.
# - Uses the project's .venv-ardea Python (CUDA build) directly.
# - Streams console output to a timestamped master log.
# - The harness itself writes live status to shared_results\autorun_STATUS.md
#   and per-stage logs to experiments\ardea_colab\local_workspace\logs\.
#
# USAGE (from anywhere):
#   powershell -ExecutionPolicy Bypass -File "<path>\scripts\run_ardea_overnight.ps1"
#
# OPTIONS:
#   -Smoke        Fast end-to-end self-test (1 epoch, tiny data, no real output)
#   -NoAgentFix   Disable the guarded AI auto-fix layer (deterministic retries only)
# =====================================================================
param(
    [switch]$Smoke,
    [switch]$NoAgentFix
)

$ErrorActionPreference = "Stop"

# Resolve project root from this script's location (scripts\ -> parent)
$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$Venv        = Join-Path $ProjectRoot ".venv-ardea\Scripts\python.exe"
$Harness     = Join-Path $ScriptDir "autorun_ardea.py"
$LogDir      = Join-Path $ProjectRoot "shared_results"
$Stamp       = Get-Date -Format "yyyyMMdd_HHmmss"
$MasterLog   = Join-Path $LogDir "autorun_console_$Stamp.log"

if (-not (Test-Path -LiteralPath $Venv))    { Write-Error "venv python not found: $Venv"; exit 1 }
if (-not (Test-Path -LiteralPath $Harness)) { Write-Error "harness not found: $Harness"; exit 1 }
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

# Build argument list for the harness
$HarnessArgs = @("-W", "ignore", $Harness)
if ($Smoke)      { $HarnessArgs += "--smoke" }
if ($NoAgentFix) { $HarnessArgs += "--no-agent-fix" }

# Keep this machine awake for the duration of THIS process (extra safety on top
# of the already-disabled AC sleep timeouts). Released automatically on exit.
$signature = @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
try {
    $es = Add-Type -MemberDefinition $signature -Name "Power" -Namespace "Win32" -PassThru
    # ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001)
    [void]$es::SetThreadExecutionState([uint32]"0x80000001")
    Write-Host "[launcher] Keep-awake asserted for this run."
} catch {
    Write-Host "[launcher] WARN: could not assert keep-awake ($($_.Exception.Message)). AC sleep is already disabled, continuing."
}

Write-Host "=============================================================="
Write-Host " Ardea overnight run"
Write-Host " Python : $Venv"
Write-Host " Harness: $Harness"
Write-Host " Mode   : $(if ($Smoke) {'SMOKE'} else {'FULL'})  AgentFix: $(-not $NoAgentFix)"
Write-Host " Console log     -> $MasterLog"
Write-Host " Live status     -> $(Join-Path $LogDir 'autorun_STATUS.md')"
Write-Host "=============================================================="
Write-Host ""

# Run the harness, streaming to both console and the master log (UTF-8).
& $Venv @HarnessArgs 2>&1 | Tee-Object -FilePath $MasterLog
$code = $LASTEXITCODE

Write-Host ""
Write-Host "[launcher] Harness exited with code $code"
Write-Host "[launcher] Read shared_results\autorun_STATUS.md for the summary."
exit $code
