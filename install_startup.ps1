<#
.SYNOPSIS
    Register (or remove) the F11 dictation app as a logon scheduled task.

.DESCRIPTION
    Runs dictate.py via the venv's pythonw.exe at logon, elevated and with no
    console window.

    It has to be a scheduled task rather than a Startup-folder shortcut: the
    `keyboard` library installs a low-level hook, and an unelevated hook cannot
    see keystrokes while an elevated window (Task Manager, an admin terminal,
    some installers) has focus. A task with -RunLevel Highest gets elevation at
    logon without a UAC prompt.

.PARAMETER Uninstall
    Remove the task instead of creating it.

.PARAMETER Backend
    Which inference backend the task should run: cuda (NVIDIA GPU, the
    default), npu / igpu / cpu (Intel, via OpenVINO), or openvino. Omit to let
    dictate.py use whatever BACKEND says.

    On the first NPU run OpenVINO compiles the model, which measured about six
    minutes. Do that once by hand -- dictate.py --selftest -- before
    registering the task, so it happens where you can watch it.

.EXAMPLE
    # From an Administrator PowerShell, in the project folder:
    .\install_startup.ps1

.EXAMPLE
    # Run on the Intel iGPU instead, leaving the NVIDIA card's VRAM free.
    .\install_startup.ps1 -Backend igpu

.EXAMPLE
    .\install_startup.ps1 -Uninstall
#>
[CmdletBinding()]
param(
    [switch]$Uninstall,

    [ValidateSet('cuda', 'openvino', 'npu', 'igpu', 'cpu')]
    [string]$Backend
)

$ErrorActionPreference = 'Stop'
$TaskName = 'WhisperDictationF11'

function Assert-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($id)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "This script must be run from an elevated (Administrator) PowerShell."
    }
}

Assert-Admin

if ($Uninstall) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed scheduled task '$TaskName'." -ForegroundColor Green
    } else {
        Write-Host "No scheduled task named '$TaskName' found; nothing to do."
    }
    Write-Host "Note: any currently running instance keeps going until you quit it from the tray."
    return
}

# --- resolve paths ----------------------------------------------------------
# $PSScriptRoot rather than $MyInvocation.MyCommand.Definition: the latter
# resolves to the caller's location when the script is dot-sourced, which would
# register a task pointing at the wrong directory.
$ProjectDir = if ($PSScriptRoot) { $PSScriptRoot }
              else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$Pythonw    = Join-Path $ProjectDir '.venv\Scripts\pythonw.exe'
$Script     = Join-Path $ProjectDir 'dictate.py'

if (-not (Test-Path $Pythonw)) {
    throw "pythonw.exe not found at '$Pythonw'. Create the venv first: python -m venv .venv"
}
if (-not (Test-Path $Script)) {
    throw "dictate.py not found at '$Script'."
}

Write-Host "Project : $ProjectDir"
Write-Host "Python  : $Pythonw"
Write-Host "Backend : $(if ($Backend) { $Backend } else { 'from dictate.py' })"

# --- build the task ---------------------------------------------------------
# Quote the script path -- $ProjectDir routinely contains a space, and an
# unquoted argument would hand pythonw.exe a truncated filename.
$taskArgs = "`"$Script`""
if ($Backend) {
    $taskArgs += " --backend $Backend"
}

$action = New-ScheduledTaskAction -Execute $Pythonw `
    -Argument $taskArgs -WorkingDirectory $ProjectDir

$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

# Interactive logon type: the process needs a desktop session for the tray
# icon and for keyboard hooks to work at all.
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive -RunLevel Highest

# The battery defaults matter on a laptop: out of the box a task is stopped
# the moment you unplug, which would silently kill dictation.
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -DontStopOnIdleEnd `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Write-Host "Replacing existing task '$TaskName'..."
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings `
    -Description 'F11 push-to-talk local Whisper dictation (English/Dutch).' | Out-Null

Write-Host ""
Write-Host "Registered scheduled task '$TaskName'." -ForegroundColor Green
Write-Host "It will start automatically at every logon."

if ($Backend -in @('npu', 'igpu', 'cpu', 'openvino')) {
    Write-Host ""
    Write-Host "OpenVINO compiles the model for the device on first load -- about" -ForegroundColor Yellow
    Write-Host "six minutes on the NPU, seconds on the iGPU. Run this once by hand" -ForegroundColor Yellow
    Write-Host "so it happens where you can see it, not silently at logon:" -ForegroundColor Yellow
    Write-Host "    .\.venv\Scripts\python dictate.py --backend $Backend --selftest"
}

Write-Host ""
Write-Host "Start it now with:  Start-ScheduledTask -TaskName $TaskName"
Write-Host "Log file:           $env:LOCALAPPDATA\WhisperDictate\dictate.log"
Write-Host "Remove it with:     .\install_startup.ps1 -Uninstall"
