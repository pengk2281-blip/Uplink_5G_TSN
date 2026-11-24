param(
    [Parameter(Mandatory=$true)][string]$TaskName,
    [Parameter(Mandatory=$true)][string]$TargetModule,
    [Parameter(Mandatory=$true)][string]$WorkingDirectory,
    [Parameter(Mandatory=$true)][string]$StatusPath,
    [Parameter(Mandatory=$true)][string]$StdoutPath,
    [Parameter(Mandatory=$true)][string]$StderrPath,
    [string]$PythonExecutable='C:\Users\KPP\miniconda3\envs\myenv\pythonw.exe',
    [string[]]$TargetArgument=@()
)
$ErrorActionPreference='Stop'
if ([System.IO.Path]::GetFileName($PythonExecutable) -ne 'pythonw.exe' -or !(Test-Path -LiteralPath $PythonExecutable)) {
    throw 'A verified same-environment pythonw.exe is required; no console fallback'
}
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) { throw 'Task exists; no replacement' }
$forward = @{}
foreach ($key in $PSBoundParameters.Keys) { $forward[$key] = $PSBoundParameters[$key] }
$forward['PythonExecutable'] = $PythonExecutable
& (Join-Path $PSScriptRoot 'start_persistent_python_task.ps1') @forward
