param(
    [Parameter(Mandatory = $true)][string]$TaskName,
    [Parameter(Mandatory = $true)][string]$TargetModule,
    [Parameter(Mandatory = $true)][string]$WorkingDirectory,
    [Parameter(Mandatory = $true)][string]$StatusPath,
    [Parameter(Mandatory = $true)][string]$StdoutPath,
    [Parameter(Mandatory = $true)][string]$StderrPath,
    [string]$PythonExecutable = "C:\Users\KPP\miniconda3\envs\myenv\python.exe",
    [string[]]$TargetArgument = @()
)

$ErrorActionPreference = "Stop"

function Quote-ProcessArgument([string]$Value) {
    return '"' + $Value.Replace('"', '\"') + '"'
}

$wrapperArguments = @(
    "-m",
    "r20_6g_tsn.research.jf_r20_persistent_task_wrapper_v1",
    "--working-directory", $WorkingDirectory,
    "--status", $StatusPath,
    "--stdout", $StdoutPath,
    "--stderr", $StderrPath,
    "--target-module", $TargetModule,
    "--"
) + $TargetArgument

$argumentString = ($wrapperArguments | ForEach-Object { Quote-ProcessArgument $_ }) -join " "
$action = New-ScheduledTaskAction `
    -Execute $PythonExecutable `
    -Argument $argumentString `
    -WorkingDirectory $WorkingDirectory
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -MultipleInstances IgnoreNew
$task = New-ScheduledTask -Action $action -Settings $settings
Register-ScheduledTask -TaskName $TaskName -InputObject $task -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
$info = Get-ScheduledTaskInfo -TaskName $TaskName
[ordered]@{
    task_name = $TaskName
    task_state = (Get-ScheduledTask -TaskName $TaskName).State.ToString()
    last_run_time = $info.LastRunTime.ToString("o")
    last_task_result = $info.LastTaskResult
    status_path = $StatusPath
    stdout_path = $StdoutPath
    stderr_path = $StderrPath
} | ConvertTo-Json -Compress
