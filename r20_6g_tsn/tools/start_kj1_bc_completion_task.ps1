param(
    [Parameter(Mandatory=$true)][string]$TaskName,
    [Parameter(Mandatory=$true)][string]$WorkingDirectory,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [Parameter(Mandatory=$true)][string]$StatusPath,
    [Parameter(Mandatory=$true)][string]$StdoutPath,
    [Parameter(Mandatory=$true)][string]$StderrPath,
    [string]$PythonExecutable='C:\Users\KPP\miniconda3\envs\myenv\pythonw.exe',
    [switch]$Resume
)
$ErrorActionPreference='Stop'
if ([IO.Path]::GetFileName($PythonExecutable) -ine 'pythonw.exe' -or !(Test-Path -LiteralPath $PythonExecutable)) {
    throw 'A verified same-environment pythonw.exe is required; no console fallback'
}
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) { throw 'Task exists; no replacement' }
$workspacePath=(Resolve-Path -LiteralPath $WorkingDirectory).Path
$outputPath=(Resolve-Path -LiteralPath $OutputDirectory).Path
$workspacePrefix=$workspacePath.TrimEnd('\')+'\'
if (!$outputPath.StartsWith($workspacePrefix,[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output directory must remain inside the project workspace'
}
foreach ($artifactPath in @($StatusPath,$StdoutPath,$StderrPath)) {
    $resolvedArtifact=[IO.Path]::GetFullPath($artifactPath)
    if (!$resolvedArtifact.StartsWith($outputPath.TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase)) {
        throw 'Wrapper paths must remain inside the frozen output directory'
    }
    if (Test-Path -LiteralPath $resolvedArtifact) { throw 'Wrapper output already exists; preserve prior attempts' }
}
foreach ($required in @('protocol.json','spec.json','binding.json')) {
    if (!(Test-Path -LiteralPath (Join-Path $outputPath $required))) { throw ('Missing frozen '+$required) }
}
$superviseCommand='supervise'
if ($Resume) { throw 'This finite package permits no resume or automatic retry' }
function Quote-ProcessArgument([string]$Value) { return '"'+$Value.Replace('"','\"')+'"' }
$arguments=@(
    '-m','r20_6g_tsn.research.jf_r20_persistent_task_wrapper_v1',
    '--working-directory',$workspacePath,'--status',$StatusPath,
    '--stdout',$StdoutPath,'--stderr',$StderrPath,
    '--target-module','r20_6g_tsn.research.kj1_bc_completion_meter_v2',
    '--',$superviseCommand,$outputPath
)
$argumentString=($arguments | ForEach-Object { Quote-ProcessArgument $_ }) -join ' '
$action=New-ScheduledTaskAction -Execute $PythonExecutable -Argument $argumentString -WorkingDirectory $workspacePath
# Engineering watchdog only. The Python supervisor enforces the frozen
# 3600-second bounded package, including previously paid preflight.
$settings=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 90) -MultipleInstances IgnoreNew
$task=New-ScheduledTask -Action $action -Settings $settings
Register-ScheduledTask -TaskName $TaskName -InputObject $task | Out-Null
$registered=Get-ScheduledTask -TaskName $TaskName
$registeredLimit=[System.Xml.XmlConvert]::ToTimeSpan($registered.Settings.ExecutionTimeLimit)
if ($registeredLimit -ne [TimeSpan]::FromMinutes(90) -or $registered.Actions.Execute -ine $PythonExecutable) {
    throw 'Registered task does not match frozen windowless/90-minute outer envelope; not started'
}
Start-ScheduledTask -TaskName $TaskName
$info=Get-ScheduledTaskInfo -TaskName $TaskName
[ordered]@{
    task_name=$TaskName
    task_state=(Get-ScheduledTask -TaskName $TaskName).State.ToString()
    last_run_time=$info.LastRunTime.ToString('o')
    last_task_result=$info.LastTaskResult
    outer_execution_limit=$registered.Settings.ExecutionTimeLimit
    python_executable=$PythonExecutable
    output_directory=$outputPath
    explicit_resume=[bool]$Resume
    status_path=$StatusPath
    stdout_path=$StdoutPath
    stderr_path=$StderrPath
} | ConvertTo-Json -Compress
