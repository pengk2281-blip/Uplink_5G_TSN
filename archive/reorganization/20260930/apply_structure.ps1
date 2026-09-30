$ErrorActionPreference = 'Stop'
$repoRoot = 'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN'
$repoRoot = (Resolve-Path -LiteralPath $repoRoot).ProviderPath.TrimEnd('\')
$planPath = Join-Path $repoRoot 'archive\reorganization\20260930\plan.json'
$plan = Get-Content -LiteralPath $planPath -Raw -Encoding UTF8 | ConvertFrom-Json
$head = (& git -C $repoRoot rev-parse HEAD).Trim()
$remote = (& git -C $repoRoot rev-parse origin/main).Trim()
if ($head -ne $plan.baseline_commit -or $remote -ne $plan.baseline_commit) {
    throw 'The pushed baseline does not match the cleanup plan.'
}
function WorkspacePath([string] $relative) {
    $absolute = [IO.Path]::GetFullPath((Join-Path $repoRoot $relative))
    if (-not $absolute.StartsWith($repoRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Target outside workspace: $absolute"
    }
    return $absolute
}
# Validate all final absolute targets before any recursive deletion or move.
foreach ($item in $plan.deletes) {
    $absolute = WorkspacePath $item
    if ($absolute -eq (Join-Path $repoRoot '.git') -or $absolute.StartsWith((Join-Path $repoRoot '.git') + '\')) {
        throw 'Refusing a Git metadata target.'
    }
}
foreach ($pair in $plan.moves) {
    $source = WorkspacePath $pair[0]
    $destination = WorkspacePath $pair[1]
    if (-not (Test-Path -LiteralPath $source)) { throw "Missing source: $source" }
    if (Test-Path -LiteralPath $destination) { throw "Existing destination: $destination" }
}
foreach ($item in $plan.deletes) {
    $absolute = WorkspacePath $item
    if (Test-Path -LiteralPath $absolute) {
        Remove-Item -LiteralPath $absolute -Recurse -Force
    }
}
foreach ($pair in $plan.moves) {
    $source = WorkspacePath $pair[0]
    $destination = WorkspacePath $pair[1]
    $parent = Split-Path -Parent $destination
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    Move-Item -LiteralPath $source -Destination $destination
}
# Remove empty containers only; local working-memory directory is preserved.
foreach ($relative in @('tools', '开题汇报')) {
    $absolute = WorkspacePath $relative
    if (Test-Path -LiteralPath $absolute) {
        Get-ChildItem -LiteralPath $absolute -Directory -Recurse | Sort-Object FullName -Descending | ForEach-Object {
            if (@(Get-ChildItem -LiteralPath $_.FullName -Force).Count -eq 0) {
                Remove-Item -LiteralPath $_.FullName
            }
        }
        if (@(Get-ChildItem -LiteralPath $absolute -Force).Count -eq 0) { Remove-Item -LiteralPath $absolute }
    }
}
Write-Output ('Moved entries: ' + $plan.moves.Count + '; cache/generated targets removed: ' + $plan.deletes.Count)
