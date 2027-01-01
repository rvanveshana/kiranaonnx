$ErrorActionPreference = "Stop"
$limits = @{
    ".krn" = 450
    ".ps1" = 450
    ".zig" = 800
}
$violations = @()
$roots = @("src", "lib", "tests", "tools")
foreach ($r in $roots) {
    if (-not (Test-Path $r)) { continue }
    Get-ChildItem -Path $r -Recurse -File | Where-Object { $limits.ContainsKey($_.Extension) } | ForEach-Object {
        if ($_.Extension -eq ".krn") {
            $lines = @(Get-Content $_.FullName | Where-Object { $_.TrimStart() -notlike '##*' }).Count
        } else {
            $lines = @(Get-Content $_.FullName).Count
        }
        $limit = $limits[$_.Extension]
        if ($lines -gt $limit) {
            $violations += [PSCustomObject]@{ File = $_.FullName; Lines = $lines; Limit = $limit }
        }
    }
}
if ($violations.Count -gt 0) {
    $violations | Format-Table -AutoSize
    exit 1
}
Write-Host "All kiranaonnx source, lib, test, and tool files satisfy line budgets (.krn non-KDoc/.ps1 <= 450, .zig <= 800)."
