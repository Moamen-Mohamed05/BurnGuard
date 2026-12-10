
$sourceFolder = Join-Path $PSScriptRoot "Member1_results_parts"
$outputFile = Join-Path $PSScriptRoot "Member1_results.zip"

$parts = Get-ChildItem $sourceFolder -File |
    Sort-Object Name

if ($parts.Count -eq 0) {
    Write-Host "No archive parts found!"
    exit 1
}

$out = [System.IO.File]::Create($outputFile)

try {
    foreach ($file in $parts) {
        $part = [System.IO.File]::OpenRead($file.FullName)
        try {
            $part.CopyTo($out)
        }
        finally {
            $part.Dispose()
        }
    }
}
finally {
    $out.Dispose()
}

Write-Host "Archive restored successfully!"
Write-Host "File: $outputFile"
