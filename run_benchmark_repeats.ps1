param(
    [ValidateRange(1, 518)]
    [int]$Samples = 30,
    [string]$OutputDirectory = ""
)

# Run after activating the hydraulic Conda environment.
Push-Location -LiteralPath $PSScriptRoot -ErrorAction Stop
try {
    if (-not $OutputDirectory) {
        $stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
        $OutputDirectory = Join-Path 'artifacts' "benchmark_repeats_$stamp"
    }
    $variants = 'b0', 'b1', 'b2'
    $results = foreach ($round in 0..2) {
        $roundNumber = $round + 1
        for ($offset = 0; $offset -lt $variants.Count; $offset++) {
            # Rotate the order so every scheme runs first, second, and third once.
            $variant = $variants[($round + $offset) % $variants.Count]
            $path = Join-Path $OutputDirectory "round_${roundNumber}_${variant}.json"
            Write-Host "Round $roundNumber / $variant"
            python -X utf8 benchmark.py --variant $variant --samples $Samples --output $path
            if ($LASTEXITCODE -ne 0) {
                throw "Benchmark failed for $variant in round $roundNumber (exit code $LASTEXITCODE)."
            }
            $record = Get-Content -LiteralPath $path -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
            $latency = $record.inference.all_three_per_cycle_ms
            [pscustomobject]@{
                Variant = $variant
                P50 = [double]$latency.p50
                P95 = [double]$latency.p95
            }
        }
    }

    $summary = foreach ($variant in $variants) {
        $runs = @($results | Where-Object Variant -eq $variant)
        $p50 = @($runs.P50 | Sort-Object)
        $p95 = @($runs.P95 | Sort-Object)
        [pscustomobject]@{
            variant = $variant
            samples_per_run = $Samples
            median_run_p50_ms = [math]::Round($p50[1], 2)
            median_run_p95_ms = [math]::Round($p95[1], 2)
            min_run_p95_ms = [math]::Round($p95[0], 2)
            max_run_p95_ms = [math]::Round($p95[2], 2)
        }
    }
    $summaryPath = Join-Path $OutputDirectory 'summary.json'
    ConvertTo-Json -InputObject @($summary) | Set-Content -LiteralPath $summaryPath -Encoding UTF8 -ErrorAction Stop
    $summary | Format-Table -AutoSize
    Write-Host "Summary saved to $summaryPath"
}
finally {
    Pop-Location
}
