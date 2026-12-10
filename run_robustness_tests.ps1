# Run after activating the hydraulic Conda environment.
Push-Location -LiteralPath $PSScriptRoot -ErrorAction Stop
try {
    foreach ($variant in 'b0', 'b1', 'b2') {
        foreach ($condition in 'clean', 'mask_fs1', 'mask_fs1_fs2', 'noise_005', 'noise_010') {
            Write-Host "Test: $variant / $condition"
            python evaluate.py --variant $variant --condition $condition
            if ($LASTEXITCODE -ne 0) {
                throw "Evaluation failed for $variant / $condition (exit code $LASTEXITCODE)."
            }
        }
    }
}
finally {
    Pop-Location
}
