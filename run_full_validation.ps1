# Run after activating the hydraulic Conda environment.
Push-Location -LiteralPath $PSScriptRoot -ErrorAction Stop
try {
    foreach ($variant in 'b1', 'b2') {
        foreach ($seconds in 10, 30, 60) {
            Write-Host "Validation: ${variant}, ${seconds}s"

            python build_features.py --variant $variant --seconds $seconds --output "data/features_${variant}_${seconds}s.csv"
            if ($LASTEXITCODE -ne 0) {
                throw "Feature construction failed for ${variant}, ${seconds}s (exit code $LASTEXITCODE)."
            }

            python train.py --variant $variant --seconds $seconds --target all
            if ($LASTEXITCODE -ne 0) {
                throw "Training failed for ${variant}, ${seconds}s (exit code $LASTEXITCODE)."
            }
        }
    }
}
finally {
    Pop-Location
}
