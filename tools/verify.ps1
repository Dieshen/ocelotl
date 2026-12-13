[CmdletBinding()]
param(
    [ValidateSet('Fast', 'Full')]
    [string]$Mode = 'Fast'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory)]
        [string]$Label,

        [Parameter(Mandatory)]
        [string]$Executable,

        [Parameter(Mandatory)]
        [string[]]$Arguments
    )

    Write-Host "==> $Label" -ForegroundColor Cyan
    & $Executable @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "$Label failed with exit code $exitCode."
    }
}

Push-Location $RepoRoot
try {
    Invoke-CheckedCommand `
        -Label 'Format check' `
        -Executable 'cargo' `
        -Arguments @('fmt', '--all', '--', '--check')

    Invoke-CheckedCommand `
        -Label 'Default workspace check' `
        -Executable 'cargo' `
        -Arguments @('check', '--workspace', '--all-targets', '--locked')

    Invoke-CheckedCommand `
        -Label 'Offline-by-default policy' `
        -Executable 'pwsh' `
        -Arguments @('-NoProfile', '-File', (Join-Path $RepoRoot 'ci/check-offline.ps1'))

    # The boundary check must be able to fail: run it on a planted violation
    # first, and refuse to trust a pass from a check that cannot see one.
    Write-Host '==> Crate-boundary check self-test' -ForegroundColor Cyan
    $plant = Join-Path ([System.IO.Path]::GetTempPath()) ("ocelotl-boundary-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $plant | Out-Null
    try {
        Set-Content -LiteralPath (Join-Path $plant 'planted.rs') -Value 'pub fn parakeet_planted_violation() {}'
        & pwsh -NoProfile -File (Join-Path $RepoRoot 'ci/check-crate-boundaries.ps1') -Path $plant | Out-Null
        if ($LASTEXITCODE -ne 1) {
            throw "Crate-boundary check did not flag a planted violation (exit $LASTEXITCODE)."
        }
    }
    finally {
        Remove-Item -LiteralPath $plant -Recurse -Force
    }

    Invoke-CheckedCommand `
        -Label 'Crate boundaries (no model-named public items in kernels)' `
        -Executable 'pwsh' `
        -Arguments @('-NoProfile', '-File', (Join-Path $RepoRoot 'ci/check-crate-boundaries.ps1'))

    if ($Mode -eq 'Full') {
        Invoke-CheckedCommand `
            -Label 'Default workspace tests' `
            -Executable 'cargo' `
            -Arguments @('test', '--workspace', '--locked')

        Invoke-CheckedCommand `
            -Label 'All-feature no-launch check' `
            -Executable 'cargo' `
            -Arguments @(
                'check',
                '--workspace',
                '--all-targets',
                '--all-features',
                '--locked'
            )

        Invoke-CheckedCommand `
            -Label 'Clippy (all targets and features)' `
            -Executable 'cargo' `
            -Arguments @(
                'clippy',
                '--workspace',
                '--all-targets',
                '--all-features',
                '--locked',
                '--',
                '-D',
                'warnings'
            )
    }

    Write-Host "Verification mode '$Mode' passed." -ForegroundColor Green
}
finally {
    Pop-Location
}
