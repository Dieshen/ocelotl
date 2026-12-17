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

# A test run counts only if it ran exactly one test and that test passed:
# exit 0 alone is not a receipt (a filter that matches nothing also exits 0).
function Assert-RanOneTest {
    param([Parameter(Mandatory)] [string]$Output, [Parameter(Mandatory)] [string]$Label)
    Assert-RanTests -Output $Output -Label $Label -Count 1
}

function Assert-RanTests {
    param([Parameter(Mandatory)] [string]$Output, [Parameter(Mandatory)] [string]$Label, [Parameter(Mandatory)] [int]$Count)
    if ($Output -notmatch "test result: ok\. $Count passed; 0 failed") {
        throw "$Label did not run exactly $Count passing tests."
    }
}

# Run opt-in tests by name prefix and require exactly $Count to pass.
function Invoke-OptInTests {
    param([Parameter(Mandatory)] [string]$Filter, [Parameter(Mandatory)] [int]$Count, [Parameter(Mandatory)] [string]$Label)
    Write-Host "==> $Label" -ForegroundColor Cyan
    $output = & cargo test --release --locked -p ocelotl --lib -- --ignored $Filter 2>&1 | Out-String
    $exit = $LASTEXITCODE
    Write-Host $output
    if ($exit -ne 0) {
        throw "$Label failed with exit code $exit."
    }
    Assert-RanTests -Output $output -Label $Label -Count $Count
}

function Write-Skipped {
    param([Parameter(Mandatory)] [string]$Label, [Parameter(Mandatory)] [string]$Why)
    $banner = '!' * 78
    Write-Host $banner -ForegroundColor Yellow
    Write-Host "SKIPPED: $Label. $Why This run did NOT check it." -ForegroundColor Yellow
    Write-Host $banner -ForegroundColor Yellow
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

        # Regression lock (docs/validation/parity.md, Gemma4 Logit Contract):
        # chunk-1 logits of the pinned Gemma4 Q4_K_M must match the pinned
        # fingerprint. It needs the 5 GB model file; without it the stage is
        # skipped loudly and the final line says so, never a silent pass.
        Write-Host '==> Gemma4 regression lock: shape-check self-test' -ForegroundColor Cyan
        $selfTestCaught = $false
        try { Assert-RanOneTest -Output 'test result: ok. 0 passed; 0 failed; 1 ignored' -Label 'self-test' }
        catch { $selfTestCaught = $true }
        if (-not $selfTestCaught) {
            throw 'Regression-lock shape check accepted a run of zero tests.'
        }

        $lock = Get-Content -LiteralPath (Join-Path $RepoRoot 'fixtures/gemma4/regression_lock_q4_k_m.json') -Raw | ConvertFrom-Json
        $lockModel = if ($env:OCELOTL_GEMMA4_GGUF_PATH) {
            $env:OCELOTL_GEMMA4_GGUF_PATH
        }
        else {
            Join-Path $RepoRoot 'local-artifacts/gemma4_e4b_it_q4_k_m/google_gemma-4-E4B-it-Q4_K_M.gguf'
        }
        if (Test-Path -LiteralPath $lockModel) {
            Write-Host '==> Gemma4 regression lock' -ForegroundColor Cyan
            $hash = (Get-FileHash -LiteralPath $lockModel -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($hash -ne $lock.artifact_sha256) {
                throw "$lockModel has SHA-256 $hash, not the pinned $($lock.artifact) ($($lock.artifact_sha256))."
            }
            $previousModel = $env:OCELOTL_GEMMA4_GGUF_PATH
            $env:OCELOTL_GEMMA4_GGUF_PATH = $lockModel
            try {
                $lockOutput = & cargo test --release --locked -p ocelotl --lib -- --ignored --exact --nocapture `
                    gemma4::tests::local_gemma4_q4_k_m_chunk1_logits_match_the_regression_lock 2>&1 | Out-String
                $lockExit = $LASTEXITCODE
            }
            finally {
                $env:OCELOTL_GEMMA4_GGUF_PATH = $previousModel
            }
            Write-Host $lockOutput
            if ($lockExit -ne 0) {
                throw "Gemma4 regression lock failed with exit code $lockExit."
            }
            Assert-RanOneTest -Output $lockOutput -Label 'Gemma4 regression lock'
            if ($lockOutput -notmatch "regression lock: chunk-1 logits fnv1a64 $($lock.logits_fnv1a64)") {
                throw 'Gemma4 regression lock passed without printing the pinned fingerprint.'
            }
            $lockState = 'ran and matched'

            # Gemma4 tokenizer against the pinned llama-tokenize fixture, and
            # the same vocabulary through the wrong scheme (must fail).
            $previousModel = $env:OCELOTL_GEMMA4_GGUF_PATH
            $env:OCELOTL_GEMMA4_GGUF_PATH = $lockModel
            try {
                Invoke-OptInTests -Filter 'tokenizer_fixtures::local_gemma4_' -Count 2 -Label 'Gemma4 tokenizer fixtures'
            }
            finally {
                $env:OCELOTL_GEMMA4_GGUF_PATH = $previousModel
            }
            $gemmaTokenizerState = 'ran and matched'
        }
        else {
            $banner = '!' * 78
            Write-Host $banner -ForegroundColor Yellow
            Write-Host "SKIPPED: Gemma4 regression lock. No model file at $lockModel." -ForegroundColor Yellow
            Write-Host 'Set OCELOTL_GEMMA4_GGUF_PATH to the pinned Q4_K_M to run it. This run did NOT check it.' -ForegroundColor Yellow
            Write-Host $banner -ForegroundColor Yellow
            $lockState = 'SKIPPED (no model file)'
            Write-Skipped -Label 'Gemma4 tokenizer fixtures' -Why "No model file at $lockModel."
            $gemmaTokenizerState = 'SKIPPED (no model file)'
        }

        # Qwen2 tokenizer against its llama-tokenize fixture: needs llama.cpp's
        # models/ggml-vocab-qwen2.gguf at the pinned commit.
        if ($env:OCELOTL_QWEN2_VOCAB_GGUF_PATH -and (Test-Path -LiteralPath $env:OCELOTL_QWEN2_VOCAB_GGUF_PATH)) {
            Invoke-OptInTests -Filter 'tokenizer_fixtures::local_qwen2_' -Count 2 -Label 'Qwen2 tokenizer fixtures'
            $qwenTokenizerState = 'ran and matched'
        }
        else {
            Write-Skipped -Label 'Qwen2 tokenizer fixtures' -Why 'Set OCELOTL_QWEN2_VOCAB_GGUF_PATH to llama.cpp b11606 models/ggml-vocab-qwen2.gguf to run it.'
            $qwenTokenizerState = 'SKIPPED (no vocabulary file)'
        }
    }

    Write-Host "Verification mode '$Mode' passed." -ForegroundColor Green
    if ($Mode -eq 'Full') {
        foreach ($line in @(
                @('Gemma4 regression lock', $lockState),
                @('Gemma4 tokenizer fixtures', $gemmaTokenizerState),
                @('Qwen2 tokenizer fixtures', $qwenTokenizerState))) {
            Write-Host "$($line[0]): $($line[1])." -ForegroundColor $(if ($line[1] -like 'SKIPPED*') { 'Yellow' } else { 'Green' })
        }
    }
}
finally {
    Pop-Location
}
