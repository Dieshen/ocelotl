# Gemma4 noise floor: llama.cpp against itself, CPU vs CUDA.
#
# The Gemma4 logit contract (docs/validation/parity.md, "Gemma4 Logit
# Contract") sets every threshold from this measurement, not by hand. This
# script reproduces it from the repository plus the official llama.cpp release
# assets pinned in fixtures/gemma4/llama_cpp_reference.json:
#
#   1. Verify the release zips, the model and the corpus against their pinned
#      SHA-256 digests. Any mismatch stops the run before a binary executes.
#   2. Extract the CPU and CUDA builds.
#   3. llama-perplexity on CPU saves the full-vocabulary log-probabilities of
#      every scored token of the corpus (--kl-divergence-base).
#   4. The same run on CUDA, then again on CPU, each against that base
#      (--kl-divergence): KL divergence per token (mean, median, p99, p99.9,
#      max) and top-1 agreement. CPU-vs-CPU is the control: it must be ~0,
#      which shows the instrument measures the backends, not itself.
#   5. Greedy generation of every prompt in fixtures/gemma4/greedy_prompts.json
#      through llama-server on CPU and on CUDA; records the first token index
#      where the two token streams differ, and the CPU prompt and generated
#      token ids as the reference ocelotl is compared with.
#
#   -GreedyOnly skips steps 3 and 4 (the hashes are still verified first).
#
# Usage:
#   pwsh -File tools/gemma4-noise-floor.ps1 -Model <gguf> -ReleaseDir <dir with
#     the three b11606 zips> -WorkDir <scratch, ~4.5 GB free> [-Out <json>]
#
# Settings are the reference settings: non-flash attention, F32 K/V cache, no
# CPU weight repacking.

[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Model,
    [Parameter(Mandatory)] [string]$ReleaseDir,
    [Parameter(Mandatory)] [string]$WorkDir,
    [string]$Out,
    [int]$Ctx = 1024,
    [int]$Chunks = 16,
    [int]$Threads = 16,
    [int]$Port = 8097,
    [switch]$GreedyOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Pin = Get-Content (Join-Path $RepoRoot 'fixtures/gemma4/llama_cpp_reference.json') -Raw | ConvertFrom-Json
$Prompts = Get-Content (Join-Path $RepoRoot 'fixtures/gemma4/greedy_prompts.json') -Raw | ConvertFrom-Json
$Corpus = Join-Path $RepoRoot $Pin.corpus.path
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null

function Assert-Sha256([string]$Path, [string]$Want, [string]$What) {
    $got = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $Want.ToLowerInvariant()) {
        throw "$What does not match its pinned SHA-256: $Path is $got, pinned $Want. Not running anything."
    }
    Write-Host "  verified $What"
}

Write-Host '==> Verifying pinned inputs' -ForegroundColor Cyan
foreach ($asset in $Pin.llama_cpp.release_assets_sha256.PSObject.Properties) {
    Assert-Sha256 (Join-Path $ReleaseDir $asset.Name) $asset.Value $asset.Name
}
$modelName = Split-Path $Model -Leaf
$modelPin = $Pin.artifacts.PSObject.Properties[$modelName]
if (-not $modelPin) { throw "$modelName is not a pinned artifact in llama_cpp_reference.json" }
Assert-Sha256 $Model $modelPin.Value.sha256 $modelName
Assert-Sha256 $Corpus $Pin.corpus.sha256 'KLD corpus'

Write-Host '==> Extracting the pinned release' -ForegroundColor Cyan
$tag = $Pin.llama_cpp.tag
$cpuDir = Join-Path $WorkDir "$tag-cpu"
$cudaDir = Join-Path $WorkDir "$tag-cuda"
foreach ($pair in @(@($cpuDir, @("llama-$tag-bin-win-cpu-x64.zip")),
        @($cudaDir, @("llama-$tag-bin-win-cuda-13.4-x64.zip", 'cudart-llama-bin-win-cuda-13.4-x64.zip')))) {
    if (Test-Path $pair[0]) { Remove-Item $pair[0] -Recurse -Force }
    New-Item -ItemType Directory -Path $pair[0] | Out-Null
    foreach ($zip in $pair[1]) { Expand-Archive -LiteralPath (Join-Path $ReleaseDir $zip) -DestinationPath $pair[0] -Force }
}

$settings = @($Pin.reference_settings)
$common = @('-m', $Model, '-f', $Corpus, '-c', "$Ctx", '--chunks', "$Chunks", '-b', "$Ctx", '-ub', '512', '-t', "$Threads") + $settings
$base = Join-Path $WorkDir "$($modelName).cpu-base.kld"

function Invoke-Perplexity([string]$Dir, [string[]]$Extra, [string]$Log) {
    $exe = Join-Path $Dir 'llama-perplexity.exe'
    & $exe @common @Extra *> $Log
    if ($LASTEXITCODE -ne 0) { throw "llama-perplexity failed ($LASTEXITCODE); see $Log" }
}

function Read-KldStats([string]$Log) {
    $text = Get-Content $Log -Raw
    $num = { param($label) if ($text -match "(?m)^$([regex]::Escape($label))\s*:\s*(-?[0-9.]+)") { [double]$Matches[1] } else { throw "no '$label' in $Log" } }
    [ordered]@{
        mean_kld   = & $num 'Mean    KLD'
        median_kld = & $num 'Median  KLD'
        p99_kld    = & $num '99.0%   KLD'
        p999_kld   = & $num '99.9%   KLD'
        max_kld    = & $num 'Maximum KLD'
        top1_agreement_pct = & $num 'Same top p'
    }
}

if (-not $GreedyOnly) {
    Write-Host '==> CPU base (full-vocabulary log-probabilities)' -ForegroundColor Cyan
    Invoke-Perplexity $cpuDir @('-ngl', '0', '--kl-divergence-base', $base) (Join-Path $WorkDir 'cpu-base.log')
    Write-Host '==> CUDA vs CPU base' -ForegroundColor Cyan
    Invoke-Perplexity $cudaDir @('-ngl', '99', '--kl-divergence-base', $base, '--kl-divergence') (Join-Path $WorkDir 'cuda-vs-cpu.log')
    Write-Host '==> CPU vs CPU base (control)' -ForegroundColor Cyan
    Invoke-Perplexity $cpuDir @('-ngl', '0', '--kl-divergence-base', $base, '--kl-divergence') (Join-Path $WorkDir 'cpu-vs-cpu.log')
}

# llama-perplexity scores positions n_ctx/2 .. n_ctx-2 of each chunk.
$scored = $Chunks * ($Ctx - 1 - [Math]::Floor($Ctx / 2))

function Get-GreedyStreams([string]$Dir, [string]$Ngl) {
    $exe = Join-Path $Dir 'llama-server.exe'
    $log = Join-Path $WorkDir "server-ngl$Ngl.log"
    $serverArgs = @('-m', $Model, '-c', '2048', '-np', '1', '-t', "$Threads", '-ngl', $Ngl, '--port', "$Port", '--host', '127.0.0.1') + $settings
    $proc = Start-Process -FilePath $exe -ArgumentList $serverArgs -RedirectStandardError $log -RedirectStandardOutput "$log.out" -PassThru -WindowStyle Hidden
    try {
        $deadline = (Get-Date).AddMinutes(3)
        while ($true) {
            try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok') { break } } catch { }
            if ((Get-Date) -gt $deadline -or $proc.HasExited) { throw "llama-server did not become ready; see $log" }
            Start-Sleep -Milliseconds 500
        }
        foreach ($p in $Prompts.prompts) {
            $body = @{ prompt = $p; n_predict = $Prompts.n_predict; temperature = 0; top_k = 1; samplers = @('top_k'); seed = 0; cache_prompt = $false; return_tokens = $true } | ConvertTo-Json
            $r = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/completion" -Body $body -ContentType 'application/json'
            $tokBody = @{ content = $p; add_special = $true } | ConvertTo-Json
            $t = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port/tokenize" -Body $tokBody -ContentType 'application/json'
            , [ordered]@{ prompt_tokens = @($t.tokens); tokens = @($r.tokens) }
        }
    }
    finally {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        $proc.WaitForExit()
    }
}

Write-Host '==> Greedy generation, CPU then CUDA' -ForegroundColor Cyan
$cpuStreams = Get-GreedyStreams $cpuDir '0'
$cudaStreams = Get-GreedyStreams $cudaDir '99'
$greedy = for ($i = 0; $i -lt $Prompts.prompts.Count; $i++) {
    $a = @($cpuStreams[$i].tokens); $b = @($cudaStreams[$i].tokens)
    $n = [Math]::Min($a.Count, $b.Count)
    $first = $null
    for ($j = 0; $j -lt $n; $j++) { if ($a[$j] -ne $b[$j]) { $first = $j; break } }
    if ($null -eq $first -and $a.Count -ne $b.Count) { $first = $n }
    [ordered]@{ prompt = $i; cpu_tokens = $a.Count; cuda_tokens = $b.Count; first_divergence = $first }
}

$result = [ordered]@{
    llama_cpp = "$tag ($($Pin.llama_cpp.commit))"
    model = $modelName
    settings = ($settings -join ' ')
    ctx = $Ctx; chunks = $Chunks; scored_tokens = $scored
    greedy = @($greedy)
    cpu_reference = @(for ($i = 0; $i -lt $Prompts.prompts.Count; $i++) {
        [ordered]@{ prompt = $i; prompt_tokens = $cpuStreams[$i].prompt_tokens; tokens = $cpuStreams[$i].tokens }
    })
}
if (-not $GreedyOnly) {
    $result.cuda_vs_cpu = Read-KldStats (Join-Path $WorkDir 'cuda-vs-cpu.log')
    $result.cpu_vs_cpu_control = Read-KldStats (Join-Path $WorkDir 'cpu-vs-cpu.log')
}
$json = $result | ConvertTo-Json -Depth 5
if ($Out) { Set-Content -LiteralPath $Out -Value $json }
$json
