# Crate-boundary gate: `ocelotl-kernels` exposes no model-named public items.
#
# Kernels are shared compute. A public item named after a model family
# (parakeet, whisper, gemma, qwen) is model knowledge leaking into the shared
# crate, and the next model then has to either reuse a misnamed item or copy
# it. See docs/crate-boundaries.md for the rule this enforces.
#
# Scans every `.rs` file under the given directory (default
# crates/kernels/src) for a line that declares a `pub` (not `pub(crate)`) fn,
# struct, enum, const, static, mod, type or trait whose name contains a model
# family, or a `pub use` that re-exports one. Exit 1 lists each hit.
#
# Limitations (honest): line-based, so a declaration split across lines before
# its name is missed, and macro-generated items are not seen. It catches
# accidents, not adversaries.
#
# Exceptions: $Allow below, each with the reason it exists. A deprecated alias
# belongs here only until it is removed.

param(
    [string]$Path
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Path) {
    $Path = Join-Path $RepoRoot 'crates/kernels/src'
}

$Models = 'parakeet|whisper|gemma|qwen'
$Allow = @(
    # Deprecated alias of layer_norm_scalar, kept for one release (0.1.x).
    'layer_norm_whisper_scalar'
)

$declaration = "^\s*pub\s+(?:unsafe\s+|async\s+|const\s+)*(?:fn|struct|enum|const|static|mod|type|trait)\s+(?<name>[A-Za-z0-9_]*(?:$Models)[A-Za-z0-9_]*)"
$reexport = "^\s*pub\s+use\s+.*\b(?<name>[A-Za-z0-9_]*(?:$Models)[A-Za-z0-9_]*)\b"

$violations = New-Object System.Collections.Generic.List[string]
$files = Get-ChildItem -Path $Path -Recurse -Filter '*.rs' -File
foreach ($file in $files) {
    $lineNo = 0
    foreach ($line in Get-Content -LiteralPath $file.FullName) {
        $lineNo++
        foreach ($pattern in @($declaration, $reexport)) {
            $m = [regex]::Match($line, $pattern, 'IgnoreCase')
            if ($m.Success -and ($Allow -notcontains $m.Groups['name'].Value)) {
                $violations.Add("$($file.FullName):${lineNo}: $($line.Trim())")
                break
            }
        }
    }
}

if ($violations.Count -gt 0) {
    Write-Host "Model-named public items in a shared crate ($Path):" -ForegroundColor Red
    foreach ($v in $violations) {
        Write-Host "  $v"
    }
    Write-Host 'Rename to what the item does, or move it into the model''s module in ocelotl-models.'
    exit 1
}

Write-Host "Crate boundaries: no model-named public items in $Path ($($files.Count) files)."
exit 0
