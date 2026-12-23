# Put the reviewed hash of CubeCL's prebuilt LLVM where its build script looks.
#
# Run once before building with `cubecl-cuda` or `cubecl-hip`; verify.ps1 does it
# itself. The build then downloads the archive if it is missing and refuses any
# file but the reviewed one. What was reviewed, and how far, is in
# docs/benchmarks/cubecl-0.11.md.
#
# After a CubeCL update that needs another LLVM version, this pins the old one
# and the build fails: review the new archive before changing $Version.

$ErrorActionPreference = 'Stop'
$Version = '23.1.0-4'
$platform = if ($IsWindows) { 'windows-x64' } elseif ($IsLinux) { 'linux-x64' } else { $null }
if (-not $platform -or [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'No LLVM archive has been reviewed for this platform.'
}
$source = Join-Path $PSScriptRoot "llvm/$platform.checksums.json"
$cache = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.cache/tracel'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
Copy-Item -LiteralPath $source -Destination (Join-Path $cache "tracel-llvm-$Version-$platform.checksums.json") -Force
Write-Host "LLVM $Version pinned for $platform."
