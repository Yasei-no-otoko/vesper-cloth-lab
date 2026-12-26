# Compile the freestanding SIMD module with Swift's Clang and wasm-ld.
[CmdletBinding()]
param([string] $Clang)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Clang) {
    $Clang = Get-Command clang++.exe -CommandType Application -All |
        Where-Object { $_.Source -match '[\\/]Swift[\\/]' } |
        Select-Object -First 1 -ExpandProperty Source
}
if (-not $Clang) { throw "Add Swift clang++ to PATH or pass -Clang with its full path." }
$null = Get-Command wasm-ld.exe -CommandType Application -ErrorAction Stop
$output = Join-Path $root 'assets/rig.wasm'
$null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $output)
$options = @(
    '--target=wasm32', '-std=c++20', '-nostdlib', '-msimd128', '-mbulk-memory', '-O3',
    '-ffp-contract=off', '-fno-exceptions', '-fno-rtti', '-Wall', '-Wextra', '-Werror',
    '-Wl,--no-entry,--export-memory,--export=__heap_base,--strip-all'
)
& $Clang @options (Join-Path $root 'src/rig.cpp') -o $output
if ($LASTEXITCODE -ne 0) { throw "WASM compilation failed with exit code $LASTEXITCODE." }
Write-Output "Built $output ($((Get-Item -LiteralPath $output).Length) bytes)"
