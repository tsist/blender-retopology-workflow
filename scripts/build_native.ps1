#requires -Version 7.0
# Build both native helpers into a fresh directory before publishing any output.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$dest = Join-Path $root 'tools/blenderctl/retopo_runtime/05'
$names = @('reducer_local.dll', 'stats.dll')
foreach ($file in ($names + 'native.json')) {
    if (Test-Path -LiteralPath (Join-Path $dest $file)) { throw "Already built $file. Use a fresh source checkout." }
}
$stage = Join-Path $root ('build/' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
& (Join-Path $root 'native/compile.cmd') $stage
if ($LASTEXITCODE) { throw 'Build failed. Check Visual Studio C++ x64 build tools and the Windows SDK.' }
$hashes = [ordered]@{}
foreach ($file in $names) {
    $hashes[$file] = (Get-FileHash -LiteralPath (Join-Path $stage $file) -Algorithm SHA256).Hash.ToLowerInvariant()
}
$hashes | ConvertTo-Json | Out-File -LiteralPath (Join-Path $stage 'native.json') -NoClobber -Encoding utf8NoBOM
foreach ($file in ($names + 'native.json')) {
    [IO.File]::Copy((Join-Path $stage $file),(Join-Path $dest $file),$false)
}
$hashes
