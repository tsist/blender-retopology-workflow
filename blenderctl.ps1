#requires -Version 7.0
# SPDX-License-Identifier: GPL-3.0-or-later
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$binary = $env:BLENDER_EXE
if (!$binary) { $binary = Join-Path $env:ProgramFiles 'Blender Foundation/Blender 5.3/blender.exe' }
for ($i=0; $i -lt $args.Count; $i++) {
    if ($args[$i] -ceq '--blender') { $binary = $args[$i+1] }
    if ($args[$i] -clike '--blender=*') { $binary = $args[$i].Substring(10) }
}
if (!$binary -or !(Test-Path -LiteralPath $binary -PathType Leaf)) {
    '{"ok":false,"error":{"code":"NOT_FOUND","message":"Set BLENDER_EXE or pass --blender with a Blender 5.3.0 executable path."}}'
    exit 3
}
$binary = (Resolve-Path -LiteralPath $binary).Path
$python = Join-Path (Split-Path -LiteralPath $binary) '5.3/python/bin/python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    '{"ok":false,"error":{"code":"NOT_FOUND","message":"Missing Blender 5.3 bundled Python."}}'
    exit 3
}
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
& $python -B -I -X utf8 (Join-Path $PSScriptRoot 'tools/blenderctl/launcher.py') $binary @args
exit $LASTEXITCODE
