#requires -Version 7.0
# SPDX-License-Identifier: GPL-3.0-or-later
[CmdletBinding()]
param(
    [string]$Source,
    [string]$Unit,
    [string]$ExpectedSha256,
    [double]$ExpectedSpanMm,
    [string]$Output,
    [int]$Timeout=1200,
    [string]$Jobs,
    [switch]$Stitch,
    [switch]$CheckHost
)
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot)
$PSNativeCommandUseErrorActionPreference = $false
$binary = $env:BLENDER_EXE
if (!$binary) { $binary = Join-Path $env:ProgramFiles 'Blender Foundation/Blender 5.3/blender.exe' }
if ([IO.Path]::GetFileName($binary) -ine "blender.exe" -or !$binary -or !(Test-Path -LiteralPath $binary -PathType Leaf)) {
    '{"ok":false,"error":{"code":"NOT_FOUND","message":"Set BLENDER_EXE with a Blender 5.3.0 executable path."}}'
    exit 3
}
$binary = (Resolve-Path -LiteralPath $binary).Path
$python = Join-Path (Split-Path -LiteralPath $binary) '5.3/python/bin/python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    '{"ok":false,"error":{"code":"NOT_FOUND","message":"Missing Blender 5.3 bundled Python."}}'
    exit 3
}
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
if(-not $Jobs){$Jobs=Join-Path $root 'runtime/audit/retopo-v7r'}
$arguments=@('-I','-B','-X','utf8',(Join-Path $PSScriptRoot 'retopo_v7r_cli.py'),'--jobs',$Jobs,'--timeout',$Timeout)
if($CheckHost){$arguments+='--host'}
else{
    if(-not ($Source -and $Unit -and $ExpectedSha256 -and $Output)){Write-Output '{"ok":false,"accepted":false,"error":"ValueError","message":"missing source, unit, hash or destination"}';exit 1}
    $arguments+=@('--project',$Source,'--unit',$Unit,'--expected-sha256',$ExpectedSha256,'--output',$Output,'--span-mm',$ExpectedSpanMm.ToString('R',[cultureinfo]::InvariantCulture))
    if($Stitch){$arguments+='--stitch'}
}
& $python @arguments
exit $LASTEXITCODE
