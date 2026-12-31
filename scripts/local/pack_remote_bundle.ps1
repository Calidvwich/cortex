param(
    [string]$OutName = "cortex-remote-bundle.zip"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$OutDir = Join-Path $RepoRoot "outputs"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$ZipPath = Join-Path $OutDir $OutName
$ShaPath = "$ZipPath.sha256"

if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}

$StageDir = Join-Path $OutDir "_bundle_stage"
if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$Items = @(
    "src",
    "configs",
    "data\probes",
    "data\probes_heldout",
    "scripts\remote",
    "requirements-remote.txt",
    "REMOTE_WORKFLOW.md"
)

foreach ($rel in $Items) {
    $srcPath = Join-Path $RepoRoot $rel
    $dstPath = Join-Path $StageDir $rel
    $dstParent = Split-Path -Parent $dstPath
    New-Item -ItemType Directory -Force -Path $dstParent | Out-Null
    Copy-Item -Recurse -Force $srcPath $dstPath
}

# Remove __pycache__ inside stage
Get-ChildItem -Path $StageDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipPath -Force
Remove-Item -Recurse -Force $StageDir

$hash = (Get-FileHash -Algorithm SHA256 $ZipPath).Hash.ToLowerInvariant()
"$hash  $OutName" | Set-Content -Encoding ASCII -Path $ShaPath

Write-Output "Created bundle: $ZipPath"
Write-Output "SHA256: $hash"
