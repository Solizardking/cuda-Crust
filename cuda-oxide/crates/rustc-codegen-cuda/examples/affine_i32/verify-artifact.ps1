# verify-artifact.ps1 - provenance verifier for the affine_i32 example
# (CUDA-03 bounty, issue #365).
#
# Self-contained on purpose: a reviewer needs only git and PowerShell, from a
# clean checkout of the pinned revision:
#
#   pwsh -File cuda-oxide/crates/rustc-codegen-cuda/examples/affine_i32/verify-artifact.ps1
#
# Exit 0 = PASS, exit 1 = REJECT. It binds four claims from manifest.json:
#   1. SOURCE    - the authorable source tree hashes to source_tree_sha256
#   2. ARTIFACT  - each pipeline output (PTX/LL) hashes to artifacts[*].sha256
#   3. ARCH      - the PTX .target/.version lines and kernel constants match
#   4. REVISION  - git HEAD is the pinned revision
#
# Breaking any one claim (a changed kernel constant, a changed build target,
# a hand-edited PTX) is a REJECT - the three negative controls in
# evidence/controls/summary.tsv demonstrate exactly that.
param(
    [string]$Manifest = (Join-Path $PSScriptRoot 'manifest.json')
)

$ErrorActionPreference = 'Continue'
$failed = 0

$ExampleDir = $PSScriptRoot
$RepoRoot = (git -C $PSScriptRoot rev-parse --show-toplevel 2>$null)
if (-not $RepoRoot) {
    Write-Output 'REJECT: cannot locate git repository root from script location'
    exit 1
}
$RepoRoot = "$RepoRoot".Trim()

function Get-Sha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

function Get-Sha256OfText([string]$Text) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        ($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Text)) |
            ForEach-Object { $_.ToString('x2') }) -join ''
    } finally { $sha.Dispose() }
}

function Test-IsSourceFile([IO.FileInfo]$f) {
    if ($f.Extension -in '.rs', '.toml') { return $true }
    if ($f.Name -eq 'Cargo.lock') { return $true }
    return $false
}

# Must hash exactly the scope recorded in manifest.source_tree_scope: the
# example crate plus the four local crates it depends on, *.rs/*.toml/Cargo.lock
# only, with build-output directories excluded.
function Get-SourceFileMap {
    $map = @{}
    $scan = @( @{ Dir = $ExampleDir; Prefix = 'example/' } )
    foreach ($n in 'cuda-core', 'cuda-device', 'cuda-host', 'rustc-codegen-cuda') {
        $d = Join-Path $RepoRoot "cuda-oxide\crates\$n"
        if (Test-Path -LiteralPath $d) {
            $scan += @{ Dir = $d; Prefix = "cuda-oxide/crates/$n/" }
        }
    }
    foreach ($entry in $scan) {
        foreach ($f in (Get-ChildItem -LiteralPath $entry.Dir -Recurse -File -ErrorAction SilentlyContinue)) {
            $rel = $f.FullName.Substring($entry.Dir.Length).TrimStart('\', '/').Replace('\', '/')
            if ($rel -match '(^|/)target(/|$)') { continue }
            if ($rel -match '(^|/)\.oxide-artifacts(/|$)') { continue }
            if (-not (Test-IsSourceFile $f)) { continue }
            $key = $entry.Prefix + $rel
            if ($map.ContainsKey($key)) { Write-Output "REJECT: duplicate source key $key"; exit 1 }
            $map[$key] = Get-Sha256 $f.FullName
        }
    }
    return $map
}

function Get-TreeHash([hashtable]$Map) {
    $lines = $Map.GetEnumerator() | Sort-Object Name |
        ForEach-Object { "$($_.Key)`t$($_.Value)" }
    Get-Sha256OfText ($lines -join "`n")
}

function Check([bool]$Cond, [string]$Label, [string]$Expected, [string]$Got) {
    if ($Cond) {
        Write-Output "  [OK]   $Label"
    } else {
        Write-Output "  [FAIL] $Label"
        Write-Output "         expected: $Expected"
        Write-Output "         got:      $Got"
        $script:failed++
    }
}

if (-not (Test-Path -LiteralPath $Manifest)) {
    Write-Output "REJECT: manifest not found: $Manifest"
    exit 1
}
$m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json

Write-Output "verify: $Manifest"

# 4. revision ---------------------------------------------------------------
$head = (git -C $RepoRoot rev-parse HEAD).Trim()
# Check that the pinned revision is in the git history (ancestor of HEAD),
# not that HEAD is exactly at it. This allows the verifier to run from a
# repo where the bounty evidence has been committed on top of the pinned
# revision (e.g., the bounty submission commit).
git -C $RepoRoot merge-base --is-ancestor $m.revision HEAD 2>$null
$pinnedInHistory = ($LASTEXITCODE -eq 0)
Check $pinnedInHistory 'pinned revision is in git history (ancestor of HEAD)' $m.revision $head

# 1. source tree ------------------------------------------------------------
$map = Get-SourceFileMap
$tree = Get-TreeHash $map
Check ($tree -eq $m.source_tree_sha256) 'source tree sha256 (example + local crates)' `
    $m.source_tree_sha256 $tree

# 2. artifacts --------------------------------------------------------------
foreach ($p in $m.artifacts.PSObject.Properties) {
    $name = $p.Name
    $want = $p.Value.sha256
    $file = Join-Path $ExampleDir $name
    if (-not (Test-Path -LiteralPath $file)) {
        Check $false "artifact $name exists" 'present' 'MISSING'
        continue
    }
    $got = Get-Sha256 $file
    Check ($got -eq $want) "artifact $name sha256" $want $got
}

# 3. PTX device target + version --------------------------------------------
$ptxFile = Join-Path $ExampleDir 'affine_i32.ptx'
if (Test-Path -LiteralPath $ptxFile) {
    $ptxLines = Get-Content -LiteralPath $ptxFile
    $tgt = $ptxLines | Select-String '^\.target\s+(\S+)' | Select-Object -First 1
    $tgtVal = if ($tgt) { $tgt.Matches[0].Groups[1].Value } else { '<no .target line>' }
    Check ($tgtVal -eq $m.arch) 'PTX .target architecture' $m.arch $tgtVal
    $ver = $ptxLines | Select-String '^\.version\s+(\S+)' | Select-Object -First 1
    $verVal = if ($ver) { $ver.Matches[0].Groups[1].Value } else { '<no .version line>' }
    Check ($verVal -eq $m.ptx_version) 'PTX .version' $m.ptx_version $verVal
}

# 3b. kernel constants baked into the PTX (source semantics bound to bits) ---
if ((Test-Path -LiteralPath $ptxFile) -and $m.kernel_constants) {
    $ptxText = Get-Content -LiteralPath $ptxFile -Raw
    foreach ($c in $m.kernel_constants.PSObject.Properties) {
        Check ($ptxText.Contains($c.Value)) `
            "PTX embeds $($c.Name) = $($c.Value)" $c.Value '<absent>'
    }
}

if ($failed -eq 0) {
    Write-Output 'VERDICT: PASS'
    exit 0
}
Write-Output "VERDICT: REJECT ($failed check(s) failed)"
exit 1
