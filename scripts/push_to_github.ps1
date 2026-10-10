<#
.SYNOPSIS
    Push this repository to a new public GitHub repository.

.DESCRIPTION
    The repository has already been initialised and committed locally.  This
    script only creates the remote and pushes, so your credentials never leave
    your machine.

    Choose ONE of the two authentication routes below.

    1. GitHub CLI (easiest, if `gh` is installed and authenticated):
           gh auth login
           .\scripts\push_to_github.ps1 -RepoName msocd-ordinal-copula -UseGh

    2. A personal access token with the `repo` scope:
           $env:GITHUB_TOKEN = "ghp_..."
           .\scripts\push_to_github.ps1 -RepoName msocd-ordinal-copula -Owner your-username

    If neither `git` nor `gh` is on your PATH, the script falls back to the
    portable Git bundled in .\tools\mingit.

.PARAMETER RepoName
    Name of the repository to create. Default: msocd-ordinal-copula

.PARAMETER Owner
    GitHub user or organisation. Defaults to the authenticated user for `gh`,
    or to $env:GITHUB_USER for the token route.

.PARAMETER UseGh
    Use the GitHub CLI instead of the REST API with a token.
#>
[CmdletBinding()]
param(
    [string]$RepoName = "msocd-ordinal-copula",
    [string]$Owner = $env:GITHUB_USER,
    [string]$Description = "Multi-Scale Ordinal-Copula Descriptor: exactly tone-map-invariant features for clustering",
    [switch]$UseGh
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

function Resolve-Git {
    $cmd = Get-Command git -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $local = Join-Path $repoRoot "tools\mingit\cmd\git.exe"
    if (Test-Path $local) { return $local }
    throw "git not found. Install Git or run scripts\fetch_git.py (if present) to unpack MinGit into tools\mingit."
}

$git = Resolve-Git
Write-Host "using git: $git"
& $git rev-parse --is-inside-work-tree | Out-Null
if ($LASTEXITCODE -ne 0) { throw "not a git repository: $repoRoot" }

$status = & $git status --porcelain
if ($status) {
    Write-Host "uncommitted changes present; committing them first" -ForegroundColor Yellow
    & $git add -A
    & $git commit -m "Update artefacts"
}

if ($UseGh) {
    $gh = Get-Command gh -ErrorAction SilentlyContinue
    if (-not $gh) { throw "gh not found on PATH; omit -UseGh to use the token route" }
    & gh repo create "$RepoName" --public --source=. --remote=origin --push --description $Description
    if ($LASTEXITCODE -ne 0) { throw "gh repo create failed" }
    Write-Host "pushed. Open: https://github.com/$(gh api user --jq .login)/$RepoName" -ForegroundColor Green
    exit 0
}

if (-not $env:GITHUB_TOKEN) { throw "set `$env:GITHUB_TOKEN (scope: repo) or pass -UseGh" }

$headers = @{
    Authorization          = "Bearer $env:GITHUB_TOKEN"
    Accept                 = "application/vnd.github+json"
    "X-GitHub-Api-Version" = "2022-11-28"
    "User-Agent"           = "msocd-push-script"
}

if (-not $Owner) {
    $me = Invoke-RestMethod -Uri "https://api.github.com/user" -Headers $headers
    $Owner = $me.login
}

Write-Host "creating $Owner/$RepoName ..."
$body = @{ name = $RepoName; description = $Description; private = $false;
           has_issues = $true; has_wiki = $false } | ConvertTo-Json
try {
    Invoke-RestMethod -Method Post -Uri "https://api.github.com/user/repos" `
        -Headers $headers -Body $body -ContentType "application/json" | Out-Null
    Write-Host "repository created"
} catch {
    Write-Host "create returned an error (it may already exist): $($_.Exception.Message)" -ForegroundColor Yellow
}

$remote = "https://github.com/$Owner/$RepoName.git"
$existing = & $git remote
if ($existing -contains "origin") { & $git remote remove origin }
& $git remote add origin $remote

# Push over HTTPS with the token supplied inline; the token is not written to disk.
$pushUrl = "https://x-access-token:$($env:GITHUB_TOKEN)@github.com/$Owner/$RepoName.git"
& $git push $pushUrl "HEAD:main" --force
if ($LASTEXITCODE -ne 0) { throw "push failed" }
Write-Host "pushed. Open: https://github.com/$Owner/$RepoName" -ForegroundColor Green
