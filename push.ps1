
param(
    [Parameter(Mandatory = $true)]
    [string]$Message
)

$ErrorActionPreference = "Stop"

Write-Host "`n=== SCAMSHIELD AI GITHUB PUSH ===" -ForegroundColor Cyan

# Check whether this is a Git repository
git rev-parse --is-inside-work-tree

if ($LASTEXITCODE -ne 0) {
    throw "This folder is not a Git repository."
}

# Check for changes
git add -A

if ($LASTEXITCODE -ne 0) {
    throw "Git add failed."
}

# Check whether there is anything to commit
git diff --cached --quiet

if ($LASTEXITCODE -eq 0) {
    Write-Host "No changes to commit." -ForegroundColor Yellow
    exit 0
}

# Create commit
git commit -m $Message

if ($LASTEXITCODE -ne 0) {
    throw "Commit failed."
}

# Push to GitHub
git push origin main

if ($LASTEXITCODE -ne 0) {
    throw "Push failed. Check your GitHub connection."
}

Write-Host "`nSuccessfully pushed to GitHub!" -ForegroundColor Green
