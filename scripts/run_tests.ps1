# This script lives in scripts/, one level below the project root.
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot ".venv/Scripts/python.exe"

if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    Write-Error "Python executable not found: $pythonPath"
    exit 1
}

$reportDirectory = Join-Path $projectRoot "logs/tests"
New-Item -ItemType Directory -Path $reportDirectory -Force -ErrorAction Stop | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss-fff"
$reportPath = Join-Path $reportDirectory "test-$timestamp.log"

# Restore the caller's working directory even if the run fails.
Push-Location $projectRoot
try {
    # Send unittest output to stdout to avoid PowerShell 5.1 stderr formatting.
    $runnerCode = "import sys, unittest; unittest.main(module=None, argv=['unittest', 'discover', '-s', 'tests', '-v'], testRunner=unittest.TextTestRunner(stream=sys.stdout, verbosity=2))"
    & $pythonPath -c $runnerCode 2>&1 |
        Tee-Object -FilePath $reportPath
    $testExitCode = $LASTEXITCODE
    Write-Host "Test report: $reportPath"
}
finally {
    Pop-Location
}

exit $testExitCode
