<#
.SYNOPSIS
    Provisions an isolated embedded Windows Python 3.11.9 runtime for RDNA-Boosts Launcher.

.DESCRIPTION
    Downloads (if absent) python-3.11.9-embed-amd64.zip into <DataDir>\runtime\python\,
    configures python311._pth to enable site-packages and expose <RepoRoot>\src (using a
    portable relative path whenever runtime\python resides under <RepoRoot>),
    bootstraps pip via get-pip.py, and installs GUI dependencies from requirements-gui.txt
    unless -SkipGuiDeps is specified.

    Zero dependency on any system-wide Python installation.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$DataDir = "",
    [string]$PythonVersion = "3.11.9",
    [string]$Proxy = "",
    [string]$MirrorBaseUrl = "",
    [string]$PipIndexUrl = "",
    [string]$ExpectedSha256 = "",
    [switch]$SkipGuiDeps,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $RepoRoot = [System.IO.Path]::GetFullPath($RepoRoot)
}

if (-not $DataDir) {
    if ($env:RDNA_LAUNCHER_DATA_DIR) {
        $DataDir = [System.IO.Path]::GetFullPath($env:RDNA_LAUNCHER_DATA_DIR)
    } else {
        $DataDir = Join-Path $RepoRoot ".local-data"
    }
} else {
    $DataDir = [System.IO.Path]::GetFullPath($DataDir)
}

$RuntimeDir = Join-Path $DataDir "runtime\python"
$PythonExe = Join-Path $RuntimeDir "python.exe"
$PythonWExe = Join-Path $RuntimeDir "pythonw.exe"
$SrcDir = Join-Path $RepoRoot "src"
$ReqFile = Join-Path $RepoRoot "requirements-gui.txt"
$ZipName = "python-$PythonVersion-embed-amd64.zip"
$OfficialBase = "https://www.python.org/ftp/python/$PythonVersion"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"

function Invoke-SafeDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$OutFile,
        [string]$ProxyUrl = ""
    )
    $params = @{
        Uri             = $Url
        OutFile         = $OutFile
        UseBasicParsing = $true
        TimeoutSec      = 180
    }
    if ($ProxyUrl) {
        $params["Proxy"] = $ProxyUrl
    }
    Invoke-WebRequest @params
}

function Get-RelativePathCompat {
    param(
        [Parameter(Mandatory = $true)][string]$BaseDir,
        [Parameter(Mandatory = $true)][string]$TargetPath
    )
    $baseFull = [System.IO.Path]::GetFullPath($BaseDir).TrimEnd('\', '/') + '\'
    $targetFull = [System.IO.Path]::GetFullPath($TargetPath)
    $baseRoot = [System.IO.Path]::GetPathRoot($baseFull)
    $targetRoot = [System.IO.Path]::GetPathRoot($targetFull)
    if ($baseRoot -ine $targetRoot) {
        return $targetFull
    }
    $baseUri = New-Object System.Uri($baseFull)
    $targetUri = New-Object System.Uri($targetFull)
    $relUri = $baseUri.MakeRelativeUri($targetUri)
    return [System.Uri]::UnescapeDataString($relUri.ToString()).Replace('/', '\')
}

function Ensure-PthFile {
    param(
        [Parameter(Mandatory = $true)][string]$PyDir,
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$ProjectRoot
    )
    $pthFiles = Get-ChildItem -Path $PyDir -Filter "python*._pth" -ErrorAction SilentlyContinue
    if (-not $pthFiles) {
        Write-Warning "No python*._pth file found in $PyDir"
        return
    }
    $resolvedSrc = [System.IO.Path]::GetFullPath($SourcePath)
    $resolvedPyDir = [System.IO.Path]::GetFullPath($PyDir)
    $resolvedRoot = [System.IO.Path]::GetFullPath($ProjectRoot).TrimEnd('\', '/') + '\'
    # Use a portable relative path whenever runtime\python lives inside <RepoRoot>
    if (($resolvedPyDir.TrimEnd('\', '/') + '\').StartsWith($resolvedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        $desiredSrc = Get-RelativePathCompat -BaseDir $resolvedPyDir -TargetPath $resolvedSrc
    } else {
        $desiredSrc = $resolvedSrc
    }

    foreach ($pth in $pthFiles) {
        $rawLines = Get-Content -Path $pth.FullName -Encoding UTF8
        $outLines = New-Object System.Collections.Generic.List[string]
        $hasImportSite = $false
        $hasDesiredSrc = $false

        foreach ($line in $rawLines) {
            $trimmed = $line.Trim()
            if ($trimmed -eq "#import site" -or $trimmed -eq "import site") {
                if (-not $hasImportSite) {
                    $outLines.Add("import site")
                    $hasImportSite = $true
                }
                continue
            }
            # Remove stale absolute or old relative entries pointing at a ...\src directory
            $isOldSrcEntry = (
                $trimmed -imatch "(^|[\\/])src$" -and
                $trimmed -ine $desiredSrc
            )
            if ($isOldSrcEntry) {
                continue
            }
            if ($trimmed -ieq $desiredSrc) {
                if (-not $hasDesiredSrc) {
                    $outLines.Add($desiredSrc)
                    $hasDesiredSrc = $true
                }
                continue
            }
            $outLines.Add($line)
        }
        if (-not $hasDesiredSrc) {
            $outLines.Add($desiredSrc)
        }
        if (-not $hasImportSite) {
            $outLines.Add("import site")
        }
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllLines($pth.FullName, $outLines, $utf8NoBom)
    }
}

function Verify-ZipChecksum {
    param(
        [Parameter(Mandatory = $true)][string]$ZipPath,
        [string]$BaseUrl = "",
        [string]$ManualSha256 = "",
        [string]$ProxyUrl = ""
    )
    $actual = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "[bootstrap] SHA-256 ($ZipName): $actual"

    $expected = $ManualSha256.Trim().ToLowerInvariant()
    if (-not $expected -and $BaseUrl) {
        $shaUrl = "$BaseUrl.sha256"
        $tmpSha = "$ZipPath.sha256"
        try {
            Invoke-SafeDownload -Url $shaUrl -OutFile $tmpSha -ProxyUrl $ProxyUrl
            $text = (Get-Content -Path $tmpSha -Raw -ErrorAction Stop).Trim()
            if ($text -match "([0-9a-fA-F]{64})") {
                $expected = $Matches[1].ToLowerInvariant()
            }
        } catch {
            Write-Host "[bootstrap] Note: optional checksum sidecar not available ($shaUrl)"
        } finally {
            if (Test-Path $tmpSha) {
                Remove-Item -Path $tmpSha -Force -ErrorAction SilentlyContinue
            }
        }
    }

    if ($expected) {
        if ($actual -ne $expected) {
            throw "SHA-256 mismatch for $ZipName! Expected $expected, got $actual."
        }
        Write-Host "[bootstrap] SHA-256 verification passed."
    } else {
        Write-Host "[bootstrap] Computed SHA-256 logged (no expected checksum supplied or sidecar found)."
    }
}

function Test-PyImport {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [Parameter(Mandatory = $true)][string]$ModuleName
    )
    # Windows PowerShell 5.1 converts native stderr into ErrorRecords which throw under
    # $ErrorActionPreference = "Stop". Temporarily relax to "Continue" inside try/finally.
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $global:LASTEXITCODE = 0
        & $Exe -c "import $ModuleName" 2>$null 1>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

if ($CheckOnly) {
    $hasPy = Test-Path $PythonExe
    $hasPyW = Test-Path $PythonWExe
    $hasPip = $false
    $hasGui = $false
    if ($hasPy) {
        $hasPip = Test-PyImport -Exe $PythonExe -ModuleName "pip"
        $hasGui = Test-PyImport -Exe $PythonExe -ModuleName "PySide6"
    }
    $result = [ordered]@{
        repo_root      = $RepoRoot
        data_dir       = $DataDir
        runtime_dir    = $RuntimeDir
        python_exe     = $PythonExe
        python_exists  = $hasPy
        pythonw_exists = $hasPyW
        pip_ready      = $hasPip
        pyside6_ready  = $hasGui
    }
    $result | ConvertTo-Json -Depth 3
    if ($hasPy -and ($SkipGuiDeps -or $hasGui)) {
        exit 0
    }
    exit 1
}

[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

if (-not (Test-Path $RuntimeDir)) {
    New-Item -ItemType Directory -Path $RuntimeDir -Force | Out-Null
}

if (-not (Test-Path $PythonExe)) {
    $tmpDir = Join-Path $DataDir "runtime\_tmp_bootstrap"
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
    $zipPath = Join-Path $tmpDir $ZipName
    try {
        $urls = New-Object System.Collections.Generic.List[string]
        if ($MirrorBaseUrl) {
            $urls.Add(($MirrorBaseUrl.TrimEnd("/") + "/" + $ZipName))
        }
        $urls.Add("$OfficialBase/$ZipName")

        $downloadedUrl = ""
        $lastErr = $null
        foreach ($u in $urls) {
            Write-Host "[bootstrap] Downloading $u ..."
            try {
                Invoke-SafeDownload -Url $u -OutFile $zipPath -ProxyUrl $Proxy
                $downloadedUrl = $u
                break
            } catch {
                $lastErr = $_
                Write-Warning "[bootstrap] Download failed from $u : $($_.Exception.Message)"
            }
        }
        if (-not $downloadedUrl) {
            throw "Failed to download $ZipName. Last error: $lastErr"
        }

        Verify-ZipChecksum -ZipPath $zipPath -BaseUrl $downloadedUrl -ManualSha256 $ExpectedSha256 -ProxyUrl $Proxy

        Write-Host "[bootstrap] Extracting to $RuntimeDir ..."
        Expand-Archive -Path $zipPath -DestinationPath $RuntimeDir -Force
    } finally {
        if (Test-Path $tmpDir) {
            Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
} else {
    Write-Host "[bootstrap] Embedded Python already present: $PythonExe"
}

Ensure-PthFile -PyDir $RuntimeDir -SourcePath $SrcDir -ProjectRoot $RepoRoot

$needPip = (-not $SkipGuiDeps) -and (-not (Test-PyImport -Exe $PythonExe -ModuleName "pip"))
if ($needPip) {
    $tmpPip = Join-Path $DataDir "runtime\get-pip.py"
    Write-Host "[bootstrap] Bootstrapping pip via $GetPipUrl ..."
    try {
        Invoke-SafeDownload -Url $GetPipUrl -OutFile $tmpPip -ProxyUrl $Proxy
        $pipArgs = @($tmpPip, "--no-warn-script-location")
        if ($Proxy) {
            $pipArgs += @("--proxy", $Proxy)
        }
        if ($PipIndexUrl) {
            $pipArgs += @("--index-url", $PipIndexUrl)
        }
        & $PythonExe @pipArgs
        if ($LASTEXITCODE -ne 0) {
            throw "get-pip.py exited with code $LASTEXITCODE"
        }
    } finally {
        if (Test-Path $tmpPip) {
            Remove-Item -Path $tmpPip -Force -ErrorAction SilentlyContinue
        }
    }
}

if (-not $SkipGuiDeps) {
    if (-not (Test-PyImport -Exe $PythonExe -ModuleName "PySide6")) {
        if (-not (Test-Path $ReqFile)) {
            throw "Missing requirements file: $ReqFile"
        }
        Write-Host "[bootstrap] Installing GUI dependencies from $ReqFile ..."
        $installArgs = @("-m", "pip", "install", "--no-warn-script-location", "-r", $ReqFile)
        if ($Proxy) {
            $installArgs += @("--proxy", $Proxy)
        }
        if ($PipIndexUrl) {
            $installArgs += @("--index-url", $PipIndexUrl)
        }
        & $PythonExe @installArgs
        if ($LASTEXITCODE -ne 0) {
            throw "pip install failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Host "[bootstrap] PySide6 already installed."
    }
}

Write-Host "[bootstrap] Runtime ready: $PythonExe"
exit 0
