# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

param(
    [Parameter(Position = 0)]
    [string] $Channel = $env:ROCM_CLI_CHANNEL,

    [string] $Repo = $env:ROCM_CLI_GITHUB_REPO,

    [string] $InstallDir = $env:ROCM_CLI_INSTALL_DIR,

    [string] $DownloadBase = $env:ROCM_CLI_DOWNLOAD_BASE,

    [string] $ArchiveExtension = $env:ROCM_CLI_ARCHIVE_EXTENSION,

    [string] $SigningPublicKeyPath = $env:ROCM_CLI_SIGNING_PUBLIC_KEY_PATH,

    [string] $SigningPublicKeyPem = $env:ROCM_CLI_SIGNING_PUBLIC_KEY_PEM,

    [switch] $RequireSignature,

    [switch] $NoPathUpdate
)

$ErrorActionPreference = "Stop"

# [Console]::IsOutputRedirected is checked alongside NO_COLOR so piped or
# logged output carries no color. It is also a conservative guard for hosts
# with no real console (WinRM, scheduled tasks), where Write-Host
# -ForegroundColor may fail; not reproduced here. Note that "redirected" is
# not the same thing as "no console attached".
$script:NoColor = (-not [string]::IsNullOrEmpty($env:NO_COLOR)) -or [Console]::IsOutputRedirected

function Write-Step {
    param([string] $Message)
    if ($script:NoColor) {
        Write-Host "==> $Message"
    } else {
        Write-Host "==> " -ForegroundColor Cyan -NoNewline
        Write-Host $Message
    }
}

function Write-Detail {
    param([string] $Message)
    Write-Host "  $Message"
}

function Write-Ok {
    param([string] $Message)
    if ($script:NoColor) {
        Write-Host ":: $Message"
    } else {
        Write-Host ":: " -ForegroundColor Green -NoNewline
        Write-Host $Message
    }
}

function Write-CompletionBanner {
    param([string] $Cmd, [string] $NextHint)
    # Kept ASCII-only so the file needs no BOM (a BOM breaks `irm | iex` on
    # Windows PowerShell 5.1): the art is drawn with placeholder letters and
    # expanded to box-drawing characters here.
    $art = @'
 ######T  ######T  ######T###T   ###T     ######T##T     ##T
 ##F==##T##F===##T##F====J####T ####|    ##F====J##|     ##|
 ######FJ##|   ##|##|     ##F####F##|    ##|     ##|     ##|
 ##F==##T##|   ##|##|     ##|L##FJ##|    ##|     ##|     ##|
 ##|  ##|L######FJL######T##| L=J ##|    L######T#######T##|
 L=J  L=J L=====J  L=====JL=J     L=J     L=====JL======JL=J
'@
    $glyphs = @{
        '#' = [char]0x2588; '=' = [char]0x2550; '|' = [char]0x2551
        'T' = [char]0x2557; 'F' = [char]0x2554; 'L' = [char]0x255A
        'J' = [char]0x255D
    }
    $art = -join ($art.ToCharArray() | ForEach-Object {
        if ($glyphs.ContainsKey([string] $_)) { $glyphs[[string] $_] } else { $_ }
    })
    # The caption stays outside the substitution: `@{}` keys are
    # case-insensitive, so the placeholders would also rewrite its letters.
    $art += "`n`n        Local AI on AMD GPUs $([char] 0x2014) one binary, zero setup"
    # Only the glyphs need UTF-8, and only a real console needs the switch:
    # redirected output keeps whatever encoding its consumer already expects.
    # Restored afterwards because under `irm | iex` this is the user's session.
    $prevEncoding = $null
    if (-not [Console]::IsOutputRedirected) {
        try {
            $prevEncoding = [Console]::OutputEncoding
            [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
        } catch {
            Write-Verbose "Could not set console output encoding to UTF-8: $_"
            $prevEncoding = $null
        }
    }
    try {
        # Art only for an interactive console; redirected output gets the
        # plain "Get started" block.
        if (-not [Console]::IsOutputRedirected) {
            if ($script:NoColor) {
                Write-Host $art
            } else {
                Write-Host $art -ForegroundColor Cyan
            }
            Write-Host ""
        }
        Write-Host "Get started:"
        Write-Host ("  {0,-20} # {1}" -f "$Cmd install sdk", "set up a managed ROCm runtime")
        Write-Host ("  {0,-20} # {1}" -f "$Cmd serve qwen", "serve a small built-in assistant model")
        Write-Host ("  {0,-20} # {1}" -f "$Cmd", "open the launcher")
        Write-Host ""
        Write-Host $NextHint
    } finally {
        if ($null -ne $prevEncoding) {
            [Console]::OutputEncoding = $prevEncoding
        }
    }
}

function Fail {
    param([string] $Message)
    Write-Error "rocm-cli installer: $Message"
    exit 1
}

function Confirm-Command {
    param([string] $Name)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        Fail "missing required command: $Name"
    }
}

# Boolean switches. Every one is read through this, so they all accept the same
# spellings, matched without regard to case and with surrounding spaces, tabs
# and line breaks ignored: 1, true, yes or on turns a switch on; 0, false, no or off turns it
# off. An unset, empty or blank value is the switch's default. Anything else is
# refused rather than guessed at: a mistyped ROCM_CLI_REQUIRE_SIGNATURE that fell
# back to off would install an unverified bundle without saying so. install.sh's
# parse_switch accepts the same spellings and words the refusal the same way.
function Get-BoolSwitch {
    param(
        [string] $Name,
        [string] $Value,
        [bool] $Default
    )
    # Only spaces, tabs and line breaks are ignored, as in install.sh: .NET's own
    # Trim() also strips other Unicode whitespace, which install.sh would refuse.
    $normalized = if ($null -eq $Value) { "" } else { $Value.Trim([char[]]@(" ", "`t", "`r", "`n")).ToLowerInvariant() }
    if ($normalized.Length -eq 0) {
        return $Default
    }
    if ($normalized -in @("1", "true", "yes", "on")) {
        return $true
    }
    if ($normalized -in @("0", "false", "no", "off")) {
        return $false
    }
    Fail "invalid value for ${Name}: '$Value' (use 1, true, yes or on to enable it; 0, false, no or off to disable it; case does not matter; only spaces, tabs and line breaks around the value are ignored)"
}

function Resolve-InstallerPath {
    param([string] $Path)
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}

function Test-PathUnder {
    param(
        [string] $Child,
        [string] $Root
    )
    $rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
    $childFull = [System.IO.Path]::GetFullPath($Child)
    if ($childFull.Equals($rootFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }
    $rootPrefix = $rootFull + [System.IO.Path]::DirectorySeparatorChar
    $childFull.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)
}

function Convert-FileUriToPath {
    param([string] $UriText)
    try {
        $uri = [System.Uri] $UriText
        if ($uri.IsFile) {
            return $uri.LocalPath
        }
    } catch {
        return $null
    }
    return $null
}

# Pinned production release signing public keys (trust roots). The Current slot
# holds the key that releases up to the signing-key rotation were signed with,
# whose canonical copy is docs/keys/rocm-cli-release-current-public.pem; the Next
# slot holds the key that signs releases since, whose canonical copy is
# docs/keys/rocm-cli-release-next-public.pem. Resolve-SigningPublicKey falls
# back to these keys whenever no key is passed with -SigningPublicKeyPath/-SigningPublicKeyPem (or
# ROCM_CLI_SIGNING_PUBLIC_KEY_PATH/ROCM_CLI_SIGNING_PUBLIC_KEY_PEM), so while a
# release key is pinned every install on any channel except a pr-<number>
# channel verifies the detached signature and a missing .sig sidecar fails it,
# whether ROCM_CLI_REQUIRE_SIGNATURE is unset or 0. A pr-<number> channel
# installs an unsigned CI bundle and empties this list. A key supplied that way replaces
# these keys rather than adding to them. Two slots support zero-downtime key
# rotation: a release signed with either the current or the next key verifies,
# so releases published before the rotation keep verifying and the next key was
# trusted before its first use.
$PinnedReleasePublicKeyCurrent = @"
-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAxuyScR/BzV+kuXqWAHtE
+9xiPCWURUYnsio9MOrf2Xe01mBngP7qPcF13+5nrfT3EnuxOn5rSCYwjOndlS+c
KzOw6GZXJD/ZqeojnbXxxsxlftAQHHEke1WCtga5ZEFxOauTeB5nTV/IbjMAl2Xc
M4PaudpFFH/6j/E3gongDmt0hWdpMLbaCcd3i1vMTEsaHZooNoAbJ/dIAHR/dDNM
pScZAZoy0LL3Afhn5Hiv71trfbfnnboVSdhnCoMmisl6/sK55zR7VM8hWDTTowl3
ultUtiz4emTfXDCb2RptOgoydBA+mu9z6O4eVF8S5dVr/S834SK6dD2fWHNnT0dc
JwIDAQAB
-----END PUBLIC KEY-----
"@
$PinnedReleasePublicKeyNext = @"
-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAwc0JnO8ZVa5ZXk33G/ws
E0M+njW09r4wKt5P/vYHAhd0gCn/WlDtYSJI19rNw/BYufQSzhbS7GCXrZ6Km8je
uErYy/nFRab0sybTFGegoZRjO9cpzkztKzXTqUZdVV798z+5gah70XQCfw/KK+nw
1q+MxOJ4CxlhJGOshQmfy/FDHkJfnWk4wmMUDO40686IquoyRKClzMeJILpBHwXT
/7fZGo47UdMD4WNIDDKsSaNrPYYOqcUjyryPyw016kyYEEOogNwB90ItfUy0jKdL
QvnuL8ASGvOn3tTig73gS+sN84Ks/cG/viwMMAuTXTadUNkzFOzH1qzWZNtXGppP
jQIDAQAB
-----END PUBLIC KEY-----
"@

function Test-HasPinnedReleaseKey {
    return (-not [string]::IsNullOrWhiteSpace($PinnedReleasePublicKeyCurrent)) `
        -or (-not [string]::IsNullOrWhiteSpace($PinnedReleasePublicKeyNext))
}

# Where the signing key comes from: path or pem when the user named one, else
# pinned. Resolve-SigningPublicKey, the pull request channel's key check and the
# signature line all decide from this, so none can disagree with the others.
function Get-SigningKeyOrigin {
    param(
        [string] $KeyPath,
        [string] $KeyPem
    )

    if (-not [string]::IsNullOrWhiteSpace($KeyPath)) {
        return "path"
    }
    if (-not [string]::IsNullOrWhiteSpace($KeyPem)) {
        return "pem"
    }
    return "pinned"
}

# Return the candidate signing public keys as an array of file paths. An explicit
# parameter/env-provided key wins (an escape hatch for private mirrors); otherwise
# the pinned production trust roots are used.
function Resolve-SigningPublicKey {
    param(
        [string] $KeyPath,
        [string] $KeyPem,
        [string] $TempRoot
    )

    $origin = Get-SigningKeyOrigin $KeyPath $KeyPem
    if ($origin -eq "path") {
        return @((Resolve-InstallerPath $KeyPath))
    }

    if ($origin -eq "pem") {
        $path = Join-Path $TempRoot "rocm-cli-signing-public-key.pem"
        Set-Content -LiteralPath $path -Value $KeyPem -Encoding ascii
        return @($path)
    }

    $paths = @()
    $index = 0
    foreach ($pinned in @($PinnedReleasePublicKeyCurrent, $PinnedReleasePublicKeyNext)) {
        if (-not [string]::IsNullOrWhiteSpace($pinned)) {
            $index++
            $path = Join-Path $TempRoot "rocm-cli-pinned-key-$index.pem"
            Set-Content -LiteralPath $path -Value $pinned -Encoding ascii
            $paths += $path
        }
    }
    return $paths
}

function Save-File {
    param(
        [string] $Url,
        [string] $OutputPath,
        [string] $FailureMessage = ""
    )
    if ([string]::IsNullOrWhiteSpace($FailureMessage)) {
        $FailureMessage = "failed to download $Url"
    }

    $localPath = Convert-FileUriToPath $Url
    if ($localPath) {
        try {
            Copy-Item -LiteralPath $localPath -Destination $OutputPath -Force -ErrorAction Stop
        } catch {
            Remove-Item -LiteralPath $OutputPath -Force -ErrorAction SilentlyContinue
            Fail "${FailureMessage}: $($_.Exception.Message)"
        }
        return
    }

    $parameters = @{
        Uri = $Url
        OutFile = $OutputPath
        ErrorAction = "Stop"
    }
    if ($PSVersionTable.PSVersion.Major -lt 6) {
        $parameters.UseBasicParsing = $true
    }
    try {
        Invoke-WebRequest @parameters
    } catch {
        Remove-Item -LiteralPath $OutputPath -Force -ErrorAction SilentlyContinue
        Fail "${FailureMessage}: $($_.Exception.Message)"
    }
}

# Resolve pull request $PrNumber to the CI artifact built from its current head
# and download it into $DestDir, so the checks and the install run exactly as
# they do for any archive. Artifacts are not public downloads, so this needs the
# GitHub CLI signed in (or GH_TOKEN set). The newest CI run for the head commit
# that still has its artifact wins. A run whose later jobs failed still uploads
# one, so the run's result is printed rather than required.
function Get-PrBundle {
    param(
        [string] $Repo,
        [string] $PrNumber,
        [string] $ArtifactName,
        [string] $DestDir
    )

    Confirm-Command gh
    $head = (& gh pr view $PrNumber -R $Repo --json headRefOid --jq .headRefOid | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        Fail "could not look up pull request #$PrNumber in $Repo (is gh signed in? try: gh auth login)"
    }
    if ([string]::IsNullOrWhiteSpace($head)) {
        Fail "pull request #$PrNumber has no head commit"
    }
    $short = $head.Substring(0, [Math]::Min(7, $head.Length))

    $runsJson = (& gh api "repos/$Repo/actions/runs?head_sha=$head&event=pull_request&per_page=100" | Out-String)
    if ($LASTEXITCODE -ne 0) {
        Fail "could not list CI runs for pull request #$PrNumber"
    }
    $runs = @(($runsJson | ConvertFrom-Json).workflow_runs | Where-Object { $_.path -eq ".github/workflows/ci.yml" })
    if ($runs.Count -eq 0) {
        Fail "no CI run found for pull request #$PrNumber at $short; CI may not have started (a first-time contributor's run waits for approval)"
    }

    $found = $null
    foreach ($run in $runs) {
        $artifactsJson = (& gh api "repos/$Repo/actions/runs/$($run.id)/artifacts?name=$ArtifactName" | Out-String)
        if ($LASTEXITCODE -ne 0) {
            Write-Detail "note: could not list the artifacts of CI run $($run.id); trying the next run"
            continue
        }
        $live = @(($artifactsJson | ConvertFrom-Json).artifacts | Where-Object { -not $_.expired })
        if ($live.Count -gt 0) {
            $found = $run
            break
        }
    }
    if ($null -eq $found) {
        Fail "no downloadable $ArtifactName build for pull request #$PrNumber at $short; builds are kept for 7 days and only made for changes that touch code, so push a commit or re-run CI"
    }

    $conclusion = if ($found.conclusion) { $found.conclusion } else { "-" }
    Write-Detail "pull request: #$PrNumber at $short"
    Write-Detail "CI run: $($found.id) ($($found.status)/$conclusion)"
    Write-Detail "note: this is an unreviewed, unsigned build of the pull request; only its checksum is verified"

    New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
    & gh run download $found.id -R $Repo -n $ArtifactName -D $DestDir
    if ($LASTEXITCODE -ne 0) {
        Fail "failed to download the $ArtifactName artifact from run $($found.id)"
    }
}

function FailSigningKeyParsing {
    param([string] $Message)
    throw [System.Security.Cryptography.CryptographicException]::new($Message)
}

# Decode the base64 body of a PEM block (the DER bytes) regardless of the
# header label. openssl and `cargo xtask keygen` emit SubjectPublicKeyInfo
# ("BEGIN PUBLIC KEY") PEM; this strips the armor and returns the raw DER.
function Convert-PemToDer {
    param([string] $Pem)

    $lines = $Pem -split "`r?`n"
    $body = New-Object System.Text.StringBuilder
    $inBody = $false
    foreach ($line in $lines) {
        $trimmed = $line.Trim()
        if ($trimmed -like "-----BEGIN *-----") {
            $inBody = $true
            continue
        }
        if ($trimmed -like "-----END *-----") {
            $inBody = $false
            continue
        }
        if ($inBody -and -not [string]::IsNullOrWhiteSpace($trimmed)) {
            [void] $body.Append($trimmed)
        }
    }
    if ($body.Length -eq 0) {
        FailSigningKeyParsing "signing public key is not a valid PEM block"
    }
    try {
        return [System.Convert]::FromBase64String($body.ToString())
    } catch {
        FailSigningKeyParsing "signing public key PEM body is not valid base64: $($_.Exception.Message)"
    }
}

# Minimal DER reader: parse (tag, length, value) triplets. Windows PowerShell 5.1
# runs on .NET Framework, which lacks RSA.ImportSubjectPublicKeyInfo (.NET Core
# 3.0+ only), so the SubjectPublicKeyInfo is decoded by hand into RSAParameters.
# Only the small subset of DER needed for an RSA SPKI is handled.
function Read-DerTlv {
    param(
        [byte[]] $Bytes,
        [ref] $Offset
    )

    $start = $Offset.Value
    if ($start + 2 -gt $Bytes.Length) {
        FailSigningKeyParsing "signing public key DER is truncated"
    }
    $tag = $Bytes[$start]
    $index = $start + 1
    $lengthByte = $Bytes[$index]
    $index++
    if ($lengthByte -lt 0x80) {
        $length = [int] $lengthByte
    } else {
        $byteCount = $lengthByte -band 0x7f
        if ($byteCount -eq 0 -or $byteCount -gt 4) {
            FailSigningKeyParsing "signing public key DER has an unsupported length encoding"
        }
        $length = 0
        for ($i = 0; $i -lt $byteCount; $i++) {
            if ($index -ge $Bytes.Length) {
                FailSigningKeyParsing "signing public key DER is truncated"
            }
            $length = ($length -shl 8) -bor [int] $Bytes[$index]
            $index++
        }
        # A 4-byte length with the high bit set decodes to a negative Int32; reject
        # it rather than letting the bounds check below pass and then blowing up in
        # the byte[] allocation with an unhandled OverflowException.
        if ($length -lt 0) {
            FailSigningKeyParsing "signing public key DER has an unsupported length encoding"
        }
    }
    $valueStart = $index
    # Compare without adding (`$valueStart + $length` can overflow Int32 for a
    # crafted multi-GB length and wrap negative, silently passing the check).
    if ($length -gt $Bytes.Length - $valueStart) {
        FailSigningKeyParsing "signing public key DER is truncated"
    }
    $value = New-Object byte[] $length
    if ($length -gt 0) {
        [System.Array]::Copy($Bytes, $valueStart, $value, 0, $length)
    }
    $Offset.Value = $valueStart + $length
    return [PSCustomObject]@{
        Tag   = $tag
        Value = $value
    }
}

# Convert a DER INTEGER value to an unsigned big-endian byte array, dropping the
# leading 0x00 sign byte that DER inserts when the high bit is set.
function ConvertFrom-DerInteger {
    param([byte[]] $Value)

    $bytes = $Value
    if ($bytes.Length -gt 1 -and $bytes[0] -eq 0) {
        $trimmed = New-Object byte[] ($bytes.Length - 1)
        [System.Array]::Copy($bytes, 1, $trimmed, 0, $trimmed.Length)
        $bytes = $trimmed
    }
    return $bytes
}

# Build an RSA verifier from a SubjectPublicKeyInfo ("BEGIN PUBLIC KEY") PEM.
# Parses the SPKI DER into modulus/exponent and imports them via RSAParameters,
# which works on both Windows PowerShell 5.1 (.NET Framework) and PowerShell 7+
# (.NET). No external process (openssl) is involved.
function Resolve-RsaVerifier {
    param([string] $PublicKeyPem)

    $der = Convert-PemToDer $PublicKeyPem

    $offset = 0
    $spki = Read-DerTlv $der ([ref] $offset)
    if ($spki.Tag -ne 0x30) {
        FailSigningKeyParsing "signing public key is not a SubjectPublicKeyInfo structure"
    }

    # Inside the outer SEQUENCE: AlgorithmIdentifier (SEQUENCE) then the
    # public key BIT STRING.
    $inner = 0
    $algorithm = Read-DerTlv $spki.Value ([ref] $inner)
    if ($algorithm.Tag -ne 0x30) {
        FailSigningKeyParsing "signing public key algorithm identifier is malformed"
    }
    $subjectPublicKey = Read-DerTlv $spki.Value ([ref] $inner)
    if ($subjectPublicKey.Tag -ne 0x03) {
        FailSigningKeyParsing "signing public key bit string is malformed"
    }

    # BIT STRING: first byte is the count of unused bits (0 for a key), the rest
    # is the DER-encoded RSAPublicKey.
    $bitString = $subjectPublicKey.Value
    if ($bitString.Length -lt 1 -or $bitString[0] -ne 0) {
        FailSigningKeyParsing "signing public key bit string padding is unsupported"
    }
    $rsaKeyDer = New-Object byte[] ($bitString.Length - 1)
    [System.Array]::Copy($bitString, 1, $rsaKeyDer, 0, $rsaKeyDer.Length)

    # RSAPublicKey ::= SEQUENCE { modulus INTEGER, publicExponent INTEGER }
    $rsaOffset = 0
    $rsaSequence = Read-DerTlv $rsaKeyDer ([ref] $rsaOffset)
    if ($rsaSequence.Tag -ne 0x30) {
        FailSigningKeyParsing "signing public key RSA structure is malformed"
    }
    $rsaInner = 0
    $modulus = Read-DerTlv $rsaSequence.Value ([ref] $rsaInner)
    $exponent = Read-DerTlv $rsaSequence.Value ([ref] $rsaInner)
    if ($modulus.Tag -ne 0x02 -or $exponent.Tag -ne 0x02) {
        FailSigningKeyParsing "signing public key modulus or exponent is malformed"
    }

    $parameters = New-Object System.Security.Cryptography.RSAParameters
    $parameters.Modulus = ConvertFrom-DerInteger $modulus.Value
    $parameters.Exponent = ConvertFrom-DerInteger $exponent.Value

    $rsa = [System.Security.Cryptography.RSA]::Create()
    try {
        $rsa.ImportParameters($parameters)
    } catch [System.Security.Cryptography.CryptographicException] {
        $rsa.Dispose()
        FailSigningKeyParsing "signing public key could not be imported: $($_.Exception.Message)"
    }
    return $rsa
}

function Confirm-ArchiveSignature {
    param(
        [string] $ArchivePath,
        [string] $SignaturePath,
        [string[]] $PublicKeyPaths
    )

    # The `.sig` sidecar is the raw RSASSA-PKCS#1 v1.5 over SHA-256 signature
    # bytes (as produced by `cargo xtask sign` / `openssl dgst -sha256 -sign`),
    # not a PKCS#7/CMS or Authenticode container. certutil/certreq only verify
    # certificate-backed CMS/Authenticode blobs and cannot check a raw detached
    # signature against a bare SubjectPublicKeyInfo public key, so verification
    # uses .NET RSA directly. This keeps the installer free of any openssl
    # runtime dependency while supporting Windows PowerShell 5.1.
    $archiveBytes = [System.IO.File]::ReadAllBytes($ArchivePath)
    $signatureBytes = [System.IO.File]::ReadAllBytes($SignaturePath)
    $hashAlgorithm = [System.Security.Cryptography.HashAlgorithmName]::SHA256
    $padding = [System.Security.Cryptography.RSASignaturePadding]::Pkcs1

    foreach ($key in $PublicKeyPaths) {
        $rsa = $null
        try {
            $pem = Get-Content -LiteralPath $key -Raw
            $rsa = Resolve-RsaVerifier $pem
            if ($rsa.VerifyData($archiveBytes, $signatureBytes, $hashAlgorithm, $padding)) {
                return
            }
        } catch [System.Security.Cryptography.CryptographicException] {
            continue
        } finally {
            if ($null -ne $rsa) {
                $rsa.Dispose()
            }
        }
    }
    Fail "signature verification failed"
}

function Get-ExpectedSha256 {
    param([string] $Path)
    $text = Get-Content -LiteralPath $Path -Raw
    $match = [regex]::Match($text, "(?i)\b[0-9a-f]{64}\b")
    if (-not $match.Success) {
        Fail "checksum file did not contain a sha256 digest"
    }
    $match.Value.ToLowerInvariant()
}

function Get-RocmConfigDir {
    if (-not [string]::IsNullOrWhiteSpace($env:ROCM_CLI_CONFIG_DIR)) {
        return Resolve-InstallerPath $env:ROCM_CLI_CONFIG_DIR
    }
    $homeDir = if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $env:USERPROFILE
    } elseif (-not [string]::IsNullOrWhiteSpace($env:HOME)) {
        $env:HOME
    } else {
        Fail "unable to determine the user home directory for rocm-cli config"
    }
    Join-Path $homeDir ".rocm"
}

function Write-MinimalConfigIfMissing {
    $configDir = Get-RocmConfigDir
    $configPath = Join-Path $configDir "config.json"
    if (Test-Path -LiteralPath $configPath -PathType Leaf) {
        Write-Detail "config: existing $configPath"
        return
    }

    New-Item -ItemType Directory -Force -Path $configDir | Out-Null
    # Deliberately no "default_engine": the CLI picks the serving engine from the
    # host GPU (vLLM on Instinct data-center parts, Lemonade elsewhere). Seeding a
    # value here would be treated as an explicit user choice and short-circuit that
    # detection -- which is how every installed Instinct box ended up on Lemonade.
    # On native Windows the detection resolves to Lemonade anyway, so nothing
    # changes there; the key is dropped on both platforms to keep them identical.
    $json = @'
{
  "telemetry": {
    "mode": "local"
  },
  "permissions": {
    "mode": "ask"
  },
  "setup": {
    "completed": false
  }
}
'@
    $utf8NoBom = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText($configPath, $json + [Environment]::NewLine, $utf8NoBom)
    Write-Detail "config: created $configPath"
}

function Expand-RocmArchive {
    param(
        [string] $ArchivePath,
        [string] $ExtractDir
    )

    if ($ArchivePath.EndsWith(".zip", [System.StringComparison]::OrdinalIgnoreCase)) {
        Expand-Archive -LiteralPath $ArchivePath -DestinationPath $ExtractDir -Force
        return
    }

    if ($ArchivePath.EndsWith(".tar.gz", [System.StringComparison]::OrdinalIgnoreCase) -or
        $ArchivePath.EndsWith(".tgz", [System.StringComparison]::OrdinalIgnoreCase)) {
        Confirm-Command tar
        & tar -xzf $ArchivePath -C $ExtractDir
        if ($LASTEXITCODE -ne 0) {
            Fail "failed to extract archive with tar"
        }
        return
    }

    Fail "unsupported archive extension for $ArchivePath"
}

function Find-BundleDir {
    param([string] $ExtractDir)

    $candidates = @((Get-Item -LiteralPath $ExtractDir))
    $candidates += Get-ChildItem -LiteralPath $ExtractDir -Directory
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath (Join-Path $candidate.FullName "bin\rocm.exe")) {
            return $candidate.FullName
        }
    }

    Fail "unable to locate extracted bundle directory"
}

function Test-PathInList {
    param(
        [string] $PathList,
        [string] $Path
    )
    if ([string]::IsNullOrWhiteSpace($PathList)) {
        return $false
    }

    $target = [System.IO.Path]::GetFullPath($Path).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
    foreach ($entry in $PathList -split ";") {
        if ([string]::IsNullOrWhiteSpace($entry)) {
            continue
        }
        try {
            $entryFull = [System.IO.Path]::GetFullPath($entry).TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
        } catch {
            continue
        }
        if ($entryFull.Equals($target, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

function Add-PathListEntry {
    param(
        [string] $PathList,
        [string] $Path
    )

    if (Test-PathInList $PathList $Path) {
        return $PathList
    }

    if ([string]::IsNullOrWhiteSpace($PathList)) {
        return $Path
    }

    return "$Path;$PathList"
}

function Add-InstallDirToUserPath {
    param([string] $Path)

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $userPathAlreadyConfigured = Test-PathInList $userPath $Path
    if (-not $userPathAlreadyConfigured) {
        # Record the entry so `rocm uninstall` can take it out again. Only an
        # entry this installer adds is recorded; one that was already on the
        # user PATH stays the user's. Written before the change itself, so an
        # installer stopped in between leaves a record of an entry that is not
        # there (which uninstall reports and skips), never an unrecorded one.
        $recordPath = Join-Path $Path ".rocm-cli-path-edit"
        $utf8NoBom = New-Object System.Text.UTF8Encoding $false
        [System.IO.File]::WriteAllText($recordPath, "user-path $Path`n", $utf8NoBom)
        $newUserPath = Add-PathListEntry $userPath $Path
        [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    }

    $processPathAlreadyConfigured = Test-PathInList $env:Path $Path
    if (-not $processPathAlreadyConfigured) {
        $env:Path = Add-PathListEntry $env:Path $Path
    }

    if ($userPathAlreadyConfigured) {
        Write-Detail "user PATH already configured:"
        Write-Detail "path: $Path"
    } else {
        Write-Ok "user PATH updated:"
        Write-Detail "added: $Path"
        Write-Detail "install record of these edits: $recordPath"
        Write-Detail "new PowerShell windows can run: rocm"
    }

    if ($processPathAlreadyConfigured) {
        Write-Detail "installer PATH already configured:"
        Write-Detail "path: $Path"
    } else {
        Write-Ok "installer PATH updated:"
        Write-Detail "this PowerShell process can run: rocm"
    }
}

# Read every switch up front, so a bad value stops the installer before it
# downloads or changes anything, whichever path it would have taken.
$envRequireSignature = Get-BoolSwitch "ROCM_CLI_REQUIRE_SIGNATURE" $env:ROCM_CLI_REQUIRE_SIGNATURE $false
$envUpdateUserPath = Get-BoolSwitch "ROCM_CLI_UPDATE_USER_PATH" $env:ROCM_CLI_UPDATE_USER_PATH $true
$envUpdateShellPath = Get-BoolSwitch "ROCM_CLI_UPDATE_SHELL_PATH" $env:ROCM_CLI_UPDATE_SHELL_PATH $true

if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = "ROCm/rocm-cli"
}

if ([string]::IsNullOrWhiteSpace($Channel)) {
    $Channel = "release"
}

if ([string]::IsNullOrWhiteSpace($ArchiveExtension)) {
    $ArchiveExtension = "zip"
}
$ArchiveExtension = $ArchiveExtension.TrimStart(".")

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $homeDir = if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $env:USERPROFILE
    } else {
        [Environment]::GetFolderPath("UserProfile")
    }
    $InstallDir = Join-Path $homeDir ".local\bin"
}
$InstallDir = Resolve-InstallerPath $InstallDir

$architecture = $env:PROCESSOR_ARCHITEW6432
if ([string]::IsNullOrWhiteSpace($architecture)) {
    $architecture = $env:PROCESSOR_ARCHITECTURE
}
switch ($architecture) {
    "AMD64" { $platformArch = "amd64" }
    default { Fail "unsupported architecture: $architecture (installer currently supports Windows x86_64 only)" }
}

$platformOs = "windows"

# `pr-<number>` installs the bundle CI built for that pull request, which is a
# workflow artifact rather than a release asset: see Get-PrBundle.
$prNumber = ""
# Case-sensitive, as in install.sh: PR-1234 is not a pull request channel.
if ($Channel -clike "pr-*") {
    # \z, not $: a trailing newline must not pass for a number.
    if ($Channel -cnotmatch '^pr-[0-9]+\z') {
        Fail "invalid channel: $Channel (a pull request channel is pr-<number>, for example pr-1234)"
    }
    if (-not [string]::IsNullOrWhiteSpace($DownloadBase)) {
        Fail "ROCM_CLI_DOWNLOAD_BASE cannot be combined with the $Channel channel: the build comes from CI, not from release assets"
    }
    $prNumber = $Channel.Substring(3)
}

if ($prNumber) {
    # CI packages the pull request bundle as a zip, whatever ArchiveExtension says.
    $assetBase = "rocm-cli-pr-$platformOs-$platformArch.zip"
    $releasePath = ""
} else {
    switch ($Channel) {
        "nightly" {
            $assetBase = "rocm-cli-nightly-$platformOs-$platformArch.$ArchiveExtension"
            $releasePath = "releases/download/nightly"
        }
        "release" {
            $assetBase = "rocm-cli-$platformOs-$platformArch.$ArchiveExtension"
            $releasePath = "releases/latest/download"
        }
        default {
            $assetBase = "rocm-cli-$platformOs-$platformArch.$ArchiveExtension"
            $releasePath = "releases/download/$Channel"
        }
    }
}

if ([string]::IsNullOrWhiteSpace($DownloadBase)) {
    $DownloadBase = "https://github.com/$Repo/$releasePath"
}
$DownloadBase = $DownloadBase.TrimEnd("/")
$archiveUrl = "$DownloadBase/$assetBase"
$shaUrl = "$archiveUrl.sha256"
$sigUrl = "$archiveUrl.sig"

Confirm-Command Expand-Archive
Confirm-Command Get-FileHash

if ($PSVersionTable.PSEdition -eq "Desktop") {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.ServicePointManager]::SecurityProtocol
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("rocm-cli-install-" + [System.Guid]::NewGuid().ToString("N"))
$archivePath = Join-Path $tempRoot $assetBase
$shaPath = "$archivePath.sha256"
$sigPath = "$archivePath.sig"
$extractDir = Join-Path $tempRoot "extract"
$manifestPath = Join-Path $InstallDir ".rocm-cli-manifest"
$signatureRequired = $RequireSignature -or $envRequireSignature
# This floor changes no outcome while a release key is pinned:
# Resolve-SigningPublicKey then always returns a key, and that alone makes the
# check below verify. If both pinned slots were emptied,
# Test-HasPinnedReleaseKey is false and the floor does not fire either, so a
# release install with no key supplied would skip verification, unless
# -RequireSignature or ROCM_CLI_REQUIRE_SIGNATURE=1 is given, which makes it
# fail for want of a key. The floor is left as it is on purpose: making a release
# install fail when no key resolves is tracked as ROCMAI-960. Pass
# -SigningPublicKeyPath/-Pem (or the env vars) to point at an alternate key
# (e.g. a private mirror).
if ($Channel -eq "release" -and (Test-HasPinnedReleaseKey)) {
    $signatureRequired = $true
}

try {
    New-Item -ItemType Directory -Force -Path $tempRoot, $extractDir | Out-Null
    $signingPublicKeys = @(Resolve-SigningPublicKey $SigningPublicKeyPath $SigningPublicKeyPem $tempRoot)

    Write-Step "rocm-cli installer"
    Write-Detail "repo: $Repo"
    Write-Detail "channel: $Channel"
    Write-Detail "install_dir: $InstallDir"

    if ($prNumber) {
        # CI does not sign pull request bundles, so the pinned release keys do
        # not apply to them: a key is used only when one was named explicitly
        # or a signature was required, and then the missing .sig fails the
        # install.
        if ((Get-SigningKeyOrigin $SigningPublicKeyPath $SigningPublicKeyPem) -eq "pinned") {
            $signingPublicKeys = @()
        }
        $prDir = Join-Path $tempRoot "pr-artifact"
        Get-PrBundle $Repo $prNumber ([IO.Path]::GetFileNameWithoutExtension($assetBase)) $prDir
        Write-Detail "archive: $(Join-Path $prDir $assetBase)"
        foreach ($sidecar in @("", ".sha256", ".sig")) {
            $source = Join-Path $prDir "$assetBase$sidecar"
            if (Test-Path -LiteralPath $source -PathType Leaf) {
                Copy-Item -LiteralPath $source -Destination "$archivePath$sidecar" -Force
            } elseif ($sidecar -ne ".sig") {
                Fail "the pull request artifact did not contain $assetBase$sidecar"
            }
        }
    } else {
        Write-Detail "download: $archiveUrl"
        Save-File $archiveUrl $archivePath
        Save-File $shaUrl $shaPath
    }

    $expected = Get-ExpectedSha256 $shaPath
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $archivePath).Hash.ToLowerInvariant()
    if ($expected -ne $actual) {
        Fail "checksum verification failed"
    }

    if ($signatureRequired -or ($signingPublicKeys.Count -gt 0)) {
        if ($signingPublicKeys.Count -eq 0) {
            # Only a pull request channel gets here with a signature required
            # and no key by design; naming a key would send the user to a
            # second failure, since CI never signs these bundles.
            if ($prNumber) {
                Fail "a signature cannot be required for the $Channel channel: CI does not sign pull request builds"
            }
            Fail "signature verification requires ROCM_CLI_SIGNING_PUBLIC_KEY_PATH, ROCM_CLI_SIGNING_PUBLIC_KEY_PEM, -SigningPublicKeyPath, or -SigningPublicKeyPem"
        }
        if (-not $prNumber) {
            Save-File $sigUrl $sigPath "required signature sidecar is missing or unavailable"
        } elseif (-not (Test-Path -LiteralPath $sigPath -PathType Leaf)) {
            Fail "required signature sidecar is missing from the pull request artifact: $assetBase.sig"
        }
        Confirm-ArchiveSignature $archivePath $sigPath $signingPublicKeys
        if ((Get-SigningKeyOrigin $SigningPublicKeyPath $SigningPublicKeyPem) -eq "pinned") {
            $signingKeyWords = "the pinned release key"
        } else {
            $signingKeyWords = "the key you supplied"
        }
        Write-Ok "signature verified: $assetBase against $signingKeyWords"
    }

    Expand-RocmArchive $archivePath $extractDir
    $bundleDir = Find-BundleDir $extractDir
    $bundleBin = Join-Path $bundleDir "bin"

    # First-party engines are built into rocm.exe and run in-process; the
    # standalone rocm-engine-*.exe binaries are an external plugin fallback.
    foreach ($required in @("rocm.exe", "rocmd.exe")) {
        if (-not (Test-Path -LiteralPath (Join-Path $bundleBin $required) -PathType Leaf)) {
            Fail "bundle did not contain bin/$required"
        }
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Write-MinimalConfigIfMissing
    Write-Detail "ROCm CLI keeps runtimes, engines, logs and caches in its data and cache folders (default: %USERPROFILE%\.rocm); rocm examine --verbose shows them"

    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        Write-Step "removing previous rocm-cli install"
        foreach ($installedPath in Get-Content -LiteralPath $manifestPath) {
            if ([string]::IsNullOrWhiteSpace($installedPath)) {
                continue
            }
            $installedPath = $installedPath.Trim()
            if (Test-PathUnder $installedPath $InstallDir) {
                Remove-Item -LiteralPath $installedPath -Force -ErrorAction SilentlyContinue
            } else {
                Write-Warning "skipping manifest entry outside install dir: $installedPath"
            }
        }
        Remove-Item -LiteralPath $manifestPath -Force -ErrorAction SilentlyContinue
    }

    $manifestEntries = New-Object System.Collections.Generic.List[string]
    foreach ($binPath in Get-ChildItem -LiteralPath $bundleBin -File) {
        $targetPath = Join-Path $InstallDir $binPath.Name
        Remove-Item -LiteralPath $targetPath -Force -ErrorAction SilentlyContinue
        Copy-Item -LiteralPath $binPath.FullName -Destination $targetPath -Force
        $manifestEntries.Add($targetPath)
    }

    $utf8NoBom = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllLines($manifestPath, [string[]] $manifestEntries, $utf8NoBom)

    Write-Step "installed:"
    foreach ($entry in $manifestEntries) {
        Write-Detail $entry
    }
    Write-Detail "install manifest: $manifestPath"

    $updateUserPath = -not $NoPathUpdate
    if (-not $envUpdateUserPath -or -not $envUpdateShellPath) {
        $updateUserPath = $false
    }

    if ($updateUserPath) {
        Add-InstallDirToUserPath $InstallDir
    } elseif (-not (Test-PathInList $env:Path $InstallDir)) {
        Write-Detail "note: $InstallDir is not on PATH"
        Write-Detail "add it to the user PATH or run:"
        Write-Detail "`$env:Path = `"$InstallDir;`$env:Path`""
    }

    if (Test-PathInList $env:Path $InstallDir) {
        $cmd = "rocm"
    } else {
        $rocmExe = Join-Path $InstallDir "rocm.exe"
        $cmd = "& `"$rocmExe`""
    }
    Write-CompletionBanner $cmd "Run: $cmd examine"
} finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
