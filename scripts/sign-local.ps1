param(
    [string]$CertSubject = "CN=元宝的癫疯日记"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$release = Join-Path $root "release"
$files = @(
    (Join-Path $release "MicLab.exe"),
    (Join-Path $release "miclab-worker.exe"),
    (Join-Path $release "MicLabTrainer.exe"),
    (Join-Path $release "meanvc_cli.exe"),
    (Join-Path $release "trainer-runtime\miclab-trainer-helper.exe")
) | Where-Object { Test-Path $_ }

if (-not $files) {
    throw "No release executables found. Run: cargo build --release"
}

$cert = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert |
    Where-Object { $_.Subject -eq $CertSubject -and $_.HasPrivateKey } |
    Select-Object -First 1

if (-not $cert) {
    Write-Host "Creating local self-signed code-signing certificate: $CertSubject"
    $cert = New-SelfSignedCertificate `
        -Type CodeSigningCert `
        -Subject $CertSubject `
        -CertStoreLocation "Cert:\CurrentUser\My" `
        -KeyUsage DigitalSignature `
        -KeyExportPolicy Exportable `
        -NotAfter (Get-Date).AddYears(5) `
        -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3")
}

Write-Host "Using certificate: $($cert.Thumbprint)"
$cerPath = Join-Path $env:TEMP "miclab-signing.cer"
Export-Certificate -Cert $cert -FilePath $cerPath -Force | Out-Null
# Trust the self-signed cert for this user so local verification succeeds.
certutil -user -addstore -f Root $cerPath | Out-Null

$signtool = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Recurse -Filter signtool.exe |
    Where-Object { $_.FullName -match '\\x64\\' } |
    Sort-Object FullName |
    Select-Object -Last 1
if (-not $signtool) {
    throw "signtool.exe not found in Windows Kits"
}

foreach ($f in $files) {
    Write-Host "Signing $f"
    & $signtool.FullName sign /sha1 $cert.Thumbprint /fd SHA256 /d "MicLab" $f
    if ($LASTEXITCODE -ne 0) {
        throw "signtool failed for $f"
    }
}
Remove-Item $cerPath -Force -ErrorAction SilentlyContinue
Write-Host "Done. Local self-signed signature; other PCs only trust it after installing the certificate."
