<#
One-shot setup of a llama.cpp RPC worker on a Devin Windows T4 VM. Safe to re-run.
Needs the Tailscale auth key in $env:TAILSCALE_AUTHKEY (never printed or written to disk).
Does not start rpc-server; tools\watchdog.ps1 does that.

Usage:
  worker-setup.ps1 -Name t4-w2 -SeedUrls url1,url2 -BlockFrom 11 -BlockTo 21   (range-reads only those blocks into the cache)
  worker-setup.ps1 -Name t4-w2 -ModelUrls url1,url2 -ModelSizes 123,456 [-KeepGguf]   (downloads whole files, seeds everything)
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [string[]]$ModelUrls = @(),
    [string[]]$ModelSizes = @(),
    [switch]$KeepGguf,
    [string[]]$SeedUrls = @(),
    [int]$BlockFrom = -1,
    [int]$BlockTo = -1,
    [string]$Root,
    [string]$Build = 'b13368'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ($Name -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$') { throw "invalid worker name: $Name" }
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
# `powershell -File` passes "a,b,c" as one string instead of an array, so split entries on commas.
$ModelUrls = @($ModelUrls | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$SeedUrls = @($SeedUrls | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$ModelSizesLong = @($ModelSizes | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ } | ForEach-Object { [long]$_ })
if ($SeedUrls.Count -gt 0 -and ($BlockFrom -lt 0 -or $BlockTo -lt $BlockFrom)) { throw '-SeedUrls needs -BlockFrom and -BlockTo (0 <= BlockFrom <= BlockTo)' }
if (-not $Root) { $Root = Split-Path -Parent $here }
function Step($m) { "[{0}] {1}" -f (Get-Date).ToUniversalTime().ToString('HH:mm:ss'), $m }
function Fetch($url, $out) {
    curl.exe -sSL --fail --retry 5 --retry-delay 5 -C - -o $out $url
    if ($LASTEXITCODE -ne 0) { throw "download failed ($LASTEXITCODE): $url" }
}
foreach ($d in 'bin', 'models', 'logs', 'tools') { New-Item -ItemType Directory -Force (Join-Path $Root $d) | Out-Null }
$tmp = Join-Path $Root 'downloads'; New-Item -ItemType Directory -Force $tmp | Out-Null

Step 'GPU driver'
$deadline = (Get-Date).AddMinutes(10); $gpu = $null
while ((Get-Date) -lt $deadline) {
    try { $gpu = (nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null) } catch { $gpu = $null }
    if ($gpu -match 'T4') { break }
    Start-Sleep 15
}
if ($gpu -notmatch 'T4') { throw 'nvidia-smi does not show a T4 after 10 minutes: install the NVIDIA driver (github.com/CognitionAI/actions setup-nvidia-driver), then re-run' }
Step "GPU: $gpu"

Step 'Visual C++ runtime'
$msvcp = Join-Path $env:WINDIR 'System32\msvcp140.dll'
if (-not (Test-Path $msvcp) -or ([version](Get-Item $msvcp).VersionInfo.ProductVersion) -lt [version]'14.40') {
    $vc = Join-Path $tmp 'vc_redist.x64.exe'
    Fetch 'https://aka.ms/vs/17/release/vc_redist.x64.exe' $vc
    $p = Start-Process $vc -ArgumentList '/install', '/quiet', '/norestart' -Wait -PassThru
    if ($p.ExitCode -notin 0, 3010, 1638) { throw "vc_redist exit $($p.ExitCode)" }
}

Step "llama.cpp $Build"
$bin = Join-Path $Root 'bin'
if (-not (Test-Path (Join-Path $bin 'ggml-rpc-server.exe')) -or -not (Test-Path (Join-Path $bin 'cublas64_12.dll'))) {
    foreach ($z in "llama-$Build-bin-win-cuda-12.4-x64.zip", 'cudart-llama-bin-win-cuda-12.4-x64.zip') {
        $zp = Join-Path $tmp $z
        Fetch "https://github.com/ggml-org/llama.cpp/releases/download/$Build/$z" $zp
        Expand-Archive -Path $zp -DestinationPath $bin -Force
    }
}
$dev = (& (Join-Path $bin 'llama-server.exe') --list-devices 2>&1 | Out-String)
if ($dev -notmatch 'CUDA0: Tesla T4') { throw "llama.cpp does not see the T4: $dev" }

Step 'Tailscale'
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
if (-not (Test-Path $ts)) {
    Set-Service iphlpsvc -StartupType Manual; Start-Service iphlpsvc
    $msi = Join-Path $tmp 'tailscale.msi'
    Fetch 'https://pkgs.tailscale.com/stable/tailscale-setup-latest-amd64.msi' $msi
    $sig = Get-AuthenticodeSignature $msi
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Tailscale Inc') { throw 'Tailscale MSI signature check failed' }
    $p = Start-Process msiexec.exe -ArgumentList '/i', "`"$msi`"", '/qn', '/norestart', 'TS_UNATTENDEDMODE=always', 'TS_NOLAUNCH=true' -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "tailscale msi exit $($p.ExitCode)" }
    Start-Sleep 5
}
$ip = (& $ts ip -4 2>$null | Select-Object -First 1)
if ($ip -notmatch '^100\.') {
    if (-not $env:TAILSCALE_AUTHKEY) { throw 'TAILSCALE_AUTHKEY is not set in this shell' }
    $out = & $ts up "--auth-key=$env:TAILSCALE_AUTHKEY" "--hostname=$Name" --accept-dns=false --accept-routes=false --unattended --timeout=90s 2>&1
    if ($LASTEXITCODE -ne 0) { throw ("tailscale up failed: " + (($out | Out-String) -replace 'tskey-[A-Za-z0-9_-]+', '[redacted]')) }
    $ip = (& $ts ip -4 | Select-Object -First 1)
}
Step "Tailscale IP: $ip"

if ($ModelUrls.Count -gt 0) {
    if ($ModelSizesLong.Count -ne $ModelUrls.Count) { throw 'ModelSizes must have one entry per ModelUrls entry' }
    Step "Downloading $($ModelUrls.Count) model file(s)"
    $files = @(); $procs = @()
    for ($i = 0; $i -lt $ModelUrls.Count; $i++) {
        $f = Join-Path $Root ('models\' + [IO.Path]::GetFileName(([uri]$ModelUrls[$i]).AbsolutePath))
        $files += $f
        $procs += Start-Process curl.exe -ArgumentList '-sSL', '--fail', '--retry', '8', '--retry-delay', '5', '-C', '-', '-o', "`"$f`"", $ModelUrls[$i] -WindowStyle Hidden -PassThru
    }
    $procs | Wait-Process
    for ($i = 0; $i -lt $files.Count; $i++) {
        if ($procs[$i].ExitCode -ne 0) { throw "download failed (exit $($procs[$i].ExitCode)): $($ModelUrls[$i])" }
        $len = (Get-Item $files[$i]).Length
        if ($len -ne $ModelSizesLong[$i]) { throw "size mismatch for $($files[$i]): got $len, want $($ModelSizesLong[$i])" }
    }
    Step 'Pre-filling the RPC tensor cache'
    foreach ($f in $files) {
        $seed = & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $here 'seed-rpc-cache.ps1') -Gguf $f | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0 -or $seed -notmatch '^SEEDED ') { throw "cache pre-fill failed for ${f}: $seed" }
        Step $seed
    }
    if (-not $KeepGguf) { $files | Remove-Item -Force; Step 'Removed GGUF files (cache holds the tensors)' }
}
if ($SeedUrls.Count -gt 0) {
    Step "Pre-filling the RPC tensor cache from $($SeedUrls.Count) URL(s), blocks $BlockFrom..$BlockTo"
    $n = 0; $b = 0
    foreach ($u in $SeedUrls) {
        $seed = & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $here 'seed-rpc-cache.ps1') -Gguf $u -BlockFrom $BlockFrom -BlockTo $BlockTo -Threads 6 | Select-Object -Last 1
        if ($LASTEXITCODE -ne 0 -or $seed -notmatch '^SEEDED tensors=(\d+) bytes=(\d+)') { throw "cache pre-fill failed for ${u}: $seed" }
        $n += [int]$Matches[1]; $b += [long]$Matches[2]
    }
    if ($n -eq 0) { throw "cache pre-fill wrote 0 tensors for blocks $BlockFrom..$BlockTo; check the URLs and block range" }
    Step "SEEDED-TOTAL tensors=$n bytes=$b"
}
$free = (nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)
$disk = [int]((Get-PSDrive C).Free / 1GB)
"WORKER-READY name=$Name ip=$ip gpu_used_total=[$free] disk_free_gb=$disk"
