<#
Keeps this VM serving as a llama.cpp RPC worker: makes sure Tailscale is connected and
ggml-rpc-server.exe is running, bound only to the Tailscale IPv4 address (the RPC protocol
has no authentication). Prints one status line per interval. Runs until killed.

Usage: watchdog.ps1 [-Port 50052] [-IntervalSeconds 60] [-Root <cluster-dir>]
#>
param(
    [int]$Port = 50052,
    [int]$IntervalSeconds = 60,
    [string]$Root
)
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
if (-not $Root) { $Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path) }
$exe = Join-Path $Root 'bin\ggml-rpc-server.exe'
if (-not (Test-Path $exe)) { throw "ggml-rpc-server.exe not found at $exe; run tools\worker-setup.ps1 first" }
$logs = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$restarts = 0

function Get-TsIp {
    $ip = (& $ts ip -4 2>$null | Select-Object -First 1)
    if ($ip -match '^100\.') { return $ip.Trim() }
    return $null
}

while ($true) {
    $note = ''
    try {
        if ((Get-Service Tailscale).Status -ne 'Running') { Start-Service Tailscale; $note += ' tailscale-service-started' }
        $ip = Get-TsIp
        if (-not $ip) { & $ts up 2>&1 | Out-Null; Start-Sleep 5; $ip = Get-TsIp; $note += ' tailscale-up' }
        if ($ip) {
            $listening = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue |
                Where-Object { $_.LocalAddress -eq $ip }
            $proc = Get-Process ggml-rpc-server -ErrorAction SilentlyContinue
            if (-not $listening -or -not $proc) {
                # also covers a changed Tailscale IP: the old listener is on the wrong address
                $proc | Stop-Process -Force -ErrorAction SilentlyContinue
                Start-Sleep 1
                $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
                Start-Process $exe -ArgumentList '--host', $ip, '--port', $Port, '--cache' -WindowStyle Hidden `
                    -RedirectStandardOutput (Join-Path $logs "rpc-$stamp.out") `
                    -RedirectStandardError (Join-Path $logs "rpc-$stamp.err")
                $restarts++
                $note += ' rpc-started'
                Start-Sleep 5
            }
        } else { $note += ' NO-TAILSCALE-IP' }
        $gpu = (nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits 2>$null) -join ''
        $rpcPid = (Get-Process ggml-rpc-server -ErrorAction SilentlyContinue | Select-Object -First 1).Id
        "{0} ip={1} port={2} rpc_pid={3} restarts={4} gpu_used_total_util_temp=[{5}]{6}" -f `
            (Get-Date).ToUniversalTime().ToString('s'), $ip, $Port, $rpcPid, $restarts, $gpu, $note
    } catch {
        "{0} WATCHDOG-ERROR {1}" -f (Get-Date).ToUniversalTime().ToString('s'), $_
    }
    Start-Sleep $IntervalSeconds
}
