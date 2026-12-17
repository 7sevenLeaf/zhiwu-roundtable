<#
.SYNOPSIS
  One-click campus SSH port-forwarder for Zhiwu Roundtable on the air-gapped lab GPU server.
.DESCRIPTION
  Automatically discovers the local campus WLAN/LAN IPv4 address (bypassing DualRoute / sing-tun
  metric-0 tunnel interfaces that drop intranet traffic), opens an SSH local port-forward tunnel
  to the lab server's FastAPI + Single-Origin SPA service on port 18000, and prints browser &
  VS Code Remote-SSH connection instructions.

  Never stores or hardcodes any SSH password; OpenSSH will prompt interactively (or use your
  configured SSH key).
.EXAMPLE
  .\scripts\connect_lab_server.ps1
.EXAMPLE
  .\scripts\connect_lab_server.ps1 -LocalPort 18000 -ForwardQwen
.EXAMPLE
  .\scripts\connect_lab_server.ps1 -PrintConfigOnly
#>
param(
    [string]$ServerHost = "172.16.33.129",
    [int]$ServerPort = 30678,
    [string]$ServerUser = "root",
    [int]$LocalPort = 18000,
    [int]$RemotePort = 18000,
    [int]$QwenLocalPort = 18080,
    [int]$QwenRemotePort = 18080,
    [string]$RemoteDir = "/gly/大创_智晤圆桌",
    [string]$BindAddress = "",
    [switch]$ForwardQwen,
    [switch]$PrintConfigOnly
)

$ErrorActionPreference = "Stop"

function Resolve-CampusBindAddress {
    param([string]$ExplicitIp)
    if ($ExplicitIp) {
        return $ExplicitIp.Trim()
    }

    $excludePattern = "(?i)DualRoute|sing-tun|tun|tap|vEthernet|WSL|Hyper-V|Loopback|Tailscale|WireGuard|ZeroTier|Clash|Mihomo|Bluetooth"
    $candidates = @()

    try {
        $addrs = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop | Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.IPAddress -notlike "172.29.91.*" -and
            $_.InterfaceAlias -notmatch $excludePattern -and
            $_.PrefixOrigin -ne "WellKnown"
        }

        foreach ($a in $addrs) {
            $adapter = Get-NetAdapter -InterfaceIndex $a.InterfaceIndex -ErrorAction SilentlyContinue
            if ($null -ne $adapter -and $adapter.Status -ne "Up") {
                continue
            }
            $score = 100
            if ($a.IPAddress -like "172.22.*") {
                $score = 10
            } elseif ($a.IPAddress -like "172.16.*" -or $a.IPAddress -like "172.17.*" -or $a.IPAddress -like "172.18.*" -or $a.IPAddress -like "172.19.*" -or $a.IPAddress -like "172.20.*" -or $a.IPAddress -like "172.21.*" -or $a.IPAddress -like "172.23.*") {
                $score = 20
            } elseif ($a.InterfaceAlias -match "(?i)WLAN|Wi-Fi|Ethernet|以太网") {
                $score = 30
            }
            $candidates += [PSCustomObject]@{
                IP    = $a.IPAddress
                Alias = $a.InterfaceAlias
                Score = $score
            }
        }
    } catch {
        # Fallback to .NET NIC enumeration if NetTCPIP cmdlets are unavailable
        $nics = [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces() | Where-Object {
            $_.OperationalStatus -eq "Up" -and $_.Name -notmatch $excludePattern
        }
        foreach ($nic in $nics) {
            foreach ($u in $nic.GetIPProperties().UnicastAddresses) {
                if ($u.Address.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork) {
                    $ip = $u.Address.ToString()
                    if ($ip -notlike "127.*" -and $ip -notlike "169.254.*" -and $ip -notlike "172.29.91.*") {
                        $score = if ($ip -like "172.22.*") { 10 } else { 40 }
                        $candidates += [PSCustomObject]@{ IP = $ip; Alias = $nic.Name; Score = $score }
                    }
                }
            }
        }
    }

    $picked = $candidates | Sort-Object Score, IP | Select-Object -First 1
    if ($null -eq $picked) {
        throw "Could not auto-detect an active campus WLAN/LAN IPv4 address. Pass -BindAddress <your-WLAN-IP> manually."
    }
    return $picked.IP
}

$wlanIp = Resolve-CampusBindAddress -ExplicitIp $BindAddress

Write-Host ""
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  Zhiwu Roundtable - Campus Lab Server Connector" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  Detected Campus Bind IP : $wlanIp (bypasses DualRoute/sing-tun)" -ForegroundColor Green
Write-Host "  Lab SSH Endpoint        : ${ServerUser}@${ServerHost}:${ServerPort}" -ForegroundColor White
Write-Host "  Remote Deploy Folder    : `"$RemoteDir`"" -ForegroundColor White
Write-Host "  Local Web UI URL        : http://127.0.0.1:${LocalPort}/" -ForegroundColor Yellow
Write-Host "  Server Info API         : http://127.0.0.1:${LocalPort}/api/v1/server/info" -ForegroundColor Yellow
if ($ForwardQwen) {
    Write-Host "  Local Qwen API Forward  : http://127.0.0.1:${QwenLocalPort}/v1" -ForegroundColor Yellow
}
Write-Host ""
Write-Host "  --- VS Code Remote-SSH (~/.ssh/config) snippet ---" -ForegroundColor DarkCyan
Write-Host "  Host zhiwu-lab-gpu" -ForegroundColor Gray
Write-Host "      HostName $ServerHost" -ForegroundColor Gray
Write-Host "      Port $ServerPort" -ForegroundColor Gray
Write-Host "      User $ServerUser" -ForegroundColor Gray
Write-Host "      BindAddress $wlanIp" -ForegroundColor Gray
Write-Host "      LocalForward $LocalPort 127.0.0.1:$RemotePort" -ForegroundColor Gray
Write-Host "      ServerAliveInterval 30" -ForegroundColor Gray
Write-Host "  (After VS Code Remote-SSH connects, open folder: `"$RemoteDir`")" -ForegroundColor DarkGray
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host ""

$sshArgs = @(
    "-b", $wlanIp,
    "-N",
    "-L", "${LocalPort}:127.0.0.1:${RemotePort}",
    "-p", "$ServerPort",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ConnectTimeout=15"
)
if ($ForwardQwen) {
    $sshArgs += @("-L", "${QwenLocalPort}:127.0.0.1:${QwenRemotePort}")
}
$sshArgs += "${ServerUser}@${ServerHost}"

Write-Host ("SSH command: ssh " + ($sshArgs -join " ")) -ForegroundColor DarkGray

if ($PrintConfigOnly) {
    Write-Host "[connect_lab_server] -PrintConfigOnly specified; not launching ssh." -ForegroundColor Cyan
    exit 0
}

Write-Host "[connect_lab_server] Opening SSH tunnel... Enter your lab SSH password when prompted." -ForegroundColor Cyan
Write-Host "[connect_lab_server] Once connected, open http://127.0.0.1:${LocalPort}/ in your browser (Ctrl+C to disconnect)." -ForegroundColor Green

& ssh @sshArgs
exit $LASTEXITCODE
