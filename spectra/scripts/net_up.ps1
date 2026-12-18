<#
  net_up.ps1 - network setup for the robot cell on Windows (run as administrator)

  Laptop, Fairino robot and GC1020C camera hang off one switch, on two subnets:
      camera  192.168.1.121   <- this PC gets CAMERA_ALIAS (192.168.1.50/24)
      robot   192.168.58.2    <- this PC gets ROBOT_ALIAS  (192.168.58.50/24)
  Both addresses go on the wired adapter of the switch (DHCP is turned off on
  THAT adapter; spectra\scripts\net_down.ps1 turns it back on). No gateway: internet
  keeps going through Wi-Fi. A firewall rule lets the robot and the camera
  reach this PC (robot state over UDP, camera stream over GigE Vision), only
  from those two subnets.

  A SECOND laptop on the same switch must use other addresses: put
      CAMERA_ALIAS=192.168.1.51
      ROBOT_ALIAS=192.168.58.51
  in spectra\scripts\net.local.env (not versioned).

  Usage (PowerShell as administrator, from the repo folder):
      powershell -ExecutionPolicy Bypass -File spectra\scripts\net_up.ps1 [-Interface "Ethernet 2"]
  or the NetSet button of the TUI (UAC prompt).
#>
param([string]$Interface = "", [string]$LogFile = "")

$ErrorActionPreference = "Stop"
if ($LogFile) { Start-Transcript -Path $LogFile -Force | Out-Null }
$rc = 0
try {
    $me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "run it as administrator (right click PowerShell -> Run as administrator), or use NetSet in the TUI"
    }

    $cfg = @{ ROBOT_ALIAS = "192.168.58.50"; CAMERA_ALIAS = "192.168.1.50" }
    $envFile = Join-Path $PSScriptRoot "net.local.env"
    if (Test-Path $envFile) {
        foreach ($l in Get-Content $envFile) {
            if ($l -match '^\s*([A-Z_]+)\s*=\s*"?([^"#\s]+)"?') { $cfg[$Matches[1]] = $Matches[2] }
        }
    }
    $addrs = @($cfg.CAMERA_ALIAS, $cfg.ROBOT_ALIAS)

    if (-not $Interface) {
        # 1) an adapter already on one of the two subnets
        $hit = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
            Where-Object { $_.IPAddress -like "192.168.1.*" -or $_.IPAddress -like "192.168.58.*" } |
            Select-Object -First 1
        if ($hit) { $Interface = $hit.InterfaceAlias }
    }
    if (-not $Interface) {
        # 2) the one physical, wired, connected adapter that is not the internet one
        $defIdx = @(Get-NetRoute -DestinationPrefix "0.0.0.0/0" -ErrorAction SilentlyContinue |
                    Select-Object -ExpandProperty ifIndex)
        $wired = @(Get-NetAdapter -Physical | Where-Object {
            $_.Status -eq "Up" -and $_.NdisPhysicalMedium -eq 14 -and $defIdx -notcontains $_.ifIndex })
        # NdisPhysicalMedium 14 = 802.3 (Ethernet); Wi-Fi is 9
        if ($wired.Count -ne 1) {
            $all = (Get-NetAdapter -Physical | ForEach-Object { "'$($_.Name)' ($($_.Status))" }) -join ", "
            throw "cannot pick the switch adapter by myself (adapters: $all). Plug the switch cable, or pass it: spectra\scripts\net_up.ps1 -Interface 'Ethernet 2'"
        }
        $Interface = $wired[0].Name
    }
    Write-Output "interface: $Interface"

    # remember the DHCP setting, for net_down.ps1
    $state = Join-Path $env:ProgramData "spectra_net_state.json"
    $ipif = Get-NetIPInterface -InterfaceAlias $Interface -AddressFamily IPv4
    if (-not (Test-Path $state)) {
        @{ Interface = $Interface; Dhcp = "$($ipif.Dhcp)"; Added = @() } | ConvertTo-Json | Set-Content $state
    }
    $st = Get-Content $state | ConvertFrom-Json

    if ($ipif.Dhcp -eq "Enabled") {
        Set-NetIPInterface -InterfaceAlias $Interface -AddressFamily IPv4 -Dhcp Disabled
        Write-Output "DHCP off on '$Interface' (net_down.ps1 turns it back on)"
    }
    $have = @(Get-NetIPAddress -InterfaceAlias $Interface -AddressFamily IPv4 -ErrorAction SilentlyContinue |
              Select-Object -ExpandProperty IPAddress)
    $added = @($st.Added)
    foreach ($a in $addrs) {
        $net = $a.Substring(0, $a.LastIndexOf(".") + 1)
        if ($have | Where-Object { $_.StartsWith($net) }) {
            Write-Output "already on ${net}x"
        } else {
            New-NetIPAddress -InterfaceAlias $Interface -IPAddress $a -PrefixLength 24 | Out-Null
            Write-Output "added $a/24"
            $added += $a
        }
    }
    $st.Added = $added
    $st | ConvertTo-Json | Set-Content $state

    $rule = "SpectraBreast robot cell"
    if (-not (Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName $rule -Direction Inbound -Action Allow -Profile Any `
            -RemoteAddress "192.168.1.0/24", "192.168.58.0/24" | Out-Null
        Write-Output "firewall: inbound allowed from 192.168.1.0/24 and 192.168.58.0/24"
    }

    Write-Output ""
    Get-NetIPAddress -InterfaceAlias $Interface -AddressFamily IPv4 |
        ForEach-Object { Write-Output "  $($_.IPAddress)/$($_.PrefixLength)" }
    Write-Output ""
    Write-Output "Robot web UI:  http://192.168.58.2"
    Write-Output "Undo with:     spectra\scripts\net_down.ps1 (as administrator)"
} catch {
    Write-Output "ERROR: $($_.Exception.Message)"
    $rc = 1
} finally {
    if ($LogFile) { Stop-Transcript | Out-Null }
}
exit $rc
