<#
  net_down.ps1 - undo spectra\scripts\net_up.ps1 (run as administrator). Safe to run
  any number of times: removes the two addresses it added, turns DHCP back on
  if it was on, removes the firewall rule.
      powershell -ExecutionPolicy Bypass -File spectra\scripts\net_down.ps1
#>
$ErrorActionPreference = "Continue"
$me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Output "run it as administrator"; exit 1
}
$state = Join-Path $env:ProgramData "spectra_net_state.json"
if (Test-Path $state) {
    $st = Get-Content $state | ConvertFrom-Json
    foreach ($a in @($st.Added)) {
        if ($a) {
            Remove-NetIPAddress -InterfaceAlias $st.Interface -IPAddress $a -Confirm:$false -ErrorAction SilentlyContinue
            Write-Output "removed $a from '$($st.Interface)'"
        }
    }
    if ($st.Dhcp -eq "Enabled") {
        Set-NetIPInterface -InterfaceAlias $st.Interface -AddressFamily IPv4 -Dhcp Enabled
        Write-Output "DHCP back on for '$($st.Interface)'"
    }
    Remove-Item $state
}
$rule = "SpectraBreast robot cell"
if (Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue) {
    Remove-NetFirewallRule -DisplayName $rule
    Write-Output "firewall rule removed"
}
Write-Output "network back to normal"
