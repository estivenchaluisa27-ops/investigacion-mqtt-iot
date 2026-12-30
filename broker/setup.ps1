# Configura el servicio Mosquitto del PC para el banco de pruebas.
# Debe ejecutarse como Administrador (UAC).
# Requiere: firmware/secrets.local.json con node_user, node_pass, gw_user, gw_pass.
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$secretsPath = Join-Path $repo 'firmware\secrets.local.json'
if (-not (Test-Path $secretsPath)) { throw "Falta $secretsPath" }
$secrets = Get-Content $secretsPath -Raw | ConvertFrom-Json

$cfgDir = 'C:\ProgramData\mosquitto'
New-Item -ItemType Directory -Force -Path $cfgDir | Out-Null
Copy-Item (Join-Path $repo 'broker\acl') (Join-Path $cfgDir 'acl') -Force

# passwd: se crea vacio primero (mosquitto_passwd -c deja un ACL inaccesible)
$pwFile = Join-Path $cfgDir 'passwd'
if (Test-Path $pwFile) {
    & takeown.exe /F $pwFile | Out-Null
    & icacls.exe $pwFile /reset | Out-Null
    Remove-Item $pwFile -Force
}
New-Item -ItemType File -Path $pwFile -Force | Out-Null
& 'C:\Program Files\Mosquitto\mosquitto_passwd.exe' -b $pwFile $secrets.node_user $secrets.node_pass
if ($LASTEXITCODE -ne 0) { throw "mosquitto_passwd node fallo ($LASTEXITCODE)" }
& 'C:\Program Files\Mosquitto\mosquitto_passwd.exe' -b $pwFile $secrets.gw_user $secrets.gw_pass
if ($LASTEXITCODE -ne 0) { throw "mosquitto_passwd gw fallo ($LASTEXITCODE)" }

# El servicio de Windows lee %MOSQUITTO_DIR%\mosquitto.conf (Program Files\Mosquitto)
$svcConf = 'C:\Program Files\Mosquitto\mosquitto.conf'
$svcConfOrig = 'C:\Program Files\Mosquitto\mosquitto.conf.orig'
if (-not (Test-Path $svcConfOrig)) { Copy-Item $svcConf $svcConfOrig -Force }
Copy-Item (Join-Path $repo 'broker\mosquitto.conf') $svcConf -Force
Set-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Services\mosquitto' -Name 'ImagePath' `
    -Value '"C:\Program Files\Mosquitto\mosquitto.exe" run' -Type ExpandString

$logFile = Join-Path $cfgDir 'mosquitto.log'
if (Test-Path $logFile) {
    & takeown.exe /F $logFile | Out-Null
    & icacls.exe $logFile /reset | Out-Null
    Remove-Item $logFile -Force -ErrorAction SilentlyContinue
}

Stop-Service mosquitto -Force -ErrorAction SilentlyContinue
$svc = Get-Service mosquitto
for ($i = 0; $i -lt 20 -and $svc.Status -ne 'Stopped'; $i++) { Start-Sleep -Milliseconds 300; $svc.Refresh() }
Start-Service mosquitto
Start-Sleep -Seconds 2

$rule = Get-NetFirewallRule -DisplayName 'Mosquitto MQTT 1883' -ErrorAction SilentlyContinue
if (-not $rule) {
    New-NetFirewallRule -DisplayName 'Mosquitto MQTT 1883' -Direction Inbound -Action Allow `
        -Protocol TCP -LocalPort 1883 -RemoteAddress LocalSubnet -Profile Any | Out-Null
}

$listen = Get-NetTCPConnection -LocalPort 1883 -State Listen -ErrorAction SilentlyContinue
"servicio: $((Get-Service mosquitto).Status)"
"escucha: " + (($listen | ForEach-Object { "$($_.LocalAddress):$($_.LocalPort)" }) -join ', ')
