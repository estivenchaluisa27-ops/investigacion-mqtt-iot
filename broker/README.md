# Broker MQTT del banco de pruebas

Mosquitto 2.1.4 en el PC (`192.168.100.5:1883`), escuchando en la LAN con usuario y ACL mínima.

## Archivos
- `mosquitto.conf`: configuración del broker (copia instalada en `C:\Program Files\Mosquitto\mosquitto.conf`).
- `acl`: permisos por usuario (copia instalada en `C:\ProgramData\mosquitto\acl`).
- `setup.ps1`: aplica todo (config, usuarios, servicio, firewall). Ejecutar como administrador.

## Usuarios
- `node_1`: firmware ESP32. Solo lee `mirror/node_1/#` y escribe `alerts/node_1`.
- `gw`: gateway Python en el PC. Lee y escribe `mirror/#`, `alerts/#` y `nodes/#`.

Las claves se generan una vez y viven fuera de git en `firmware/secrets.local.json`
(ignorado por `.gitignore`); el broker guarda solo hashes en `C:\ProgramData\mosquitto\passwd`.
