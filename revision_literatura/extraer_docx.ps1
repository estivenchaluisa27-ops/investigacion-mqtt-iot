# Extrae el XML de los .docx a word\_x\tN para auditarlos sin abrir Word.
# Usa System.IO.Compression porque Expand-Archive (PS 5.1) solo acepta la extension .zip.
$ErrorActionPreference = "Stop"
if (-not ("System.IO.Compression.ZipFile" -as [type])) { Add-Type -AssemblyName System.IO.Compression.FileSystem }
$raiz = Split-Path -Parent $MyInvocation.MyCommand.Path
$w = Join-Path $raiz "word"
$x = Join-Path $w "_x"
New-Item -ItemType Directory -Force -Path $x | Out-Null
foreach ($t in 1..4) {
  $docx = Join-Path $w "fichas_tema$t.docx"
  if (-not (Test-Path $docx)) { Write-Host "FALTA $docx"; continue }
  $d = Join-Path $x "t$t"
  if (Test-Path $d) { Remove-Item -Recurse -Force $d }
  [System.IO.Compression.ZipFile]::ExtractToDirectory($docx, $d)
  $xml = Join-Path $d "word\document.xml"
  Write-Host ("T{0}: {1} bytes extraidos" -f $t, (Get-Item $xml).Length)
}
