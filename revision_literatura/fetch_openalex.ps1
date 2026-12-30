$ErrorActionPreference = "Stop"
$base = Join-Path $PSScriptRoot "datos"
if (-not (Test-Path $base)) { New-Item -ItemType Directory -Path $base | Out-Null }

$temas = @{}
$temas[1] = @(
 "10.1016/j.sciaf.2025.e02809",
 "10.1145/3695998",
 "10.1016/j.comnet.2021.108661",
 "10.1016/j.comnet.2023.110072",
 "10.1016/j.comnet.2023.109809",
 "10.1109/ojcoms.2025.3610132",
 "10.1109/tii.2021.3126728",
 "10.1109/jiot.2021.3100755",
 "10.3390/s22155690",
 "10.3390/iot6030053",
 "10.1038/s41598-025-93501-8",
 "10.1038/s41598-025-25175-1",
 "10.3390/jcp6010010",
 "10.1371/journal.pone.0329227",
 "10.5324/jrxdjb92",
 "10.3390/app16031665",
 "10.1109/access.2021.3094024",
 "10.1109/access.2022.3176317",
 "10.1016/j.ins.2023.119000",
 "10.1016/j.knosys.2023.110941",
 "10.1186/s13638-019-1402-8",
 "10.1080/24751839.2020.1767484",
 "10.1016/j.iot.2024.101398",
 "10.1016/j.future.2024.107625",
 "10.1080/03772063.2026.2658696"
)
$temas[2] = @(
 "10.3390/engproc2023047019",
 "10.3390/engproc2023047024",
 "10.1109/access.2024.3350182",
 "10.1109/camad62243.2024.10942890",
 "10.3390/telecom7060145",
 "10.14209/jcis.2025.2",
 "10.1016/j.dib.2024.111146",
 "10.1109/access.2021.3108423",
 "10.1109/access.2021.3097633",
 "10.1109/tmc.2023.3274708",
 "10.1016/j.comnet.2024.110207",
 "10.1109/ojcoms.2024.3499370",
 "10.1109/access.2022.3229588",
 "10.1109/ojcoms.2021.3107287",
 "10.1109/tmc.2023.3252662",
 "10.1016/j.aej.2022.10.052",
 "10.1155/2023/6205689",
 "10.3390/s21196608",
 "10.1109/ojcoms.2026.3756807",
 "10.1109/tnsm.2022.3179924",
 "10.1109/mwc.007.2200260",
 "10.1109/access.2024.3404870",
 "10.1109/access.2023.3243732",
 "10.1109/ojcoms.2022.3189013",
 "10.1016/j.vehcom.2022.100537"
)
$temas[3] = @(
 "10.1109/iotm.001.2300198",
 "10.1109/mcom.001.2500034",
 "10.1109/mcomstd.2025.3573818",
 "10.1109/iccc59590.2023.10507628",
 "10.1109/swc62898.2024.00333",
 "10.1109/mcomstd.2025.3573065",
 "10.1109/access.2022.3227499",
 "10.1109/comst.2018.2841964",
 "10.1109/jsen.2018.2861431",
 "10.1109/apwc.2019.8870568",
 "10.1109/apusncursinrsm.2019.8889330",
 "10.3390/agronomy11050820",
 "10.3390/s23218859",
 "10.1109/jsen.2020.2968351",
 "10.3390/s21217243",
 "10.1371/journal.pone.0350236",
 "10.1109/icict55905.2022.00047",
 "10.3390/agriculture15151679",
 "10.5281/zenodo.24817507",
 "10.1109/lwc.2019.2911500",
 "10.1109/jiot.2018.2872515",
 "10.1109/mwc.009.2100423",
 "10.1145/3386367.3432883",
 "10.1109/jiot.2018.2799848",
 "10.3390/plants11030432"
)
$temas[4] = @(
 "10.48550/arxiv.2010.08895",
 "10.48550/arxiv.2207.05209",
 "10.1103/physrevresearch.4.023210",
 "10.1063/5.0161114",
 "10.1063/5.0250663",
 "10.1063/5.0234960",
 "10.1016/j.matdes.2023.111969",
 "10.1016/j.tsep.2024.102606",
 "10.1016/j.csite.2024.105088",
 "10.1016/j.csite.2024.104331",
 "10.1016/j.ijheatmasstransfer.2024.126581",
 "10.1080/10407790.2023.2266772",
 "10.1063/5.0278796",
 "10.1016/j.ijheatmasstransfer.2025.127502",
 "10.3384/ecp204599",
 "10.1515/phys-2020-0218",
 "10.1016/j.fmre.2026.04.002",
 "10.1080/10407790.2023.2267173",
 "10.1016/j.aitf.2026.100040",
 "10.1109/iecon.2019.8927494",
 "10.48550/arxiv.2502.09692",
 "10.3390/fluids10080193",
 "10.1016/j.jdd.2024.100002",
 "10.1126/sciadv.abi8605",
 "10.1016/j.cma.2024.117130"
)

function Get-Abstract($w) {
  $inv = $w.abstract_inverted_index
  if ($null -eq $inv) { return "" }
  $pairs = New-Object System.Collections.ArrayList
  foreach ($p in $inv.PSObject.Properties) {
    foreach ($pos in $p.Value) { [void]$pairs.Add([pscustomobject]@{ Pos = [int]$pos; Word = $p.Name }) }
  }
  if ($pairs.Count -eq 0) { return "" }
  return (($pairs | Sort-Object Pos | ForEach-Object { $_.Word }) -join " ")
}

foreach ($t in 1,2,3,4) {
  $items = New-Object System.Collections.ArrayList
  $n = 0
  foreach ($doi in $temas[$t]) {
    $n++
    $url = "https://api.openalex.org/works/doi:" + $doi + "?mailto=research@example.org"
    $rec = [pscustomobject]@{
      n = $n; doi_pedido = $doi; titulo = ""; autores = @(); anio = 0;
      revista = ""; editorial = ""; doi = ""; citas = 0; abstract = ""; error = ""
    }
    try {
      $w = Invoke-RestMethod -Uri $url -TimeoutSec 40
      $rec.titulo = $w.title
      $rec.autores = @($w.authorships | ForEach-Object { $_.author.display_name })
      $rec.anio = $w.publication_year
      $rec.revista = $w.primary_location.source.display_name
      $rec.editorial = $w.primary_location.source.host_organization_name
      $rec.doi = $w.doi
      $rec.citas = $w.cited_by_count
      $rec.abstract = Get-Abstract $w
    } catch {
      $rec.error = $_.Exception.Message
    }
    [void]$items.Add($rec)
    Start-Sleep -Milliseconds 150
  }
  $items | ConvertTo-Json -Depth 6 | Out-File -FilePath (Join-Path $base ("tema{0}.json" -f $t)) -Encoding UTF8
  $ok = @($items | Where-Object { $_.error -eq "" }).Count
  Write-Output ("tema {0}: {1}/{2} ok" -f $t, $ok, $items.Count)
}
