$ErrorActionPreference = 'Stop'
$base = 'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\开题汇报\6G_TSN迁移校订_20260929'
$qa = 'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\.codex-doc-build'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
  foreach ($name in @('开题报告_6G_TSN迁移校订', '文献综述_6G_TSN迁移校订')) {
    $doc = $word.Documents.Open((Join-Path $base ($name + '.docx')), $false, $true)
    try {
      $doc.Repaginate()
      $pages = $doc.ComputeStatistics(2)
      $pdf = Join-Path $qa ($name + '_format_source.pdf')
      $doc.ExportAsFixedFormat($pdf, 17)
      Write-Output "$name`t$pages`t$pdf"
    } finally { $doc.Close($false) }
  }
} finally { $word.Quit() }
