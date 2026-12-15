# Jalankan semua kondisi di test set (s3, s5, s6), lalu evaluasi.
# Pakai (dari root repo, di PowerShell dengan env sr_project aktif):
#   .\scripts\run_test_set.ps1                                   # Whisper-small asli: B1 + B2
#   .\scripts\run_test_set.ps1 -Model models\ct2_finetuned        # fine-tuned: FT + FTG
param([string]$Model = "")

$ErrorActionPreference = "Stop"
$segs = "s3", "s5", "s6"
$extra = @()
if ($Model -ne "") { $extra = @("--model", $Model) }

foreach ($s in $segs) {
    $wav = "data/test/${s}_test.wav"
    if (-not (Test-Path $wav)) { Write-Error "Tidak ada $wav" }
    Write-Host "`n===== $s : tanpa glossary =====" -ForegroundColor Cyan
    python scripts/stream_v1.py --wav $wav @extra
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "`n===== $s : dengan glossary =====" -ForegroundColor Cyan
    python scripts/stream_v1.py --wav $wav --glossary @extra
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

python scripts/evaluate.py --show-errors
