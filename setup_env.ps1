# LogoRemover – Einrichtung (erst ausführen, wenn keine Aufnahmen laufen!)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
Add-Type -AssemblyName System.Windows.Forms, System.Drawing

function Show-DownloadProgress {
    param([array]$Files)  # @(@{Url='...'; Target='models\x.pth'})
    $form = New-Object Windows.Forms.Form
    $form.Text = 'LogoRemover – Downloads'; $form.Width = 620; $form.Height = 120 + 60 * $Files.Count
    $form.StartPosition = 'CenterScreen'
    $bars = @(); $labels = @(); $y = 10
    foreach ($f in $Files) {
        $l = New-Object Windows.Forms.Label; $l.Text = Split-Path $f.Target -Leaf; $l.SetBounds(10,$y,580,18); $form.Controls.Add($l)
        $b = New-Object Windows.Forms.ProgressBar; $b.SetBounds(10,$y+20,580,20); $form.Controls.Add($b)
        $labels += $l; $bars += $b; $y += 60
    }
    $tl = New-Object Windows.Forms.Label; $tl.Text = 'Gesamt'; $tl.SetBounds(10,$y,580,18); $form.Controls.Add($tl)
    $tb = New-Object Windows.Forms.ProgressBar; $tb.SetBounds(10,$y+20,580,20); $form.Controls.Add($tb)
    $form.Show(); [Windows.Forms.Application]::DoEvents()
    for ($i = 0; $i -lt $Files.Count; $i++) {
        $f = $Files[$i]
        New-Item -ItemType Directory -Force -Path (Split-Path $f.Target) | Out-Null
        $req = [Net.HttpWebRequest]::Create($f.Url); $resp = $req.GetResponse()
        $total = $resp.ContentLength; $in = $resp.GetResponseStream()
        $out = [IO.File]::Create((Join-Path $PSScriptRoot $f.Target))
        $buf = New-Object byte[] 1MB; $done = 0; $sw = [Diagnostics.Stopwatch]::StartNew()
        while (($n = $in.Read($buf,0,$buf.Length)) -gt 0) {
            $out.Write($buf,0,$n); $done += $n
            $mbs = [math]::Round(($done/1MB)/[math]::Max($sw.Elapsed.TotalSeconds,0.001),1)
            if ($total -gt 0) { $bars[$i].Value = [int](100*$done/$total) }
            $labels[$i].Text = "$(Split-Path $f.Target -Leaf): $([math]::Round($done/1MB,1)) MB – $mbs MB/s"
            $tb.Value = [int](100*($i + ($(if ($total -gt 0) {$done/$total} else {0})))/$Files.Count)
            [Windows.Forms.Application]::DoEvents()
        }
        $out.Close(); $in.Close(); $resp.Close(); $bars[$i].Value = 100
    }
    $tb.Value = 100; $tl.Text = 'Gesamt: fertig'; Start-Sleep 2; $form.Close()
}

Write-Host '== Prüfe Python ==' -ForegroundColor Cyan
python --version
Write-Host '== Prüfe ffmpeg/ffprobe ==' -ForegroundColor Cyan
foreach ($t in 'ffmpeg','ffprobe') {
    if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Write-Warning "$t nicht im PATH gefunden – bitte installieren (z. B. winget install Gyan.FFmpeg)." }
}
if (-not (Test-Path .venv)) { python -m venv .venv }
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
Write-Host '== PyTorch (CUDA) ==' -ForegroundColor Cyan
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
& $py -m pip install -r requirements.txt
# Optional: LaMa
# & $py -m pip install simple-lama-inpainting
# Optional: Modelle mit Fortschrittsfenster laden, Beispiel:
# Show-DownloadProgress @(@{Url='https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth'; Target='models\ProPainter.pth'})
Write-Host 'Fertig. Start mit start_logoremover.bat' -ForegroundColor Green
