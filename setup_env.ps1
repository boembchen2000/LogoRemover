# LogoRemover – Einrichtung (erst ausführen, wenn keine GPU-Aufnahmen/Encoder laufen!)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Show-DownloadProgress {
    param([array]$Files)  # @(@{Url='...'; Target='weights\x.pth'})
    $form = New-Object Windows.Forms.Form
    $form.Text = 'LogoRemover – ProPainter Modell-Downloads'
    $form.Width = 660
    $form.Height = 140 + 65 * $Files.Count
    $form.StartPosition = 'CenterScreen'
    $form.TopMost = $true
    $form.FormBorderStyle = 'FixedDialog'
    $form.MaximizeBox = $false

    $bars = @(); $labels = @(); $y = 14
    foreach ($f in $Files) {
        $l = New-Object Windows.Forms.Label
        $l.Text = (Split-Path $f.Target -Leaf) + ': wartet...'
        $l.SetBounds(14, $y, 616, 20); $form.Controls.Add($l)
        $b = New-Object Windows.Forms.ProgressBar
        $b.SetBounds(14, $y + 22, 616, 22); $b.Minimum = 0; $b.Maximum = 100
        $form.Controls.Add($b)
        $labels += $l; $bars += $b; $y += 62
    }
    $tl = New-Object Windows.Forms.Label
    $tl.Text = 'Gesamt: 0% – 0.0 MB/s'
    $tl.Font = New-Object Drawing.Font('Segoe UI', 9, [Drawing.FontStyle]::Bold)
    $tl.SetBounds(14, $y, 616, 20); $form.Controls.Add($tl)
    $tb = New-Object Windows.Forms.ProgressBar
    $tb.SetBounds(14, $y + 22, 616, 24); $tb.Minimum = 0; $tb.Maximum = 100
    $form.Controls.Add($tb)

    $form.Show(); [Windows.Forms.Application]::DoEvents()
    $totalSw = [Diagnostics.Stopwatch]::StartNew()
    $totalBytesDone = [long]0

    for ($i = 0; $i -lt $Files.Count; $i++) {
        $f = $Files[$i]
        $name = Split-Path $f.Target -Leaf
        $dest = Join-Path $PSScriptRoot $f.Target
        New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
        $req = [Net.HttpWebRequest]::Create($f.Url)
        $req.AllowAutoRedirect = $true
        $req.UserAgent = 'LogoRemover-Setup/1.0'
        $resp = $req.GetResponse()
        $total = $resp.ContentLength
        $in = $resp.GetResponseStream()
        $out = [IO.File]::Create($dest)
        $buf = New-Object byte[] (256KB)
        $done = [long]0
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $lastUi = 0
        while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) {
            $out.Write($buf, 0, $n); $done += $n; $totalBytesDone += $n
            $nowMs = $sw.ElapsedMilliseconds
            if (($nowMs - $lastUi) -ge 80 -or ($total -gt 0 -and $done -ge $total)) {
                $lastUi = $nowMs
                $mbs = [math]::Round(($done / 1MB) / [math]::Max($sw.Elapsed.TotalSeconds, 0.001), 2)
                $totMbs = [math]::Round(($totalBytesDone / 1MB) / [math]::Max($totalSw.Elapsed.TotalSeconds, 0.001), 2)
                $pct = if ($total -gt 0) { [int][math]::Min(100, (100.0 * $done / $total)) } else { 0 }
                $totMB = if ($total -gt 0) { [math]::Round($total / 1MB, 1) } else { 0 }
                $bars[$i].Value = $pct
                $labels[$i].Text = "${name}: $([math]::Round($done / 1MB, 1)) / $totMB MB ($pct%) – $mbs MB/s"
                $overallPct = [int][math]::Min(100, 100.0 * ($i + ($(if ($total -gt 0) { $done / $total } else { 0 }))) / $Files.Count)
                $tb.Value = $overallPct
                $tl.Text = "Gesamt: $overallPct% ($([math]::Round($totalBytesDone / 1MB, 1)) MB) – $totMbs MB/s"
                [Windows.Forms.Application]::DoEvents()
            }
        }
        $out.Close(); $in.Close(); $resp.Close()
        $bars[$i].Value = 100
        $finalMbs = [math]::Round(($done / 1MB) / [math]::Max($sw.Elapsed.TotalSeconds, 0.001), 2)
        $labels[$i].Text = "${name}: Fertig ($([math]::Round($done / 1MB, 1)) MB) – $finalMbs MB/s"
        [Windows.Forms.Application]::DoEvents()
    }
    $finalTotMbs = [math]::Round(($totalBytesDone / 1MB) / [math]::Max($totalSw.Elapsed.TotalSeconds, 0.001), 2)
    $tb.Value = 100
    $tl.Text = "Gesamt: Fertig ($([math]::Round($totalBytesDone / 1MB, 1)) MB) – Durchschnitt $finalTotMbs MB/s"
    [Windows.Forms.Application]::DoEvents()
    Start-Sleep -Seconds 2
    $form.Close(); $form.Dispose()
}

Write-Host '== Prüfe Python 3.11 ==' -ForegroundColor Cyan
$usePyLauncher = $null -ne (Get-Command py -ErrorAction SilentlyContinue)
if (-not (Test-Path .venv)) {
    if ($usePyLauncher) { py -3.11 -m venv .venv } else { python -m venv .venv }
}
$py = '.\.venv\Scripts\python.exe'
& $py --version

Write-Host '== Prüfe ffmpeg/ffprobe ==' -ForegroundColor Cyan
foreach ($t in 'ffmpeg', 'ffprobe') {
    if (-not (Get-Command $t -ErrorAction SilentlyContinue)) {
        Write-Warning "$t nicht im PATH gefunden – bitte installieren: winget install Gyan.FFmpeg"
    }
}

& $py -m pip install --upgrade pip
Write-Host '== PyTorch (CUDA 12.4) ==' -ForegroundColor Cyan
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt

Write-Host '== ProPainter integrieren ==' -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path 'third_party' | Out-Null
if (-not (Test-Path 'third_party\ProPainter')) {
    git clone --depth 1 https://github.com/sczhou/ProPainter.git third_party\ProPainter
}

$weightFiles = @(
    @{ Url = 'https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth'; Target = 'weights\ProPainter.pth' },
    @{ Url = 'https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth'; Target = 'weights\recurrent_flow_completion.pth' },
    @{ Url = 'https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth'; Target = 'weights\raft-things.pth' }
)
$missing = $weightFiles | Where-Object { -not (Test-Path (Join-Path $PSScriptRoot $_.Target)) }
if ($missing.Count -gt 0) {
    Write-Host '== Lade ProPainter-Modelle herunter ==' -ForegroundColor Cyan
    Show-DownloadProgress $missing
}

Write-Host 'Fertig. Start mit start_logoremover.bat' -ForegroundColor Green
