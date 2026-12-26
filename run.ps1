<#
Exam paper OCR kit for a Windows PC with an AMD/Intel/NVIDIA GPU (Vulkan).
Installs everything into THIS folder, then reads the papers with the same
runner the Colab notebook uses (colab/run_ocr.py), so both pick up each
other's work:
  - papers already read (seed/*.zip, and any old .ocr.txt next to a PDF) are skipped
  - broken PDFs in colab/excluded.txt are left out
  - a paper that fails twice is skipped; one that failed once goes to the back
  - PDFs not in the repo are downloaded one at a time, just before reading

    RUN.cmd                      every paper still unread
    RUN.cmd -Mode karnataka      one state only (telangana, andhra, karnataka, tamilnadu)
    RUN.cmd -Retry               also read again the papers that failed before

Stop any time (close the window); run the same command again to carry on.
Results: results\ (text\, failed.csv, report_text.csv) and results.zip to send back.
#>
param(
    [ValidateSet('full', 'telangana', 'andhra', 'karnataka', 'tamilnadu')][string]$Mode = 'full',
    [Alias('Models')][ValidateSet('dots', 'tiny')][string]$Model = 'dots',
    [ValidateSet('vulkan', 'cpu')][string]$Backend = 'vulkan',
    [int]$Port = 1234,
    [int]$GpuLayers = 99,
    [switch]$Retry
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is very slow with the progress bar
$root = $PSScriptRoot
$tools = Join-Path $root 'tools'
$modelsDir = Join-Path $root 'models'
$logs = Join-Path $root 'logs'
$results = Join-Path $root 'results'
New-Item -ItemType Directory -Force $tools, $modelsDir, $logs, $results | Out-Null

# name -> Hugging Face repo, model file, vision file (dots won the November comparison and ran on Colab)
$catalog = @{
    dots = @('SandLogicTechnologies/dots.mocr-GGUF', 'dots.mocr-IQ4_NL.gguf', 'mmproj-dotsmocr-bf16.gguf')
    tiny = @('Qwen/Qwen3-VL-2B-Instruct-GGUF', 'Qwen3VL-2B-Instruct-Q4_K_M.gguf', 'mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf')
}

function Get-File($url, $dest) {
    # curl resumes a broken download; a finished file is left alone.
    if (Test-Path "$dest.done") { return }
    Write-Host "  downloading $(Split-Path $dest -Leaf)"
    & "$env:SystemRoot\System32\curl.exe" -L --fail --retry 5 -C - -# -o $dest $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
    Set-Content "$dest.done" 'ok'
}

function Expand-Zip($zip, $dest) {
    # Windows' own tar reads zip files; Expand-Archive breaks on some PowerShell setups.
    New-Item -ItemType Directory -Force $dest | Out-Null
    & "$env:SystemRoot\System32\tar.exe" -xf $zip -C $dest
    if ($LASTEXITCODE -ne 0) { throw "Could not unpack $zip" }
}

Write-Host '[1/4] Python environment'
$uv = Join-Path $tools 'uv\uv.exe'
if (-not (Test-Path $uv)) {
    Get-File 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' (Join-Path $tools 'uv.zip')
    Expand-Zip (Join-Path $tools 'uv.zip') (Join-Path $tools 'uv')
}
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    & $uv venv --python 3.12 (Join-Path $root '.venv'); if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment' }
}
& $uv pip install --quiet --python $py pymupdf requests; if ($LASTEXITCODE -ne 0) { throw 'Could not install Python libraries' }

Write-Host "[2/4] llama.cpp server ($Backend)"
$llamaDir = Join-Path $tools "llama-$Backend"
$server = Get-ChildItem $llamaDir -Recurse -Filter 'llama-server.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $server) {
    $releases = Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10' -Headers @{ 'User-Agent' = 'exam-ocr-kit' }
    $asset = $releases | ForEach-Object { $_.assets } | Where-Object { $_.name -like "llama-*-bin-win-$Backend-x64.zip" } | Select-Object -First 1
    if (-not $asset) { throw "No llama.cpp Windows $Backend build found in the latest releases" }
    Get-File $asset.browser_download_url (Join-Path $tools $asset.name)
    Expand-Zip (Join-Path $tools $asset.name) $llamaDir
    $server = Get-ChildItem $llamaDir -Recurse -Filter 'llama-server.exe' | Select-Object -First 1
}

Write-Host "[3/4] Model '$Model'"
$repo, $modelFile, $visionFile = $catalog[$Model]
$dir = Join-Path $modelsDir $Model
New-Item -ItemType Directory -Force $dir | Out-Null
Get-File "https://huggingface.co/$repo/resolve/main/$modelFile" (Join-Path $dir $modelFile)
Get-File "https://huggingface.co/$repo/resolve/main/$visionFile" (Join-Path $dir $visionFile)

$env:PYTHONUTF8 = '1'
$serverArgs = "-m `"$(Join-Path $dir $modelFile)`" --mmproj `"$(Join-Path $dir $visionFile)`" --port $Port --host 127.0.0.1 -ngl $GpuLayers -c 32768 -np 1 --alias $Model"
$errLog = Join-Path $logs "server-$Model.err.log"
$code = 1
# The runner stops (exit 3) when the server stops answering; restart it and carry on, a few times at most.
foreach ($attempt in 1..5) {
    $proc = Start-Process $server.FullName -ArgumentList $serverArgs -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "server-$Model.out.log") -RedirectStandardError $errLog
    try {
        $up = $false
        foreach ($i in 1..300) {
            if ($proc.HasExited) { break }
            try { if ((Invoke-WebRequest "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) { $up = $true; break } } catch { }
            Start-Sleep 2
        }
        if (-not $up) { throw "The model server did not start. See logs\server-$Model.err.log" }
        if ($Backend -eq 'vulkan') {
            # Builds differ in which log (stdout/stderr) gets the device lines; read both.
            $both = @($errLog, (Join-Path $logs "server-$Model.out.log")) | Where-Object { Test-Path $_ }
            $gpu = Select-String -Path $both -Pattern 'Vulkan\d* *[:=]|ggml_vulkan|offloaded \d+/\d+ layers' |
                Select-Object -First 3 | ForEach-Object { $_.Line.Trim() }
            if ($gpu) { $gpu | ForEach-Object { Write-Host "  GPU: $_" } }
            else { Write-Host 'WARNING: no GPU lines in the server logs. If pages take over 40 s each, the GPU is not in use; send the logs folder.' -ForegroundColor Yellow }
        }
        Write-Host "[4/4] Reading papers ($Mode)"
        & $py (Join-Path $root 'colab\run_ocr.py') --out $results --mode $Mode --model $Model --no-server --port $Port --max-hours 100000 @(if ($Retry) { '--retry-failed' })
        $code = $LASTEXITCODE
    }
    finally { if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }; Start-Sleep 2 }
    if ($code -ne 3) { break }
    Write-Host "Model server stopped answering; restarting it (attempt $($attempt + 1) of 5)" -ForegroundColor Yellow
}

# results.zip has the same layout as the Colab one: text\..., failed.csv, report_text.csv, logs\.
New-Item -ItemType Directory -Force (Join-Path $results 'logs') | Out-Null
Copy-Item (Join-Path $logs '*') (Join-Path $results 'logs') -Force
$zip = Join-Path $root 'results.zip'
if (Test-Path $zip) { Remove-Item $zip }
# Python writes the zip (tar.exe failed on the Halo); it copes with paths over 260 characters.
& $py (Join-Path $root 'colab\zip_results.py') $results $zip
if ($LASTEXITCODE -ne 0) { throw "Could not write the results zip. Your texts are safe in $results - zip that folder by hand." }
$count = @(Get-ChildItem (Join-Path $results 'text') -Recurse -Filter '*.ocr.txt' -ErrorAction SilentlyContinue).Count
Write-Host ''
Write-Host "Done. $count paper texts in results\text. Send back: $zip"
exit $code
