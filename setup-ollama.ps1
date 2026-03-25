# Setup Ollama on Windows
Write-Host "Setting up Ollama..." -ForegroundColor Green

# Download Ollama installer
$OllamaInstallerUrl = "https://ollama.ai/download/OllamaSetup.exe"
$InstallerPath = "$env:TEMP\OllamaSetup.exe"

Write-Host "Downloading Ollama..." -ForegroundColor Yellow
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    (New-Object System.Net.WebClient).DownloadFile($OllamaInstallerUrl, $InstallerPath)
    Write-Host "Download complete!" -ForegroundColor Green
} catch {
    Write-Host "Download failed. Please visit https://ollama.ai and download manually." -ForegroundColor Red
    exit 1
}

# Run installer
Write-Host "Running Ollama installer..." -ForegroundColor Yellow
Start-Process -FilePath $InstallerPath -Wait
Write-Host "Ollama installed!" -ForegroundColor Green

# Wait for Ollama service to start
Write-Host "Waiting for Ollama to start..." -ForegroundColor Yellow
Start-Sleep -Seconds 5

# Pull mistral model
Write-Host "Pulling Mistral model (this may take a few minutes)..." -ForegroundColor Yellow
& ollama pull mistral

Write-Host "Setup complete! Ollama is running on http://localhost:11434" -ForegroundColor Green
Write-Host "Model: mistral" -ForegroundColor Cyan
