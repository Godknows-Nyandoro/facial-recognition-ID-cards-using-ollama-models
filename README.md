# Face Verification Service

FastAPI service for ID + selfie/video verification.

Pipeline used by this app:
- VLM quality checks (via Ollama)
- OCR extraction (via Ollama)
- Face matching (InsightFace)
- Optional multi-frame liveness (for video capture)

## Prerequisites

- Python 3.10+
- Ollama server reachable from this machine

## 1) Create environment and install dependencies

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks script activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 2) Configure environment

This project now uses a local .env file for configuration.

Start by copying .env.example to .env, then edit the values for your machine.

macOS / Linux:

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Edit .env as needed:

- OLLAMA_URL
- VLM_MODEL
- HOST
- PORT
- Optional thresholds and timeouts

Default .env values are already included in this repo.

## 3) Verify Ollama connectivity (optional)

From this project, you can verify connectivity:

macOS / Linux:

```bash
./check_ollama.sh http://165.245.132.151:11434
```

Windows PowerShell:

```powershell
Invoke-WebRequest "http://165.245.132.151:11434/api/tags" | Select-Object -ExpandProperty StatusCode
```

## 4) Run the API

Option A: helper script (recommended)

macOS / Linux:

```bash
./run.sh
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
$env:HOST = "0.0.0.0"
$env:PORT = "8000"
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app:app --host $env:HOST --port $env:PORT --reload
```

Option B: manual run with Uvicorn

macOS / Linux:

```bash
source .venv/bin/activate
set -a; source .env; set +a
uvicorn app:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --reload
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
$env:HOST = "0.0.0.0"
$env:PORT = "8000"
$env:OLLAMA_URL = "http://127.0.0.1:11434"
uvicorn app:app --host $env:HOST --port $env:PORT --reload
```

If you use a local .env file on Windows, load the values into your shell before starting Uvicorn.

The app will be available at:
- http://localhost:8000

## 5) Use the UI and choose model

1. Open http://localhost:8000
2. Upload ID image
3. Upload capture image or video, or use the built-in camera controls
4. In Vision model:
   - choose from dropdown, or
   - type a custom model name in the text box
5. Click refresh if new models were added in Ollama after page load
6. Click Verify

## API endpoints

- GET /health
  - Checks Ollama reachability and InsightFace initialization
- GET /models
  - Returns available Ollama models + default model
- POST /verify
  - Multipart form fields:
    - id_image (required, image)
    - capture (required, image or video)
    - model (optional, overrides default)
    - require_liveness (optional: true/false)

## Quick test with curl

```bash
curl -X POST "http://localhost:8000/verify" \
  -F "id_image=@/absolute/path/to/id.jpg" \
  -F "capture=@/absolute/path/to/selfie.jpg" \
  -F "model=qwen3-vl:32b"
```

## Troubleshooting

- Model dropdown is empty:
  - Check GET /models response
  - Confirm OLLAMA_URL in .env is correct
- Verify fails with server error:
  - Confirm Ollama is reachable
  - Confirm selected model exists in Ollama
- Slow response:
  - VLM calls can take 10-60 seconds depending on model/hardware
- InsightFace initialization issues:
  - Confirm dependencies installed successfully in current virtual environment

## Notes

- Temporary uploads are deleted after each request.
- If capture is a video, liveness checks are enforced by default.
- The included .gitignore covers Python caches, local virtual environments, macOS and Windows junk files, and local environment files.
