# Hosting on Render

This folder contains the FastAPI server ready to deploy on Render with automatic HTTPS (`https://...` and `wss://...`).

## Files
- `main.py` — FastAPI app serving `/agents`, `/agents/step`, `/health`, and `/ws/{client_id}`.
- `requirements.txt` — Python dependencies.
- `render.yaml` — Render Blueprint configuration.

## Deploy on Render

### Option 1: Using `render.yaml` (Blueprint)
1. Push this repository to GitHub/GitLab.
2. In Render Dashboard, click **New +** -> **Blueprint** and select your repo.
3. Render will detect `host/render.yaml` (note: if Render expects `render.yaml` at the repo root, either move `render.yaml` to the repo root or set **Root Directory** to `host` in a manual Web Service).

### Option 2: Manual Web Service
1. In Render Dashboard, click **New +** -> **Web Service** and connect your repo.
2. Set:
   - **Root Directory:** `host`
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
3. Deploy. Render gives you a live HTTPS URL like `https://browser-agent-host.onrender.com`.

## Connecting Your Chrome MV3 Extension
In your extension's `manifest.json`, match your Render URL so the content script bridge loads on `/agents`:

```json
{
  "host_permissions": [
    "https://browser-agent-host.onrender.com/*",
    "<all_urls>"
  ],
  "content_scripts": [
    {
      "matches": ["https://browser-agent-host.onrender.com/agents*"],
      "js": ["agents_bridge.js"]
    }
  ]
}
```
