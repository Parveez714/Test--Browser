import os
from typing import Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Agent Browser Host")

# Configure allowed origins via ALLOWED_ORIGINS env var (comma-separated) or default to "*"
raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"^(chrome|moz)-extension://.*$",
    allow_credentials=False if allowed_origins == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Optional: active WebSocket connections keyed by client_id for direct wss:// control
connected_extensions: dict[str, WebSocket] = {}


class AgentStepRequest(BaseModel):
    prompt: str
    tabId: Optional[int] = None
    last_observation: Optional[dict[str, Any]] = None
    step_count: int = 0


AGENTS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Browser Agents</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    h1 { font-size: 1.5rem; margin-bottom: 8px; }
    .status { font-size: 0.9rem; margin-bottom: 16px; padding: 8px 12px; border-radius: 6px; background: #1e293b; }
    .ok { color: #4ade80; }
    .warn { color: #fbbf24; }
    textarea { width: 100%; min-height: 90px; padding: 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 1rem; box-sizing: border-box; }
    button { margin-top: 10px; padding: 10px 18px; border: none; border-radius: 8px; background: #3b82f6; color: #fff; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    pre { margin-top: 20px; padding: 14px; border-radius: 8px; background: #020617; border: 1px solid #1e293b; overflow-x: auto; font-size: 0.85rem; line-height: 1.45; }
  </style>
</head>
<body>
  <h1>Browser Automation Agent</h1>
  <div id="ext-status" class="status warn">Extension bridge: waiting for response (install/load MV3 extension with agents_bridge.js)...</div>

  <textarea id="prompt" placeholder="Describe what the browser should do (e.g. Open https://example.com and read the page)..."></textarea>
  <br />
  <button id="run-btn">Run Agent</button>

  <pre id="log">Ready.</pre>

  <script>
    const logEl = document.getElementById("log");
    const statusEl = document.getElementById("ext-status");
    const runBtn = document.getElementById("run-btn");
    const promptEl = document.getElementById("prompt");

    function appendLog(msg) {
      logEl.textContent += "\\n" + (typeof msg === "string" ? msg : JSON.stringify(msg, null, 2));
    }

    function runExtensionCommand(payload, timeoutMs = 15000) {
      return new Promise((resolve, reject) => {
        const requestId = crypto.randomUUID();
        const timer = setTimeout(() => {
          window.removeEventListener("message", handler);
          reject(new Error("Timed out waiting for extension bridge. Is the MV3 extension installed and matching this URL?"));
        }, timeoutMs);

        function handler(event) {
          if (event.data?.source === "AGENTS_EXTENSION" && event.data.requestId === requestId) {
            clearTimeout(timer);
            window.removeEventListener("message", handler);
            statusEl.textContent = "Extension bridge: connected";
            statusEl.className = "status ok";
            resolve(event.data.response);
          }
        }

        window.addEventListener("message", handler);
        window.postMessage({ source: "AGENTS_UI", requestId, payload }, "*");
      });
    }

    // Ping extension on load
    runExtensionCommand({ action: "ping" }, 1500).catch(() => {});

    runBtn.addEventListener("click", async () => {
      const prompt = promptEl.value.trim();
      if (!prompt) return;

      runBtn.disabled = true;
      logEl.textContent = "Starting agent for: " + prompt;

      let state = {
        prompt,
        tabId: null,
        last_observation: null,
        step_count: 0,
      };

      try {
        while (state.step_count < 20) {
          const res = await fetch("/agents/step", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(state),
          });
          if (!res.ok) throw new Error("Server error: " + res.status);

          const step = await res.json();
          appendLog({ server_step: step });

          if (step.done) {
            appendLog("Done: " + (step.message || "Completed."));
            break;
          }

          const result = await runExtensionCommand({
            ...step.command,
            tabId: state.tabId,
          });
          appendLog({ extension_result: result });

          if (result?.tabId) state.tabId = result.tabId;
          state.last_observation = result;
          state.step_count += 1;
        }
      } catch (err) {
        appendLog("Error: " + err.message);
      } finally {
        runBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
@app.get("/agents", response_class=HTMLResponse)
def agents_ui():
    return AGENTS_HTML


@app.post("/agents/step")
def next_agent_step(state: AgentStepRequest):
    """
    Decide the next browser automation command based on the user's prompt
    and the latest observation from the extension.
    Replace this demo logic with your LLM/agent planner.
    """
    if state.step_count == 0 and state.tabId is None:
        return {
            "done": False,
            "command": {"action": "open_tab", "url": "https://example.com"},
        }

    if state.step_count == 1:
        return {
            "done": False,
            "command": {"action": "get_dom"},
        }

    return {
        "done": True,
        "message": "Agent finished.",
        "observation": state.last_observation,
    }


@app.websocket("/ws/{client_id}")
async def extension_ws(websocket: WebSocket, client_id: str):
    await websocket.accept()
    connected_extensions[client_id] = websocket
    try:
        while True:
            data = await websocket.receive_json()
            if data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        connected_extensions.pop(client_id, None)


@app.post("/automate/{client_id}")
async def send_automation_command(client_id: str, command: dict[str, Any]):
    ws = connected_extensions.get(client_id)
    if not ws:
        return {"ok": False, "error": "Extension not connected"}
    await ws.send_json(command)
    return {"ok": True, "status": "sent"}
