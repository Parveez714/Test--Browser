import json
import mimetypes
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

mimetypes.add_type("application/x-chrome-extension", ".crx")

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

static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/ext", StaticFiles(directory=str(static_dir)), name="ext")

# Optional: active WebSocket connections keyed by client_id for direct wss:// control
connected_extensions: dict[str, WebSocket] = {}


class AgentStepRequest(BaseModel):
    prompt: str
    tabId: Optional[int] = None
    last_observation: Optional[dict[str, Any]] = None
    history: list[dict[str, Any]] = Field(default_factory=list)
    step_count: int = 0


SYSTEM_PROMPT = """You are a browser automation agent controlling a user's Chrome browser through an MV3 extension.
At each step, decide the single next action to fulfill ALL parts of the user's request, or return done=true only when every part is complete.

Available actions:
1. {"action": "open_tab", "url": "https://..."}  (use when tabId is null)
2. {"action": "navigate", "url": "https://..."}  (navigate the active controlled tab)
3. {"action": "get_dom"}  (read current page URL, title, visible text, and interactive elements with CSS selectors)
4. {"action": "click", "selector": "<CSS selector from get_dom>", "text": "<optional visible label fallback>"}
5. {"action": "type", "selector": "<CSS selector from get_dom>", "text": "<text to type>", "submit": true}  (set submit=true to press Enter after typing, or omit/false and click Send)
6. {"action": "wait", "ms": 4000}  (wait 500-15000ms for page render or AI/chat response, and return updated page text)

Rules:
- Respond with ONLY a single JSON object.
- If continuing, return:
  {"done": false, "thought": "brief reason", "command": { ... }}
- CRITICAL: Do NOT return done=true after only navigating or completing part of the task. You MUST complete every sub-step requested by the user (e.g., open app, send first message, wait for response, send follow-up message, wait for final response) before returning done=true.
- Only return {"done": true, "thought": "brief reason", "message": "clear final answer"} when the entire user request is finished or you are genuinely blocked (e.g., login wall or repeated failure).
- After open_tab, navigate, or clicking a link/tab/menu, call get_dom to inspect the page's interactive elements and use the exact CSS selectors returned in elements[].selector.
- After submitting a message in a chat/agent UI, call wait (4000-8000ms) and verify the assistant's response appeared in the page text before sending the next message or finishing. If it is still generating/loading, wait again.
- Do not repeat the exact same failed action twice in a row.
- When searching websites like Amazon India, prefer direct search URLs (e.g. https://www.amazon.in/s?k=...) when helpful, then run get_dom to read results.
"""


AGENTS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Browser Agents</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 820px; margin: 40px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    h1 { font-size: 1.5rem; margin-bottom: 8px; }
    .status { font-size: 0.9rem; margin-bottom: 16px; padding: 8px 12px; border-radius: 6px; background: #1e293b; }
    .ok { color: #4ade80; }
    .warn { color: #fbbf24; }
    textarea { width: 100%; min-height: 90px; padding: 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 1rem; box-sizing: border-box; }
    button { margin-top: 10px; padding: 10px 18px; border: none; border-radius: 8px; background: #3b82f6; color: #fff; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .answer { margin-top: 20px; padding: 16px; border-radius: 8px; background: #064e3b; border: 1px solid #10b981; white-space: pre-wrap; display: none; line-height: 1.5; }
    pre { margin-top: 20px; padding: 14px; border-radius: 8px; background: #020617; border: 1px solid #1e293b; overflow-x: auto; font-size: 0.85rem; line-height: 1.45; }
  </style>
</head>
<body>
  <h1>Browser Automation Agent</h1>
  <div id="ext-status" class="status warn">Extension bridge: waiting for response (install/load MV3 extension with agents_bridge.js)...</div>

  <textarea id="prompt" placeholder="Describe what the browser should do (e.g. Check Amazon for laptops under ₹80,000)..."></textarea>
  <br />
  <button id="run-btn">Run Agent</button>

  <div id="answer" class="answer"></div>
  <pre id="log">Ready.</pre>

  <script>
    const logEl = document.getElementById("log");
    const statusEl = document.getElementById("ext-status");
    const runBtn = document.getElementById("run-btn");
    const promptEl = document.getElementById("prompt");
    const answerEl = document.getElementById("answer");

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
      answerEl.style.display = "none";
      answerEl.textContent = "";
      logEl.textContent = "Starting agent for: " + prompt;

      let state = {
        prompt,
        tabId: null,
        last_observation: null,
        history: [],
        step_count: 0,
      };

      try {
        while (state.step_count < 30) {
          const res = await fetch("/agents/step", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(state),
          });
          if (!res.ok) throw new Error("Server error: " + res.status);

          const step = await res.json();
          appendLog({ server_step: step });

          if (step.done) {
            answerEl.textContent = step.message || "Completed.";
            answerEl.style.display = "block";
            break;
          }

          const result = await runExtensionCommand({
            ...step.command,
            tabId: state.tabId,
          });
          appendLog({ extension_result: result });

          if (result?.tabId) state.tabId = result.tabId;
          state.history.push({ command: step.command, result });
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
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return {
            "done": True,
            "message": "GEMINI_API_KEY is not set in Render Environment Variables.",
        }

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)

    context_payload = {
        "user_prompt": state.prompt,
        "tabId": state.tabId,
        "step_count": state.step_count,
        "history": state.history[-10:],  # keep recent steps to stay within context limits
        "last_observation": state.last_observation,
    }

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=json.dumps(context_payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        raw_text = (response.text or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").removeprefix("json").strip()
        parsed = json.loads(raw_text)
        return parsed
    except Exception as exc:
        return {
            "done": True,
            "message": f"Agent error: {exc}",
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
