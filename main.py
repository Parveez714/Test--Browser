import json
import logging
import mimetypes
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger("host_agent")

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
Follow the Observe -> Plan -> Execute -> Verify -> Recover workflow.

Available actions:
1. {"action": "open_tab", "url": "https://..."}  (use when tabId is null)
2. {"action": "navigate", "url": "https://..."}  (navigate the active controlled tab; ONLY use exact URLs from the user or hrefs observed in get_dom)
3. {"action": "get_dom"}  (read current page URL, title, visible text, and interactive elements with CSS selectors, hrefs, and checked/disabled state)
4. {"action": "click", "selector": "<CSS selector from get_dom>", "text": "<optional visible label fallback>", "expectedChecked": true|false, "verifyPagination": true|false}
5. {"action": "type", "selector": "<CSS selector from get_dom>", "text": "<text to type>", "submit": true|false}
6. {"action": "select", "selector": "<CSS selector from get_dom>", "value": "<option value or label>"}
7. {"action": "wait", "ms": 4000}  (wait 500-15000ms for page render or AI/chat response, and return updated page text)

Response format (respond with ONLY a single JSON object):
- To execute one or more sequential actions on the current page:
  {"done": false, "thought": "brief reason", "plan": [ { ...action1... }, { ...action2... } ]}
- To finish:
  {"done": true, "thought": "brief reason", "message": "clear final answer"}

Workflow & Efficiency Rules:
- BATCH SAFE ACTIONS: When you can see all target elements in get_dom (e.g., filling multiple inputs, selecting dropdowns, clicking checkboxes, and clicking Submit/Next), put them together in "plan" (up to 6 actions) so the extension executes and verifies them sequentially without extra Gemini calls.
- Stop a plan at any action that navigates to a new page; the extension will automatically re-observe the new page before calling you again.
- NEVER GUESS URLS: Never invent or guess paths like /data-grid or /dashboard. Always inspect the actual `href` attribute from `get_dom` elements[] or click the link/button directly. If navigation returns a 404, do NOT guess another URL—inspect actual `href` links in `get_dom` or go back.
- VERIFICATION: For checkboxes, set `expectedChecked` so the extension verifies the checked state. For pagination buttons/links, set `verifyPagination: true` so the extension verifies the page changed.
- CONDITIONAL ROW SELECTION: When asked to select only rows matching a condition (e.g., a specific department like Engineering), inspect each checkbox's `rowText` (and `label`) carefully. ONLY click checkboxes whose `rowText` explicitly matches the condition. NEVER click a header "Select All" checkbox (`isHeaderCheckbox: true` or in `<thead>`) when filtering by row values. Avoid clicking checkboxes that are already `checked: true`.
- RECOVERY: If an action fails (click failed, element missing, 404, verification failed), the extension will re-observe the DOM and call you with the error and updated elements so you can pick a new locator or recover. Do not repeat the exact same failed action twice in a row.
- CRITICAL: Do NOT return done=true after only navigating or completing part of the task. Complete every sub-step requested by the user before returning done=true.
- After submitting a message in a chat/agent UI, include `wait` (4000-8000ms) and verify the assistant's response appeared in the page text before sending the next message or finishing.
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

    async function _hashB64(b64) {
      const bin = atob(b64);
      const buf = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
      const digest = await crypto.subtle.digest("SHA-1", buf);
      return Array.from(new Uint8Array(digest)).map(b => b.toString(16).padStart(2,"0")).join("");
    }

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
        _lastScreenshotHash: null,
      };

      try {
        while (state.step_count < 60) {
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

          const actions = Array.isArray(step.plan) && step.plan.length > 0
            ? step.plan
            : (step.command ? [step.command] : []);

          if (actions.length === 0) {
            throw new Error("Agent returned neither a plan nor a command.");
          }

          let lastExecutedAction = null;
          let planFailed = false;

          for (let i = 0; i < actions.length; i++) {
            const cmd = actions[i];
            const urlBefore = state.last_observation?.url || null;
            const result = await runExtensionCommand({
              ...cmd,
              tabId: state.tabId,
            });
            appendLog({ action: cmd.action, extension_result: result });
            lastExecutedAction = cmd.action;

            if (result?.tabId) state.tabId = result.tabId;
            state.history.push({ command: cmd, result });
            state.last_observation = result;

            if (!result || result.ok === false) {
              planFailed = true;
              // Re-observe current DOM so Gemini can recover with fresh locators
              if (state.tabId && cmd.action !== "get_dom") {
                try {
                  const freshDom = await runExtensionCommand({ action: "get_dom", tabId: state.tabId });
                  state.last_observation = { ...freshDom, previous_error: result?.error || "Action failed", failed_command: cmd };
                } catch {}
              }
              break;
            }

            // If page navigated unexpectedly while more actions remain, re-observe and hand back to Gemini
            const urlAfter = result?.url || null;
            const nextCmd = actions[i + 1];
            if (nextCmd && urlBefore && urlAfter && urlAfter !== urlBefore && nextCmd.action !== "wait" && nextCmd.action !== "get_dom") {
              if (state.tabId) {
                try {
                  state.last_observation = await runExtensionCommand({ action: "get_dom", tabId: state.tabId });
                } catch {}
              }
              break;
            }
          }

          // After a successful plan, screenshot-gate before get_dom to skip redundant DOM calls
          if (!planFailed && state.tabId && lastExecutedAction !== "get_dom" && lastExecutedAction !== "wait") {
            try {
              const shot = await runExtensionCommand({ action: "screenshot", tabId: state.tabId });
              const rawB64 = shot?.dataUrl ? (shot.dataUrl.includes(",") ? shot.dataUrl.split(",")[1] : shot.dataUrl) : null;
              const newHash = rawB64 ? await _hashB64(rawB64) : null;
              if (newHash && newHash === state._lastScreenshotHash) {
                appendLog({ auto_observe: "skipped (page unchanged)" });
              } else {
                state._lastScreenshotHash = newHash;
                const obs = await runExtensionCommand({ action: "get_dom", tabId: state.tabId });
                state.last_observation = obs;
                appendLog({
                  auto_observe: {
                    url: obs?.url,
                    title: obs?.title,
                    pagination: obs?.pagination ?? null,
                    checkedCount: obs?.checkedCount ?? null,
                  }
                });
              }
            } catch {}
          }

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


def _is_transient_gemini_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    transient_markers = (
        "503",
        "unavailable",
        "service unavailable",
        "429",
        "resource_exhausted",
        "rate limit",
        "500",
        "502",
        "504",
        "timed out",
        "timeout",
        "connection",
        "overloaded",
    )
    return any(marker in msg for marker in transient_markers)


def generate_step_with_retry(
    client: Any,
    model_name: str,
    contents: str,
    config: Any,
    *,
    max_retries: int = 4,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_transient_gemini_error(exc):
                raise
            delay = base_delay * (2 ** attempt)
            if sleep_fn is time.sleep:
                delay += random.uniform(0, 0.3 * base_delay)
            logger.warning(
                "Gemini transient error (attempt %d/%d): %s. Retrying in %.2fs...",
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model output: {text[:120]}")
    parsed, _ = json.JSONDecoder().raw_decode(text, start)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON root must be an object.")
    return parsed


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
        response = generate_step_with_retry(
            client=client,
            model_name=model_name,
            contents=json.dumps(context_payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        parsed = _parse_json_object(response.text or "")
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
