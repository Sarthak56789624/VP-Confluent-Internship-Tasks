"""Local web UI for the Google Drive Resume Search Agent.

Run without command-prompt interaction by double-clicking launch_ui.bat
or running: .venv\\Scripts\\pythonw.exe app.py
"""
import argparse
import json
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from googleapiclient.errors import HttpError

import resume_agent

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

STATE_LOCK = threading.Lock()
APP_STATE = {
    "folder_id": resume_agent.normalize_folder_id(os.environ.get("DRIVE_FOLDER_ID", "")),
    "folder_name": "",
    "provider": resume_agent.resolve_provider(),
    "resumes": [],
    "last_error": "",
}


def cache_path_for_folder(folder_id):
    """Use the default cache file for the .env folder and per-folder files for others."""
    env_folder = resume_agent.normalize_folder_id(os.environ.get("DRIVE_FOLDER_ID", ""))
    if folder_id and env_folder and folder_id == env_folder:
        return resume_agent.CACHE
    return f"resume_cache_{folder_id}.json"


def load_folder_resumes(folder_input, provider=None, force_reindex=False):
    """Connect to a Drive folder, index supported resumes, and return status."""
    folder_id = resume_agent.normalize_folder_id(folder_input)
    if not folder_id:
        raise ValueError("Please enter a Google Drive folder URL or Folder ID.")

    active_provider = resume_agent.resolve_provider(None if provider in (None, "", "auto") else provider)
    drive = resume_agent.drive_client()

    try:
        meta = drive.files().get(
            fileId=folder_id,
            fields="id,name,mimeType",
            supportsAllDrives=True,
        ).execute()
        cache_file = cache_path_for_folder(folder_id)
        resumes = resume_agent.index_folder(
            drive,
            folder_id,
            cache_path=cache_file,
            force_reindex=force_reindex,
            provider=active_provider,
        )
    except HttpError as exc:
        raise RuntimeError(resume_agent.friendly_drive_error(exc, folder_id)) from exc

    with STATE_LOCK:
        APP_STATE["folder_id"] = folder_id
        APP_STATE["folder_name"] = meta.get("name", folder_id)
        APP_STATE["provider"] = active_provider
        APP_STATE["resumes"] = resumes
        APP_STATE["last_error"] = ""

    return {
        "folder_id": folder_id,
        "folder_name": meta.get("name", folder_id),
        "provider": active_provider,
        "count": len(resumes),
        "files": [
            {
                "name": r.get("name", ""),
                "file": r.get("file", ""),
                "years": resume_agent.years_of_experience(r.get("jobs", [])),
                "link": r.get("link", ""),
            }
            for r in resumes
        ],
    }


def search_loaded_resumes(query, folder_input=None, provider=None):
    """Search currently loaded resumes (loading the folder first if needed)."""
    query = (query or "").strip()
    if not query:
        raise ValueError("Please enter a search query.")

    target_folder = resume_agent.normalize_folder_id(folder_input) if folder_input else APP_STATE["folder_id"]
    requested_provider = None if provider in (None, "", "auto") else provider
    active_provider = resume_agent.resolve_provider(requested_provider)

    with STATE_LOCK:
        needs_load = (
            not APP_STATE["resumes"]
            or (target_folder and target_folder != APP_STATE["folder_id"])
            or (active_provider != APP_STATE["provider"])
        )

    if needs_load:
        load_folder_resumes(target_folder, provider=active_provider, force_reindex=False)

    with STATE_LOCK:
        resumes = list(APP_STATE["resumes"])
        folder_name = APP_STATE["folder_name"]
        folder_id = APP_STATE["folder_id"]
        used_provider = APP_STATE["provider"]

    found = resume_agent.search(resumes, query, provider=used_provider)
    return {
        "query": query,
        "folder_id": folder_id,
        "folder_name": folder_name,
        "provider": used_provider,
        "total": len(resumes),
        "matches": [
            {
                "name": r.get("name") or r.get("file", "Unknown"),
                "years": years,
                "file": r.get("file", ""),
                "link": r.get("link", ""),
                "reason": reason,
            }
            for years, r, reason in found
        ],
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Drive Resume Search Agent</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }
    .container { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 24px; }
    .subtitle { color: var(--muted); margin: 0 0 20px; font-size: 14px; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 18px;
    }
    label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    input[type="text"], select {
      background: #0b1220;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 14px;
    }
    input[type="text"] { flex: 1; min-width: 260px; }
    button {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 10px 16px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    button.secondary {
      background: #334155;
      color: var(--text);
    }
    button.secondary:hover { background: #475569; }
    button:disabled { opacity: 0.55; cursor: wait; }
    .checkbox-label {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
      font-size: 13px;
      margin: 0;
      font-weight: 400;
      cursor: pointer;
    }
    .hint { font-size: 12px; color: var(--muted); margin-top: 8px; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .chip {
      background: #0b1220;
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 12px;
      cursor: pointer;
    }
    .chip:hover { border-color: var(--accent); color: var(--accent); }
    .status { font-size: 13px; margin-top: 10px; }
    .status.ok { color: var(--ok); }
    .status.warn { color: var(--warn); }
    .status.err { color: var(--err); }
    .auth-badge {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
    }
    .auth-badge.oauth { background: rgba(34, 197, 94, 0.15); color: var(--ok); border: 1px solid rgba(34, 197, 94, 0.35); }
    .auth-badge.sa { background: rgba(245, 158, 11, 0.15); color: var(--warn); border: 1px solid rgba(245, 158, 11, 0.35); }
    .resume-list { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .file-badge {
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 12px;
    }
    .file-badge a { color: var(--accent); text-decoration: none; }
    .match-card {
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      margin-top: 10px;
    }
    .match-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
    .match-name { font-size: 16px; font-weight: 700; }
    .yrs-badge {
      background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 999px;
      padding: 2px 10px;
      font-size: 12px;
      font-weight: 600;
    }
    .match-reason { margin: 8px 0; font-size: 14px; color: #e2e8f0; }
    .match-link a { color: var(--accent); font-size: 13px; text-decoration: none; }
    .match-link a:hover { text-decoration: underline; }
    code { background: #0b1220; padding: 2px 6px; border-radius: 4px; font-size: 12px; }
    .guide-box {
      display: none;
      margin-top: 10px;
      padding: 12px;
      background: #0b1220;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 13px;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>Google Drive Resume Search Agent</h1>
    <p class="subtitle">Paste any Google Drive folder link and search resumes without using the command prompt.</p>

    <div class="card">
      <div class="row" style="justify-content: space-between;">
        <div>
          <span id="authBadge" class="auth-badge sa">Checking Drive Auth...</span>
          <span id="authDesc" class="hint" style="margin-left:8px;"></span>
        </div>
        <div class="row">
          <button id="loginBtn" onclick="signInGoogle()">Sign in with Google</button>
          <button id="logoutBtn" class="secondary" style="display:none;" onclick="signOutGoogle()">Sign Out</button>
        </div>
      </div>
      <div id="oauthGuide" class="guide-box">
        <strong>One-time setup to open ANY folder in your Google Drive automatically (without sharing):</strong>
        <ol style="margin:6px 0 0 18px; padding:0;">
          <li>Open <a href="https://console.cloud.google.com/apis/credentials" target="_blank" style="color:var(--accent);">Google Cloud Console → Credentials</a> (in project <code>internship-work-516610</code>).</li>
          <li>Click <strong>Create Credentials → OAuth client ID</strong> (if prompted, configure OAuth consent screen as <em>External</em> and add your Gmail under <em>Test users</em>).</li>
          <li>Choose Application type: <strong>Desktop app</strong> → Create → Download JSON.</li>
          <li>Save that file as <code>oauth_credentials.json</code> in your project folder, then click <strong>Sign in with Google</strong> above.</li>
        </ol>
      </div>
      <div id="authStatus" class="status"></div>
    </div>

    <div class="card">
      <label for="folderInput">1. Google Drive Folder URL or ID</label>
      <div class="row">
        <input type="text" id="folderInput" placeholder="https://drive.google.com/drive/folders/..." />
        <select id="providerSelect" title="Search backend">
          <option value="auto">Auto (Gemini / Available)</option>
          <option value="gemini">Gemini (AI)</option>
          <option value="local">Local (Offline)</option>
          <option value="anthropic">Anthropic</option>
          <option value="openai">OpenAI Compatible</option>
        </select>
        <button id="loadBtn" onclick="loadFolder()">Load Folder</button>
      </div>
      <div class="row" style="margin-top: 10px; justify-content: space-between;">
        <label class="checkbox-label">
          <input type="checkbox" id="reindexChk" /> Force re-index all resumes
        </label>
        <div class="hint" style="margin:0;">
          If using Service Account only, share folder (Viewer) with:
          <code id="saEmail">loading...</code>
          <button class="secondary" style="padding:4px 8px; font-size:12px;" onclick="copySA()">Copy Email</button>
        </div>
      </div>
      <div id="folderStatus" class="status"></div>
      <div id="fileList" class="resume-list"></div>
    </div>

    <div class="card">
      <label for="queryInput">2. Search Resumes (Plain English)</label>
      <div class="row">
        <input type="text" id="queryInput" placeholder="e.g. 8+ years experience, mechanical engineer, AWS D1.1..." onkeydown="if(event.key==='Enter') runSearch()" />
        <button id="searchBtn" onclick="runSearch()">Search</button>
      </div>
      <div class="pill-row">
        <span class="chip" onclick="quickSearch('8+ years experience')">8+ years experience</span>
        <span class="chip" onclick="quickSearch('mechanical engineer')">mechanical engineer</span>
        <span class="chip" onclick="quickSearch('Mechanical Engineering degree')">Mechanical Engineering degree</span>
        <span class="chip" onclick="quickSearch('QA/QC or inspection engineer')">QA/QC or inspection engineer</span>
        <span class="chip" onclick="quickSearch('Reliance Refinery Jamnagar')">Reliance Refinery Jamnagar</span>
        <span class="chip" onclick="quickSearch('Python developer')">Python developer</span>
      </div>
      <div id="searchStatus" class="status"></div>
      <div id="results"></div>
    </div>
  </div>

  <script>
    let saEmailValue = "";

    function renderAuth(auth) {
      const badge = document.getElementById("authBadge");
      const desc = document.getElementById("authDesc");
      const loginBtn = document.getElementById("loginBtn");
      const logoutBtn = document.getElementById("logoutBtn");
      const guide = document.getElementById("oauthGuide");

      saEmailValue = (auth && auth.service_account_email) || "(service_account.json not found)";
      document.getElementById("saEmail").textContent = saEmailValue;

      if (auth && auth.mode === "oauth") {
        badge.className = "auth-badge oauth";
        badge.textContent = "Google Account Signed In (OAuth)";
        desc.textContent = "Any folder you can access in Google Drive will load automatically.";
        loginBtn.textContent = "Switch Account";
        logoutBtn.style.display = "inline-block";
        guide.style.display = "none";
      } else {
        badge.className = "auth-badge sa";
        badge.textContent = "Service Account Mode";
        desc.textContent = "Only folders shared with the service account (or Anyone with link) can open.";
        loginBtn.textContent = "Sign in with Google";
        logoutBtn.style.display = "none";
        guide.style.display = (auth && !auth.oauth_client_exists) ? "block" : "none";
      }
    }

    async function init() {
      const resp = await fetch("/api/state");
      const data = await resp.json();
      document.getElementById("folderInput").value = data.folder_id || "";
      renderAuth(data.auth);
      if (data.folder_id) {
        loadFolder();
      }
    }

    async function signInGoogle() {
      const st = document.getElementById("authStatus");
      const btn = document.getElementById("loginBtn");
      btn.disabled = true;
      st.className = "status";
      st.textContent = "Opening Google sign-in window... Complete sign-in in the browser tab.";
      try {
        const resp = await fetch("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Sign-in failed");
        renderAuth(data.auth);
        st.className = "status ok";
        st.textContent = "Signed in with Google! You can now paste any Drive folder link and click Load Folder.";
      } catch (err) {
        st.className = "status err";
        st.textContent = err.message;
        document.getElementById("oauthGuide").style.display = "block";
      } finally {
        btn.disabled = false;
      }
    }

    async function signOutGoogle() {
      const resp = await fetch("/api/auth/logout", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      const data = await resp.json();
      renderAuth(data.auth);
      const st = document.getElementById("authStatus");
      st.className = "status warn";
      st.textContent = "Signed out of Google OAuth. Reverted to Service Account mode.";
    }

    function copySA() {
      if (!saEmailValue) return;
      navigator.clipboard.writeText(saEmailValue);
      const st = document.getElementById("folderStatus");
      st.className = "status ok";
      st.textContent = "Copied service account email to clipboard.";
    }

    async function loadFolder() {
      const btn = document.getElementById("loadBtn");
      const st = document.getElementById("folderStatus");
      const listEl = document.getElementById("fileList");
      const folder = document.getElementById("folderInput").value.trim();
      const provider = document.getElementById("providerSelect").value;
      const reindex = document.getElementById("reindexChk").checked;

      btn.disabled = true;
      st.className = "status";
      st.textContent = "Connecting to Google Drive and indexing resumes...";
      listEl.innerHTML = "";

      try {
        const resp = await fetch("/api/load", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ folder_id: folder, provider, force_reindex: reindex }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Failed to load folder");
        st.className = "status ok";
        st.textContent = `Connected to "${data.folder_name}" — ${data.count} resume(s) indexed (provider: ${data.provider}).`;
        listEl.innerHTML = data.files.map(f =>
          `<div class="file-badge"><a href="${escapeHtml(f.link)}" target="_blank">${escapeHtml(f.file)}</a> (${f.years} yrs)</div>`
        ).join("");
      } catch (err) {
        st.className = "status err";
        st.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    }

    function quickSearch(text) {
      document.getElementById("queryInput").value = text;
      runSearch();
    }

    async function runSearch() {
      const btn = document.getElementById("searchBtn");
      const st = document.getElementById("searchStatus");
      const resEl = document.getElementById("results");
      const query = document.getElementById("queryInput").value.trim();
      const folder = document.getElementById("folderInput").value.trim();
      const provider = document.getElementById("providerSelect").value;

      if (!query) {
        st.className = "status err";
        st.textContent = "Enter a search requirement first.";
        return;
      }

      btn.disabled = true;
      st.className = "status";
      st.textContent = "Screening resumes...";
      resEl.innerHTML = "";

      try {
        const resp = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, folder_id: folder, provider }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || "Search failed");
        st.className = "status ok";
        st.textContent = `${data.matches.length} of ${data.total} resumes match in "${data.folder_name}" (provider: ${data.provider})`;
        if (data.matches.length === 0) {
          resEl.innerHTML = `<div class="hint">No candidates matched all parts of that requirement.</div>`;
        } else {
          resEl.innerHTML = data.matches.map(m => `
            <div class="match-card">
              <div class="match-head">
                <span class="match-name">${escapeHtml(m.name)}</span>
                <span class="yrs-badge">${m.years} yrs</span>
              </div>
              <div class="match-reason"><strong>Why:</strong> ${escapeHtml(m.reason)}</div>
              <div class="match-link">File: <a href="${escapeHtml(m.link)}" target="_blank">${escapeHtml(m.file)} ↗</a></div>
            </div>
          `).join("");
        }
      } catch (err) {
        st.className = "status err";
        st.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    }

    function escapeHtml(s) {
      return String(s ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    init();
  </script>
</body>
</html>
"""


class ResumeUIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # Keep pythonw / background runs quiet

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/state":
            auth = resume_agent.drive_auth_status()
            with STATE_LOCK:
                payload = {
                    "folder_id": APP_STATE["folder_id"],
                    "folder_name": APP_STATE["folder_name"],
                    "provider": APP_STATE["provider"],
                    "count": len(APP_STATE["resumes"]),
                    "auth": auth,
                }
            self._send_json(HTTPStatus.OK, payload)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self):
        try:
            body = self._read_json()
            if self.path == "/api/auth/login":
                resume_agent.run_oauth_login()
                self._send_json(HTTPStatus.OK, {"auth": resume_agent.drive_auth_status()})
                return
            if self.path == "/api/auth/logout":
                resume_agent.logout_oauth()
                self._send_json(HTTPStatus.OK, {"auth": resume_agent.drive_auth_status()})
                return
            if self.path == "/api/load":
                result = load_folder_resumes(
                    body.get("folder_id", ""),
                    provider=body.get("provider"),
                    force_reindex=bool(body.get("force_reindex", False)),
                )
                self._send_json(HTTPStatus.OK, result)
                return
            if self.path == "/api/search":
                result = search_loaded_resumes(
                    body.get("query", ""),
                    folder_input=body.get("folder_id"),
                    provider=body.get("provider"),
                )
                self._send_json(HTTPStatus.OK, result)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="Start the local Drive Resume Search Web UI.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab.")
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parent)
    server = ThreadingHTTPServer((args.host, args.port), ResumeUIHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Resume Search UI running at {url}")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
