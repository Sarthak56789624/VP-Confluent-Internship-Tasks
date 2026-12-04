import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import MagicMock

import app
import resume_agent


def _request_json(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    payload = json.dumps(body).encode("utf-8") if body is not None else None
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    data = json.loads(resp.read().decode("utf-8"))
    status = resp.status
    conn.close()
    return status, data


def test_web_ui_state_load_and_search(monkeypatch, tmp_path):
    monkeypatch.setattr(
        app,
        "APP_STATE",
        {
            "folder_id": "folder1",
            "folder_name": "",
            "provider": "local",
            "resumes": [],
            "last_error": "",
        },
    )
    monkeypatch.setattr(app, "cache_path_for_folder", lambda fid: str(tmp_path / f"{fid}.json"))

    fake_drive = MagicMock()
    fake_drive.files.return_value.get.return_value.execute.return_value = {
        "id": "folder1",
        "name": "Test Drive Folder",
        "mimeType": "application/vnd.google-apps.folder",
    }
    monkeypatch.setattr(resume_agent, "drive_client", lambda: fake_drive)
    monkeypatch.setattr(
        resume_agent,
        "index_folder",
        lambda _d, _fid, cache_path=None, force_reindex=False, provider=None: [
            {
                "name": "Shrawan Kumar",
                "file": "Shrawan Kumar.pdf",
                "link": "https://drive/1",
                "jobs": [{"start": "2016-05", "end": "2026-12", "internship": False}],
                "other_details": ["Quality engineer"],
            },
            {
                "name": "Afroz Alam",
                "file": "Afroz Alam.pdf",
                "link": "https://drive/2",
                "jobs": [{"start": "2019-08", "end": "2022-03", "internship": False}],
                "other_details": ["Mechanical QA/QC"],
            },
        ],
    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), app.ResumeUIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, state = _request_json(port, "GET", "/api/state")
        assert status == 200
        assert state["folder_id"] == "folder1"
        assert "auth" in state

        status, loaded = _request_json(
            port,
            "POST",
            "/api/load",
            {"folder_id": "https://drive.google.com/drive/folders/folder1", "provider": "local"},
        )
        assert status == 200
        assert loaded["folder_name"] == "Test Drive Folder"
        assert loaded["count"] == 2

        status, searched = _request_json(
            port,
            "POST",
            "/api/search",
            {"query": "8+ years experience", "folder_id": "folder1", "provider": "local"},
        )
        assert status == 200
        assert searched["total"] == 2
        assert len(searched["matches"]) == 1
        assert searched["matches"][0]["name"] == "Shrawan Kumar"
    finally:
        server.shutdown()
        server.server_close()
