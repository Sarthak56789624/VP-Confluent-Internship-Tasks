import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from docx import Document
import pytest

import resume_agent


def make_docx_bytes(paragraphs, table_rows=None):
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_normalize_folder_id():
    assert resume_agent.normalize_folder_id("1AbCdEf123") == "1AbCdEf123"
    assert (
        resume_agent.normalize_folder_id(
            "https://drive.google.com/drive/folders/1AbCdEf123?usp=sharing"
        )
        == "1AbCdEf123"
    )
    assert (
        resume_agent.normalize_folder_id("https://drive.google.com/open?id=1AbCdEf123")
        == "1AbCdEf123"
    )


def test_years_of_experience_handles_overlaps_internships_and_bad_dates():
    jobs = [
        {"title": "Intern", "start": "2020-01", "end": "2020-07", "internship": True},
        {"title": "Dev A", "start": "2021-01", "end": "2022-01", "internship": False},
        {"title": "Dev B (overlapping)", "start": "2021-07", "end": "2022-07", "internship": False},
        {"title": "Broken", "start": "unknown", "end": "2023-01", "internship": False},
    ]
    assert resume_agent.years_of_experience(jobs) == 1.5


def test_list_resumes_filters_supported_and_paginates():
    drive = MagicMock()
    list_api = drive.files.return_value.list
    list_api.return_value.execute.side_effect = [
        {
            "files": [
                {"id": "1", "name": "a.pdf", "mimeType": resume_agent.PDF},
                {"id": "2", "name": "notes.txt", "mimeType": "text/plain"},
            ],
            "nextPageToken": "page2",
        },
        {
            "files": [
                {"id": "3", "name": "b.docx", "mimeType": resume_agent.DOCX},
                {"id": "4", "name": "c.gdoc", "mimeType": resume_agent.GDOC},
            ]
        },
    ]

    files = resume_agent.list_resumes(drive, "https://drive.google.com/drive/folders/folder123")
    assert [f["id"] for f in files] == ["1", "3", "4"]
    assert list_api.call_count == 2


def test_read_resume_supports_gdoc_pdf_and_docx():
    drive = MagicMock()

    drive.files.return_value.export_media.return_value.execute.return_value = "Alice — Python".encode("utf-8")
    gdoc_block = resume_agent.read_resume(drive, {"id": "g1", "mimeType": resume_agent.GDOC})
    assert gdoc_block == {"type": "text", "text": "Alice — Python"}

    drive.files.return_value.get_media.return_value.execute.return_value = b"%PDF-1.4 fake"
    pdf_block = resume_agent.read_resume(drive, {"id": "p1", "mimeType": resume_agent.PDF})
    assert pdf_block["type"] == "document"
    assert pdf_block["source"]["media_type"] == resume_agent.PDF

    docx_bytes = make_docx_bytes(["Bob Smith"], [["Skill", "Python"]])
    drive.files.return_value.get_media.return_value.execute.return_value = docx_bytes
    docx_block = resume_agent.read_resume(drive, {"id": "d1", "mimeType": resume_agent.DOCX})
    assert docx_block["type"] == "text"
    assert "Bob Smith" in docx_block["text"]
    assert "Python" in docx_block["text"]


def test_index_folder_uses_cache_for_unchanged_files(tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(
        json.dumps(
            {
                "f1": {
                    "name": "Cached Alice",
                    "jobs": [],
                    "file": "alice.pdf",
                    "link": "https://drive/f1",
                    "modified": "2026-01-01T00:00:00Z",
                    "_provider": "anthropic",
                }
            }
        ),
        encoding="utf-8",
    )

    drive = MagicMock()
    monkeypatch.setattr(
        resume_agent,
        "list_resumes",
        lambda _d, _fid: [
            {
                "id": "f1",
                "name": "alice.pdf",
                "mimeType": resume_agent.PDF,
                "modifiedTime": "2026-01-01T00:00:00Z",
                "webViewLink": "https://drive/f1",
            },
            {
                "id": "f2",
                "name": "bob.gdoc",
                "mimeType": resume_agent.GDOC,
                "modifiedTime": "2026-02-01T00:00:00Z",
                "webViewLink": "https://drive/f2",
            },
        ],
    )
    extract_calls = []

    def fake_extract(_drive, f, **_kwargs):
        extract_calls.append(f["id"])
        return {"name": "New Bob", "jobs": [{"title": "SWE", "start": "2023-01", "end": "2025-01", "internship": False}]}

    monkeypatch.setattr(resume_agent, "extract", fake_extract)

    resumes = resume_agent.index_folder(drive, "folder123", cache_path=str(cache_path), provider="anthropic")
    assert extract_calls == ["f2"]
    assert len(resumes) == 2
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert set(saved.keys()) == {"f1", "f2"}


def test_search_and_ask_json_sorts_by_experience(monkeypatch):
    fake_response = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text='Here is the JSON:\n{"matches": [{"id": 0, "reason": "Has Python"}, {"id": 1, "reason": "Senior Python"}]}',
            )
        ]
    )
    fake_llm = MagicMock()
    fake_llm.messages.create.return_value = fake_response
    monkeypatch.setattr(resume_agent, "llm", fake_llm)

    resumes = [
        {"name": "Junior", "file": "jr.pdf", "link": "l1", "jobs": [{"start": "2024-01", "end": "2025-01", "internship": False}]},
        {"name": "Senior", "file": "sr.pdf", "link": "l2", "jobs": [{"start": "2020-01", "end": "2025-01", "internship": False}]},
    ]
    found = resume_agent.search(resumes, "Python developer")
    assert len(found) == 2
    assert found[0][1]["name"] == "Senior"
    assert found[0][0] == 5.0
    assert found[1][1]["name"] == "Junior"


def test_ask_json_raises_on_missing_json(monkeypatch):
    fake_response = SimpleNamespace(content=[SimpleNamespace(type="text", text="No json here")])
    fake_llm = MagicMock()
    fake_llm.messages.create.return_value = fake_response
    monkeypatch.setattr(resume_agent, "llm", fake_llm)

    with pytest.raises(ValueError):
        resume_agent.ask_json("hello")


def test_gemini_provider_payload_and_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(resume_agent, "llm", None)

    mock_resp = MagicMock(ok=True)
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"status": "ok"}'}]}}]
    }
    post_mock = MagicMock(return_value=mock_resp)
    monkeypatch.setattr(resume_agent.requests, "post", post_mock)

    result = resume_agent.ask_json(
        [
            {"type": "document", "source": {"type": "base64", "media_type": resume_agent.PDF, "data": "YWJj"}},
            {"type": "text", "text": "Extract"},
        ],
        provider="gemini",
    )
    assert result == {"status": "ok"}
    sent_parts = post_mock.call_args.kwargs["json"]["contents"][0]["parts"]
    assert sent_parts[0]["inline_data"]["mime_type"] == resume_agent.PDF
    assert sent_parts[1]["text"] == "Extract"


def test_gemini_retries_and_falls_back_on_503(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(resume_agent, "llm", None)
    monkeypatch.setattr(resume_agent.time, "sleep", lambda _s: None)

    resp_503 = MagicMock(ok=False, status_code=503, text='{"error": {"code": 503}}')
    resp_ok = MagicMock(ok=True)
    resp_ok.json.return_value = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}
    post_mock = MagicMock(side_effect=[resp_503, resp_503, resp_503, resp_ok])
    monkeypatch.setattr(resume_agent.requests, "post", post_mock)

    result = resume_agent.ask_json("ping", provider="gemini")
    assert result == {"ok": True}
    assert "gemini-2.5-flash-lite" in post_mock.call_args.args[0]


def test_local_search_matches_keywords_and_experience():
    resumes = [
        {
            "name": "Alice",
            "file": "alice.docx",
            "link": "l1",
            "other_details": ["Summary\nReactJS\tand Python APIs"],
            "jobs": [{"start": "2021-01", "end": "2025-01", "internship": False}],
        },
        {
            "name": "Bob",
            "file": "bob.pdf",
            "link": "l2",
            "other_details": ["Java backend engineer"],
            "jobs": [{"start": "2024-01", "end": "2025-01", "internship": False}],
        },
    ]
    found = resume_agent.search(resumes, "3+ years Python React", provider="local")
    assert len(found) == 1
    assert found[0][1]["name"] == "Alice"
    assert found[0][0] == 4.0


def test_drive_client_prefers_valid_oauth_and_friendly_error(monkeypatch):
    fake_creds = MagicMock()
    monkeypatch.setattr(resume_agent, "get_oauth_credentials", lambda: fake_creds)
    build_mock = MagicMock(return_value="oauth_drive")
    monkeypatch.setattr(resume_agent, "build", build_mock)

    client = resume_agent.drive_client()
    assert client == "oauth_drive"
    assert build_mock.call_args.kwargs["credentials"] is fake_creds

    monkeypatch.setattr(
        resume_agent,
        "drive_auth_status",
        lambda: {"mode": "service_account", "service_account_email": "bot@proj.iam.gserviceaccount.com"},
    )
    err = resume_agent.HttpError(SimpleNamespace(status=404, reason="Not Found"), b"Not found")
    msg = resume_agent.friendly_drive_error(err, "folderXYZ")
    assert "Service Account mode" in msg
    assert "bot@proj.iam.gserviceaccount.com" in msg
    assert "Sign in with Google" in msg
