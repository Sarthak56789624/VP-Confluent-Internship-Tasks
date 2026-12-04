"""Diagnostic utility to verify Google Drive & LLM setup before running resume_agent.py.

Usage:
  python verify_drive.py
  python verify_drive.py --read-sample
  python verify_drive.py --read-sample --test-llm
"""
import argparse
import json
import os
import sys
from pathlib import Path

from resume_agent import (
    GEMINI_MODEL,
    MODEL,
    OPENAI_MODEL,
    PLACEHOLDER_VALUES,
    SUPPORTED_MIME_TYPES,
    ask_json,
    drive_client,
    load_env,
    normalize_folder_id,
    read_resume,
    resolve_provider,
)


def check_dependencies():
    missing = []
    for pkg, import_name in [
        ("anthropic", "anthropic"),
        ("google-api-python-client", "googleapiclient"),
        ("google-auth", "google.oauth2"),
        ("python-docx", "docx"),
        ("pypdf", "pypdf"),
        ("requests", "requests"),
    ]:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[FAIL] Missing Python packages: {', '.join(missing)}")
        print("       Run: pip install -r requirements.txt")
        return False
    print("[OK]   All required Python packages are installed.")
    return True


def check_service_account(path):
    sa_path = Path(path)
    if not sa_path.is_file():
        print(f"[FAIL] Service account file not found: {sa_path.resolve()}")
        print("       Download your Google Cloud service account JSON key and save it there.")
        return None
    try:
        data = json.loads(sa_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[FAIL] Could not parse {sa_path}: {e}")
        return None

    required_keys = ("client_email", "private_key", "token_uri")
    missing_keys = [k for k in required_keys if not data.get(k)]
    if missing_keys:
        print(f"[FAIL] {sa_path} is missing expected service account fields: {', '.join(missing_keys)}")
        return None

    print(f"[OK]   Service account loaded: {data['client_email']}")
    print(f"       Project ID: {data.get('project_id', 'unknown')}")
    return data


def _mask(key):
    return f"{key[:7]}...{key[-4:]}" if len(key) > 12 else "***"


def check_env_vars(folder_override=None, provider_override=None):
    load_env()
    raw_folder = folder_override or os.environ.get("DRIVE_FOLDER_ID", "")
    folder_id = normalize_folder_id(raw_folder)

    ok = True
    if not folder_id or folder_id in PLACEHOLDER_VALUES:
        print("[FAIL] DRIVE_FOLDER_ID is not set (or still uses the placeholder).")
        ok = False
    else:
        print(f"[OK]   DRIVE_FOLDER_ID = {folder_id}")

    provider = resolve_provider(provider_override)
    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        model = os.environ.get("GEMINI_MODEL", GEMINI_MODEL)
        print(f"[OK]   Active provider = gemini ({_mask(key)}), MODEL = {model}")
    elif provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        model = os.environ.get("OPENAI_MODEL", OPENAI_MODEL)
        print(f"[OK]   Active provider = openai ({_mask(key)}), MODEL = {model}")
    elif provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        model = os.environ.get("ANTHROPIC_MODEL", MODEL)
        print(f"[OK]   Active provider = anthropic ({_mask(key)}), MODEL = {model}")
    else:
        print("[INFO] Active provider = local (offline keyword + PDF/DOCX text search, no API key needed).")
        print("       Tip: For free AI extraction, add GEMINI_API_KEY from https://aistudio.google.com/apikey")

    return folder_id if ok else None


def check_drive_access(service_account_path, folder_id, client_email, read_sample=False):
    from googleapiclient.errors import HttpError

    try:
        drive = drive_client(service_account_path)
    except Exception as e:
        print(f"[FAIL] Could not initialize Google Drive client: {e}")
        return False

    try:
        meta = drive.files().get(
            fileId=folder_id,
            fields="id,name,mimeType,driveId",
            supportsAllDrives=True,
        ).execute()
    except HttpError as e:
        status = getattr(e.resp, "status", None)
        print(f"[FAIL] Cannot access Drive folder '{folder_id}' (HTTP {status}): {e}")
        if status == 404:
            print(f"       Either the folder ID is wrong OR it is not shared with {client_email}.")
        elif status == 403:
            print("       Ensure Google Drive API is enabled in Google Cloud and the folder is shared")
            print(f"       with {client_email} (Viewer role).")
        return False

    if meta.get("mimeType") != "application/vnd.google-apps.folder":
        print(f"[WARN] Target '{meta.get('name')}' has mimeType '{meta.get('mimeType')}', not a folder.")
    else:
        print(f"[OK]   Connected to Drive folder: '{meta.get('name')}' (id: {meta.get('id')})")

    all_files, token = [], None
    while True:
        resp = drive.files().list(
            q=f"'{folder_id}' in parents and trashed=false",
            fields="nextPageToken, files(id,name,mimeType,size,modifiedTime,webViewLink)",
            pageToken=token,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        all_files.extend(resp.get("files", []))
        token = resp.get("nextPageToken")
        if not token:
            break

    supported = [f for f in all_files if f.get("mimeType") in SUPPORTED_MIME_TYPES]
    ignored = [f for f in all_files if f.get("mimeType") not in SUPPORTED_MIME_TYPES]

    print(f"[OK]   Total items in folder: {len(all_files)} | Supported resumes: {len(supported)} | Ignored: {len(ignored)}")
    for f in supported:
        size_str = f" | {f['size']} bytes" if "size" in f else ""
        print(f"       + {f['name']} ({f['mimeType']}{size_str})")
    for f in ignored:
        print(f"       - [ignored] {f['name']} ({f['mimeType']})")

    if read_sample:
        if not supported:
            print("[WARN] No supported resumes found to sample-read.")
        else:
            sample = supported[0]
            print(f"[INFO] Reading sample file: {sample['name']} ...")
            block = read_resume(drive, sample)
            if block["type"] == "document":
                b64_len = len(block["source"]["data"])
                print(f"[OK]   Read PDF sample successfully (base64 length: {b64_len} chars).")
            else:
                preview = block["text"][:160].replace("\n", " ")
                print(f"[OK]   Read text sample successfully ({len(block['text'])} chars): {preview!r}")

    return True


def check_llm(provider_override=None):
    provider = resolve_provider(provider_override)
    if provider == "local":
        print("[OK]   Local mode requires no external LLM API call.")
        return True
    try:
        res = ask_json('Reply with JSON only: {"status": "ok"}', provider=provider)
        if res.get("status") == "ok":
            print(f"[OK]   LLM API responded via '{provider}'.")
            return True
        print(f"[WARN] LLM API ({provider}) returned unexpected JSON: {res}")
        return False
    except Exception as e:
        print(f"[FAIL] LLM API ({provider}) call failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Verify Google Drive and LLM setup.")
    parser.add_argument("--folder-id", help="Google Drive folder ID or URL (overrides DRIVE_FOLDER_ID).")
    parser.add_argument("--service-account", help="Path to service_account.json.")
    parser.add_argument("--provider", choices=["auto", "gemini", "anthropic", "openai", "local"], default=None)
    parser.add_argument("--read-sample", action="store_true", help="Download and parse the first resume in Drive.")
    parser.add_argument("--test-llm", action="store_true", help="Send a minimal test prompt to the active LLM.")
    args = parser.parse_args()

    if not check_dependencies():
        sys.exit(1)

    sa_path = args.service_account or os.environ.get("SERVICE_ACCOUNT_FILE", "service_account.json")
    sa_data = check_service_account(sa_path)
    folder_id = check_env_vars(args.folder_id, args.provider)

    if not sa_data or not folder_id:
        sys.exit(1)

    drive_ok = check_drive_access(
        sa_path,
        folder_id,
        sa_data["client_email"],
        read_sample=args.read_sample,
    )
    if not drive_ok:
        sys.exit(1)

    if args.test_llm and not check_llm(args.provider):
        sys.exit(1)

    print("\nAll requested checks passed.")


if __name__ == "__main__":
    main()
