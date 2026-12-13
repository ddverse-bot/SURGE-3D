
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

CREDENTIALS_FILE = ROOT / "credentials.json"
TOKEN_FILE = ROOT / "token.json"

SCOPES = ["https://www.googleapis.com/auth/drive.file"]

DRIVE_ROOT_NAME = "SURGE-3D-Checkpoints"

SOURCES = [
    ("SURGE-3D", ROOT / "checkpoints"),
    ("Ablations", ROOT / "ablation"),
    ("Loss-Baselines", Path.home() / "Downloads" / "chkpts"),
]

CHUNK_SIZE = 8 * 1024 * 1024


# ==================================================
# AUTHENTICATION
# ==================================================

def authenticate():
    creds = None

    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(
            str(TOKEN_FILE), SCOPES
        )

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )
            creds = flow.run_local_server(port=0)

        TOKEN_FILE.write_text(creds.to_json())

    return build("drive", "v3", credentials=creds)


# ==================================================
# DRIVE FOLDER MANAGEMENT
# ==================================================

def escape_query(value):
    return value.replace("\\", "\\\\").replace("'", "\\'")


def find_item(service, name, parent_id, mime_type=None):
    safe_name = escape_query(name)

    query = (
        f"name = '{safe_name}' "
        f"and '{parent_id}' in parents "
        f"and trashed = false"
    )

    if mime_type:
        query += f" and mimeType = '{mime_type}'"

    response = service.files().list(
        q=query,
        spaces="drive",
        fields="files(id,name,mimeType)",
        pageSize=100,
    ).execute()

    items = response.get("files", [])

    return items[0]["id"] if items else None


def get_or_create_folder(service, name, parent_id):
    folder_type = "application/vnd.google-apps.folder"

    folder_id = find_item(
        service, name, parent_id, folder_type
    )

    if folder_id:
        return folder_id

    folder = service.files().create(
        body={
            "name": name,
            "mimeType": folder_type,
            "parents": [parent_id],
        },
        fields="id",
    ).execute()

    print(f"Created folder: {name}")

    return folder["id"]


# ==================================================
# FILE UPLOAD
# ==================================================

def upload_file(service, local_path, parent_id):
    filename = local_path.name

    existing_id = find_item(
        service, filename, parent_id
    )

    media = MediaFileUpload(
        str(local_path),
        mimetype="application/octet-stream",
        chunksize=CHUNK_SIZE,
        resumable=True,
    )

    if existing_id:
        request = service.files().update(
            fileId=existing_id,
            media_body=media,
            fields="id,name",
        )
        action = "Updated"
    else:
        request = service.files().create(
            body={
                "name": filename,
                "parents": [parent_id],
            },
            media_body=media,
            fields="id,name",
        )
        action = "Uploaded"

    response = None

    while response is None:
        status, response = request.next_chunk()

        if status:
            print(
                f"  {filename}: "
                f"{int(status.progress() * 100)}%"
            )

    print(f"{action}: {filename}")


# ==================================================
# MAIN
# ==================================================

def main():

    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"Credentials not found: {CREDENTIALS_FILE}"
        )

    service = authenticate()

    drive_root = get_or_create_folder(
        service, DRIVE_ROOT_NAME, "root"
    )

    upload_jobs = []

    for drive_folder, local_root in SOURCES:

        if not local_root.exists():
            print(f"Skipping missing folder: {local_root}")
            continue

        for path in local_root.rglob("*"):

            if path.is_file() and path.suffix.lower() == ".pt":
                relative = path.relative_to(local_root)

                upload_jobs.append(
                    (drive_folder, relative, path)
                )

    total = len(upload_jobs)

    if total == 0:
        print("No checkpoint files found.")
        return

    total_size = sum(
        path.stat().st_size
        for _, _, path in upload_jobs
    )

    print("\n================================")
    print("SURGE-3D CHECKPOINT UPLOAD")
    print("================================")
    print(f"Files found: {total}")
    print(f"Total size: {total_size / (1024**3):.2f} GB")

    answer = input(
        "\nUpload these files to Google Drive? (yes/no): "
    )

    if answer.strip().lower() != "yes":
        print("Upload cancelled.")
        return

    uploaded = 0

    for index, (drive_folder, relative, path) in enumerate(
        upload_jobs, start=1
    ):

        print(f"\n[{index}/{total}] {path}")

        parent_id = get_or_create_folder(
            service, drive_folder, drive_root
        )

        for folder in relative.parts[:-1]:
            parent_id = get_or_create_folder(
                service, folder, parent_id
            )

        upload_file(service, path, parent_id)
        uploaded += 1

    print("\n================================")
    print(f"UPLOAD COMPLETE: {uploaded}/{total}")
    print("================================")


if __name__ == "__main__":
    main()

