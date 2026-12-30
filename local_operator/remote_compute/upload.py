"""Runner workspace file upload endpoint (cross-lane contract v1 §5.1, addendum §3).

Writes only inside ``<workspace>/uploads/`` (default ``/workspace/uploads`` under
``LOP_CLOUD_WORKSPACE``). Mounted on the runner's in-VM ``mobile/daemon`` behind
``Gateway`` and daemon ``gate`` auth, so tokens/cookies never reach the response.
Writes files in place (no rename/unlink/rmtree anywhere near session state).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.requests import Request
from starlette.responses import JSONResponse

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# 25 MiB of raw bytes is ~33.4 MiB of base64; 36 MiB admits that JSON body whole.
MAX_UPLOAD_BODY_BYTES = 36 * 1024 * 1024
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class UploadValidationError(ValueError):
    def __init__(self, message: str, *, code: str = "invalid_request", status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"code": code, "error": {"code": code, "message": message}},
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


def sanitize_upload_rel(path: str | None, filename: str | None = None) -> str:
    """Return normalized ``uploads/...`` relative path or raise ``UploadValidationError``."""
    raw = (path or "").strip()
    if not raw and filename:
        raw = str(filename).replace("\\", "/").rsplit("/", 1)[-1].strip()
    if (
        not raw
        or raw.startswith(("/", "\\"))
        or "\\" in raw
        or "\x00" in raw
        or _DRIVE_RE.match(raw)
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
    ):
        raise UploadValidationError("Invalid file path.")
    parts = raw.split("/")
    if parts[0] == "uploads":
        rel_parts = parts[1:]
    else:
        rel_parts = parts
    if (
        not rel_parts
        or len(rel_parts) > 4
        or any(seg in ("", ".", "..") for seg in rel_parts)
        or len(rel_parts[-1]) > 200
    ):
        raise UploadValidationError("Invalid file path.")
    return "uploads/" + "/".join(rel_parts)


def resolve_upload_target(
    workspace_root: Path | str, path: str | None, filename: str | None = None
) -> tuple[Path, str]:
    """Resolve a safe destination file strictly under ``uploads/`` inside workspace."""
    ws = Path(workspace_root).resolve()
    uploads_dir = ws / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True, mode=0o755)
    uploads_root = uploads_dir.resolve()
    if not uploads_root.is_relative_to(ws):
        raise UploadValidationError("Invalid file path.")
    rel = sanitize_upload_rel(path, filename)
    candidate = ws / rel
    if candidate.is_symlink():
        raise UploadValidationError("Invalid file path.")
    parent_real = candidate.parent.resolve()
    if not parent_real.is_relative_to(uploads_root):
        raise UploadValidationError("Invalid file path.")
    dest = parent_real / candidate.name
    if dest == uploads_root or not dest.is_relative_to(uploads_root):
        raise UploadValidationError("Invalid file path.")
    return dest, dest.relative_to(ws).as_posix()


def _decode_json_body(raw_body: bytes) -> tuple[bytes, str | None, None]:
    if len(raw_body) > MAX_UPLOAD_BODY_BYTES:
        raise UploadValidationError("File exceeds 25 MB limit.", code="file_too_large", status=413)
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise UploadValidationError("Invalid upload body.") from None
    if not isinstance(body, dict):
        raise UploadValidationError("Invalid upload body.")
    b64 = body.get("content_base64", body.get("contentBase64"))
    path = body.get("path") if isinstance(body.get("path"), str) else None
    if b64 is None or not isinstance(b64, str):
        raise UploadValidationError("content_base64 is required.")
    if len(b64) > (MAX_UPLOAD_BYTES * 4 // 3) + 16:
        raise UploadValidationError("File exceeds 25 MB limit.", code="file_too_large", status=413)
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise UploadValidationError("content_base64 is not valid base64.") from None
    return raw, path, None


async def read_upload_payload(
    request: Request,
) -> tuple[bytes, str | None, str | None]:
    """Extract ``(raw_bytes, path, filename)`` from JSON or multipart form."""
    ctype = request.headers.get("content-type", "").lower()
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        try:
            upload: Any = form.get("file")
            if not isinstance(upload, StarletteUploadFile):
                for val in form.values():
                    if isinstance(val, StarletteUploadFile):
                        upload = val
                        break
            if not isinstance(upload, StarletteUploadFile):
                raise UploadValidationError("A file part is required.")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise UploadValidationError(
                        "File exceeds 25 MB limit.", code="file_too_large", status=413
                    )
                chunks.append(chunk)
            raw = b"".join(chunks)
            form_path = form.get("path")
            path = form_path if isinstance(form_path, str) else None
            filename = upload.filename if isinstance(upload.filename, str) else None
            return raw, path, filename
        finally:
            for val in form.values():
                if isinstance(val, StarletteUploadFile):
                    try:
                        await val.close()
                    except Exception:
                        pass
    raw_body = await request.body()
    raw, path, filename = _decode_json_body(raw_body)
    return raw, path, filename


async def api_cloud_workspace_upload(request: Request) -> JSONResponse:
    """``POST /api/cloud-workspace/upload`` → ``{ok, path, size, sha256}`` (bare dict)."""
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > MAX_UPLOAD_BODY_BYTES:
                return _err(413, "file_too_large", "File exceeds 25 MB limit.")
        except ValueError:
            return _err(400, "invalid_request", "Invalid Content-Length.")
    try:
        raw, path, filename = await read_upload_payload(request)
    except UploadValidationError as exc:
        return _err(exc.status, exc.code, str(exc))
    except Exception:
        return _err(400, "invalid_request", "Invalid upload body.")

    if len(raw) > MAX_UPLOAD_BYTES:
        return _err(413, "file_too_large", "File exceeds 25 MB limit.")
    workspace_root = Path(os.environ.get("LOP_CLOUD_WORKSPACE") or "/workspace")
    try:
        dest, rel_posix = resolve_upload_target(workspace_root, path, filename)
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
        # Re-resolve parent after mkdir in case a concurrent symlink was planted.
        uploads_root = (Path(workspace_root).resolve() / "uploads").resolve()
        if not dest.parent.resolve().is_relative_to(uploads_root) or dest.is_symlink():
            return _err(400, "invalid_request", "Invalid file path.")
        with open(dest, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(dest, 0o644)
        except OSError:
            pass
    except UploadValidationError as exc:
        return _err(exc.status, exc.code, str(exc))
    except OSError:
        return _err(400, "invalid_request", "Could not store uploaded file.")

    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "path": rel_posix,
            "size": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


__all__ = [
    "MAX_UPLOAD_BYTES",
    "MAX_UPLOAD_BODY_BYTES",
    "UploadValidationError",
    "api_cloud_workspace_upload",
    "resolve_upload_target",
    "sanitize_upload_rel",
]
