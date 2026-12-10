"""Plugin marketplace registry, sync engine, and multi-format manifest parsers.

Manages ``~/.local-operator/marketplaces.json`` (atomic write, mode ``0600``):
- Built-in ``"local-operator-curated"`` source backed by packaged
  ``catalog_data.json`` (cannot be removed).
- Future-ready ``"radient-hub"`` source type (placeholder hook returning no
  entries until the remote marketplace endpoint ships).
- User-addable sources:
  - ``"folder"``: local directory containing a marketplace manifest
  - ``"git"``: shallow clone under ``~/.local-operator/marketplaces/<id>/``
    with ``GIT_TERMINAL_PROMPT=0``, ``GIT_ASKPASS=/bin/false``, and strict
    path-traversal containment
  - ``"url"``: HTTPS JSON manifest capped at 2 MiB (``MAX_MANIFEST_BYTES``)

Supports three marketplace manifest formats:
1. Local Operator ``marketplace.json``
2. OpenAI ``.agents/plugins/marketplace.json``
3. Claude Code ``.claude-plugin/marketplace.json``

All external marketplace manifests are parsed with ``release_owned=False`` so
untrusted sources can never inject prompt routing hints or forge release-owned
verification tiers.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from local_operator.atomic_files import atomic_write_text
from local_operator.paths import config_dir
from local_operator.plugins.catalog import load_curated_catalog
from local_operator.plugins.manifest import (
    PluginManifest,
    PluginManifestError,
    load_plugin_manifest_from_dir,
    normalize_category,
    normalize_plugin_id,
    parse_plugin_manifest,
)

logger = logging.getLogger(__name__)

CURATED_MARKETPLACE_ID = "local-operator-curated"
RADIENT_HUB_MARKETPLACE_ID = "radient-hub"
MAX_MANIFEST_BYTES = 2 * 1024 * 1024  # 2 MiB cap for remote HTTPS manifests
MARKETPLACE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_SAFE_GIT_SCHEMES = frozenset({"https", "ssh", "git", "file"})
_SCP_GIT_RE = re.compile(r"^[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+:[A-Za-z0-9._/-]+$")

MarketplaceKind = Literal["curated", "radient-hub", "folder", "git", "url"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MarketplaceError(ValueError):
    """Raised when a marketplace cannot be added, synced, parsed, or removed."""

    def __init__(self, message: str, code: str = "marketplace_error") -> None:
        super().__init__(message)
        self.code = code


class MarketplaceEntry(BaseModel):
    """One configured plugin marketplace source."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    name: str
    kind: MarketplaceKind
    location: str = ""
    ref: str | None = None
    enabled: bool = True
    builtin: bool = False
    added_at: str = Field(default_factory=_utc_now_iso)
    last_synced_at: str | None = None
    last_error: str | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not MARKETPLACE_ID_RE.fullmatch(cleaned):
            raise ValueError(f"invalid marketplace id {value!r}")
        return cleaned


class MarketplacesDocument(BaseModel):
    """Root JSON schema persisted at ``~/.local-operator/marketplaces.json``."""

    model_config = ConfigDict(extra="ignore")

    schema_version: int = 1
    marketplaces: dict[str, MarketplaceEntry] = Field(default_factory=dict)


class MarketplacePluginRef(BaseModel):
    """A plugin offered by a marketplace, along with its local path if cloned/local."""

    model_config = ConfigDict(extra="ignore")

    marketplace_id: str
    manifest: PluginManifest
    local_path: str | None = None
    source_url: str | None = None


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        resolved_root = root.expanduser().resolve()
        resolved_candidate = candidate.expanduser().resolve()
    except OSError:
        return False
    return resolved_candidate == resolved_root or resolved_candidate.is_relative_to(resolved_root)


def _validate_git_source(location: str, ref: str | None = None) -> None:
    loc = location.strip()
    if not loc or loc.startswith("-"):
        raise MarketplaceError(f"invalid git repository URL {location!r}", code="invalid_url")
    if loc.lower().startswith("ext::"):
        raise MarketplaceError("git ext:: helper URLs are forbidden", code="invalid_url")
    if ref is not None:
        cleaned_ref = ref.strip()
        if (
            cleaned_ref.startswith("-")
            or ".." in cleaned_ref
            or not _GIT_REF_RE.fullmatch(cleaned_ref)
        ):
            raise MarketplaceError(f"invalid git ref {ref!r}", code="invalid_ref")

    # Allow standard https/ssh/git/file URLs, SCP-style git@host:org/repo, or
    # local bare/working repository directories (used in offline/test setups).
    if _SCP_GIT_RE.fullmatch(loc):
        return
    parsed = urlsplit(loc)
    if parsed.scheme:
        if parsed.scheme.lower() not in _SAFE_GIT_SCHEMES:
            raise MarketplaceError(
                f"unsupported git URL scheme {parsed.scheme!r}",
                code="invalid_url",
            )
        if parsed.scheme.lower() in ("https", "ssh", "git") and not parsed.hostname:
            raise MarketplaceError(f"git URL missing hostname: {loc!r}", code="invalid_url")
        return
    local_repo = Path(loc).expanduser()
    if not local_repo.exists():
        raise MarketplaceError(
            f"git source must be a valid URL or existing local git repo: {loc!r}",
            code="invalid_url",
        )


def _validate_https_url(url: str) -> None:
    parsed = urlsplit(url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        raise MarketplaceError(
            f"marketplace URL must use https:// with a hostname: {url!r}",
            code="invalid_url",
        )


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = "/bin/false"
    # Prevent git from reading global credential helpers or prompting on stdin.
    env.setdefault("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
    return env


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise MarketplaceError(f"cannot read marketplace manifest {path}: {exc}") from exc
    if len(data) > MAX_MANIFEST_BYTES:
        raise MarketplaceError(
            f"marketplace manifest {path} exceeds {MAX_MANIFEST_BYTES} byte limit",
            code="manifest_too_large",
        )
    try:
        loaded = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise MarketplaceError(f"invalid JSON in {path}: {exc}", code="invalid_manifest") from exc
    if not isinstance(loaded, dict):
        raise MarketplaceError(
            f"marketplace manifest {path} must be a JSON object", code="invalid_manifest"
        )
    return loaded


def _resolve_contained_plugin_dir(root: Path, rel_path: str) -> Path | None:
    """Resolve a plugin directory path strictly inside ``root``."""
    raw = rel_path.strip()
    if not raw or Path(raw).is_absolute():
        return None
    candidate = root / raw
    if not _is_within_root(candidate, root):
        return None
    resolved = candidate.resolve()
    if not resolved.is_dir():
        return None
    return resolved


def parse_marketplace_manifest(
    doc: Mapping[str, Any],
    *,
    marketplace_id: str,
    root_dir: Path | None = None,
    source_url: str | None = None,
) -> list[MarketplacePluginRef]:
    """Parse Local Operator, OpenAI, or Claude Code marketplace manifests.

    Enforces ``release_owned=False`` on every parsed plugin and verifies every
    local relative path resolves strictly inside ``root_dir``.
    """
    raw_plugins = doc.get("plugins")
    if not isinstance(raw_plugins, list):
        raise MarketplaceError(
            "marketplace manifest missing 'plugins' list", code="invalid_manifest"
        )

    refs: list[MarketplacePluginRef] = []
    seen_ids: set[str] = set()
    untrusted_ver: Literal["local", "community"] = (
        "local" if root_dir is not None and not source_url else "community"
    )

    for item in raw_plugins:
        if not isinstance(item, Mapping):
            continue

        # Shape 1: Local Operator full inline manifest (has 'kind' or 'mcp' or 'builtin').
        if any(k in item for k in ("kind", "mcp", "builtin", "schema_version")):
            rel_path = item.get("path")
            if isinstance(rel_path, str) and root_dir is not None:
                pdir = _resolve_contained_plugin_dir(root_dir, rel_path)
                if pdir is None:
                    logger.debug(
                        "Skipping out-of-bounds plugin path %r in %s", rel_path, marketplace_id
                    )
                    continue
                try:
                    manifest = load_plugin_manifest_from_dir(
                        pdir,
                        release_owned=False,
                        untrusted_verification=untrusted_ver,
                    )
                except PluginManifestError:
                    continue
                if manifest.id not in seen_ids:
                    seen_ids.add(manifest.id)
                    refs.append(
                        MarketplacePluginRef(
                            marketplace_id=marketplace_id,
                            manifest=manifest,
                            local_path=str(pdir),
                            source_url=source_url,
                        )
                    )
                continue

            try:
                manifest = parse_plugin_manifest(
                    item,
                    release_owned=False,
                    untrusted_verification=untrusted_ver,
                )
            except Exception:  # noqa: BLE001
                logger.debug(
                    "Skipping invalid inline plugin entry in %s", marketplace_id, exc_info=True
                )
                continue
            if manifest.id not in seen_ids:
                seen_ids.add(manifest.id)
                refs.append(
                    MarketplacePluginRef(
                        marketplace_id=marketplace_id,
                        manifest=manifest,
                        source_url=source_url,
                    )
                )
            continue

        # Shape 2: Local Operator path pointer {"id": "...", "path": "./plugins/foo"}
        if isinstance(item.get("path"), str) and root_dir is not None:
            pdir = _resolve_contained_plugin_dir(root_dir, item["path"])
            if pdir is None:
                logger.debug(
                    "Skipping out-of-bounds plugin path %r in %s", item["path"], marketplace_id
                )
                continue
            try:
                manifest = load_plugin_manifest_from_dir(
                    pdir,
                    release_owned=False,
                    untrusted_verification=untrusted_ver,
                )
            except PluginManifestError:
                continue
            if manifest.id not in seen_ids:
                seen_ids.add(manifest.id)
                refs.append(
                    MarketplacePluginRef(
                        marketplace_id=marketplace_id,
                        manifest=manifest,
                        local_path=str(pdir),
                        source_url=source_url,
                    )
                )
            continue

        # Shape 3 & 4: OpenAI (.agents/plugins/marketplace.json) and Claude Code
        # (.claude-plugin/marketplace.json) entries carrying ``name`` + ``source``.
        raw_source = item.get("source")
        local_rel: str | None = None
        remote_src_url: str | None = None
        if isinstance(raw_source, str):
            if raw_source.startswith(("https://", "http://")):
                remote_src_url = raw_source
            else:
                local_rel = raw_source
        elif isinstance(raw_source, Mapping):
            src_kind = str(raw_source.get("source") or "").strip().lower()
            if src_kind == "local" and isinstance(raw_source.get("path"), str):
                local_rel = raw_source["path"]
            elif src_kind in ("github", "git", "url"):
                if isinstance(raw_source.get("url"), str):
                    remote_src_url = raw_source["url"]
                elif isinstance(raw_source.get("repo"), str):
                    remote_src_url = f"https://github.com/{raw_source['repo'].lstrip('/')}"

        if local_rel is not None and root_dir is not None:
            pdir = _resolve_contained_plugin_dir(root_dir, local_rel)
            if pdir is None:
                logger.debug(
                    "Skipping out-of-bounds plugin source %r in %s", local_rel, marketplace_id
                )
                continue
            try:
                manifest = load_plugin_manifest_from_dir(
                    pdir,
                    release_owned=False,
                    untrusted_verification=untrusted_ver,
                )
            except PluginManifestError:
                continue
            if item.get("category") and manifest.category == "productivity":
                manifest = manifest.model_copy(
                    update={"category": normalize_category(item["category"])}
                )
            if manifest.id not in seen_ids:
                seen_ids.add(manifest.id)
                refs.append(
                    MarketplacePluginRef(
                        marketplace_id=marketplace_id,
                        manifest=manifest,
                        local_path=str(pdir),
                        source_url=source_url,
                    )
                )
            continue

        # Fallback metadata-only entry (e.g. remote GitHub plugin reference in Claude marketplace)
        raw_name = item.get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            try:
                pid = normalize_plugin_id(raw_name)
                manifest = parse_plugin_manifest(
                    {
                        "id": pid,
                        "name": raw_name.strip(),
                        "tagline": str(item.get("description") or "")[:140],
                        "description": str(item.get("description") or ""),
                        "version": str(item.get("version") or "1.0.0"),
                        "category": normalize_category(item.get("category")),
                        "homepage": remote_src_url,
                        "kind": "bundle",
                        "auth_mode": "keyless",
                        "verified": untrusted_ver,
                        "source_format": "claude-code" if "owner" in doc else "openai",
                    },
                    release_owned=False,
                    untrusted_verification=untrusted_ver,
                )
            except Exception:  # noqa: BLE001
                continue
            if manifest.id not in seen_ids:
                seen_ids.add(manifest.id)
                refs.append(
                    MarketplacePluginRef(
                        marketplace_id=marketplace_id,
                        manifest=manifest,
                        source_url=remote_src_url or source_url,
                    )
                )

    return refs


def load_marketplace_directory(
    root_dir: Path,
    *,
    marketplace_id: str,
    source_url: str | None = None,
) -> list[MarketplacePluginRef]:
    """Load plugins from a local or cloned marketplace directory.

    Checks manifest locations in priority order:
    1. ``marketplace.json`` (Local Operator format)
    2. ``.agents/plugins/marketplace.json`` (OpenAI format)
    3. ``.claude-plugin/marketplace.json`` (Claude Code format)
    If no marketplace manifest exists, falls back to scanning direct child
    plugin folders inside ``root_dir`` with symlink-safe containment.
    """
    resolved_root = root_dir.expanduser().resolve()
    if not resolved_root.is_dir():
        raise MarketplaceError(
            f"marketplace directory does not exist: {root_dir}", code="not_found"
        )

    manifest_candidates = (
        resolved_root / "marketplace.json",
        resolved_root / ".agents" / "plugins" / "marketplace.json",
        resolved_root / ".claude-plugin" / "marketplace.json",
    )
    for manifest_path in manifest_candidates:
        if manifest_path.is_file() and _is_within_root(manifest_path, resolved_root):
            doc = _read_json_file(manifest_path)
            return parse_marketplace_manifest(
                doc,
                marketplace_id=marketplace_id,
                root_dir=resolved_root,
                source_url=source_url,
            )

    # Fallback: folder of plugin directories directly under root_dir.
    refs: list[MarketplacePluginRef] = []
    seen_ids: set[str] = set()
    for child in sorted(resolved_root.iterdir(), key=lambda p: p.name.casefold()):
        if child.name.startswith(".") or not _is_within_root(child, resolved_root):
            continue
        resolved_child = child.resolve()
        if not resolved_child.is_dir():
            continue
        try:
            manifest = load_plugin_manifest_from_dir(
                resolved_child,
                release_owned=False,
                untrusted_verification="local" if not source_url else "community",
            )
        except PluginManifestError:
            continue
        if manifest.id not in seen_ids:
            seen_ids.add(manifest.id)
            refs.append(
                MarketplacePluginRef(
                    marketplace_id=marketplace_id,
                    manifest=manifest,
                    local_path=str(resolved_child),
                    source_url=source_url,
                )
            )
    return refs


class MarketplaceStore:
    """Manage configured plugin marketplaces in ``~/.local-operator/marketplaces.json``."""

    def __init__(self, config_root: Path | None = None) -> None:
        self._config_root = config_root

    @property
    def config_root(self) -> Path:
        return (self._config_root if self._config_root is not None else config_dir()).expanduser()

    @property
    def store_path(self) -> Path:
        return self.config_root / "marketplaces.json"

    @property
    def marketplaces_dir(self) -> Path:
        return self.config_root / "marketplaces"

    def _curated_entry(self) -> MarketplaceEntry:
        return MarketplaceEntry(
            id=CURATED_MARKETPLACE_ID,
            name="Local Operator Curated",
            kind="curated",
            location="builtin://catalog_data.json",
            enabled=True,
            builtin=True,
        )

    def load_document(self) -> MarketplacesDocument:
        path = self.store_path
        if not path.is_file():
            return MarketplacesDocument()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            logger.debug("Unreadable marketplaces.json at %s; using defaults", path, exc_info=True)
            return MarketplacesDocument()
        if not isinstance(raw, dict):
            return MarketplacesDocument()
        try:
            return MarketplacesDocument.model_validate(raw)
        except Exception:  # noqa: BLE001
            return MarketplacesDocument()

    def save_document(self, doc: MarketplacesDocument) -> Path:
        path = self.store_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(doc.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
        try:
            atomic_write_text(path, payload, mode=0o600)
        except OSError as exc:
            raise MarketplaceError(f"could not write {path}: {exc}", code="write_failed") from exc
        return path

    def list_marketplaces(self) -> list[MarketplaceEntry]:
        """Return built-in curated source first, followed by user-configured sources."""
        doc = self.load_document()
        entries = [self._curated_entry()]
        for mid, entry in sorted(doc.marketplaces.items()):
            if mid == CURATED_MARKETPLACE_ID:
                continue
            entries.append(entry)
        return entries

    def get_marketplace(self, marketplace_id: str) -> MarketplaceEntry | None:
        key = marketplace_id.strip().lower()
        if key == CURATED_MARKETPLACE_ID:
            return self._curated_entry()
        return self.load_document().marketplaces.get(key)

    def add_marketplace(
        self,
        marketplace_id: str,
        *,
        name: str,
        kind: Literal["folder", "git", "url", "radient-hub"],
        location: str = "",
        ref: str | None = None,
    ) -> MarketplaceEntry:
        """Register a new external marketplace source in ``marketplaces.json``."""
        cleaned_id = marketplace_id.strip().lower()
        if not MARKETPLACE_ID_RE.fullmatch(cleaned_id):
            raise MarketplaceError(f"invalid marketplace id {marketplace_id!r}", code="invalid_id")
        if cleaned_id == CURATED_MARKETPLACE_ID:
            raise MarketplaceError(
                f"marketplace id {CURATED_MARKETPLACE_ID!r} is reserved",
                code="reserved_id",
            )

        loc = location.strip()
        if kind == "folder":
            folder = Path(loc).expanduser().resolve()
            if not folder.is_dir():
                raise MarketplaceError(
                    f"folder marketplace does not exist: {loc!r}", code="not_found"
                )
            loc = str(folder)
        elif kind == "git":
            _validate_git_source(loc, ref=ref)
        elif kind == "url":
            _validate_https_url(loc)
        elif kind == "radient-hub":
            # Future-ready hook for the Radient public/org plugin hub.
            if loc:
                _validate_https_url(loc)
        else:
            raise MarketplaceError(f"unsupported marketplace kind {kind!r}", code="invalid_kind")

        doc = self.load_document()
        if cleaned_id in doc.marketplaces:
            raise MarketplaceError(
                f"marketplace {cleaned_id!r} already exists",
                code="already_exists",
            )
        entry = MarketplaceEntry(
            id=cleaned_id,
            name=name.strip() or cleaned_id,
            kind=kind,
            location=loc,
            ref=ref.strip() if isinstance(ref, str) and ref.strip() else None,
            enabled=True,
            builtin=False,
        )
        doc.marketplaces[cleaned_id] = entry
        self.save_document(doc)
        return entry

    def _git_clone_dir(self, marketplace_id: str) -> Path:
        if not MARKETPLACE_ID_RE.fullmatch(marketplace_id):
            raise MarketplaceError(f"invalid marketplace id {marketplace_id!r}", code="invalid_id")
        base = self.marketplaces_dir
        target = base / marketplace_id
        # Ensure target is a direct child under marketplaces/ (never traversal).
        if target.parent != base:
            raise MarketplaceError("marketplace clone path escaped root", code="invalid_id")
        return target

    def _sync_git_marketplace(self, entry: MarketplaceEntry) -> Path:
        _validate_git_source(entry.location, ref=entry.ref)
        clone_dir = self._git_clone_dir(entry.id)
        if clone_dir.is_symlink():
            raise MarketplaceError(
                f"marketplace clone path must not be a symlink: {clone_dir}",
                code="invalid_path",
            )
        clone_dir.parent.mkdir(parents=True, exist_ok=True)
        env = _git_env()

        if (clone_dir / ".git").exists():
            fetch_cmd = [
                "git",
                "-c",
                "core.symlinks=false",
                "-c",
                "protocol.ext.allow=never",
                "-C",
                str(clone_dir),
                "fetch",
                "--depth",
                "1",
                "origin",
            ]
            if entry.ref:
                fetch_cmd.append(entry.ref)
            try:
                proc = subprocess.run(
                    fetch_cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise MarketplaceError(
                    f"git fetch failed for {entry.id!r}: {exc}", code="sync_failed"
                ) from exc
            if proc.returncode != 0:
                detail = proc.stderr.strip() or proc.stdout.strip()
                raise MarketplaceError(
                    f"git fetch failed for {entry.id!r}: {detail}",
                    code="sync_failed",
                )
            try:
                reset_proc = subprocess.run(
                    [
                        "git",
                        "-c",
                        "core.symlinks=false",
                        "-C",
                        str(clone_dir),
                        "reset",
                        "--hard",
                        "FETCH_HEAD",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise MarketplaceError(
                    f"git reset failed for {entry.id!r}: {exc}", code="sync_failed"
                ) from exc
            if reset_proc.returncode != 0:
                raise MarketplaceError(
                    f"git reset failed for {entry.id!r}: {reset_proc.stderr.strip()}",
                    code="sync_failed",
                )
            return clone_dir

        clone_cmd = [
            "git",
            "-c",
            "core.symlinks=false",
            "-c",
            "protocol.ext.allow=never",
            "clone",
            "--depth",
            "1",
            "--single-branch",
        ]
        if entry.ref:
            clone_cmd.extend(["--branch", entry.ref])
        clone_cmd.extend(["--", entry.location, str(clone_dir)])
        try:
            proc = subprocess.run(
                clone_cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise MarketplaceError(
                f"git clone failed for {entry.id!r}: {exc}", code="sync_failed"
            ) from exc
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip()
            raise MarketplaceError(
                f"git clone failed for {entry.id!r}: {detail}",
                code="sync_failed",
            )
        return clone_dir

    def _fetch_url_manifest(
        self, entry: MarketplaceEntry, *, http_client: Any = None
    ) -> dict[str, Any]:
        _validate_https_url(entry.location)
        import httpx

        owned_client = http_client is None
        client = http_client or httpx.Client(timeout=15.0, follow_redirects=False)
        try:
            with client.stream(
                "GET",
                entry.location,
                headers={"Accept": "application/json"},
            ) as response:
                if response.status_code != 200:
                    raise MarketplaceError(
                        f"marketplace URL returned HTTP {response.status_code}",
                        code="sync_failed",
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > MAX_MANIFEST_BYTES:
                        raise MarketplaceError(
                            f"marketplace manifest exceeds {MAX_MANIFEST_BYTES} byte limit",
                            code="manifest_too_large",
                        )
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
        except MarketplaceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise MarketplaceError(
                f"failed to fetch marketplace URL: {exc}", code="sync_failed"
            ) from exc
        finally:
            if owned_client:
                client.close()

        try:
            loaded = json.loads(raw_bytes.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise MarketplaceError(
                f"invalid JSON from marketplace URL: {exc}", code="invalid_manifest"
            ) from exc
        if not isinstance(loaded, dict):
            raise MarketplaceError(
                "marketplace JSON root must be an object", code="invalid_manifest"
            )
        return loaded

    def sync_marketplace(
        self,
        marketplace_id: str,
        *,
        http_client: Any = None,
    ) -> list[MarketplacePluginRef]:
        """Sync one marketplace and return its parsed plugin entries."""
        key = marketplace_id.strip().lower()
        if key == CURATED_MARKETPLACE_ID:
            return [
                MarketplacePluginRef(marketplace_id=CURATED_MARKETPLACE_ID, manifest=plugin)
                for plugin in load_curated_catalog()
            ]

        doc = self.load_document()
        entry = doc.marketplaces.get(key)
        if entry is None:
            raise MarketplaceError(f"unknown marketplace {marketplace_id!r}", code="not_found")

        try:
            if entry.kind == "radient-hub":
                # Placeholder hook for future Radient public/org hub endpoint.
                refs: list[MarketplacePluginRef] = []
            elif entry.kind == "folder":
                refs = load_marketplace_directory(
                    Path(entry.location),
                    marketplace_id=entry.id,
                )
            elif entry.kind == "git":
                clone_dir = self._sync_git_marketplace(entry)
                refs = load_marketplace_directory(
                    clone_dir,
                    marketplace_id=entry.id,
                    source_url=entry.location,
                )
            elif entry.kind == "url":
                manifest_doc = self._fetch_url_manifest(entry, http_client=http_client)
                # Cache the fetched manifest JSON inside marketplaces/<id>.json.
                cache_path = self.marketplaces_dir / f"{entry.id}.json"
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    cache_path,
                    json.dumps(manifest_doc, indent=2, ensure_ascii=False) + "\n",
                    mode=0o600,
                )
                refs = parse_marketplace_manifest(
                    manifest_doc,
                    marketplace_id=entry.id,
                    source_url=entry.location,
                )
            else:
                raise MarketplaceError(
                    f"unsupported marketplace kind {entry.kind!r}", code="invalid_kind"
                )
        except MarketplaceError as exc:
            entry.last_error = str(exc)
            self.save_document(doc)
            raise

        entry.last_synced_at = _utc_now_iso()
        entry.last_error = None
        self.save_document(doc)
        return refs

    def list_marketplace_plugins(
        self,
        marketplace_id: str,
        *,
        http_client: Any = None,
    ) -> list[MarketplacePluginRef]:
        """Read cached or local plugins for one marketplace (syncs URL/Git if uncached)."""
        key = marketplace_id.strip().lower()
        if key == CURATED_MARKETPLACE_ID:
            return [
                MarketplacePluginRef(marketplace_id=CURATED_MARKETPLACE_ID, manifest=plugin)
                for plugin in load_curated_catalog()
            ]
        entry = self.get_marketplace(key)
        if entry is None:
            raise MarketplaceError(f"unknown marketplace {marketplace_id!r}", code="not_found")
        if entry.kind == "radient-hub":
            return []
        if entry.kind == "folder":
            return load_marketplace_directory(Path(entry.location), marketplace_id=entry.id)
        if entry.kind == "git":
            clone_dir = self._git_clone_dir(entry.id)
            if clone_dir.is_dir():
                return load_marketplace_directory(
                    clone_dir,
                    marketplace_id=entry.id,
                    source_url=entry.location,
                )
            return self.sync_marketplace(entry.id)
        if entry.kind == "url":
            cache_path = self.marketplaces_dir / f"{entry.id}.json"
            if cache_path.is_file():
                return parse_marketplace_manifest(
                    _read_json_file(cache_path),
                    marketplace_id=entry.id,
                    source_url=entry.location,
                )
            return self.sync_marketplace(entry.id, http_client=http_client)
        return []

    def remove_marketplace(self, marketplace_id: str) -> bool:
        """Remove a user-added marketplace and clean up any cloned/cached files."""
        key = marketplace_id.strip().lower()
        if key == CURATED_MARKETPLACE_ID:
            raise MarketplaceError(
                f"built-in marketplace {CURATED_MARKETPLACE_ID!r} cannot be removed",
                code="reserved_id",
            )
        doc = self.load_document()
        entry = doc.marketplaces.pop(key, None)
        if entry is None:
            return False
        self.save_document(doc)

        if entry.kind == "git":
            self._remove_cloned_marketplace_dir(entry.id)
        elif entry.kind == "url":
            self._remove_cached_marketplace_json(entry.id)
        return True

    def _remove_cloned_marketplace_dir(self, marketplace_id: str) -> None:
        """Delete only ``<config_root>/marketplaces/<id>/`` for a validated slug."""
        if not MARKETPLACE_ID_RE.fullmatch(marketplace_id):
            return
        base = self.marketplaces_dir
        if not base.is_dir():
            return
        target = base / marketplace_id
        # Strict containment: direct child of ``marketplaces/``, never a symlink.
        if target.parent != base or target.is_symlink() or not target.is_dir():
            return
        if not _is_within_root(target, base):
            return
        shutil.rmtree(target)

    def _remove_cached_marketplace_json(self, marketplace_id: str) -> None:
        """Delete only ``<config_root>/marketplaces/<id>.json`` for a validated slug."""
        if not MARKETPLACE_ID_RE.fullmatch(marketplace_id):
            return
        base = self.marketplaces_dir
        target = base / f"{marketplace_id}.json"
        if target.parent != base or target.is_symlink() or not target.is_file():
            return
        target.unlink()
