"""Owner-side publisher for Radient Cloud credential leases (design §4.4–§4.7).

The OWNER DEVICE (this laptop) publishes a lease for one credential key over its
own authenticated cloud route (``PUT /v1/remote-compute/cloud/credential-leases``).
Only the owner device can author a lease; the control plane never mints a
credential it was not handed.

NO MATERIAL IN ANY OUTPUT. A :class:`LeaseCandidate` holds its material in a
``repr=False`` field, nothing here logs a value, and :func:`sync_credential_leases`
returns server metadata rows only. The CLI prints key / kind / action / lease_id /
expires_at and never the secret.

Sources (each read through the store's own in-process API, never a subprocess
other than the existing ``gh`` token ladder the mesh already owns):
  * MCP OAuth rows (``provider='mcp-oauth'``) from ``auth.db`` — the exact row
    shape :class:`~local_operator.mcp.auth.McpTokenStorage` writes.
  * ``${NAME}`` references declared by the user-scope ``mcp.json`` env/headers,
    read from the local encrypted secret store (``secret:<NAME>``).
  * The GitHub source ladder (``network.credentials.github``): GitHub App =>
    ``refresh_custody``; ``GITHUB_TOKEN``-class PAT or ``gh`` CLI token =>
    ``static``.

EXPLICIT SELECTION AND CUSTODY OPT-IN (security boundary):
  * ``sync`` publishes NOTHING unless the user selects credentials explicitly:
    ``--key K`` (repeatable) or ``--all``. A bare ``sync`` only previews what
    could be published (key / kind / label, no material) and exits non-zero.
  * ``refresh_custody`` is per-credential opt-in via ``--custody <key>``.
    Without it an MCP OAuth row publishes as ``bearer`` only (access token +
    expiry + scope — never a refresh token or client secret) and a GitHub App
    is skipped with a clear message. ``--custody`` on a key with no refresh
    material is an error naming the key.
"""

from __future__ import annotations

import dataclasses
import datetime
import logging
import socket
from collections.abc import Awaitable, Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from local_operator.remote_compute.cloud_client import CloudComputeClient
from local_operator.remote_compute.errors import InvalidRequest

logger = logging.getLogger(__name__)

#: Lease kinds from design §4.2.
KIND_STATIC = "static"
KIND_BEARER = "bearer"
KIND_REFRESH_CUSTODY = "refresh_custody"
LEASE_KINDS = (KIND_STATIC, KIND_BEARER, KIND_REFRESH_CUSTODY)

#: Key prefixes / the one bare key the owner publisher emits.
MCP_KEY_PREFIX = "mcp:"
SECRET_KEY_PREFIX = "secret:"
GITHUB_KEY = "github"

#: Fallback owner-device id when this install has no mesh identity file.
OWNER_DEVICE_FALLBACK = "owner-device"


@dataclasses.dataclass(frozen=True)
class LeaseCandidate:
    """One credential this device can offer the lease service.

    ``material`` is the payload published WITHOUT custody opt-in — it never
    carries a refresh token or a client secret. ``custody_material`` is the
    full ``refresh_custody`` payload (design §4.2/§4.6), published only when
    the user explicitly opts this key in with ``--custody <key>``. Both are
    ``repr=False`` so no log, traceback or pytest failure output carries them.
    """

    key: str
    kind: str
    label: str
    material: dict[str, Any] = dataclasses.field(repr=False)
    custody_material: dict[str, Any] | None = dataclasses.field(default=None, repr=False)

    def for_publish(self, *, custody: bool) -> tuple[str, dict[str, Any]] | None:
        """``(kind, material)`` for this publish, or ``None`` when not publishable.

        Without ``custody``: the non-custody payload (``static``/``bearer``),
        or ``None`` when the credential exists only as custodial material (a
        GitHub App). With ``custody``: the full ``refresh_custody`` payload when
        the key has one.
        """
        if custody and self.custody_material is not None:
            return KIND_REFRESH_CUSTODY, self.custody_material
        if self.material:
            return self.kind, self.material
        return None


def _iso_epoch(moment: float) -> str:
    return datetime.datetime.fromtimestamp(moment, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _mcp_expires_at(data: Mapping[str, Any], tokens: Mapping[str, Any]) -> str | None:
    """Absolute ISO expiry for an MCP OAuth access token, when known.

    The row carries a relative ``expires_in`` plus the wall-clock issue time
    ``tokens_obtained_at`` (McpTokenStorage's shape); together they give a
    deadline that survives the process.
    """
    obtained = data.get("tokens_obtained_at")
    expires_in = tokens.get("expires_in")
    if (
        isinstance(obtained, (int, float))
        and not isinstance(obtained, bool)
        and obtained > 0
        and isinstance(expires_in, (int, float))
        and not isinstance(expires_in, bool)
        and expires_in > 0
    ):
        return _iso_epoch(float(obtained) + float(expires_in))
    raw = tokens.get("expires_at")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


async def _token_endpoint_for(
    url: str, discover: Callable[[str], Awaitable[Any]]
) -> tuple[str, str]:
    """``(token_endpoint, revocation_endpoint)`` from OAuth metadata discovery.

    Discovery is the same PRM/ASM probe the local MCP refresh uses; the server
    re-pins the endpoint to the credential's origin/registry at refresh time
    (design §4.6), so this is a hint, not an authority. An unreachable or
    metadata-less server yields ``("", "")`` and the candidate degrades to a
    bearer.
    """
    try:
        endpoints = await discover(url)
    except Exception:  # noqa: BLE001 — discovery failure is not a publish failure
        return "", ""
    meta = getattr(endpoints, "oauth_metadata", None)
    endpoint = str(getattr(meta, "token_endpoint", "") or "")
    revocation = str(getattr(meta, "revocation_endpoint", "") or "")
    return endpoint, revocation


async def _mcp_oauth_candidates(
    auth_store: Any,
    discover: Callable[[str], Awaitable[Any]],
) -> list[LeaseCandidate]:
    """Candidates from ``mcp-oauth`` rows in ``auth.db``."""
    from local_operator.mcp.auth import MCP_OAUTH_PROVIDER

    try:
        rows = auth_store.list_credentials(MCP_OAUTH_PROVIDER)
    except Exception:  # noqa: BLE001 — an unreadable store yields no candidates
        logger.debug("credential lease publish: auth store read failed", exc_info=True)
        return []
    out: list[LeaseCandidate] = []
    for row in rows:
        url = str(getattr(row, "identity_key", "") or "").strip()
        data = getattr(row, "data", None)
        if not url or not isinstance(data, Mapping):
            continue
        tokens = data.get("tokens")
        if not isinstance(tokens, Mapping):
            continue
        access = str(tokens.get("access_token") or "").strip()
        refresh = str(tokens.get("refresh_token") or "").strip()
        expires_at = _mcp_expires_at(data, tokens)
        scope = str(tokens.get("scope") or "").strip()
        client_info = data.get("client_info")
        client_id = ""
        client_secret = ""
        if isinstance(client_info, Mapping):
            client_id = str(client_info.get("client_id") or "").strip()
            client_secret = str(client_info.get("client_secret") or "").strip()
        key = f"{MCP_KEY_PREFIX}{url}"
        label = f"{url} (MCP OAuth)"
        # Non-custody payload: access token only — NEVER the refresh token or
        # client secret; custody is an explicit per-key opt-in (--custody).
        bearer: dict[str, Any] = {}
        if access:
            bearer["access_token"] = access
            if expires_at:
                bearer["expires_at"] = expires_at
            if scope:
                bearer["scope"] = scope
        custody_material: dict[str, Any] | None = None
        if refresh and client_id:
            token_endpoint, revocation_endpoint = await _token_endpoint_for(url, discover)
            if token_endpoint:
                client: dict[str, Any] = {
                    "id": client_id,
                    "token_endpoint": token_endpoint,
                }
                if client_secret:
                    client["secret"] = client_secret
                if scope:
                    client["scope"] = scope
                if revocation_endpoint:
                    client["revocation_endpoint"] = revocation_endpoint
                custody_material = {"refresh_token": refresh, "client": client}
                if access:
                    custody_material["access_token"] = access
                if expires_at:
                    custody_material["expires_at"] = expires_at
        if not bearer and custody_material is None:
            continue  # no usable token on this row
        out.append(
            LeaseCandidate(
                key=key,
                kind=KIND_BEARER,
                label=label,
                material=bearer,
                custody_material=custody_material,
            )
        )
    return out


def _declared_secret_refs(root: Path) -> frozenset[str]:
    """``${NAME}`` references declared by the user-scope ``mcp.json`` env/headers."""
    from local_operator.network.credentials import sync as credentials_sync

    return credentials_sync.needs_names(root)


def _read_local_secret(name: str, root: Path) -> str | None:
    """One secret's value from the local encrypted store, or ``None``."""

    from local_operator.secrets import access
    from local_operator.secrets.errors import SecretNotFound, SecretStoreError
    from local_operator.secrets.keys import store_path

    if not store_path(root).exists():
        return None
    try:
        raw = access.retrieve_secret(name, root)
    except (SecretNotFound, SecretStoreError):
        return None
    except Exception:  # noqa: BLE001 — an unreadable store is not a publish failure
        logger.debug("credential lease publish: secret read failed", exc_info=True)
        return None
    try:
        value = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return value or None


def _secret_ref_candidates(
    root: Path,
    *,
    names_fn: Callable[[Path], Iterable[str]] | None = None,
    read_value: Callable[[str, Path], str | None] | None = None,
) -> list[LeaseCandidate]:
    names_fn = names_fn or _declared_secret_refs
    read_value = read_value or _read_local_secret
    try:
        names = sorted(str(name) for name in names_fn(root))
    except Exception:  # noqa: BLE001 — an unreadable mcp.json declares no refs
        logger.debug("credential lease publish: secret ref scan failed", exc_info=True)
        return []
    out: list[LeaseCandidate] = []
    for name in names:
        if not name:
            continue
        try:
            value = read_value(name, root)
        except Exception:  # noqa: BLE001
            logger.debug("credential lease publish: secret read raised", exc_info=True)
            continue
        if not value:
            continue
        out.append(
            LeaseCandidate(
                key=f"{SECRET_KEY_PREFIX}{name}",
                kind=KIND_STATIC,
                label=f"Secret {name}",
                material={"access_token": value},
            )
        )
    return out


def _github_candidates(root: Path) -> list[LeaseCandidate]:
    """The GitHub credential via the existing source ladder, strongest first."""
    from local_operator.network.credentials import github

    try:
        source = github.resolve_source(root)
    except Exception:  # noqa: BLE001 — ladder read failure yields no candidate
        logger.debug("credential lease publish: github ladder read failed", exc_info=True)
        return []
    if source == github.SOURCE_APP:
        try:
            app = github.read_app_key(root)
        except Exception:  # noqa: BLE001 — a broken App is not publishable
            return []
        return [
            LeaseCandidate(
                key=GITHUB_KEY,
                kind=KIND_REFRESH_CUSTODY,
                label="GitHub App",
                material={},
                custody_material={
                    "app": {
                        "app_id": app.app_id,
                        "installation_id": app.installation_id,
                        "pem": app.private_key,
                    }
                },
            )
        ]
    if source == github.SOURCE_TOKEN:
        try:
            token = github.read_token_secret(root)
        except Exception:  # noqa: BLE001
            return []
        material: dict[str, Any] = {"access_token": token}
        expires_at = _github_token_expires_at(root)
        if expires_at:
            material["expires_at"] = expires_at
        return [
            LeaseCandidate(
                key=GITHUB_KEY, kind=KIND_STATIC, label="GitHub token", material=material
            )
        ]
    if source == github.SOURCE_GH:
        try:
            token = github.read_gh_token()
        except Exception:  # noqa: BLE001
            return []
        return [
            LeaseCandidate(
                key=GITHUB_KEY,
                kind=KIND_STATIC,
                label="GitHub CLI",
                material={"access_token": token},
            )
        ]
    return []


def _github_token_expires_at(root: Path) -> str | None:
    """The last token-check expiry for the stored GITHUB_TOKEN, when it is a date."""
    from local_operator.network.credentials import github

    try:
        check = github.token_check(root)
        raw = str(check.get("expires") or "")
        if not raw or raw in (github.EXPIRES_NEVER, github.EXPIRES_UNKNOWN):
            return None
        moment = github.expires_at(raw)
    except Exception:  # noqa: BLE001
        return None
    if not moment:
        return None
    return _iso_epoch(moment)


def _resolve_root(config_dir: Path | None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    from local_operator.paths import config_dir as default_config_dir

    return default_config_dir()


def _default_auth_store(root: Path) -> Any:
    from local_operator.providers.auth_store import AuthStore

    return AuthStore(db_path=root / "auth.db", config_dir=root)


async def build_candidates(
    *,
    config_dir: Path | None = None,
    auth_store: Any = None,
    discover: Callable[[str], Awaitable[Any]] | None = None,
    secret_names_fn: Callable[[Path], Iterable[str]] | None = None,
    read_secret_fn: Callable[[str, Path], str | None] | None = None,
    github_candidates_fn: Callable[[Path], list[LeaseCandidate]] | None = None,
) -> list[LeaseCandidate]:
    """Every credential this device can publish, with injectable seams for tests."""
    root = _resolve_root(config_dir)
    if discover is None:
        from local_operator.mcp.auth import discover_oauth_endpoints as discover
    store = auth_store
    if store is None:
        try:
            store = _default_auth_store(root)
        except Exception:  # noqa: BLE001 — no auth.db is an empty MCP source
            store = None
    candidates: list[LeaseCandidate] = []
    if store is not None:
        candidates.extend(await _mcp_oauth_candidates(store, discover))
    candidates.extend(
        _secret_ref_candidates(root, names_fn=secret_names_fn, read_value=read_secret_fn)
    )
    github_fn = github_candidates_fn or _github_candidates
    candidates.extend(github_fn(root))
    return candidates


def _device_source(root: Path) -> dict[str, Any]:
    """The lease `source` block: this device's id/name and the app version."""
    device_id = OWNER_DEVICE_FALLBACK
    try:
        from local_operator.network import identity

        ident = identity.load(root)
        if ident is not None and getattr(ident, "device_id", ""):
            device_id = str(ident.device_id)
    except Exception:  # noqa: BLE001 — identity is attribution only
        pass
    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = ""
    try:
        from local_operator.update import installed_version

        version = installed_version()
    except Exception:  # noqa: BLE001
        version = ""
    return {
        "device_id": device_id,
        "device_name": hostname or OWNER_DEVICE_FALLBACK,
        "app_version": version,
    }


def _lease_row(candidate: LeaseCandidate, response: Mapping[str, Any]) -> dict[str, Any]:
    """Merge one PUT response into a metadata-only result row."""
    lease = response.get("lease") if isinstance(response.get("lease"), Mapping) else response
    row: dict[str, Any] = {
        "key": candidate.key,
        "kind": candidate.kind,
        "action": "published",
    }
    for field in ("lease_id", "expires_at", "status", "material_version", "label"):
        value = lease.get(field) if isinstance(lease, Mapping) else None
        if value is not None:
            row[field] = value
    return row


async def sync_credential_leases(
    client: CloudComputeClient,
    *,
    config_dir: Path | None = None,
    keys: list[str] | None = None,
    select_all: bool = False,
    custody_keys: list[str] | None = None,
    ttl_seconds: int | None = None,
    auth_store: Any = None,
    discover: Callable[[str], Awaitable[Any]] | None = None,
    secret_names_fn: Callable[[Path], Iterable[str]] | None = None,
    read_secret_fn: Callable[[str, Path], str | None] | None = None,
    github_candidates_fn: Callable[[Path], list[LeaseCandidate]] | None = None,
) -> list[dict[str, Any]]:
    """PUT one lease per EXPLICITLY SELECTED candidate; metadata rows only.

    Selection is required: pass ``keys=[...]`` or ``select_all=True``. With
    neither, nothing is PUT and ``[]`` is returned — publishing never defaults
    to "every credential on this device".

    ``custody_keys`` opts named keys into ``refresh_custody``; every other
    candidate publishes its non-custody payload (never a refresh token or a
    client secret). A custody key with no refresh material raises
    :class:`InvalidRequest` naming the key. A key that exists only as custodial
    material (a GitHub App) without custody is skipped with an
    ``skipped_requires_custody`` row. A 404 from the lease route raises
    :class:`RemoteComputeError` ("credential leases are not enabled").
    """
    root = _resolve_root(config_dir)
    candidates = await build_candidates(
        config_dir=root,
        auth_store=auth_store,
        discover=discover,
        secret_names_fn=secret_names_fn,
        read_secret_fn=read_secret_fn,
        github_candidates_fn=github_candidates_fn,
    )
    rows: list[dict[str, Any]] = []
    custody_set = {str(k) for k in (custody_keys or [])}
    by_key = {c.key: c for c in candidates}
    for custody_key in sorted(custody_set):
        cand = by_key.get(custody_key)
        if cand is None or cand.custody_material is None:
            raise InvalidRequest(
                f"--custody {custody_key}: this credential has no refresh material to hold.",
                code="invalid_request",
                status=400,
            )
    if select_all:
        selected = list(candidates)
    elif keys is not None:
        wanted = [str(k) for k in keys]
        for key in wanted:
            if key not in by_key:
                rows.append({"key": key, "kind": "", "action": "no_local_credential"})
        selected = [by_key[k] for k in dict.fromkeys(wanted) if k in by_key]
    else:
        return rows
    source = _device_source(root)
    from local_operator.remote_compute.credential_lease_custody import (
        clear_custody_bearer_cache,
        custody_entry_for_key,
        record_custody_lease,
    )

    for candidate in selected:
        resolved = candidate.for_publish(custody=candidate.key in custody_set)
        previous = custody_entry_for_key(candidate.key, root)
        if resolved is None:
            rows.append(
                {
                    "key": candidate.key,
                    "kind": candidate.kind,
                    "label": candidate.label,
                    "action": "skipped_requires_custody",
                }
            )
            continue
        kind, material = resolved
        if previous is not None and previous.state == "active":
            # BLOCKER 1 / S-1: while a custody lease is active the local row is
            # stale by construction (the lease service is the single refresher and
            # has been rotating the token). Any material-bearing PUT — including a
            # renew with --custody — would overwrite the server's rotated refresh
            # token with the spent pre-rotation one. The owner must hand back
            # first: handback adopts the rotated material, then re-publish.
            raise InvalidRequest(
                f"{candidate.key} is in Radient Cloud refresh custody "
                f"(lease {previous.lease_id}); the local credential is stale while "
                "custody is active. Run "
                f"`lop cloud credentials handback {candidate.key}` to adopt the "
                "rotated material, then publish again.",
                code="custody_handback_required",
                status=409,
            )
        response = await client.put_credential_lease(
            key=candidate.key,
            kind=kind,
            material=material,
            ttl_seconds=ttl_seconds,
            label=candidate.label,
            source=source,
        )
        row = _lease_row(candidate, response if isinstance(response, Mapping) else {})
        row["kind"] = kind
        rows.append(row)
        if kind == KIND_REFRESH_CUSTODY and row.get("lease_id"):
            if previous is not None and previous.lease_id != str(row["lease_id"]):
                clear_custody_bearer_cache()
            record_custody_lease(
                candidate.key,
                str(row["lease_id"]),
                kind=KIND_REFRESH_CUSTODY,
                label=candidate.label,
                expires_at=(
                    row.get("expires_at") if isinstance(row.get("expires_at"), str) else None
                ),
                material_version=row.get("material_version"),
                root=root,
            )
    return rows


def format_lease_row(row: Mapping[str, Any]) -> str:
    """One result line: key / kind / action / lease_id / expires_at (+ label) — never material."""
    line = (
        f"key={row.get('key', '')} kind={row.get('kind', '')} "
        f"action={row.get('action', '')} lease_id={row.get('lease_id', '')} "
        f"expires_at={row.get('expires_at', '')}"
    )
    label = row.get("label")
    if label:
        line += f" label={label}"
    return line


def cloud_credentials_command(args: Any) -> int:
    """``lop cloud credentials list|sync|revoke|revoke-all|handback|bearer|reconcile``."""
    import asyncio
    import sys

    from local_operator.remote_compute.cloud_client import has_radient_login

    sub = getattr(args, "cloud_credentials_command", None)
    if sub not in ("list", "sync", "revoke", "revoke-all", "handback", "bearer", "reconcile"):
        print(
            "Usage: lop cloud credentials list|sync|revoke|revoke-all|handback|bearer|reconcile",
            file=sys.stderr,
        )  # i18n: ignore CLI usage line
        return 2
    keys: list[str] = []
    all_candidates = False
    custody_keys: list[str] | None = None
    if sub == "sync":
        ttl = getattr(args, "ttl_seconds", None)
        if ttl is not None and (not isinstance(ttl, int) or ttl <= 0):
            print(
                "--ttl-seconds must be a positive integer.", file=sys.stderr
            )  # i18n: ignore CLI usage line
            return 2
        raw_keys = getattr(args, "keys", None)
        keys = [str(k) for k in raw_keys] if raw_keys else []
        all_candidates = bool(getattr(args, "all_candidates", False))
        raw_custody = getattr(args, "custody_keys", None)
        custody_keys = [str(k) for k in raw_custody] if raw_custody else None
        if not keys and not all_candidates:
            # EXPLICIT SELECTION: a bare sync never publishes. Preview what
            # could be published (key / kind / label — never material) and
            # exit non-zero telling the user how to select.
            try:
                candidates = asyncio.run(build_candidates())
            except Exception as exc:  # noqa: BLE001 — mapped message, no traceback
                print(str(exc) or type(exc).__name__, file=sys.stderr)
                return 1
            for cand in candidates:
                kind = cand.kind if cand.material else KIND_REFRESH_CUSTODY
                print(f"key={cand.key} kind={kind} label={cand.label}")
            print(
                "Pass --key KEY (repeatable) or --all to publish; "
                "add --custody KEY to hold a refresh token.",
                file=sys.stderr,
            )  # i18n: ignore CLI usage line
            return 2
    if not has_radient_login():
        print(
            "Sign in with Radient to manage cloud credential leases.", file=sys.stderr
        )  # i18n: ignore CLI status line
        return 1

    async def _go() -> tuple[int, list[str], list[str]]:
        from local_operator.remote_compute.credential_lease_custody import (
            clear_custody_bearer_cache,
            custody_entry_for_key,
            forget_custody_lease,
            handback_custody_lease,
            list_custody_entries,
            reconcile_custody_leases,
            resolve_custody_bearer,
        )

        client = CloudComputeClient()
        try:
            if sub == "list":
                payload = await client.list_credential_leases()
                leases = payload.get("leases") if isinstance(payload, dict) else None
                lines = []
                for row in leases if isinstance(leases, list) else []:
                    if isinstance(row, Mapping):
                        lines.append(format_lease_row({**row, "action": row.get("status", "")}))
                return 0, lines, []
            if sub == "sync":
                # First online sync restores any custody lease that ended while
                # this device was offline (design §4.6.4) before publishing.
                notes: list[str] = []
                for result in await reconcile_custody_leases(client):
                    if result.get("action") == "restored":
                        notes.append(
                            f"Restored {result.get('key', '')} from returned custody "
                            f"(lease {result.get('lease_id', '')})."
                        )
                    elif result.get("action") == "purged":
                        notes.append(
                            f"Purged custody for {result.get('key', '')}: no returned material "
                            "was available; re-authorize it if needed."
                        )
                    elif result.get("action") == "restore_failed":
                        notes.append(
                            f"Could not restore {result.get('key', '')}: {result.get('error', '')}"
                        )
                rows = await sync_credential_leases(
                    client,
                    keys=keys or None,
                    select_all=all_candidates,
                    custody_keys=custody_keys,
                    ttl_seconds=getattr(args, "ttl_seconds", None),
                )
                lines = [format_lease_row(row) for row in rows]
                notes.extend(
                    f"Skipping {row.get('key', '')}: pass --custody {row.get('key', '')} "
                    "to publish its refresh material."
                    for row in rows
                    if row.get("action") == "skipped_requires_custody"
                )
                return 0, lines, notes
            if sub == "revoke":
                lease_id = str(getattr(args, "lease_id", "") or "")
                payload = await client.revoke_credential_lease(lease_id)
                if forget_custody_lease(lease_id=lease_id):
                    clear_custody_bearer_cache()
                return 0, [format_lease_row({**payload, "action": "revoked"})], []
            if sub == "revoke-all":
                payload = await client.revoke_all_credential_leases()
                for entry in list_custody_entries():
                    forget_custody_lease(key=entry.key)
                clear_custody_bearer_cache()
                return 0, [format_lease_row({**payload, "action": "revoked_all"})], []
            if sub == "handback":
                target = str(getattr(args, "credential", "") or "").strip()
                if not target:
                    print("Usage: lop cloud credentials handback <key>", file=sys.stderr)
                    return 2, [], []
                if custody_entry_for_key(target) is not None:
                    row = await handback_custody_lease(key=target, client=client)
                else:
                    row = await handback_custody_lease(lease_id=target, client=client)
                return 0, [format_lease_row(row)], []
            if sub == "bearer":
                target = str(getattr(args, "credential", "") or "").strip()
                if not target:
                    print("Usage: lop cloud credentials bearer <key>", file=sys.stderr)
                    return 2, [], []
                bearer = await resolve_custody_bearer(target, client=client)
                # Metadata only: the access token stays in memory and is never printed.
                material_version = (
                    bearer.material_version if bearer.material_version is not None else ""
                )
                return (
                    0,
                    [
                        f"key={target} action=bearer lease_id={bearer.lease_id} "
                        f"expires_at={bearer.expires_at or ''} "
                        f"material_version={material_version}",
                    ],
                    [],
                )
            rows = await reconcile_custody_leases(client)
            lines = [format_lease_row(row) for row in rows]
            return 0, lines, []
        finally:
            await client.aclose()

    try:
        code, lines, notes = asyncio.run(_go())
    except Exception as exc:  # noqa: BLE001 — mapped message, never a traceback
        from local_operator.tunnels.errors import LoginRequired

        if isinstance(exc, LoginRequired) or getattr(exc, "status", None) == 401:
            print(
                "Sign in with Radient to manage cloud credential leases.", file=sys.stderr
            )  # i18n: ignore CLI status line
        else:
            print(str(exc) or type(exc).__name__, file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    for note in notes:
        print(note, file=sys.stderr)
    if not lines and sub == "list":
        print("No credential leases.")  # i18n: ignore CLI status line
    return code


__all__ = [
    "GITHUB_KEY",
    "KIND_BEARER",
    "KIND_REFRESH_CUSTODY",
    "KIND_STATIC",
    "LEASE_KINDS",
    "LeaseCandidate",
    "build_candidates",
    "cloud_credentials_command",
    "format_lease_row",
    "sync_credential_leases",
]
