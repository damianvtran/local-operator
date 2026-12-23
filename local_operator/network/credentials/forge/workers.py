"""Which bot accounts this device can run, read from its own ``config.yml``.

``network.credentials.forge.workers`` maps a worker name to one bot on one host and one
owner (a GitLab group path or a GitHub organization). It holds public ids and the NAME of
the secret; the secret itself stays in the encrypted store.

THE CONFIGURATION IS ALL OR NOTHING. One malformed entry stops every worker: a half-read
file could drop the entry that says which secret must never be copied.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from local_operator.network.credentials.forge.errors import (
    ForgeConfigError,
    ForgeRefusal,
)
from local_operator.network.credentials.types import (
    credential_key_for_forge,
    forge_name_from_key,
)
from local_operator.network.credentials.types import is_forge_key as is_forge_key
from local_operator.network.credentials.types import is_secret_key, secret_name_from_key

WORKERS_PATH: tuple[str, ...] = ("network", "credentials", "forge", "workers")
WORKERS_SETTING = ".".join(WORKERS_PATH)

_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_HOST = re.compile(r"[a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?(:[0-9]{1,5})?")
_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
_LOGIN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*(\[bot\])?")

_FIELDS = frozenset(
    {"host", "owner", "login", "bot_id", "assignee_id", "secret", "app_id", "installation_id"}
)


@dataclass(frozen=True)
class ForgeWorker:
    """One bot account on one host, limited to one owner."""

    name: str
    host: str
    owner: str
    login: str
    bot_id: int
    #: Out of ``repr`` so that a logged worker cannot name the secret.
    secret: str = field(repr=False)
    assignee_id: int | None = None
    app_id: int | None = None
    installation_id: int | None = None
    #: Derived from the configuration: a GitHub worker is an App, so it has App ids.
    kind: Literal["gitlab", "github"] = "gitlab"


def forge_key(name: str) -> str:
    """The placement key (the switch) of the worker called ``name``."""
    return credential_key_for_forge(name)


# -- the configuration ------------------------------------------------------


_cache_lock = threading.Lock()
_cache: dict[Path, tuple[tuple[int, int, int], Any]] = {}


def _raw_config(root: Path | None) -> Any:
    """The configured value, ``None`` when unset.

    Remembered per file version (inode, size, mtime): the secret guard asks once per stored
    secret on every sync pass, and each parse of ``config.yml`` costs milliseconds. An edit
    changes the version, so this is not a delay on turning anything off.
    """
    from local_operator import settings_io
    from local_operator.config import CONFIG_FILE_NAME
    from local_operator.network import store
    from local_operator.paths import config_dir

    path = (Path(root) if root is not None else config_dir()) / CONFIG_FILE_NAME
    try:
        stat = path.stat()
    except FileNotFoundError:
        # Any reader that meets a broken config.yml moves it to ``config.yml.bad.<time>`` and
        # goes on with defaults. That must not turn a worker's secret into an ordinary one.
        if any(path.parent.glob(f"{CONFIG_FILE_NAME}.bad.*")):
            raise ForgeConfigError(f"{CONFIG_FILE_NAME} was damaged and moved aside") from None
        return None
    except OSError as exc:
        raise ForgeConfigError(f"{CONFIG_FILE_NAME} could not be read") from exc
    version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    with _cache_lock:
        cached = _cache.get(path)
    if cached is not None and cached[0] == version:
        return cached[1]
    try:
        settings_io.require_readable_config_path(path)
        value = store.read_config(WORKERS_PATH, None, path.parent)
    except Exception as exc:  # noqa: BLE001 — an unreadable file must not read as "no workers"
        raise ForgeConfigError(f"{CONFIG_FILE_NAME} could not be read") from exc
    with _cache_lock:
        _cache[path] = (version, value)
    return value


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,18}", value):
        value = int(value)
    return value if isinstance(value, int) and value > 0 else None


def _parse(name: Any, raw: Any) -> ForgeWorker:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ForgeConfigError(
            f"{WORKERS_SETTING}: {name!r} is not a usable worker name "
            "(lower-case letters, digits and hyphens, at most 32)"
        )

    def bad(what: str) -> ForgeConfigError:
        return ForgeConfigError(f"{WORKERS_SETTING}.{name}: {what}")

    if not isinstance(raw, dict):
        raise bad("must be a mapping")
    unknown = sorted(str(key) for key in raw if key not in _FIELDS)
    if unknown:
        raise bad(f"unknown field {unknown[0]!r}")

    def text(field_name: str) -> str:
        value = raw.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise bad(f"{field_name} is missing")
        return value.strip()

    def number(field_name: str, *, required: bool = False) -> int | None:
        if raw.get(field_name) is None:
            if required:
                raise bad(f"{field_name} is missing")
            return None
        value = _positive_int(raw[field_name])
        if value is None:
            raise bad(f"{field_name} must be a positive number")
        return value

    host = text("host").lower()
    if not _HOST.fullmatch(host) or ".." in host:
        raise bad("host must be a bare host name such as gitlab.example")
    owner = text("owner")
    if not all(_SEGMENT.fullmatch(part) for part in owner.split("/")):
        raise bad("owner must be a group or organization path without a leading or trailing slash")
    login = text("login")
    if not _LOGIN.fullmatch(login):
        raise bad("login is not a forge user name")
    secret = text("secret")
    if _is_harness_secret(secret):
        # Those names already have a sharing path of their own (the ``github`` key lends
        # GITHUB_TOKEN as a bearer), so a bot credential stored there would leave the device.
        raise bad("secret names a credential this device already shares another way; use its own")
    bot_id = number("bot_id", required=True)
    app_id, installation_id = number("app_id"), number("installation_id")
    if (app_id is None) != (installation_id is None):
        raise bad("app_id and installation_id go together")
    if app_id is None and host == "github.com":
        raise bad("a GitHub worker needs app_id and installation_id")
    if app_id is not None and "/" in owner:
        raise bad("owner must be one GitHub organization")
    assert bot_id is not None  # required above
    return ForgeWorker(
        name=name,
        host=host,
        owner=owner,
        login=login,
        bot_id=bot_id,
        secret=secret,
        assignee_id=number("assignee_id"),
        app_id=app_id,
        installation_id=installation_id,
        kind="gitlab" if app_id is None else "github",
    )


def _is_harness_secret(name: str) -> bool:
    from local_operator.network.credentials import github
    from local_operator.secrets.store import is_reserved_secret_name

    return is_reserved_secret_name(name.upper()) or _fold(name) in {
        _fold(github.APP_SECRET_NAME),
        _fold(github.TOKEN_SECRET_NAME),
    }


def load_workers(root: Path | None = None) -> dict[str, ForgeWorker]:
    """Every configured worker by name. Raises :class:`ForgeConfigError` if any is malformed."""
    raw = _raw_config(root)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ForgeConfigError(f"{WORKERS_SETTING} must map worker names to their settings")
    workers: dict[str, ForgeWorker] = {}
    for name, value in raw.items():
        worker = _parse(name, value)
        for other in workers.values():
            # Overlapping owners would make "which bot serves this repository" a matter of
            # order, and one switch would then reach the other's repositories.
            if other.host == worker.host and (
                _is_within(other.owner, worker.owner) or _is_within(worker.owner, other.owner)
            ):
                raise ForgeConfigError(
                    f"{WORKERS_SETTING}: {other.name} and {worker.name} cover the same owner"
                )
        workers[worker.name] = worker
    return workers


def worker_for_key(key: str, root: Path | None = None) -> ForgeWorker | None:
    """The worker behind a ``forge:<name>`` key, or ``None``."""
    return load_workers(root).get(forge_name_from_key(key)) if is_forge_key(key) else None


def require_configured(key: str, root: Path | None = None) -> ForgeWorker:
    """The worker behind ``key``, or a refusal that tells the OWNER's operator what to fix."""
    from local_operator.network.types import MeshRefusal

    try:
        worker = worker_for_key(key, root)
    except ForgeConfigError as exc:
        raise MeshRefusal("forge_config_invalid", exc.message) from exc
    if worker is None:
        raise MeshRefusal(
            "no_local_credential",
            f"no forge worker is configured here for {key!r}; add it under {WORKERS_SETTING} "
            "in config.yml first",
        )
    return worker


def worker_for_repo(host: str, path: str, root: Path | None = None) -> ForgeWorker | None:
    """The one worker that covers ``path`` on ``host``, or ``None``. Never a fallback.

    A lookup, not a check: pass the path through ``gate.canonical_repo`` before using it.
    """
    for worker in load_workers(root).values():
        if worker.host == host.lower() and _is_within(path, worker.owner):
            return worker
    return None


def _is_within(path: str, owner: str) -> bool:
    """Whether ``path`` is ``owner`` or below it. Forges compare owner names without case."""
    return f"{path.lower()}/".startswith(f"{owner.lower()}/")


def public_view(worker: ForgeWorker) -> dict[str, Any]:
    """What a borrower may be told: public ids only, and never the secret's name.

    Fields are listed one by one so that a field added to the dataclass stays private.
    """
    return {
        "name": worker.name,
        "kind": worker.kind,
        "host": worker.host,
        "owner": worker.owner,
        "login": worker.login,
        "bot_id": worker.bot_id,
        "assignee_id": worker.assignee_id,
    }


# -- the secret -------------------------------------------------------------


def read_secret(worker: ForgeWorker, root: Path | None = None) -> str:
    """The bot's credential, read at use. The caller must not store, log or send it."""
    from local_operator.secrets import access

    try:
        value = access.retrieve_secret(worker.secret, root).decode("utf-8").strip()
    except Exception:  # noqa: BLE001 — every cause is the same answer
        value = ""
    if not value:
        # Raised outside the handler: the store's own errors quote the secret's name.
        raise ForgeRefusal(
            "forge_error",
            f"the credential of the {worker.name} worker could not be read on its own device",
        )
    return value


def _fold(name: str) -> str:
    return unicodedata.normalize("NFKC", name).strip().casefold()


def is_worker_secret(name: str, root: Path | None = None) -> bool:
    """Whether the stored secret ``name`` belongs to a worker, so it must never leave here.

    Compared without case: names are typed by people, and withholding one key too many is
    the safe error. For the same reason a configuration too damaged to say which secrets it
    names answers ``True`` for all of them; entries damaged elsewhere still name theirs.
    """
    try:
        raw = _raw_config(root)
    except ForgeConfigError:
        return True
    if raw is None:
        return False
    if not isinstance(raw, dict):
        return True
    names: set[str] = set()
    for entry in raw.values():
        secret = entry.get("secret") if isinstance(entry, dict) else None
        if not isinstance(secret, str) or not secret.strip():
            return True
        names.add(_fold(secret))
    return _fold(name) in names


def is_worker_secret_key(key: str, root: Path | None = None) -> bool:
    """:func:`is_worker_secret` for a placement key; ``False`` for every other key family."""
    return is_secret_key(key) and is_worker_secret(secret_name_from_key(key), root)
