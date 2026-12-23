"""The borrower's side: how a session here reaches a worker that runs on another device.

Holds no credential and enforces nothing. It gives a session's shell the git settings that
send one owner's repositories to :mod:`remote_helper`, the bot's name and email for commits in
those repositories, and it carries one operation at a time to the owner device.

Two small public files are kept per worker (its public view, its commit identity). They are not
a permission: the owner re-reads the switch for every frame, whatever is written here.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import json
import logging
import os
import re
import secrets
import shlex
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from local_operator.network.credentials.forge.errors import REFUSAL_CODES, ForgeRefusal
from local_operator.network.credentials.types import (
    FORGE_KINDS,
    forge_name_from_key,
    is_forge_key,
)

logger = logging.getLogger(__name__)

#: ``git-remote-<this>`` is what git runs for a URL that starts with ``<this>::``.
TRANSPORT = "lop-forge"
LOCAL_OP = "credential_forge"

#: One frame. A shell command waits at most :data:`SETUP_BUDGET_S` for all of its frames.
ASK_TIMEOUT_S = 60.0
SETUP_BUDGET_S = 8.0
REFRESH_AFTER_S = 24 * 3600.0
RETRY_AFTER_S = 120.0
#: How long an operation that already started keeps trying through a dropped link.
RECONNECT_S = 30.0

#: A worker's name, as ``workers`` accepts it.
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_HOST = re.compile(r"[a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?(:[0-9]{1,5})?")
_OWNER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*)*")

#: The device whose bot ``forge-agent push`` was told to use, for the remote helper git starts.
DEVICE_ENV = "LOCAL_OPERATOR_FORGE_DEVICE"

_retry_at: dict[tuple[str, str], float] = {}
_setup_lock = threading.Lock()


def _root(root: Path | None) -> Path:
    if root is None:
        from local_operator.paths import config_dir

        root = config_dir()
    return Path(root)


def node_dir(root: Path | None = None) -> Path:
    return _root(root) / "network" / "forge-node"


# -- asking the owner --------------------------------------------------------


def ask(
    key: str,
    kind: str,
    fields: Mapping[str, Any] | None = None,
    *,
    root: Path | None = None,
    timeout: float = ASK_TIMEOUT_S,
) -> dict[str, Any]:
    """One frame to the owner of ``key`` through this device's relay. Raises ``ForgeRefusal``."""
    from local_operator.network import store
    from local_operator.network.relay import control_request

    record = store.find_own_relay(root)
    reply = None
    if record is not None:
        try:
            reply = control_request(
                record,
                LOCAL_OP,
                timeout=timeout,
                credential_key=key,
                kind=kind,
                body=dict(fields or {}),
            )
        except ForgeRefusal:
            raise
        except Exception as exc:  # noqa: BLE001 — an unreadable reply is no answer
            logger.debug("forge ask failed (%s)", type(exc).__name__)
    detail = reply.get("detail") if isinstance(reply, dict) else None
    if not isinstance(detail, dict):
        raise ForgeRefusal(
            "mac_offline",
            "this device's mesh relay did not answer. Your commits are safe here; try again soon.",
        )
    if detail.get("kind") == "forge":
        return detail
    code = detail.get("code")
    params = detail.get("params")
    raise ForgeRefusal(
        code if code in REFUSAL_CODES else "forge_error",
        # Printed on a terminal, so a peer's text may not carry control sequences.
        _printable(detail.get("message")) or "the owner device refused this",
        **(
            {str(name): value for name, value in params.items() if name not in ("code", "message")}
            if isinstance(params, dict)
            else {}
        ),
    )


def forward(client: Any, frame: Mapping[str, Any]) -> dict[str, Any]:
    """The relay's half of :func:`ask`: pass one ``forge_*`` frame to the key's owner.

    Only those kinds and only that device, so this local op cannot become a way to send any
    other broker request, or to ask a device that does not own the key.
    """
    key, kind = frame.get("credential_key"), frame.get("kind")
    body = frame.get("body")
    if (
        not isinstance(key, str)
        or not is_forge_key(key)
        or not isinstance(kind, str)
        or kind not in FORGE_KINDS
        or not isinstance(body, dict)
    ):
        return ForgeRefusal("forge_error", "the request is malformed").to_detail()
    owner = client.owner_of(key) if client is not None else ""
    if client is None or not owner or owner == client.self_device:
        return ForgeRefusal("access_off", "no device lends this bot to this one").to_detail()
    label = client.owner_label(key)
    reply = client._ask_owner_directly(
        owner,
        {
            **body,
            "op": "net_broker",
            "kind": kind,
            "network_id": client.network_id,
            "from_device": client.self_device,
            "key": key,
        },
    )
    detail = reply.get("detail") if isinstance(reply, dict) else None
    if not isinstance(detail, dict) and isinstance(reply, dict):
        # The owner's relay answered, but refused the frame before the forge code saw it.
        from local_operator.network.credentials.client import _transport_refusal_code

        code = _transport_refusal_code(str(reply.get("message") or ""))
        if code == "not_a_holder":
            # A revoke can also take away the permission to ask at all.
            return ForgeRefusal(
                "access_off",
                f"access is off for this device. Turn it on in Mesh on {label}.",
                owner=label,
            ).to_detail()
        if code == "unsupported":
            return ForgeRefusal(
                "forge_error", f"{label} runs a version that cannot do this. Update it first."
            ).to_detail()
    if not isinstance(detail, dict):
        return ForgeRefusal(
            "mac_offline",
            f"{label} is not reachable. Your commits are safe here; try again when it is back.",
            owner=label,
        ).to_detail()
    return detail


# -- running one operation ---------------------------------------------------


def run_job(
    key: str,
    verb: str,
    fields: Mapping[str, Any],
    *,
    upload: Path | None = None,
    download: Path | None = None,
    request_id: str = "",
    root: Path | None = None,
    budget_s: float | None = None,
    writes: bool = False,
) -> dict[str, Any]:
    """Run ``verb`` on the owner and return its result; files travel in chunks.

    Every frame here may be sent twice. The request id makes a repeated start return the first
    job, and chunks name their offset, so a reply lost on the way costs a retry and nothing more.
    When the owner goes silent after a verb that ``writes`` was under way, the refusal says that
    the result is unknown.
    """
    from local_operator.network.sync import SYNC_CHUNK_BYTES

    until = time.monotonic() + budget_s if budget_s is not None else None

    def send(kind: str, **body: Any) -> dict[str, Any]:
        lost_at: float | None = None
        while True:
            now = time.monotonic()
            left = until - now if until is not None else ASK_TIMEOUT_S
            if left <= 0:
                raise ForgeRefusal("mac_offline", "the owner device took too long to answer")
            try:
                return ask(key, kind, body, root=root, timeout=min(left, ASK_TIMEOUT_S))
            except ForgeRefusal as exc:
                if exc.code != "mac_offline" or until is not None:
                    raise
                lost_at = lost_at if lost_at is not None else now
                # A start that never got through has nothing to save: say so right away.
                if kind == "forge_start" and "job" not in state or now - lost_at > RECONNECT_S:
                    raise
            time.sleep(1.0)

    state: dict[str, Any] = {}
    job = ""
    finished = False
    try:
        start = {"verb": verb, "fields": dict(fields), "request_id": request_id or new_request_id()}
        job = str(send("forge_start", **start).get("job") or "")
        state["job"] = job
        sent = upload is None
        pause = 0.02
        while True:
            try:
                view = send("forge_poll", job=job)
            except ForgeRefusal as exc:
                if not writes or not sent:
                    raise
                raise ForgeRefusal(
                    exc.code,
                    f"{exc.message} The owner device had started, so it is unknown whether this "
                    "was done.",
                    **{**exc.params, "outcome": "unknown"},
                ) from None
            if view.get("state") == "failed":
                finished = True
                raise _refusal_of(view.get("error"))
            if view.get("state") == "done":
                break
            if not sent and view.get("receiving"):
                assert upload is not None
                with open(upload, "rb") as handle:
                    offset = 0
                    while chunk := handle.read(SYNC_CHUNK_BYTES):
                        data = base64.b64encode(chunk).decode("ascii")
                        send("forge_chunk_put", job=job, offset=offset, data=data)
                        offset += len(chunk)
                sent, pause = True, 0.02
                continue
            time.sleep(pause)
            pause = min(pause * 1.5, 1.0)
        result = view.get("result")
        result = result if isinstance(result, dict) else {}
        if download is not None:
            with open(download, "wb") as handle:
                offset, eof = 0, not result.get("size")
                while not eof:
                    part = send("forge_chunk_get", job=job, offset=offset, limit=SYNC_CHUNK_BYTES)
                    data_bytes = base64.b64decode(str(part.get("data") or ""), validate=True)
                    handle.write(data_bytes)
                    offset += len(data_bytes)
                    eof = bool(part.get("eof"))
                    if not data_bytes and not eof:
                        raise ForgeRefusal("forge_error", "the download stopped part-way")
        else:
            finished = True
        return result
    finally:
        if job and not finished:
            # Stops a running job, or frees the finished one's files on the owner.
            with contextlib.suppress(ForgeRefusal):
                ask(key, "forge_cancel", {"job": job}, root=root, timeout=5.0)


def new_request_id() -> str:
    return secrets.token_hex(16)


def _refusal_of(error: Any) -> ForgeRefusal:
    error = error if isinstance(error, dict) else {}
    code = error.get("code")
    params = error.get("params")
    unknown = isinstance(params, dict) and params.get("outcome") == "unknown"
    return ForgeRefusal(
        code if code in REFUSAL_CODES else "forge_error",
        _printable(error.get("message")) or "the operation failed on the owner device",
        **({"outcome": "unknown"} if unknown else {}),
    )


def _printable(text: Any) -> str:
    return "".join(ch for ch in str(text or "")[:2000] if ch.isprintable())


# -- which workers this device is lent ---------------------------------------


def known_workers(root: Path | None = None, *, refresh: bool = True) -> list[dict[str, Any]]:
    """The public view of every worker another device lends, or used to lend, to this one.

    A worker whose switch is off STAYS here once it was seen: its repositories must go on
    being sent to the owner and be answered ``access_off``. Dropping it would hand them back to
    whatever personal login this device has.
    """
    from local_operator.network import identity
    from local_operator.network.credentials.placement import (
        PlacementDocument,
        has_any_placement,
    )

    root = _root(root)
    if not has_any_placement(root):
        return []
    me = identity.load(root)
    placement = PlacementDocument.resolve(root, self_device=me.device_id) if me else None
    if me is None or placement is None:
        return []
    # The keys were written by other devices, and each one names files here.
    keys = [
        key
        for key in sorted(placement.entries)
        if is_forge_key(key) and _NAME.fullmatch(forge_name_from_key(key))
    ]
    if not keys:
        return []
    until = time.monotonic() + SETUP_BUDGET_S
    found = []
    for key in keys:
        if placement.owner_of(key) == me.device_id:
            continue  # sessions on the owner device use its own tools
        view = _read_view(root, key)
        if refresh and placement.is_holder(key, me.device_id):
            if view is None or not view.get("identity"):
                view = _refresh_view(root, key, until) or view
            elif _age(view) > REFRESH_AFTER_S:
                # What is here still works, so a command does not wait for the new copy.
                threading.Thread(
                    target=_refresh_view,
                    args=(root, key, until),
                    name="forge-view",
                    daemon=True,
                ).start()
        if view is not None:
            entry = placement.entries[key]
            name = _printable(entry.owner_device_name) or entry.owner_device
            found.append({**view, "key": key, "device_id": entry.owner_device, "device": name})
    return found


def _age(view: Mapping[str, Any]) -> float:
    at = view.get("at")
    age = time.time() - at if isinstance(at, (int, float)) else -1.0
    return age if age >= 0 else REFRESH_AFTER_S + 1


def _view_path(root: Path, key: str) -> Path:
    return node_dir(root) / f"{forge_name_from_key(key)}.json"


def _read_view(root: Path, key: str) -> dict[str, Any] | None:
    try:
        return _checked_view(json.loads(_view_path(root, key).read_text("utf-8")))
    except (OSError, ValueError):
        return None


def _checked_view(raw: Any) -> dict[str, Any] | None:
    """The view, if it is safe to build git settings and file contents from."""
    if not isinstance(raw, dict):
        return None
    host, owner = raw.get("host"), raw.get("owner")
    if not (isinstance(host, str) and _HOST.fullmatch(host)):
        return None
    if not (isinstance(owner, str) and _OWNER.fullmatch(owner)):
        return None
    view = dict(raw)
    person = raw.get("identity")
    if not (
        isinstance(person, dict)
        and all(
            isinstance(person.get(part), str) and person[part] and person[part].isprintable()
            for part in ("name", "email")
        )
    ):
        view.pop("identity", None)
    return view


def _refresh_view(root: Path, key: str, until: float) -> dict[str, Any] | None:
    now = time.monotonic()
    slot = (str(root), key)
    # One caller asks; others go on with what is known. A device that is asleep must not cost
    # every command the full wait.
    if now >= until or now < _retry_at.get(slot, 0.0) or not _setup_lock.acquire(blocking=False):
        return None
    try:
        reply = ask(key, "forge_describe", root=root, timeout=until - now)
        views = reply.get("workers")
        view = _checked_view(views[0]) if isinstance(views, list) and views else None
        if view is None:
            raise ForgeRefusal("forge_error", "the owner device described no worker")
        view["at"] = time.time()
        known = _read_view(root, key) or {}
        view["identity"] = known.get("identity")  # kept if the next question goes unanswered
        try:
            left = max(until - time.monotonic(), 0.1)
            view["identity"] = run_job(key, "git_identity", {}, root=root, budget_s=left)
        except ForgeRefusal:
            _retry_at[slot] = time.monotonic() + RETRY_AFTER_S
        view = _checked_view(view)
        _write(_view_path(root, key), json.dumps(view, sort_keys=True))
        return view
    except (ForgeRefusal, OSError) as exc:
        logger.debug("forge: %s is not described yet (%s)", key, type(exc).__name__)
        _retry_at[slot] = time.monotonic() + RETRY_AFTER_S
        return None
    finally:
        _setup_lock.release()


def _write(path: Path, text: str, mode: int = 0o600) -> None:
    """Atomically, and only when it changes: several sessions share these files."""
    with contextlib.suppress(OSError):
        if path.read_text("utf-8") == text:
            return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{secrets.token_hex(6)}")
    try:
        temp.write_text(text, "utf-8")
        temp.chmod(mode)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


# -- the session's environment -----------------------------------------------


def session_env(base: Mapping[str, str], *, root: Path | None = None) -> dict[str, str]:
    """What to add to ``base`` for one shell. ``{}`` when no worker is lent here. Never raises.

    BLOCKING on the first use of a worker (it asks the owner once); call it off the event loop.
    """
    try:
        if os.name == "nt":  # pragma: no cover - the launchers below are shell scripts
            return {}
        root = _root(root)
        workers = known_workers(root)
        if not workers:
            return {}
        # The last identity git reads wins, and ``worker_for_url`` takes the first bot. When two
        # devices lend one for the same repositories, both have to mean the same bot.
        entries = [entry for view in reversed(workers) for entry in _git_entries(root, view)]
        # Unknown transports are refused inside submodules unless allowed by name.
        entries.append((f"protocol.{TRANSPORT}.allow", "always"))
        path = os.pathsep.join(part for part in (str(_launchers(root)), base.get("PATH")) if part)
        return {**append_git_config(base, entries), "PATH": path}
    except Exception as exc:  # noqa: BLE001 — a command must not fail because of this
        logger.warning("forge: session git settings are unavailable (%s)", type(exc).__name__)
        return {}


def append_git_config(base: Mapping[str, str], entries: list[tuple[str, str]]) -> dict[str, str]:
    """``GIT_CONFIG_*`` for ``base``'s own entries followed by ``entries``.

    The earlier entries are repeated, not only counted: the child's environment may be filtered,
    and a count that names a missing entry stops git from running at all.
    """
    raw = base.get("GIT_CONFIG_COUNT", "")
    kept = []
    for index in range(int(raw) if raw.isascii() and raw.isdigit() and len(raw) < 5 else 0):
        key = base.get(f"GIT_CONFIG_KEY_{index}")
        if key is not None:
            kept.append((key, base.get(f"GIT_CONFIG_VALUE_{index}", "")))
    env = {}
    for index, (key, value) in enumerate([*kept, *entries]):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value
    return {**env, "GIT_CONFIG_COUNT": str(len(kept) + len(entries))}


def _prefixes(view: Mapping[str, Any]) -> Iterator[str]:
    host, owner = view["host"], view["owner"]
    name = host.partition(":")[0]
    yield f"https://{host}/{owner}/"
    yield f"git@{name}:{owner}/"
    yield f"ssh://git@{name}/{owner}/"


def _git_entries(root: Path, view: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    base = f"url.{TRANSPORT}::https://{view['host']}/{view['owner']}/"
    person = view.get("identity")
    include = node_dir(root) / f"{forge_name_from_key(view['key'])}.gitconfig"
    if person:
        _write(
            include,
            f"[user]\n\tname = {_quoted(person['name'])}\n\temail = {_quoted(person['email'])}\n",
        )
    for prefix in _prefixes(view):
        yield f"{base}.insteadOf", prefix
        # A person's own ``pushInsteadOf`` for the host would otherwise win for pushes.
        yield f"{base}.pushInsteadOf", prefix
        if person:
            # At command scope this beats the repository's own user.email; the same include in
            # a config file does not.
            yield f"includeIf.hasconfig:remote.*.url:{prefix}**.path", str(include)


def _quoted(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _launchers(root: Path) -> Path:
    """The folder with the commands a session gets, and nothing else (it goes first on PATH)."""
    from local_operator.interpreter import python_argv

    folder = node_dir(root) / "bin"
    for command, module in (
        (f"git-remote-{TRANSPORT}", "remote_helper"),
        ("forge-agent", "agent_cli"),
    ):
        name = f"{__package__}.{module}"
        if importlib.util.find_spec(name) is None:
            continue
        # The config folder is written in: a filtered environment may not carry it.
        _write(
            folder / command,
            "#!/bin/sh\n"
            f"LOCAL_OPERATOR_CONFIG_DIR={shlex.quote(str(root))}\n"
            "export LOCAL_OPERATOR_CONFIG_DIR\n"
            f'exec {shlex.join(python_argv("-m", name))} "$@"\n',
            mode=0o700,
        )
    return folder


def worker_for_url(host: str, path: str, root: Path | None = None) -> dict[str, Any] | None:
    """The known worker whose owner covers ``path`` on ``host``. Reads files only."""
    found = [
        view
        for view in known_workers(root, refresh=False)
        if view["host"] == host.lower() and path.lower().startswith(f"{view['owner'].lower()}/")
    ]
    chosen = os.environ.get(DEVICE_ENV)
    found.sort(key=lambda view: view.get("device_id") != chosen)
    return found[0] if found else None
