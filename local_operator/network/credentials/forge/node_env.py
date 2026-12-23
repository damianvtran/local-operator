"""The borrower's side: how a session here reaches a worker that runs on another device.

Holds no credential and enforces nothing. It gives a session's shell the git settings that
send one owner's repositories to :mod:`remote_helper`, the bot's name and email for commits in
those repositories, and it carries one operation at a time to the owner device.

A lending device decides which repositories come to it, what a fetch from them contains and whose
name commits carry. So only a device that may PROMPT sessions here is listened to
(:func:`may_lend`): it can direct the work on this device already.

Two small public files are kept per worker (its public view, its commit identity). They are not
a permission: the owner re-reads the switch for every frame, whatever is written here.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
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
from local_operator.network.credentials.forge.workers import (
    _is_within,
    load_workers,
    normal_host,
)
from local_operator.network.credentials.types import (
    FORGE_KINDS,
    forge_name_from_key,
    is_forge_key,
    split_lent_forge_key,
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
CANCEL_BUDGET_S = 5.0

#: A worker's name, as ``workers`` accepts it.
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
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
    if (
        client is None
        or not owner
        or owner == client.self_device
        or not may_lend(client.placement.root, client.network_id, owner)
    ):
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
            "key": split_lent_forge_key(key)[0],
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
        entry = client.entry(key)
        if entry is not None and not entry.is_holder(client.self_device):
            # This device already knows of the revoke, so waking the owner would not help.
            return ForgeRefusal(
                "access_off",
                f"access is off for this device. Turn it on in Mesh on {label}.",
                owner=label,
            ).to_detail()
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
    From the frame that can set off a verb that ``writes`` (the last chunk, or the start when there
    is no upload), a missing answer means that the result is unknown, never that it was refused.
    """
    from local_operator.network.sync import SYNC_CHUNK_BYTES

    until = time.monotonic() + budget_s if budget_s is not None else None

    def send(kind: str, **body: Any) -> dict[str, Any]:
        lost_at: float | None = None
        while True:
            now = time.monotonic()
            left = until - now if until is not None else ASK_TIMEOUT_S
            if left <= 0:
                state["lost"] = True
                raise ForgeRefusal("mac_offline", "the owner device took too long to answer")
            try:
                return ask(key, kind, body, root=root, timeout=min(left, ASK_TIMEOUT_S))
            except ForgeRefusal as exc:
                state["lost"] = state["lost"] or exc.code == "mac_offline"
                if exc.code != "mac_offline" or until is not None:
                    raise
                lost_at = lost_at if lost_at is not None else now
                # A start that never got through has nothing to save: say so right away.
                if kind == "forge_start" or now - lost_at > RECONNECT_S:
                    raise
            time.sleep(1.0)

    #: ``lost``: a frame went unanswered. ``begun``: the owner has all it needs to do the work.
    state = {"lost": False, "begun": False}
    job = ""
    finished = last = False
    try:
        start = {"verb": verb, "fields": dict(fields), "request_id": request_id or new_request_id()}
        sent = last = upload is None
        job = str(send("forge_start", **start).get("job") or "")
        state["begun"] = sent
        pause = 0.02
        while True:
            view = send("forge_poll", job=job)
            if view.get("state") == "failed":
                finished = True
                raise _refusal_of(view.get("error"))
            if view.get("state") == "done":
                break
            if not sent and view.get("receiving"):
                assert upload is not None
                with open(upload, "rb") as handle:
                    offset, size = 0, os.fstat(handle.fileno()).st_size
                    while chunk := handle.read(SYNC_CHUNK_BYTES):
                        if offset + len(chunk) >= size:
                            last, state["lost"] = True, False
                        data = base64.b64encode(chunk).decode("ascii")
                        send("forge_chunk_put", job=job, offset=offset, data=data)
                        offset += len(chunk)
                sent = state["begun"] = True
                pause = 0.02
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
    except ForgeRefusal as exc:
        if not writes or finished or not (state["begun"] or last and state["lost"]):
            raise
        raise ForgeRefusal(
            exc.code,
            f"{exc.message} The owner device may have started, so it is unknown whether this was "
            "done.",
            **{**exc.params, "outcome": "unknown"},
        ) from None
    finally:
        if job and not finished:
            # Stops a running job, or frees the finished one's files on the owner. If it does not
            # get through, the owner ends the job itself once nobody asks about it.
            _cancel(key, job, root)


def _cancel(key: str, job: str, root: Path | None) -> None:
    until = time.monotonic() + CANCEL_BUDGET_S
    while (left := until - time.monotonic()) > 0:
        try:
            ask(key, "forge_cancel", {"job": job}, root=root, timeout=left)
            return
        except ForgeRefusal as exc:
            if exc.code != "mac_offline":
                return
        time.sleep(0.5)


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


def may_lend(root: Path | None, network_id: str, device: str) -> bool:
    """Whether ``device`` may decide where git goes here: it may already prompt sessions here.

    Read each time from THIS device's own membership record, the one the relay checks a prompt
    against. Whatever the other device says about its rights does not count.
    """
    from local_operator.network.credentials.sync import _network_record

    try:
        record = _network_record(root, network_id)
        if record is None or record.trust != "active" or not device:
            return False
        member = record.member(device)
        return member is not None and member.active and member.has("prompt")
    except Exception:  # noqa: BLE001 — a right that cannot be read is not there
        logger.debug("forge: the rights of a lending device could not be read", exc_info=True)
        return False


def known_workers(
    root: Path | None = None, *, refresh: bool = True, every: bool = False
) -> list[dict[str, Any]]:
    """The public view of every worker another device lends, or used to lend, to this one.

    A worker whose switch is off STAYS here once it was seen: its repositories must go on
    being sent to the owner and be answered ``access_off``. Dropping it would hand them back to
    whatever personal login this device has.

    Where several devices cover the same repositories only the one git uses is returned, unless
    ``every``: ``forge-agent --device`` lets a person name another of them.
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
    keys = []
    for key, entry in sorted(placement.entries.items()):
        own, device = split_lent_forge_key(key)
        if (
            entry.lent
            and _NAME.fullmatch(forge_name_from_key(own))
            and may_lend(root, placement.network_id, device)
        ):
            keys.append(key)
    if not keys:
        return []
    until = time.monotonic() + SETUP_BUDGET_S
    own = _own_workers(root)
    views, on = {}, set()
    for key in keys:
        view = _read_view(root, key)
        if placement.is_holder(key, me.device_id):
            on.add(key)
            if view is None:
                # The row says where this worker works, so git is sent there from the first
                # command on, whether or not its device can be asked for the rest now.
                view = _view_of_row(root, key, placement.entries[key].identity_label)
            if refresh and (view is None or not view.get("identity")):
                view = _refresh_view(root, key, until) or view
            elif refresh and view is not None and _age(view) > REFRESH_AFTER_S:
                # What is here still works, so a command does not wait for the new copy.
                threading.Thread(
                    target=_refresh_view,
                    args=(root, key, until),
                    name="forge-view",
                    daemon=True,
                ).start()
        if view is not None and not any(_overlap(view, mine) for mine in own):
            entry = placement.entries[key]
            name = _printable(entry.owner_device_name) or entry.owner_device
            views[key] = {**view, "key": key, "device_id": entry.owner_device, "device": name}
    return list(views.values()) if every else _settle_routes(root, views, on)


def ignored_workers(root: Path | None = None) -> list[dict[str, Any]]:
    """Lent workers this device ignores, each with :func:`lend_ignored`'s reason.

    ``forge-agent check`` names one when nothing else covers a repository, so a missing
    right is shown as such instead of as a missing bot.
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
    found: list[dict[str, Any]] = []
    for key, entry in sorted(placement.entries.items()):
        own, device = split_lent_forge_key(key)
        if not (entry.lent and _NAME.fullmatch(forge_name_from_key(own))):
            continue
        reason = lend_ignored(root, placement.network_id, device)
        if not reason:
            continue
        view = _read_view(root, key) or {}
        host, owner = str(view.get("host") or ""), str(view.get("owner") or "")
        if not host or not owner:
            host, _, owner = entry.identity_label.partition("/")
        if not host or not owner:
            continue
        name = _printable(entry.owner_device_name) or entry.owner_device
        found.append(
            {
                "key": key,
                "host": host,
                "owner": owner,
                "device_id": entry.owner_device,
                "device": name,
                "reason": reason,
            }
        )
    return found


def _view_of_row(root: Path, key: str, label: str) -> dict[str, Any] | None:
    """A first view from the placement row, whose label is ``host/owner``. Kept on disk, so
    that the route stays when the switch goes off before anybody could be asked."""
    host, _, owner = label.partition("/")
    view = _checked_view({"host": host, "owner": owner, "at": 0})
    if view is None:
        logger.warning("forge: the row of %s does not say where it works", key)
        return None
    with contextlib.suppress(OSError):
        _write(_view_path(root, key), json.dumps(view, sort_keys=True))
    return view


def _own_workers(root: Path) -> list[dict[str, Any]]:
    """Workers configured here: sessions on their own device use its own tools."""
    try:
        return [{"host": one.host, "owner": one.owner} for one in load_workers(root).values()]
    except ForgeRefusal:
        return []


def _overlap(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    return one["host"] == other["host"] and (
        _is_within(one["owner"], other["owner"]) or _is_within(other["owner"], one["owner"])
    )


def _settle_routes(root: Path, views: dict[str, Any], on: set[str]) -> list[dict[str, Any]]:
    """The views that apply when several cover the same repositories: whoever was first stays.

    The choice is written down, so a later device cannot take over a route by its name or by
    claiming a subgroup of it. A route moves only when its device is gone, may no longer lend,
    or has switched this device off while another one is on.
    """
    path = node_dir(root) / "routes.json"
    try:
        before = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        before = []
    pins = [tuple(row) for row in before if isinstance(row, list)] if before else []
    order = {pin: at for at, pin in enumerate(pins)}

    def rank(key: str) -> tuple[bool, int, str]:
        pin = (key, views[key]["host"], views[key]["owner"])
        return key not in on, order.get(pin, len(order)), key

    chosen: list[dict[str, Any]] = []
    for key in sorted(views, key=rank):
        view = views[key]
        if any(_overlap(view, other) for other in chosen):
            logger.info("forge: %s is not used, another device already covers its owner", key)
        else:
            chosen.append(view)
    after = [[view["key"], view["host"], view["owner"]] for view in chosen]
    if after != before:
        with contextlib.suppress(OSError):
            _write(path, json.dumps(after))
    return chosen


def _age(view: Mapping[str, Any]) -> float:
    at = view.get("at")
    age = time.time() - at if isinstance(at, (int, float)) else -1.0
    return age if age >= 0 else REFRESH_AFTER_S + 1


def _file(root: Path, key: str, suffix: str) -> Path:
    """This worker's file here. The device id is hashed: it is another device's text."""
    own, device = split_lent_forge_key(key)
    mark = hashlib.sha256(device.encode()).hexdigest()[:16]
    return node_dir(root) / f"{forge_name_from_key(own)}-{mark}{suffix}"


def _view_path(root: Path, key: str) -> Path:
    return _file(root, key, ".json")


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
    host = normal_host(host) if isinstance(host, str) else ""
    if not host:
        return None
    if not (isinstance(owner, str) and _OWNER.fullmatch(owner)):
        return None
    view = {**raw, "host": host}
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
    slot = (str(root), key)
    # A device that is asleep must not cost every command the full wait.
    if time.monotonic() < _retry_at.get(slot, 0.0):
        return None
    # One caller asks and the others wait for its answer: commits need the bot's name too.
    if not _setup_lock.acquire(timeout=max(0.0, until - time.monotonic())):
        return None
    try:
        now = time.monotonic()
        known = _read_view(root, key) or {}
        if known.get("identity") and _age(known) <= REFRESH_AFTER_S:
            return known
        if now >= until or now < _retry_at.get(slot, 0.0):
            return None
        reply = ask(key, "forge_describe", root=root, timeout=until - now)
        views = reply.get("workers")
        view = _checked_view(views[0]) if isinstance(views, list) and views else None
        if view is None:
            raise ForgeRefusal("forge_error", "the owner device described no worker")
        view["at"] = time.time()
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
        env = append_git_config(base, entries)
        try:
            launchers = str(_launchers(root))
        except OSError as exc:  # git then stops at the missing helper; it must not go direct
            logger.warning("forge: the git helper could not be stored (%s)", type(exc).__name__)
            return env
        return {**env, "PATH": os.pathsep.join(p for p in (launchers, base.get("PATH")) if p)}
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


def _spellings(view: Mapping[str, Any]) -> list[str]:
    """The owner in the ways people write it. Git compares it with case, forges do not."""
    owner = str(view["owner"])
    low = owner.lower()
    return list(dict.fromkeys([owner, low, low[:1].upper() + low[1:], low.upper()]))


def _prefixes(view: Mapping[str, Any]) -> Iterator[str]:
    host = str(view["host"])
    name, _, port = host.partition(":")
    for owner in _spellings(view):
        yield f"https://{host}/{owner}/"
        yield f"https://{host}//{owner}/"
        if not port:
            yield f"https://{host}:443/{owner}/"
            yield f"http://{host}/{owner}/"
            yield f"http://{host}:80/{owner}/"
            yield f"http://{host}//{owner}/"
        for user in ("git@", ""):
            yield f"{user}{name}:{owner}/"
            yield f"{user}{name}:/{owner}/"
            yield f"ssh://{user}{name}/{owner}/"
            yield f"ssh://{user}{name}:22/{owner}/"


def _git_entries(root: Path, view: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    base = f"url.{TRANSPORT}::https://{view['host']}/{view['owner']}/"
    person = view.get("identity")
    include = _file(root, view["key"], ".gitconfig")
    if person:
        try:
            _write(
                include,
                f"[user]\n\tname = {_quoted(person['name'])}\n"
                f"\temail = {_quoted(person['email'])}\n",
            )
        except OSError as exc:  # the routes below matter more than the name
            logger.warning("forge: the bot's name could not be stored (%s)", type(exc).__name__)
    for prefix in _prefixes(view):
        yield f"{base}.insteadOf", prefix
        # A person's own ``pushInsteadOf`` for the host would otherwise win for pushes.
        yield f"{base}.pushInsteadOf", prefix
        if person:
            # At command scope this beats the repository's own user.email; the same include in
            # a config file does not.
            yield f"includeIf.hasconfig:remote.*.url:{prefix}**.path", str(include)
    # ``insteadOf`` compares text, so ``https://user@host/`` gets past it, and so does a host in
    # another case. Git matches these settings by the parts of the URL instead. An invalid
    # boolean prints its own value, so the address to use is in git's error on every version.
    for owner in _spellings(view):
        block = f"http.https://{view['host']}/{owner}"
        plain = f"https://{view['host']}/{view['owner']}/"
        yield f"{block}.sslVerify", f"a lent bot works here, write the address as {plain}"
        yield f"{block}.pinnedPubkey", "sha256//blocked"


def _quoted(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def lend_ignored(root: Path | None, network_id: str, device: str) -> str:
    """Why a lending device's worker is ignored here, or ``""`` when it may lend.

    A device without ``prompt`` on this device's own membership record is ignored, so the
    worker is not routed. This is shown to a person in listings instead of failing silently.
    """
    if may_lend(root, network_id, device):
        return ""
    from local_operator.network.credentials.sync import _network_record

    record = _network_record(root, network_id)
    if record is None or getattr(record, "trust", "") != "active":
        return "this network is not active here, so the lend is ignored"
    member = record.member(device) if device else None
    if member is None or not member.active:
        return "the lending device is not a member of this network here, so the lend is ignored"
    if not member.has("prompt"):
        return (
            "the lending device has no prompt right on this device, so its git settings are "
            "ignored and git would use this device's own login"
        )
    return "the lending device is not allowed to lend a bot to this device here"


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
            "PYTHONUTF8=1\nexport PYTHONUTF8\n"
            f'exec {shlex.join(python_argv("-m", name))} "$@"\n',
            mode=0o700,
        )
    return folder


def worker_for_url(host: str, path: str, root: Path | None = None) -> dict[str, Any] | None:
    """The known worker whose owner covers ``path`` on ``host``. Reads files only."""
    host = normal_host(host)
    chosen = os.environ.get(DEVICE_ENV)
    views = known_workers(root, refresh=False)
    if chosen:
        named = known_workers(root, refresh=False, every=True)
        views = [view for view in named if view["device_id"] == chosen] + views
    for view in views:
        if view["host"] == host and path.lower().startswith(f"{view['owner'].lower()}/"):
            return view
    return None
