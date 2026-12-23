"""The owner's front door for the ``forge_*`` kinds of ``net_broker``.

A borrower's request, all fields inside the ordinary broker frame::

    {"kind": "forge_describe"}                       every worker switched on for the asker
    {"kind": "forge_start", "key": "forge:<worker>", "verb": …, "fields": {…}, "request_id": …}
    {"kind": "forge_poll" | "forge_cancel", "key": …, "job": …}
    {"kind": "forge_chunk_put", "key": …, "job": …, "offset": n, "data": <base64>}
    {"kind": "forge_chunk_get", "key": …, "job": …, "offset": n, "limit": n}

Every reply is ``{"kind": "forge", …}`` or :meth:`ForgeRefusal.to_detail`.

NOTHING IN THE FRAME IS TRUSTED. The device and the network come from the authenticated
link, and every kind re-reads the switch, poll and chunks included: a borrower that is
switched off while an operation runs gets no more of its result.

NOTHING SLOW RUNS HERE. The relay has four slow workers for every peer op, so a start hands
the work to the worker's own job threads and answers with a job id.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import importlib
import json
import logging
import re
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from local_operator.network.credentials.forge import gate, workers
from local_operator.network.credentials.forge.errors import (
    ForgeConfigError,
    ForgeRefusal,
)
from local_operator.network.credentials.forge.workers import ForgeWorker
from local_operator.network.credentials.types import FORGE_KINDS, is_forge_key

logger = logging.getLogger(__name__)

#: The mesh's own chunk size (``network/sync.py``), after decoding.
MAX_CHUNK_BYTES = 512 * 1024

_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{0,128}")

#: Modules that serve verbs. Each exposes ``HANDLERS = {verb: handler}``.
_VERB_MODULES = ("mirror", "push", "requests")

#: Signs job ids (:func:`_seal`). Per process: a job does not outlive its relay either.
_JOB_KEY = secrets.token_bytes(32)


@dataclass(frozen=True)
class OperationContext:
    """What a verb handler gets. ``device_id`` is the authenticated borrower."""

    server: Any
    worker: ForgeWorker
    network_id: str
    device_id: str
    job: Any
    #: The borrower's own id for this request, for a handler that replays a finished write.
    request_id: str = ""

    def recheck(self) -> None:
        """Re-read the switch. MUST be the last statement before any forge write."""
        gate.require_open(self.server, self.network_id, self.device_id, self.worker)


Handler = Callable[[OperationContext, dict[str, Any]], dict[str, Any]]

_handlers: dict[str, Handler] = {}
_load_lock = threading.Lock()
_loaded = False


def register(verb: str, handler: Handler) -> None:
    """Serve ``verb`` with ``handler``. This table IS the allowlist: nothing else runs."""
    if _handlers.setdefault(verb, handler) is not handler:
        raise ValueError(f"the forge verb {verb!r} is already registered")


def _handler_for(verb: str) -> Handler | None:
    global _loaded
    with _load_lock:
        if not _loaded:
            for name in _VERB_MODULES:
                module_name = f"{__package__}.{name}"
                try:
                    module = importlib.import_module(module_name)
                except ModuleNotFoundError as exc:
                    if exc.name != module_name:
                        raise
                    continue  # a verb family this build does not have
                for served, handler in getattr(module, "HANDLERS", {}).items():
                    register(served, handler)
            _loaded = True
    return _handlers.get(verb)


# -- the job pool -----------------------------------------------------------

_JOBS_ATTR = "_forge_jobs"
_jobs_lock = threading.Lock()


def _new_jobs(server: Any) -> Any:
    from local_operator.network.credentials.forge.jobs import ForgeJobs

    return ForgeJobs(server)


def jobs_for_relay(server: Any) -> Any:
    """The relay's one job pool, built on first need. Refuses once the relay is stopping.

    The stop check shares the lock with :func:`close_jobs` so that no pool can be built
    behind the shutdown that would have closed it (``owner.broker_for_relay``'s rule).
    """
    with _jobs_lock:
        stop = getattr(server, "_stop", None)
        if stop is not None and stop.is_set():
            raise ForgeRefusal("forge_error", "the owner device is shutting down; try again later")
        jobs = getattr(server, _JOBS_ATTR, None)
        if jobs is None:
            jobs = _new_jobs(server)
            setattr(server, _JOBS_ATTR, jobs)
        return jobs


def kill_jobs(
    server: Any, *, key: str | None = None, device_id: str | None = None, cause: str
) -> int:
    """End running operations for a worker key, a device, or everything. Never raises.

    Called by every path that takes access away. Those have already written the refusal
    the next switch read finds, so a failed kill leaves an operation that cannot write.
    """
    with _jobs_lock:
        jobs = getattr(server, _JOBS_ATTR, None)
    if jobs is None:
        return 0
    from local_operator.network.credentials.forge import github_tokens

    name = workers.forge_name_from_key(key) if key is not None else None
    try:
        return int(jobs.kill(worker_name=name, device_id=device_id, cause=cause) or 0)
    except Exception:  # noqa: BLE001 — see above
        logger.warning("forge: ending running operations failed (%s)", cause, exc_info=True)
        return 0
    finally:
        # Not left to the job: a thread inside a call to the forge ends on its own time.
        github_tokens.end_scopes(name, device_id)


def close_jobs(server: Any) -> None:
    """End every operation and its processes: the relay is stopping."""
    with _jobs_lock:
        jobs = getattr(server, _JOBS_ATTR, None)
    if jobs is None:
        return
    from local_operator.network.credentials.forge import github_tokens

    try:
        jobs.close()
    except Exception:  # noqa: BLE001 — a relay must finish stopping
        logger.warning("forge: closing the job pool failed", exc_info=True)
    finally:
        github_tokens.end_scopes()
        github_tokens.wait_for_deletions()


def _seal(job_id: str, worker: ForgeWorker, network_id: str, device_id: str) -> str:
    """``job_id`` bound to what it was started under.

    The pool knows a job's device but not the switch it was started through. Without this a
    borrower with one worker on could read a job of another worker that is now off.
    """
    scope = "\n".join((job_id, worker.name, network_id, device_id)).encode()
    return f"{job_id}.{hmac.new(_JOB_KEY, scope, hashlib.sha256).hexdigest()[:32]}"


def _unseal(token: Any, worker: ForgeWorker, network_id: str, device_id: str) -> str:
    job_id = token.rpartition(".")[0] if isinstance(token, str) and token.isascii() else ""
    if not job_id or not hmac.compare_digest(_seal(job_id, worker, network_id, device_id), token):
        raise ForgeRefusal("forge_error", "there is no such operation")
    return job_id


# -- the frame --------------------------------------------------------------


def on_forge_frame(
    broker: Any, link: Any, frame: dict[str, Any], *, server: Any = None
) -> dict[str, Any]:
    """Answer one ``forge_*`` frame. Returns the reply detail and never raises.

    ``server`` stands in for the broker on a device that has shared nothing yet: it has no
    broker, and still owes the borrower ``access_off`` rather than "not implemented".
    """
    server = server if server is not None else getattr(broker, "_server", None)
    try:
        return {"kind": "forge", **_answer(server, link, frame)}
    except ForgeConfigError as exc:
        # The detail is the owner's to read. It names this device's settings.
        logger.warning("forge: %s", exc.message)
        return ForgeRefusal(
            "forge_error", "the forge workers on the owner device are not configured correctly"
        ).to_detail()
    except ForgeRefusal as exc:
        return exc.to_detail()
    except Exception as exc:  # noqa: BLE001 — a fault answers the borrower, without detail
        logger.warning("forge: a request failed (%s)", type(exc).__name__)
        return ForgeRefusal("forge_error", "the owner device could not run this").to_detail()


def _answer(server: Any, link: Any, frame: dict[str, Any]) -> dict[str, Any]:
    # The frame's own ``from_device`` or ``network_id`` are never read.
    device_id = str(getattr(link, "device_id", "") or "")
    network_id = str(getattr(link, "network_id", "") or "")
    kind = frame.get("kind")
    if kind not in FORGE_KINDS:
        raise ForgeRefusal("forge_error", "the owner device does not know this request")
    worker = _open_worker(server, network_id, device_id, frame.get("key"))
    if kind == "forge_describe":
        return {"workers": [workers.public_view(worker)]}
    if kind == "forge_start":
        return _start(server, worker, network_id, device_id, frame)

    job_id = _unseal(frame.get("job"), worker, network_id, device_id)
    jobs = jobs_for_relay(server)
    if kind == "forge_poll":
        reply = jobs.poll(job_id, device_id)
    elif kind == "forge_cancel":
        reply = jobs.cancel(job_id, device_id)
    elif kind == "forge_chunk_put":
        reply = jobs.chunk_put(job_id, device_id, _offset(frame), _chunk(frame.get("data")))
    else:
        limit = frame.get("limit")
        if type(limit) is not int or not 0 < limit <= MAX_CHUNK_BYTES:
            limit = MAX_CHUNK_BYTES
        reply = jobs.chunk_get(job_id, device_id, _offset(frame), limit)
    reply = dict(reply) if isinstance(reply, dict) else {}
    if "job" in reply:
        reply["job"] = frame["job"]
    return reply


def _open_worker(server: Any, network_id: str, device_id: str, key: Any) -> ForgeWorker:
    """The worker behind ``key`` if it is on for this device, else ``access_off``.

    The switch is read before the configuration, so a device without access learns nothing
    about either, a malformed configuration included.
    """
    usable = isinstance(key, str) and is_forge_key(key) and len(key) <= 64 and key.isprintable()
    name = workers.forge_name_from_key(key) if usable else ""
    if not gate.is_open(server, network_id, device_id, name):
        raise gate.access_off(server, name)
    worker = workers.load_workers(server.root).get(name)
    if worker is None:
        raise gate.access_off(server, name)
    return worker


def _start(
    server: Any, worker: ForgeWorker, network_id: str, device_id: str, frame: dict[str, Any]
) -> dict[str, Any]:
    verb = frame.get("verb")
    handler = _handler_for(verb) if isinstance(verb, str) else None
    if handler is None:
        owner = str(getattr(getattr(server, "identity", None), "name", "") or "the owner device")
        _audit(server, worker, network_id, device_id, "unknown", "mac_only")
        raise ForgeRefusal(
            "mac_only",
            f"This is not available from here. Merging and approving happen on {owner}. "
            "Ask the manager session there.",
            owner=owner,
        )
    fields = frame.get("fields", {})
    request_id = frame.get("request_id", "")
    if (
        not isinstance(fields, dict)
        or not isinstance(request_id, str)
        or not _REQUEST_ID.fullmatch(request_id)
    ):
        raise ForgeRefusal("forge_error", "the request is malformed")

    from local_operator.network.credentials.forge import github_tokens
    from local_operator.network.credentials.forge.jobs import UploadPending

    def run(job: Any) -> dict[str, Any]:
        context = OperationContext(server, worker, network_id, device_id, job, request_id)
        outcome = "forge_error"

        def still_on() -> None:
            job.check()
            context.recheck()

        try:
            # It may have waited in the queue while the switch went off.
            context.recheck()
            # GitHub tokens made for this job end with it, however it ends.
            with github_tokens.scope(worker.name, device_id, still_on) as end_tokens:
                job.on_kill = end_tokens
                result = handler(context, dict(fields))
            outcome = "ok"
            return result
        except UploadPending:
            outcome = ""  # it runs again when the upload is in, and is recorded then
            raise
        except ForgeConfigError:
            raise ForgeRefusal(
                "forge_error", "the forge workers on the owner device are not configured correctly"
            ) from None
        except ForgeRefusal as exc:
            outcome = str(exc.params.get("outcome") or exc.code)
            raise
        except Exception as exc:  # noqa: BLE001
            # Only the type: the text of a git or HTTP failure can quote a credential.
            logger.warning("forge: %s failed (%s)", verb, type(exc).__name__)
            raise ForgeRefusal("forge_error", "the owner device could not finish this") from None
        finally:
            if outcome:
                _audit(server, worker, network_id, device_id, str(verb), outcome)

    replay_id = _replay_id(request_id, network_id, str(verb), fields)
    started = jobs_for_relay(server).start(worker, device_id, verb, run, replay_id)
    return {"job": _seal(str(started["job"]), worker, network_id, device_id)}


def _replay_id(request_id: str, network_id: str, verb: str, fields: dict[str, Any]) -> str:
    """The id under which the pool may answer a repeated start with the earlier job.

    The pool never sees the fields, so they are part of the id: the same ``request_id`` with
    other content is another request and must not get the first one's result.
    """
    if not request_id:
        return ""
    content = json.dumps([request_id, network_id, verb, fields], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def _offset(frame: dict[str, Any]) -> int:
    offset = frame.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ForgeRefusal("forge_error", "the request is malformed")
    return offset


def _chunk(data: Any) -> bytes:
    if not isinstance(data, str):
        raise ForgeRefusal("forge_error", "the request is malformed")
    if len(data) > 4 * (MAX_CHUNK_BYTES // 3 + 1):
        raise ForgeRefusal("too_large", f"one chunk carries at most {MAX_CHUNK_BYTES} bytes")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ForgeRefusal("forge_error", "the request is malformed") from None


def _audit(
    server: Any, worker: ForgeWorker, network_id: str, device_id: str, verb: str, outcome: str
) -> None:
    """One row per operation: who asked, through which worker, and how it ended."""
    try:
        from local_operator.network.audit import AuditEvent

        self_device = str(getattr(getattr(server, "identity", None), "device_id", "") or "")
        server.audit.record(
            AuditEvent(
                event="credential.forge",
                # "unknown": the forge may have done it, so it is neither.
                outcome=outcome if outcome in ("ok", "unknown") else "refused",
                network_id=network_id,
                actor=device_id,
                actor_kind="device",
                subject=workers.forge_key(worker.name),
                detail={
                    "credential_key": workers.forge_key(worker.name),
                    "act": self_device,
                    "sub": device_id,
                    "verb": verb,
                    "code": outcome,
                },
            )
        )
    except Exception:  # noqa: BLE001 — a log that cannot be written is not a refusal
        logger.debug("forge: audit row not written", exc_info=True)
