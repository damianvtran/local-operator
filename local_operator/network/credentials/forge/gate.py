"""The two checks every forge operation passes on the owner: the switch and the repository."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import unquote

from local_operator.network.credentials.forge import workers
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.workers import ForgeWorker

logger = logging.getLogger(__name__)

_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


def access_off(server: Any, name: str) -> ForgeRefusal:
    """The one answer to "off", "not configured" and "no such worker".

    One sentence for all three: a borrower must not learn which workers exist here.
    """
    owner = str(getattr(getattr(server, "identity", None), "name", "") or "the owner device")
    return ForgeRefusal(
        "access_off",
        f"{name or 'this'} access is off for this device. Turn it on in Mesh on {owner}.",
        worker=name,
        owner=owner,
    )


def is_open(server: Any, network_id: str, device_id: str, name: str) -> bool:
    """Whether the switch for ``name`` is on for ``device_id``, read from disk now.

    Every condition is re-read because an operation can outlast any of them: the holder row,
    a denial a revoke recorded before it reached that row, membership, the right to use lent
    credentials at all, and the panic latch. Anything unreadable is off, and so is a GitHub
    worker while GitHub workers are off here.
    """
    from local_operator.network.credentials import consent
    from local_operator.network.credentials.placement import PlacementDocument
    from local_operator.network.credentials.sync import (
        _member_is_active,
        _network_record,
    )

    self_device = str(getattr(getattr(server, "identity", None), "device_id", "") or "")
    if not (network_id and device_id and self_device and name) or device_id == self_device:
        return False
    root = server.root
    key = workers.forge_key(name)
    try:
        record = _network_record(root, network_id)
        if record is None or record.trust != "active":
            return False
        if not _member_is_active(root, network_id, device_id):
            return False
        # New frames need this right to get here; work that has begun loses it here too.
        member = record.member(device_id)
        if member is None or not member.has("broker_credential"):
            return False
        entry = PlacementDocument.load(network_id, root, self_device=self_device).entry(key)
        # A row this device does not own is a peer's claim, whatever holders it lists.
        if entry is None or entry.owner_device != self_device:
            return False
        holder = entry.holder(device_id)
        if holder is None or holder.scope != "device":
            return False
        consent.check_borrow(network_id, self_device, device_id, key, {}, root)
    except Exception:  # noqa: BLE001 — a switch that cannot be read is off
        logger.debug("forge: the switch for %s could not be read as on", key, exc_info=True)
        return False
    # Last, so that only a device with access can learn of a broken configuration.
    worker = workers.load_workers(root).get(name)
    return worker is not None and workers.is_kind_on(worker, root)


def require_open(server: Any, network_id: str, device_id: str, worker: ForgeWorker) -> None:
    """Refuse unless ``worker`` is switched on for ``device_id`` right now.

    ``device_id`` comes from the authenticated link. A worker whose configuration changed
    since the operation began is off too: its checks were made for the old one.
    """
    if (
        not is_open(server, network_id, device_id, worker.name)
        or workers.load_workers(server.root).get(worker.name) != worker
    ):
        raise access_off(server, worker.name)


def canonical_repo(worker: ForgeWorker, raw: str) -> str:
    """``raw`` as this worker's ``owner/…/repo`` path, or a ``wrong_org`` refusal.

    Takes a path, never a URL. The forge may still know the repository under another path (a
    rename or transfer): compare the path the forge reports with this function too.
    """
    text = raw if isinstance(raw, str) else ""
    path = text.removesuffix(".git")
    segments = path.split("/")
    if (
        len(text) > 1024
        # An encoded path would be read once here and once more by the forge.
        or unquote(text) != text
        or not all(_SEGMENT.fullmatch(part) for part in segments)
        or len(segments) <= worker.owner.count("/") + 1
        or not workers._is_within(path, worker.owner)
        or (worker.kind == "github" and len(segments) != 2)
    ):
        raise ForgeRefusal(
            "wrong_org",
            f"{worker.login} works only in {worker.host}/{worker.owner}. Nothing was sent.",
            host=worker.host,
            owner=worker.owner,
        )
    # The configured spelling of the owner, so one repository has one mirror and one lock.
    rest = segments[worker.owner.count("/") + 1 :]
    return "/".join((worker.owner, *rest))
