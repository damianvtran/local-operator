"""Out-of-process Guard v2 sender/seeder for the step-3a tests (not a test module).

Run as ``python _ta3a_child.py '<json>'`` with ``PYTHONPATH`` pointing at EITHER
the build under test or an extracted legacy tree (``git archive v0.118.16``): the
same script then drives that build's own queue and uploader, which is what lets a
test compare the new build against the real shipped client byte for byte and
race two real OS processes. It reads no real config dir: everything it touches
is named in the JSON it is given.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any


class FileKeyStore:
    """Install-key store shared across processes (the real one is an OS keychain)."""

    name = "file"

    def __init__(self, path: str) -> None:
        self._path = Path(path)

    def _read(self) -> dict[str, str]:
        return json.loads(self._path.read_text()) if self._path.exists() else {}

    def load(self, install_id: str) -> str | None:
        return self._read().get(install_id)

    def store(self, install_id: str, secret_hex: str) -> None:
        data = self._read()
        data[install_id] = secret_hex
        self._path.write_text(json.dumps(data))

    def delete(self, install_id: str) -> None:
        data = self._read()
        data.pop(install_id, None)
        self._path.write_text(json.dumps(data))


def _seed(cfg: dict[str, Any]) -> dict[str, Any]:
    from local_operator.guard.v2_queue import GuardV2Queue

    queue = GuardV2Queue(cfg["config_dir"], clock=lambda: float(cfg["now"]))
    inserted = 0
    for batch in cfg["batches"]:
        inserted += queue.promote(**batch)
    return {"inserted": inserted}


def _flush(cfg: dict[str, Any]) -> dict[str, Any]:
    from pydantic import SecretStr

    from local_operator.clients.radient import RadientClient
    from local_operator.guard import work_runtime as WR

    fixed = cfg.get("fixed_ts")
    if fixed is not None:
        import secrets

        def fixed_token_hex(nbytes: int = 16) -> str:
            return "ab" * nbytes  # deterministic nonce => byte-equal wire

        secrets.token_hex = fixed_token_hex

    park_dir = cfg.get("park_dir")
    if cfg.get("enable_names"):
        # TEST-ONLY: the one way to reach the enabled branch. No shipped module does this.
        # NOTE what the stub below bypasses: ``_names_permitted`` is the SECOND lock (the live
        # consent must hold the ``team_attribution`` scope, which the local vocabulary cannot
        # hold in 3a). Replacing it with ``True`` means the child-process tests prove the
        # named dispatch plumbing (gate, re-check, handoff, fail closed) and nothing about
        # scope gating; that lock is only pinned in-process (disabled-flush test).
        from local_operator.guard import team_names

        team_names._ENABLED = True
        WR.WorkV2Uploader._names_permitted = staticmethod(lambda consent: True)
    if cfg.get("org_team_id"):
        from local_operator.guard import work_scope as WS

        owners = {cfg["org_team_id"]: cfg["tenant"]}
        WS._load_verified_team_org_owners = lambda _root: (owners, set(), False)

    class Uploader(WR.WorkV2Uploader):
        def _before_dispatch(self) -> None:  # absent on legacy trees: never called there
            if not park_dir:
                return
            Path(park_dir, "parked").write_text(str(os.getpid()))
            deadline = time.monotonic() + 60
            while not Path(park_dir, "go").exists() and time.monotonic() < deadline:
                time.sleep(0.01)

    key_store = FileKeyStore(cfg["key_file"])
    up = Uploader(
        cfg["config_dir"],
        transport_factory=lambda: (
            RadientClient(api_key=SecretStr("child-bearer"), base_url=cfg["base_url"]),
            cfg["account"],
        ),
        key_store=key_store,
        clock=(lambda: float(fixed)) if fixed is not None else time.time,
    )
    t0 = time.monotonic()
    report = up.flush_destination(cfg["account"], cfg["tenant"], cfg["install"])
    return {
        "sent_batches": report.sent_batches,
        "sent_traces": report.sent_traces,
        "results": list(report.results),
        "skipped": report.skipped,
        "elapsed_s": round(time.monotonic() - t0, 4),
        "pid": os.getpid(),
    }


def _consent_ops(cfg: dict[str, Any]) -> dict[str, Any]:
    """What an older client does to a store another build wrote: read, decline, fully revoke."""

    from local_operator.guard.consent import ConsentOffer, GuardConsentHost

    host = GuardConsentHost(
        cfg["config_dir"], transport=None, mirror=False, key_store=FileKeyStore(cfg["key_file"])
    )
    out: dict[str, Any] = {"live_before": [c["tenant"] for c in host.live_consents()]}
    if cfg.get("decline_offer"):
        offer = ConsentOffer.from_wire(cfg["decline_offer"])
        host.offer(offer)
        host.decline(offer.tenant, offer.collection_rev, surface="tui")
        out["declined"] = sorted(host.declined_scopes(offer.tenant)) or ["org"]
    if cfg.get("revoke"):
        out["revoke"] = host.revoke(cfg["tenant"]).status
    out["live_after"] = [c["tenant"] for c in host.live_consents()]
    return out


if __name__ == "__main__":
    request = json.loads(sys.argv[1])
    out = {"seed": _seed, "flush": _flush, "consent_ops": _consent_ops}[request["mode"]](request)
    print("CHILD_JSON " + json.dumps(out))
