"""Controller-local OSWorld launch admission. Also staged beside the native manager.

Keep this module stdlib-only: native controllers don't import the adapter or
inherit its environment. Only the offline initializer may create a ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUN = "OSWORLD_RUN_ID"
LEDGER = "OSWORLD_FLEET_LEDGER"
HOURS = "OSWORLD_INSTANCE_HOURS"
TRIAL = "OSWORLD_GP3_TRIAL_MIBPS"
EPISODE = "OSWORLD_EPISODE_ID"
BASELINE = 1000


class FleetError(ValueError):
    """Admission refused before RunInstances."""


def _identifier(name: str, value: str) -> str:
    # Public tag values; exclude whitespace, wildcard filters and tag delimiters.
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,255}", value):
        raise FleetError(f"missing or invalid {name}")
    return value


@dataclass(frozen=True)
class Fleet:
    run: str
    ledger: Path
    hours: int
    throughput: int

    @classmethod
    def parse(cls, values: Mapping[str, str]) -> Fleet:
        run = _identifier(RUN, values.get(RUN, ""))
        ledger = Path(values.get(LEDGER, ""))
        if not ledger.is_absolute():
            raise FleetError(f"{LEDGER} must be an absolute controller path")
        hours = values.get(HOURS, "")
        if not re.fullmatch(r"[1-9][0-9]*", hours):
            raise FleetError(f"{HOURS} must be positive whole instance-hours")
        throughput = BASELINE
        if TRIAL in values:
            trial = values[TRIAL]
            # gp3's included minimum through strictly below the matched baseline.
            if not re.fullmatch(r"[1-9][0-9]{2}", trial) or int(trial) < 125:
                raise FleetError(f"{TRIAL} must be 125..999 MiB/s")
            throughput = int(trial)
        return cls(run, ledger, int(hours), throughput)

    def initialize(self) -> None:
        # Never truncate a live ledger, even when two controllers race to init.
        self.ledger.touch(mode=0o600, exist_ok=False)
        with closing(sqlite3.connect(self.ledger)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE fleet (run TEXT PRIMARY KEY, hours INTEGER, mibps INTEGER)")
            db.execute(
                "INSERT INTO fleet VALUES (?, ?, ?)", (self.run, self.hours, self.throughput)
            )
            db.execute(
                "CREATE TABLE leases (episode TEXT NOT NULL, replaces TEXT NOT NULL, "
                "seconds INTEGER NOT NULL, PRIMARY KEY (episode, replaces))"
            )

    def reserve(self, episode: str, seconds: int, *, replaces: str = "") -> None:
        """Charge once, after local preflight but BEFORE any potentially ambiguous send."""
        _identifier(EPISODE, episode)
        if type(seconds) is not int or seconds <= 0:
            raise FleetError("a positive TTL in seconds is required")
        # mode=rw prevents a missing mount or typo resetting the budget. Serialize
        # the read/check/insert, not boot or the timed episode. Never refund on
        # exceptions or early teardown: the caller cannot prove AWS didn't bill.
        uri = self.ledger.as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT run, hours, mibps FROM fleet").fetchall() != [
                (self.run, self.hours, self.throughput)
            ]:
                raise FleetError("fleet run, instance-hours or throughput mismatch")
            # Only a fresh episode can start a chain. Each old guest buys at
            # most one successor, even if two setup retries race to replace it.
            claimed = "SELECT 1 FROM leases WHERE episode = ? AND replaces = ?"
            if replaces and not db.execute(claimed, (episode, "")).fetchone():
                raise FleetError("replacement has no original episode reservation")
            if db.execute(claimed, (episode, replaces)).fetchone():
                raise FleetError("episode already reserved; reconcile before retrying")
            used = db.execute("SELECT coalesce(sum(seconds), 0) FROM leases").fetchone()[0]
            if used + seconds > self.hours * 3600:
                raise FleetError("fleet instance-hour budget exhausted")
            db.execute("INSERT INTO leases VALUES (?, ?, ?)", (episode, replaces, seconds))

    def tags(self) -> dict[str, str]:
        tags = {"osworld:run": self.run}
        if self.throughput != BASELINE:
            tags["osworld:gp3-trial-mibps"] = str(self.throughput)
        return tags


def native_launch(
    params: dict[str, Any],
    ttl_seconds: int,
    enabled: bool,
    role: str,
    *,
    parent: tuple[str, dict[str, Any]] | None = None,
) -> None:
    """Finalize the pinned one-guest request in place; never claim adapter ownership."""
    if not enabled or not role.strip():
        raise FleetError("native AWS requires ENABLE_TTL and AWS_SCHEDULER_ROLE_ARN")
    fleet = Fleet.parse(os.environ)
    episode = _identifier(EPISODE, os.getenv(EPISODE, ""))
    identity = f"osworld|{fleet.run}|{episode}"
    replaces = ""
    if parent is not None:
        old_id, instance = parent
        replaces = _identifier("parent instance", old_id)
        owner = {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}
        if (
            instance.get("InstanceId") != old_id
            or owner.get("osworld:run") != fleet.run
            or owner.get("osworld:episode") != episode
            or "lop:adapter" in owner
        ):
            raise FleetError("refusing to replace a guest not owned by this native episode")
        identity += f"|{old_id}"
    params["ClientToken"] = hashlib.sha256(identity.encode()).hexdigest()
    root = params["BlockDeviceMappings"][0]["Ebs"]
    root.update(Throughput=fleet.throughput, DeleteOnTermination=True)
    tags = [{"Key": key, "Value": value} for key, value in fleet.tags().items()]
    tags.append({"Key": "osworld:episode", "Value": episode})
    if replaces:
        tags.append({"Key": "osworld:replaces", "Value": replaces})
    # The pinned request optionally already has a Name on the instance only.
    specs = params.setdefault("TagSpecifications", [])
    if not specs:
        specs.append({"ResourceType": "instance", "Tags": []})
    specs[0]["Tags"].extend(tags)
    specs.append({"ResourceType": "volume", "Tags": tags})
    fleet.reserve(episode, ttl_seconds, replaces=replaces)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Initialize one new OSWorld fleet ledger").parse_args()
    Fleet.parse(os.environ).initialize()
