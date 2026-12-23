"""The one way a test waits for a session runtime's discovery record.

A runtime applies a record change on the loop that made it and writes the file
from the publisher's own thread, so "the push finished" does not mean "the file
says so". A test that reads the file after such a change waits here first.

This is the publisher's own completion signal, not a poll: it resolves when the
updates made SO FAR have been written. A change that was never requested is not
waited for, so a test whose subject is "this change reaches the record" still
fails when it does not.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from local_operator.session.runtime.server import RuntimeServer


async def record_settled(server: RuntimeServer) -> None:
    """Return once every record update ``server`` has made so far is on disk."""
    settled = server.record_settled()
    assert settled is not None, "the runtime has no published record"
    await asyncio.wait_for(asyncio.wrap_future(settled), 10)
