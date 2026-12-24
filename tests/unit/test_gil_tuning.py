"""The interactive GIL-slice tuning stays a short, idempotent, opt-respecting change."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Iterator

import pytest

from local_operator.gil_tuning import (
    INTERACTIVE_SWITCH_INTERVAL_S,
    tune_interactive_switch_interval,
)


@pytest.fixture(autouse=True)
def _restore_switch_interval() -> Iterator[None]:
    previous = sys.getswitchinterval()
    yield
    sys.setswitchinterval(previous)


def test_tuning_shortens_the_default_and_returns_the_effective_interval() -> None:
    sys.setswitchinterval(0.005)
    assert tune_interactive_switch_interval() == pytest.approx(INTERACTIVE_SWITCH_INTERVAL_S)
    assert sys.getswitchinterval() == pytest.approx(INTERACTIVE_SWITCH_INTERVAL_S)


def test_a_shorter_operator_interval_is_respected_not_widened() -> None:
    sys.setswitchinterval(0.0005)
    assert tune_interactive_switch_interval() == pytest.approx(0.0005)
    assert sys.getswitchinterval() == pytest.approx(0.0005)


def test_tuning_is_idempotent() -> None:
    sys.setswitchinterval(0.005)
    first = tune_interactive_switch_interval()
    second = tune_interactive_switch_interval()
    assert first == second == pytest.approx(INTERACTIVE_SWITCH_INTERVAL_S)


def test_every_long_running_serving_loop_calls_the_tuning() -> None:
    """A silent deletion at any entry point would leave that serving loop on 5 ms.

    ``server.app.lifespan`` is the server's own wrapper: it covers both the
    normal serve process and a uvicorn ``--reload`` child, which imports the
    app directly and never runs ``_serve_command``.
    """
    from local_operator.mobile import service as mobile_service
    from local_operator.network import relay
    from local_operator.server import app as server_app
    from local_operator.session.runtime import process

    for owner, name in (
        (server_app, "lifespan"),
        (process, "amain"),
        (mobile_service, "amain"),
        (relay, "amain"),
    ):
        source = inspect.getsource(getattr(owner, name))
        assert "tune_interactive_switch_interval()" in source, f"{owner.__name__}.{name}"
        assert "gil_tuning" in source
