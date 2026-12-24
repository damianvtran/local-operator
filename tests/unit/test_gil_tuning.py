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


def test_both_interactive_entry_points_call_the_tuning() -> None:
    """A silent deletion at either entry point would leave the serving loop on 5 ms."""
    from local_operator import cli
    from local_operator.session.runtime import process

    for owner, name in ((cli, "_serve_command"), (process, "amain")):
        source = inspect.getsource(getattr(owner, name))
        assert "tune_interactive_switch_interval()" in source, f"{owner.__name__}.{name}"
        assert "gil_tuning" in source
