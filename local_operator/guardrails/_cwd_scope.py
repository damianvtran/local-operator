"""Lifetime of a failed lsof probe, without importing provenance on cheap calls."""

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(slots=True)
class CwdInspection:
    # Context copies share this object. Closing it also disarms copies retained
    # by tasks past the checkpoint; resetting the parent's token alone cannot.
    active: bool = True
    timeout: str = ""


CWD_INSPECTION: ContextVar[CwdInspection | None] = ContextVar("guard_cwd_inspection", default=None)
