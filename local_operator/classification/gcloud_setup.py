"""Whole-message intent for the Cloud CLI setup hint, separate from mail setup."""

from __future__ import annotations

import re

_CLI = r"(?:the )?(?:google cloud cli|gcloud(?: cli)?)"
_SETUP = re.compile(
    r"(?:please )?(?:(?:can|could|would) you (?:please )?)?"
    rf"(?:set up {_CLI}|install {_CLI} and (?:sign|log) (?:me )?in|"
    rf"(?:sign|log) me in(?:to| to| with) {_CLI})"
    r"(?: locally| on this (?:mac|computer|machine))?(?: for me)?(?:,? please)?[.!?]?",
    re.IGNORECASE,
)


def requested_gcloud_setup(text: str) -> bool:
    """A direct setup/sign-in request, not instructions, a quote, or install only."""
    # Consume the entire message. A prefix followed by a hold, a different
    # task, or an account/config override is not the setup this guide covers.
    return _SETUP.fullmatch(" ".join(text.split())) is not None
