"""High-confidence wording for first-party plugin setup, not for using mail tools."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

PluginSetupAction = Literal["install", "connect", "add"]


@dataclass(frozen=True)
class PluginSetupIntent:
    action: PluginSetupAction
    bundles: frozenset[str]


# Anchor on a direct request and the service as its object. A mail subject, a
# pasted command, a reauth message or a request to set up a Gmail filter is not
# a request to start OAuth. Explicit tool/guide reads aren't subject to this hint.
_PREFIX = re.compile(
    r"\A(?:please\s+)?(?:(?:can|could|would) you\s+(?:please\s+)?|"
    r"(?:i (?:want|need|would like)|i['’]d like) to\s+)?(?:help me\s+)?"
    r"(?P<verb>connect|set up|install|enable|link|(?:sign|log) (?:me )?in(?:to| to| with)|add)\s+"
    r"(?P<other>(?:(?:my |a )?(?:second|another|additional|new)\s+))?"
    r"(?:the |my |our |an? )?(?:(?:work|personal)\s+)?",
    re.I,
)
_SERVICE = re.compile(
    r"(?P<google>gmail|google[- ]workspace)|(?P<microsoft>outlook|microsoft[- ]365|office[- ]365)",
    re.I,
)
_OBJECT_END = re.compile(
    r"(?:\s+(?:account|plugin))?(?=\s*(?:$|[,.?!;])|\s+"
    r"(?:and|also|too|please|(?:in|on|to) (?:local operator|lop)|"
    r"for me|with|including|plus|so (?:that )?i)\b)",
    re.I,
)
_NEXT = re.compile(r"\s*(?:,\s*(?:and\s+)?|\s+and\s+)(?:my |our |the )?", re.I)
_CONJUNCTION = re.compile(r"\s+(?:and|also)\s+", re.I)
# These phrases can explicitly request a new grant, but they are not the same
# thing as repairing/replacing an existing one. Do not route the latter here.
_REAUTH = re.compile(
    r"\b(?:reauth\w*|re[- ]?connect|sign (?:back in|in again)|log (?:back in|in again))\b", re.I
)
_NEGATED_SETUP = re.compile(
    r"\b(?:don['’]t|do not|never|skip|cancel)\s+"
    r"(?:connect|set up|install|enable|link|sign in|log in)\b",
    re.I,
)
_OPTION_CLAUSE = re.compile(
    r"\s*,?\s+(?:with(?: access to)?|including|plus|and allow)\s+([^.!?;\"“”]+)(?=$|[.!?;])",
    re.I,
)
_OPTION_SEPARATOR = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.I)
_SEND_WORDS = r"(?:send(?:ing)? (?:e-?mails?|mail|messages)|mail send(?:ing)?)"
_OPTION_TERMS = {
    "gmail_send": re.compile(rf"(?:gmail_send|{_SEND_WORDS})", re.I),
    "mail_send": re.compile(rf"(?:mail_send|{_SEND_WORDS})", re.I),
    "calendar": re.compile(r"calendar(?: access)?", re.I),
    "drive": re.compile(r"(?:google )?drive(?: access)?", re.I),
    "onedrive": re.compile(r"onedrive(?: access)?", re.I),
    "sharepoint": re.compile(r"sharepoint(?: access)?", re.I),
}
_GOOGLE_OPTIONS = ("gmail_send", "calendar", "drive")
_MICROSOFT_OPTIONS = ("mail_send", "calendar", "onedrive", "sharepoint")


def _grant_bundles(text: str, pos: int, *, google: bool) -> frozenset[str]:
    # Only an affirmative grant clause attached to THIS service counts, and
    # every item must be a complete recognized permission. A later reminder,
    # code/quote, another service's options or a negative never widens OAuth.
    clause = _OPTION_CLAUSE.match(text, pos)
    if clause is None:
        return frozenset()
    terms = _GOOGLE_OPTIONS if google else _MICROSOFT_OPTIONS
    granted: set[str] = set()
    for item in _OPTION_SEPARATOR.split(clause[1].strip()):
        match = next((bundle for bundle in terms if _OPTION_TERMS[bundle].fullmatch(item)), None)
        if match is None:
            return frozenset()
        granted.add(match)
    return frozenset(granted)


def requested_plugin_setup(text: str) -> dict[str, PluginSetupIntent]:
    """Name the directly requested built-ins; do not infer from a bare service mention."""
    text = " ".join(text.strip().split())
    if _REAUTH.search(text) or _NEGATED_SETUP.search(text):
        return {}
    requests: dict[str, PluginSetupIntent] = {}
    pos = 0
    while prefix := _PREFIX.match(text[pos:]):
        verb = prefix["verb"].casefold()
        other = bool(prefix["other"])
        action: PluginSetupAction = (
            "install" if verb in {"install", "enable"} else "add" if other else "connect"
        )
        pos += prefix.end()
        while service := _SERVICE.match(text, pos):
            end = _OBJECT_END.match(text, service.end())
            if end is None:
                return requests
            google = bool(service["google"])
            plugin_id = "google-workspace" if google else "microsoft-365"
            pos = end.end()
            requests[plugin_id] = PluginSetupIntent(
                action, _grant_bundles(text, pos, google=google)
            )
            joined = _NEXT.match(text, pos)
            if joined is None or _SERVICE.match(text, joined.end()) is None:
                break
            pos = joined.end()
        conjunction = _CONJUNCTION.match(text, pos)
        if conjunction is None:
            break
        pos = conjunction.end()
    return requests
