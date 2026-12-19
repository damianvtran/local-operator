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


# This is an authority grammar, not an intent classifier: every word must be
# consumed by an affirmative setup command. Never authorize a prefix followed by
# arbitrary prose (including corrections, capabilities or quoted instructions).
_GREETING = re.compile(r"(?:hey|hi|hello)[,!] +", re.I)
_PREFIX = re.compile(
    r"(?:please )?(?:(?:can|could|would) you (?:please )?|"
    r"(?:i (?:want|need|would like)|i['’]d like) to )?(?:help me )?"
    r"(?P<verb>connect(?: to)?|set ?up|install|enable|link(?: to)?|"
    r"(?:sign|log) (?:me )?in(?:to| to| with)|add) "
    r"(?P<other>(?:(?:my |a )?(?:second|another|additional|new) ))?"
    r"(?:the |my |our |an? )?(?:(?:work|personal) )?",
    re.I,
)
_SERVICE = re.compile(
    r"(?P<google>gmail|google[- ]workspace)|(?P<microsoft>outlook|microsoft[- ]365|office[- ]365)",
    re.I,
)
_OBJECT_END = re.compile(
    r"(?: (?:e-?mail|mail|inbox)(?![\w-]))?(?: (?P<object>account|plugin|integration)(?![\w-]))?",
    re.I,
)
_OBJECT_DETERMINER = re.compile(r"(?:my |our |the )", re.I)
_NEXT = re.compile(r"(?: *, *(?:and )?| and )", re.I)
_OPTION_CLAUSE = re.compile(r" *,? +(?:with(?: access to)?|including|plus|and allow) +", re.I)
_MODIFIERS = re.compile(r"(?: (?:in|on|to) (?:local operator|lop))?(?: for me)?(?: too)?", re.I)
_END = re.compile(r"(?:,? please)?[.!?]?", re.I)
_SEND_WORDS = r"(?:send(?:ing)? (?:e-?mails?|mail|messages)|mail send(?:ing)?)"
_OPTION_TERMS = {
    # Mail is already the minimum grant. Accept explicit mail-only wording as
    # part of the command without treating it as any optional permission.
    "mail": re.compile(
        r"(?:(?:e-?mail|mail|inbox)(?: access)?(?: only)?|only (?:e-?mail|mail|inbox)(?: access)?)",
        re.I,
    ),
    "gmail_send": re.compile(rf"(?:gmail_send|{_SEND_WORDS})", re.I),
    "mail_send": re.compile(rf"(?:mail_send|{_SEND_WORDS})", re.I),
    "calendar_readonly": re.compile(
        r"(?:calendar_readonly|"
        r"read[- ]?only (?:google )?calendar|"
        r"(?:google )?calendar read[- ]?only)(?: access)?",
        re.I,
    ),
    "calendar": re.compile(r"calendar(?: access)?", re.I),
    "drive": re.compile(r"(?:google )?drive(?: access)?", re.I),
    "onedrive": re.compile(r"onedrive(?: access)?", re.I),
    "sharepoint": re.compile(r"sharepoint(?: access)?", re.I),
}
_GOOGLE_OPTIONS = ("gmail_send", "calendar_readonly", "calendar", "drive")
_MICROSOFT_OPTIONS = ("mail_send", "calendar", "onedrive", "sharepoint")


def _grant_bundles(text: str, pos: int, *, google: bool) -> tuple[int, frozenset[str]] | None:
    clause = _OPTION_CLAUSE.match(text, pos)
    if clause is None:
        return pos, frozenset()
    terms = (*(_GOOGLE_OPTIONS if google else _MICROSOFT_OPTIONS), "mail")
    granted: set[str] = set()
    mail_only = False
    pos = clause.end()
    while True:
        for bundle in terms:
            match = _OPTION_TERMS[bundle].match(text, pos)
            if match and (match.end() == len(text) or text[match.end()] in " ,.!?"):
                break
        else:
            return None
        assert match is not None
        if bundle != "mail":
            granted.add(bundle)
        elif "only" in match[0].casefold():
            mail_only = True
        pos = match.end()
        joined = _NEXT.match(text, pos)
        # Leave the next service or setup command for the outer parser; grant
        # language applies only to the service beside it.
        if joined is None or not any(_OPTION_TERMS[b].match(text, joined.end()) for b in terms):
            break
        pos = joined.end()
    return None if mail_only and granted else (pos, frozenset(granted))


def requested_plugin_setup(text: str) -> dict[str, PluginSetupIntent]:
    """Accept only complete, unambiguous owner commands for curated services."""
    text = " ".join(text.split())
    greeting = _GREETING.match(text)
    pos = greeting.end() if greeting else 0
    requests: dict[str, PluginSetupIntent] = {}
    action: PluginSetupAction | None = None
    while True:
        prefix = _PREFIX.match(text, pos)
        if prefix:
            verb = prefix["verb"].casefold()
            if verb in {"install", "enable"}:
                if prefix["other"]:
                    return {}
                action = "install"
            elif prefix["other"]:
                action = "add"
            else:
                # “Add my Gmail plugin” is normal first-time setup. The verb
                # alone does not authorize opening a second account grant.
                action = "connect"
            pos = prefix.end()
        else:
            # Do not carry extra-account authority onto a different provider
            # that the owner did not explicitly ask to add a second account to.
            if action == "add":
                return {}
            determiner = _OBJECT_DETERMINER.match(text, pos)
            if determiner:
                pos = determiner.end()
        service = _SERVICE.match(text, pos)
        if service is None or action is None:
            return {}
        google = bool(service["google"])
        plugin_id = "google-workspace" if google else "microsoft-365"
        if plugin_id in requests:
            return {}
        pos = service.end()
        end = _OBJECT_END.match(text, pos)
        assert end is not None
        if action == "add" and (end["object"] or "").casefold() != "account":
            return {}
        options = _grant_bundles(text, end.end(), google=google)
        if options is None:
            return {}
        pos, bundles = options
        if action == "install" and bundles:
            return {}
        requests[plugin_id] = PluginSetupIntent(action, bundles)
        modifiers = _MODIFIERS.match(text, pos)
        assert modifiers is not None
        pos = modifiers.end()
        if _END.fullmatch(text, pos):
            return requests
        joined = _NEXT.match(text, pos)
        if joined is None:
            return {}
        pos = joined.end()
