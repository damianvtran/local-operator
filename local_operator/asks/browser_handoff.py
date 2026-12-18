"""Redacted, non-authorizing browser shortcut metadata for queued asks."""

from __future__ import annotations

import re
from collections.abc import Mapping
from hashlib import sha256
from ipaddress import IPv4Address, IPv6Address
from urllib.parse import urlsplit

# The desktop allocates positive JS safe integers, written in decimal. Match the
# public label separately from the capability so a wire reader can reject the latter.
_UI_SURFACE = r"ui:[1-9][0-9]{0,15}"
_UI_HANDLE = re.compile(rf"({_UI_SURFACE}):[A-Za-z0-9_-]+")
_MAX_SAFE_TAB_ID = 2**53 - 1


def _valid_surface(surface: str) -> bool:
    return bool(re.fullmatch(_UI_SURFACE, surface)) and int(surface[3:]) <= _MAX_SAFE_TAB_ID


def _http_origin(url: str) -> str:
    """Project a browser-observed URL to the desktop's serialized HTTP(S) origin."""
    try:
        parts = urlsplit(url)
        scheme, host, port = parts.scheme, parts.hostname, parts.port
        if scheme not in ("http", "https") or not host:
            return ""
        if ":" in host:
            # Scoped IPv6 literals are not valid browser URL hosts.
            if "%" in host:
                return ""
            host = f"[{IPv6Address(host).compressed}]"
        elif not re.fullmatch(r"[a-z0-9_.-]+", host):
            # Browser-reported IDNs are already Punycode. Don't guess at an
            # ambiguous or non-serialized host and advertise a different origin.
            return ""
        elif re.fullmatch(r"[0-9]+|0x[0-9a-f]*", host.rstrip(".").rsplit(".", 1)[-1]):
            # Browsers serialize numeric hosts as dotted IPv4. Refuse aliases
            # rather than projecting an origin the live tab cannot match.
            host = str(IPv4Address(host))
    except ValueError:
        return ""
    default = 443 if scheme == "https" else 80
    return f"{scheme}://{host}" + (f":{port}" if port is not None and port != default else "")


def owned_tab_label(handle: str) -> str:
    """Validate the private embedded-browser handle before an ownership read."""
    match = _UI_HANDLE.fullmatch(handle)
    return match[1] if match is not None and _valid_surface(match[1]) else ""


def for_owned_tab(handle: str, observed_url: str) -> dict[str, str] | None:
    """Build only from a private embedded-browser handle and its observed page."""
    surface = owned_tab_label(handle)
    origin = _http_origin(observed_url) if surface else ""
    if not origin:
        return None
    # The fingerprint distinguishes recycled tab IDs; it never drives or opens
    # a tab. The desktop must independently match the live owner, tab and origin.
    return {
        "surface": surface,
        "origin": origin,
        "key": sha256(handle.encode("utf-8")).hexdigest(),
    }


def browser_handoff_shape(value: object) -> dict[str, str] | None:
    """Allowlist the public metadata; do not coerce malformed or private values."""
    if not isinstance(value, Mapping):
        return None
    surface, origin, key = (value.get(k) for k in ("surface", "origin", "key"))
    if not isinstance(surface, str) or not _valid_surface(surface):
        return None
    if not isinstance(origin, str) or not origin or _http_origin(origin) != origin:
        return None
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        return None
    return {"surface": surface, "origin": origin, "key": key}
