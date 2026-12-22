"""Recognize a whole, explicit Computer app request, never a substring or path."""

from __future__ import annotations

import plistlib
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# This is a candidate for exact installed-name lookup, NOT authority to launch.
# In particular don't interpret a prefix of a multi-step instruction, a URL,
# a bundle identifier, a document, or a shell argument as an app name.
_REQUEST = re.compile(
    r"(?:hey[,!.?]? )?(?:please,? )?(?:(?:can|could|would|will) you (?:please )?)?"
    r"(?P<verb>open(?: up)?|launch|focus(?: on)?|switch to) (?:the )?"
    r"(?P<name>[^\W_]+(?:[ -][^\W_]+)*?)(?: app)?(?:,? please)?[.!?。！？]*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AppRequest:
    name: str
    focus_only: bool


def parse_app_request(text: str) -> AppRequest | None:
    if len(text.strip().splitlines()) != 1:
        return None
    match = _REQUEST.fullmatch(" ".join(text.split()))
    if not match or re.search(
        r"\b(?:and|or|then|instead|after|before|unless|if)\b", match["name"], re.IGNORECASE
    ):
        return None
    return AppRequest(match["name"], match["verb"].lower() not in {"open", "open up", "launch"})


def _application_dirs() -> tuple[Path, ...]:
    if sys.platform != "darwin":
        return ()
    return (
        Path("/Applications"),
        Path("/System/Applications"),
        Path("/System/Library/CoreServices"),
        Path.home() / "Applications",
    )


def _iter_app_bundles(root: Path, *, max_depth: int) -> Iterator[Path]:
    """Yield ``*.app`` bundles under ``root`` up to ``max_depth`` subdirs deep.

    Never recurses inside ``*.app`` bundles (skipping ``.app/Contents``), skips
    hidden directories, and skips symlinked subdirectories to avoid cycles.
    """
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = sorted(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            entry_name = entry.name
            if entry_name.startswith("."):
                continue
            if entry_name.endswith(".app"):
                yield entry
                continue
            if depth < max_depth and not entry.is_symlink() and entry.is_dir():
                stack.append((entry, depth + 1))


def installed_app_ids(name: str) -> set[str]:
    """Resolve locally, off-loop. The companion lists running apps only.

    Enumerate standard installation directories, never construct paths from
    speech. Also scans ``~/Applications`` up to depth 2 so CrossOver/Wine
    bottle launchers (e.g. ``~/Applications/CrossOver/<Bottle>/*.app``) are
    discovered without deep recursive walks into ``.app/Contents``. Retain case
    for the native host; policy normalizes separately. Ambiguous names must not
    silently pick a winner in directory order.
    """
    matches: set[str] = set()
    user_apps_dir = Path.home() / "Applications"
    for root in _application_dirs():
        if root == user_apps_dir:
            bundles: Iterator[Path] = _iter_app_bundles(root, max_depth=2)
        else:
            bundles = (
                bundle
                for directory in (root, root / "Utilities")
                for bundle in directory.glob("*.app")
            )
        for bundle in bundles:
            if bundle.stem.casefold() != name.casefold():
                continue
            metadata = bundle / "Contents" / "Info.plist"
            if not metadata.is_file():
                raise ValueError("missing bundle metadata")
            with metadata.open("rb") as stream:
                info = plistlib.load(stream)
            app_id = info.get("CFBundleIdentifier")
            if not isinstance(app_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+", app_id
            ):
                raise ValueError("invalid bundle identifier")
            matches.add(app_id)
    return matches
