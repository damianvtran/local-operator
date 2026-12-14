"""Target-resident desktop MCP server for hybrid GUI + native-tool agents.

Serves a small, benchmark-agnostic set of desktop interaction tools over stdio
MCP (``python -m local_operator.evaluation.desktop_mcp``) so a standard
``local-operator`` session running inside a Linux X11 VM or container can drive
the GUI alongside its native file, shell, Python and subagent tools:

* ``desktop_actions`` — execute a batch of GUI actions in ``model_visible``
  coordinates, capture a fresh bounded screenshot, detect pixel changes, and
  emit ``CAPTURE_CLAIM_META_KEY`` metadata so stale-frame compaction works.
* ``desktop_inspect_region`` — read-only 1:1 native-pixel zoom of a region from
  the cached native screenshot without an extra capture round-trip.
* ``desktop_ui_tree`` — opt-in AT-SPI XML accessibility tree inspection mapped
  into ``model_visible`` coordinates and strictly bounded to ``max_chars``.
* ``start_service`` — launch a persistent background service that survives
  worker exit (``systemd-run --user`` with clean ``Popen(start_new_session)``
  fallback).
* ``ask_user`` — file-bridged clarification channel, registered *only* when
  ``--ask-dir`` is supplied.

All side-effecting backends (screen capture, accessibility fetch, GUI action
execution, service spawning) are injectable through :class:`DesktopMcpRuntime`
so unit tests exercise every tool deterministically without an X11 display.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeGuard

from local_operator.evaluation.adapters.api import bound_screen_frame
from local_operator.evaluation.protocol import FrameGeometry, FrameSize
from local_operator.imaging import (
    IMAGE_MAX_BYTES,
    IMAGE_SCREEN_MAX_EDGE,
    bound_image_for_model,
)
from local_operator.mcp.tool_bridge import CAPTURE_CLAIM_META_KEY
from local_operator.media import sniff_image
from local_operator.redaction_shapes import is_credential_name
from local_operator.tools.shell_env import is_credential_shaped

#: Default MCP server name declared in ``mcp.json``.
SERVER_NAME = "desktop"

#: MCP tool names exported by this server.
DESKTOP_ACTIONS_TOOL = "desktop_actions"
DESKTOP_INSPECT_REGION_TOOL = "desktop_inspect_region"
DESKTOP_UI_TREE_TOOL = "desktop_ui_tree"
START_SERVICE_TOOL = "start_service"
ASK_USER_TOOL = "ask_user"

#: Capture stream identifiers stamped via ``CAPTURE_CLAIM_META_KEY``.
DESKTOP_STREAM_ID = "desktop"
DESKTOP_CROP_STREAM_ID = "desktop_crop"

DEFAULT_SERVICE_PREFIX = "lop-svc"
DEFAULT_SETTLE_S = 0.5
DEFAULT_ASK_TIMEOUT_S = 300.0
DEFAULT_ASK_POLL_S = 0.25
DEFAULT_UI_TREE_MAX_CHARS = 8000
MAX_ACTION_BATCH_SIZE = 64
MAX_WAIT_SECONDS = 30.0
MAX_DRAG_DURATION_S = 10.0
MAX_TYPE_INTERVAL_S = 1.0
MAX_TYPE_CHARS = 10_000
MAX_TYPE_DURATION_S = 200.0
MAX_PASTE_CHARS = 100_000
MAX_HOTKEY_KEYS = 8
MAX_SCROLL_DELTA = 500
MAX_ASK_QUESTION_CHARS = 16000
MAX_A11Y_XML_BYTES = 10 * 1024 * 1024
MAX_SCREENSHOT_BYTES = 50 * 1024 * 1024

_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_SERVICE_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
_COORD_PAIR_RE = re.compile(r"^\s*\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)?\s*$")

_PASSTHROUGH_ENV_VARS = (
    "PATH",
    "DISPLAY",
    "XAUTHORITY",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "WAYLAND_DISPLAY",
    "XDG_SESSION_TYPE",
    "LANG",
    "LC_ALL",
)

_SUPPORTED_ACTIONS = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "move",
        "drag",
        "scroll",
        "type",
        "key",
        "hotkey",
        "paste_text",
        "wait",
        "screenshot",
    }
)

_NON_MUTATING_ACTIONS = frozenset({"screenshot", "wait"})
_MOUSE_BUTTONS = frozenset({"left", "right", "middle"})

# Normalize X11 keysyms and common model spellings into pyautogui key names.
_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "kp_enter": "enter",
    "escape": "esc",
    "control": "ctrl",
    "control_l": "ctrlleft",
    "control_r": "ctrlright",
    "ctl": "ctrl",
    "ctrl_l": "ctrlleft",
    "ctrl_r": "ctrlright",
    "alt_l": "altleft",
    "alt_r": "altright",
    "shift_l": "shiftleft",
    "shift_r": "shiftright",
    "super": "win",
    "super_l": "winleft",
    "super_r": "winright",
    "meta": "win",
    "cmd": "win",
    "command": "win",
    "backspace": "backspace",
    "back_space": "backspace",
    "delete": "delete",
    "del": "delete",
    "insert": "insert",
    "prior": "pageup",
    "page_up": "pageup",
    "pgup": "pageup",
    "next": "pagedown",
    "page_down": "pagedown",
    "pgdn": "pagedown",
    "arrow_up": "up",
    "arrow_down": "down",
    "arrow_left": "left",
    "arrow_right": "right",
    "spacebar": "space",
    " ": "space",
    "plus": "+",
    "minus": "-",
    "equal": "=",
    "slash": "/",
    "backslash": "\\",
    "period": ".",
    "comma": ",",
    "semicolon": ";",
    "colon": ":",
    "bracketleft": "[",
    "bracketright": "]",
    "iso_left_tab": "tab",
    "caps_lock": "capslock",
    "num_lock": "numlock",
    "scroll_lock": "scrolllock",
    "print_screen": "printscreen",
    "kp_add": "add",
    "kp_subtract": "subtract",
    "kp_multiply": "multiply",
    "kp_divide": "divide",
    "grave": "`",
    "asciitilde": "~",
    "apostrophe": "'",
    "quotedbl": '"',
}

# Canonical pyautogui-compatible key names: every single printable ASCII key
# plus standard navigation, editing, modifier, function, numpad, and media keys.
_VALID_KEYS: frozenset[str] = frozenset(chr(code) for code in range(33, 127)) | frozenset(
    {
        "enter",
        "esc",
        "tab",
        "space",
        "backspace",
        "delete",
        "insert",
        "home",
        "end",
        "pageup",
        "pagedown",
        "up",
        "down",
        "left",
        "right",
        "ctrl",
        "ctrlleft",
        "ctrlright",
        "alt",
        "altleft",
        "altright",
        "shift",
        "shiftleft",
        "shiftright",
        "win",
        "winleft",
        "winright",
        "option",
        "optionleft",
        "optionright",
        "fn",
        "capslock",
        "numlock",
        "scrolllock",
        "printscreen",
        "prtsc",
        "prtscr",
        "pause",
        "apps",
        "menu",
        "clear",
        "help",
        "select",
        "execute",
        "print",
        "playpause",
        "nexttrack",
        "prevtrack",
        "stop",
        "volumedown",
        "volumeup",
        "volumemute",
        "browserback",
        "browserforward",
        "browserrefresh",
        "browserhome",
        "browsersearch",
        "browserstop",
        "browserfavorites",
        "add",
        "subtract",
        "multiply",
        "divide",
        "decimal",
        "separator",
        *(f"num{i}" for i in range(10)),
        *(f"f{i}" for i in range(1, 25)),
    }
)

# Roles that are almost always structural noise unless they carry explicit text/name.
_CONTAINER_ROLES = frozenset(
    {
        "desktop",
        "desktop-frame",
        "application",
        "frame",
        "window",
        "dialog",
        "panel",
        "filler",
        "scroll-pane",
        "viewport",
        "grouping",
        "split-pane",
        "layered-pane",
        "root-pane",
        "glass-pane",
        "section",
        "redundant-object",
        "unknown",
    }
)

# Roles treated as interactive/meaningful even when compact.
_INTERACTIVE_ROLES = frozenset(
    {
        "push-button",
        "button",
        "toggle-button",
        "check-box",
        "checkbox",
        "radio-button",
        "combo-box",
        "menu",
        "menu-bar",
        "menu-item",
        "check-menu-item",
        "radio-menu-item",
        "page-tab",
        "tab",
        "text",
        "entry",
        "password-text",
        "spin-button",
        "slider",
        "scroll-bar",
        "link",
        "list-item",
        "tree-item",
        "table-cell",
        "table-column-header",
        "table-row-header",
        "icon",
        "canvas",
        "tool-bar",
        "label",
        "heading",
        "document-web",
        "document-frame",
        "terminal",
        "alert",
        "notification",
        "status-bar",
        "info-bar",
    }
)

_WINDOW_ROLES = frozenset({"frame", "window", "dialog", "alert"})


ScreenCaptureFn = Callable[[], bytes]
A11yFetchFn = Callable[[], str]


class ActionExecutor(Protocol):
    """Pluggable low-level GUI action executor operating in native screen pixels."""

    def click(self, x: int, y: int, *, button: str = "left", clicks: int = 1) -> None: ...

    def move_pointer(self, x: int, y: int) -> None: ...

    def drag(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        *,
        button: str = "left",
        duration: float = 0.3,
    ) -> None: ...

    def scroll(
        self,
        x: int | None,
        y: int | None,
        *,
        delta_x: int = 0,
        delta_y: int = 0,
    ) -> None: ...

    def type_text(self, text: str, *, interval: float = 0.02) -> None: ...

    def paste_text(self, text: str) -> None: ...

    def press_key(self, key: str) -> None: ...

    def hotkey(self, keys: Sequence[str]) -> None: ...


class ServiceLauncher(Protocol):
    """Pluggable background service launcher for ``start_service``."""

    def launch(self, *, unit_name: str, cwd: str, command: str) -> dict[str, Any]: ...


def validate_service_prefix(prefix: str) -> str:
    """Validate that ``prefix`` is systemd-safe and cannot inject CLI flags."""
    if not isinstance(prefix, str) or not _SERVICE_PREFIX_RE.match(prefix):
        raise ValueError(
            "service_prefix must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$ " f"(got {prefix!r})"
        )
    return prefix


def _validate_http_url(url: str, *, label: str) -> str:
    """Restrict HTTP helper endpoints strictly to ``http://`` or ``https://``."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{label} URL must use http:// or https:// scheme (got {url!r})")
    return url


def _is_credential_env_name(name: str) -> bool:
    """Whether an env var name should be stripped before spawning detached services."""
    return is_credential_shaped(name) or is_credential_name(name)


def normalize_key_name(key: str) -> str:
    """Normalize and validate X11 / common model key names into pyautogui identifiers."""
    if key == " ":
        return "space"
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("key must be a non-empty string")
    if len(cleaned) > 1 and "+" in cleaned:
        raise ValueError(
            f"compound key chord {key!r} is not valid as a single key; "
            "use action type 'hotkey' with a list of separate keys (e.g. ['ctrl', 's'])"
        )
    lowered = cleaned.lower()
    normalized = _KEY_ALIASES.get(lowered, lowered)
    if normalized not in _VALID_KEYS:
        raise ValueError(
            f"unknown key {key!r} (normalized {normalized!r}); "
            "supply a valid key name or single printable character"
        )
    return normalized


def _set_x11_clipboard(text: str) -> None:
    """Copy UTF-8 text into the X11 CLIPBOARD selection via ``xclip`` or ``xsel``."""
    payload = text.encode("utf-8")
    candidates: list[list[str]] = []
    if shutil.which("xclip"):
        candidates.append(["xclip", "-selection", "clipboard", "-in"])
    if shutil.which("xsel"):
        candidates.append(["xsel", "-b", "-i"])
    if not candidates:
        raise RuntimeError("clipboard paste requires 'xclip' or 'xsel' on PATH; neither was found")
    last_error = ""
    for argv in candidates:
        # Redirect stdout/stderr to DEVNULL: xclip forks a background clipboard
        # owner that inherits open pipes, which would make capture_output=True
        # hang until the timeout expires.
        try:
            completed = subprocess.run(
                argv,
                input=payload,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
            )
        except subprocess.TimeoutExpired:
            last_error = f"{argv[0]} timed out"
            continue
        except OSError as error:
            last_error = f"{argv[0]} failed: {error}"
            continue
        if completed.returncode == 0:
            return
        last_error = f"{argv[0]} exited {completed.returncode}"
    raise RuntimeError(f"failed to write clipboard: {last_error}")


class PyAutoGUIActionExecutor:
    """Default X11 action executor backed by ``pyautogui`` and ``xclip``/``xsel``."""

    def _pyautogui(self) -> Any:
        import pyautogui  # pyright: ignore[reportMissingImports,reportMissingModuleSource]

        pyautogui.FAILSAFE = False
        return pyautogui

    def click(self, x: int, y: int, *, button: str = "left", clicks: int = 1) -> None:
        pg = self._pyautogui()
        pg.click(x=x, y=y, clicks=clicks, button=button)

    def move_pointer(self, x: int, y: int) -> None:
        pg = self._pyautogui()
        pg.moveTo(x=x, y=y)

    def drag(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        *,
        button: str = "left",
        duration: float = 0.3,
    ) -> None:
        pg = self._pyautogui()
        pg.moveTo(x=start_x, y=start_y)
        pg.dragTo(x=end_x, y=end_y, duration=duration, button=button)

    def scroll(
        self,
        x: int | None,
        y: int | None,
        *,
        delta_x: int = 0,
        delta_y: int = 0,
    ) -> None:
        pg = self._pyautogui()
        if x is not None and y is not None:
            pg.moveTo(x=x, y=y)
        if delta_y:
            pg.scroll(delta_y, x=x, y=y)
        if delta_x:
            if hasattr(pg, "hscroll"):
                pg.hscroll(delta_x, x=x, y=y)
            else:
                raise RuntimeError(
                    "horizontal scroll (delta_x) requires pyautogui.hscroll, which is "
                    "unavailable in this environment"
                )

    def type_text(self, text: str, *, interval: float = 0.02) -> None:
        pg = self._pyautogui()
        pg.write(text, interval=interval)

    def paste_text(self, text: str) -> None:
        _set_x11_clipboard(text)
        pg = self._pyautogui()
        pg.hotkey("ctrl", "v")

    def press_key(self, key: str) -> None:
        pg = self._pyautogui()
        pg.press(key)

    def hotkey(self, keys: Sequence[str]) -> None:
        pg = self._pyautogui()
        pg.hotkey(*keys)


class DefaultServiceLauncher:
    """Start detached background services via user systemd with ``Popen`` fallback."""

    def launch(self, *, unit_name: str, cwd: str, command: str) -> dict[str, Any]:
        shell_bin = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"
        passthrough = {
            key: os.environ[key]
            for key in _PASSTHROUGH_ENV_VARS
            if key in os.environ and os.environ[key]
        }

        systemd_run = shutil.which("systemd-run")
        systemd_error: str | None = None
        if systemd_run:
            argv = [
                systemd_run,
                "--user",
                "--collect",
                "--quiet",
                f"--unit={unit_name}",
                f"--working-directory={cwd}",
                "--property=Type=exec",
                *[f"--setenv={key}={value}" for key, value in passthrough.items()],
                "--",
                shell_bin,
                "-c",
                command,
            ]
            try:
                completed = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as error:
                systemd_error = f"{type(error).__name__}: {error}"
            else:
                if completed.returncode == 0:
                    return {
                        "ok": True,
                        "unit": unit_name,
                        "backend": "systemd-user",
                        "cwd": cwd,
                    }
                stderr = (completed.stderr or "").strip()
                lowered = stderr.lower()
                # Only fall back to Popen when user systemd itself is unavailable;
                # an explicit unit collision or bad command stays surfaced clearly.
                if _is_systemd_unavailable(lowered):
                    systemd_error = stderr or f"systemd-run exited {completed.returncode}"
                else:
                    raise RuntimeError(
                        f"systemd-run failed (exit {completed.returncode}): {stderr or 'no output'}"
                    )

        # Strip credential-shaped env vars before spawning detached services so
        # provider API keys never leak into background servers.
        child_env = {
            key: value for key, value in os.environ.items() if not _is_credential_env_name(key)
        }
        child_env.update(passthrough)
        proc = subprocess.Popen(
            [shell_bin, "-c", command],
            cwd=cwd,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        result: dict[str, Any] = {
            "ok": True,
            "unit": unit_name,
            "backend": "popen",
            "pid": proc.pid,
            "cwd": cwd,
        }
        if systemd_error:
            result["fallback_reason"] = systemd_error
        return result


def _is_systemd_unavailable(stderr_lower: str) -> bool:
    markers = (
        "failed to connect to bus",
        "no medium found",
        "system has not been booted with systemd",
        "dbus_session_bus_address",
        "xdg_runtime_dir",
        "cannot find",
        "not found",
        "transport endpoint is not connected",
        "connection refused",
        "no such file or directory",
    )
    return any(marker in stderr_lower for marker in markers)


def capture_screen_http(url: str, *, timeout_s: float = 15.0) -> bytes:
    """Fetch raw screenshot PNG bytes from an HTTP(S) GET endpoint."""
    _validate_http_url(url, label="screenshot")
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(f"screenshot endpoint returned HTTP {status}")
            payload = response.read(MAX_SCREENSHOT_BYTES + 1)
    except urllib.error.URLError as error:
        raise RuntimeError(f"screenshot request to {url!r} failed: {error}") from error
    if len(payload) > MAX_SCREENSHOT_BYTES:
        raise RuntimeError(f"screenshot payload exceeded {MAX_SCREENSHOT_BYTES} bytes limit")
    if not payload:
        raise RuntimeError(f"screenshot endpoint {url!r} returned empty body")
    return payload


def capture_screen_local() -> bytes:
    """Capture the local display as PNG bytes via Pillow ``ImageGrab`` or ``scrot``."""
    errors: list[str] = []
    try:
        from PIL import ImageGrab

        image = ImageGrab.grab()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    except Exception as error:  # noqa: BLE001 — fallback to scrot on Linux X11
        errors.append(f"ImageGrab: {type(error).__name__}: {error}")

    scrot = shutil.which("scrot")
    if scrot:
        fd, tmp_path = tempfile.mkstemp(prefix="lop-screen-", suffix=".png")
        os.close(fd)
        try:
            completed = subprocess.run(
                [scrot, "-o", tmp_path],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if completed.returncode != 0:
                # Older scrot builds reject ``-o``; retry writing to a fresh non-existent path.
                os.unlink(tmp_path)
                completed = subprocess.run(
                    [scrot, tmp_path],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
            if completed.returncode == 0 and os.path.exists(tmp_path):
                payload = Path(tmp_path).read_bytes()
                if payload:
                    return payload
            errors.append(
                f"scrot exited {completed.returncode}: {(completed.stderr or '').strip()}"
            )
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
    else:
        errors.append("scrot not found on PATH")

    raise RuntimeError("local screen capture failed: " + "; ".join(errors))


def fetch_a11y_http(url: str, *, timeout_s: float = 15.0) -> str:
    """Fetch AT-SPI XML from an HTTP(S) GET endpoint returning ``{\"AT\": \"<xml>\"}`` or XML."""
    _validate_http_url(url, label="accessibility")
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(f"accessibility endpoint returned HTTP {status}")
            raw_bytes = response.read(MAX_A11Y_XML_BYTES + 1)
    except urllib.error.URLError as error:
        raise RuntimeError(f"accessibility request to {url!r} failed: {error}") from error
    if len(raw_bytes) > MAX_A11Y_XML_BYTES:
        raise RuntimeError(f"accessibility payload exceeded {MAX_A11Y_XML_BYTES} bytes limit")
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    if text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            at_xml = parsed.get("AT")
            if isinstance(at_xml, str):
                return at_xml
            if at_xml is None:
                return ""
            raise RuntimeError("accessibility JSON 'AT' field is not a string")
    return text


def _native_dimensions(raw_bytes: bytes) -> FrameSize:
    """Read native image dimensions directly from captured bytes (never hardcoded)."""
    info = sniff_image(raw_bytes)
    if info is not None and info.width and info.height:
        return FrameSize(width=info.width, height=info.height)
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        width, height = img.size
    return FrameSize(width=int(width), height=int(height))


@dataclass(frozen=True)
class _CachedFrame:
    raw_png: bytes
    sha256: str
    geometry: FrameGeometry
    bound_bytes: bytes
    bound_media_type: str
    seq: int


@dataclass(frozen=True)
class CachedUiNode:
    """One cached visible UI node in ``model_visible`` coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    role: str
    name: str
    text: str = ""

    @property
    def label(self) -> str:
        if self.name and self.text and self.text != self.name:
            return f"{self.name} {self.text}"
        return self.name or self.text


#: Clickable UI control roles subject to the cached-tree irreversible-verb guard
#: (excludes container panels/windows/documents so prose mentions never trigger).
_CLICK_GUARD_ROLES: frozenset[str] = frozenset(
    {
        "push-button",
        "button",
        "menu-item",
        "menuitem",
        "toggle-button",
        "radio-button",
        "check-menu-item",
        "radio-menu-item",
        "split-button",
        "link",
        "list-item",
        "tree-item",
        "table-cell",
    }
)
MAX_CACHED_UI_NODES = 500


def _strip_ns(tag: str) -> str:
    """Remove an XML ``{namespace}`` prefix if present."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _clean_attrs(element: ET.Element) -> dict[str, str]:
    """Return element attributes with XML namespace prefixes stripped."""
    cleaned: dict[str, str] = {}
    for key, value in element.attrib.items():
        local = _strip_ns(key)
        # Preserve first value if duplicate local names exist across namespaces.
        if local not in cleaned:
            cleaned[local] = value
    return cleaned


def _parse_bool_attr(attrs: Mapping[str, str], key: str) -> bool | None:
    raw = attrs.get(key)
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    return None


def _parse_states(attrs: Mapping[str, str]) -> set[str]:
    raw = attrs.get("states", "")
    if not raw:
        return set()
    return {part.strip().lower() for part in re.split(r"[\s,]+", raw) if part.strip()}


def _parse_pair(raw: str | None) -> tuple[float, float] | None:
    if not raw:
        return None
    match = _COORD_PAIR_RE.match(raw)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def _parse_bbox(attrs: Mapping[str, str]) -> tuple[float, float, float, float] | None:
    """Extract ``(x, y, width, height)`` in native pixels from AT-SPI attributes."""
    pos = _parse_pair(attrs.get("screencoord"))
    size = _parse_pair(attrs.get("size"))
    if pos is not None and size is not None:
        return pos[0], pos[1], size[0], size[1]

    x_raw = attrs.get("x")
    y_raw = attrs.get("y")
    w_raw = attrs.get("width", attrs.get("w"))
    h_raw = attrs.get("height", attrs.get("h"))
    if x_raw is not None and y_raw is not None and w_raw is not None and h_raw is not None:
        try:
            return float(x_raw), float(y_raw), float(w_raw), float(h_raw)
        except ValueError:
            return None
    return None


def _is_visible_showing(attrs: Mapping[str, str], states: set[str]) -> bool:
    showing = _parse_bool_attr(attrs, "showing")
    visible = _parse_bool_attr(attrs, "visible")
    if showing is False or visible is False:
        return False
    if showing is True or visible is True:
        return True
    if states:
        return "showing" in states or "visible" in states
    # Minimal XML without explicit state flags defaults to visible when it has bounds.
    return True


def _is_active_window(attrs: Mapping[str, str], states: set[str]) -> bool:
    active = _parse_bool_attr(attrs, "active")
    return active is True or "active" in states


def _parse_xml_safely(xml_text: str) -> ET.Element:
    """Parse XML while forbidding DOCTYPE and entity declarations (XXE/billion-laughs defense).

    Validates via ``xml.parsers.expat`` before ``ET.fromstring`` because CPython's
    C-accelerated ``ET.XMLParser`` does not expose ``.parser`` on Python 3.12+.
    """
    validator = expat.ParserCreate()

    def _forbid_doctype(*_args: Any) -> None:
        raise ValueError("XML DOCTYPE/entity declarations are forbidden")

    def _forbid_external_entity(*_args: Any) -> int:
        raise ValueError("XML DOCTYPE/entity declarations are forbidden")

    validator.StartDoctypeDeclHandler = _forbid_doctype
    validator.EntityDeclHandler = _forbid_doctype
    validator.UnparsedEntityDeclHandler = _forbid_doctype
    validator.ExternalEntityRefHandler = _forbid_external_entity
    try:
        validator.Parse(xml_text.encode("utf-8"), True)
    except expat.ExpatError as error:
        raise ET.ParseError(str(error)) from error
    return ET.fromstring(xml_text)


def _compact_inline(text: str, *, max_len: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1] + "…"


def _parse_ui_tree_formatted_and_nodes(
    xml_text: str,
    *,
    geometry: FrameGeometry | None,
    active_window_only: bool = True,
    max_chars: int = DEFAULT_UI_TREE_MAX_CHARS,
) -> tuple[str, tuple[CachedUiNode, ...]]:
    """Parse AT-SPI XML into both formatted text and cached ``model_visible`` nodes."""
    if max_chars < 1:
        raise ValueError("max_chars must be a positive integer")

    if not xml_text or not xml_text.strip():
        return (
            _enforce_max_chars("UI tree is empty (no accessibility nodes returned).", max_chars),
            (),
        )

    try:
        root = _parse_xml_safely(xml_text)
    except ET.ParseError as error:
        return _enforce_max_chars(f"Failed to parse accessibility XML: {error}", max_chars), ()

    search_roots: list[ET.Element] = []
    used_active_filter = False
    if active_window_only:
        active_windows: list[ET.Element] = []
        for elem in root.iter():
            attrs = _clean_attrs(elem)
            role = (attrs.get("role") or _strip_ns(elem.tag)).strip().lower()
            states = _parse_states(attrs)
            if role in _WINDOW_ROLES and _is_active_window(attrs, states):
                active_windows.append(elem)
        if active_windows:
            search_roots = active_windows
            used_active_filter = True
        else:
            search_roots = [root]
    else:
        search_roots = [root]

    lines: list[str] = []
    cached_nodes: list[CachedUiNode] = []
    seen_elements: set[int] = set()
    for subtree in search_roots:
        for elem in subtree.iter():
            elem_id = id(elem)
            if elem_id in seen_elements:
                continue
            seen_elements.add(elem_id)

            attrs = _clean_attrs(elem)
            raw_role = (attrs.get("role") or _strip_ns(elem.tag)).strip().lower()
            states = _parse_states(attrs)
            if not _is_visible_showing(attrs, states):
                continue

            bbox = _parse_bbox(attrs)
            if bbox is None:
                continue
            nx, ny, nw, nh = bbox
            if nw <= 0 or nh <= 0:
                continue
            if nx + nw <= 0 or ny + nh <= 0:
                continue
            if geometry is not None and (
                nx >= geometry.native.width or ny >= geometry.native.height
            ):
                continue

            name = _compact_inline(attrs.get("name", ""))
            raw_text = attrs.get("text")
            if raw_text is None and elem.text and elem.text.strip():
                raw_text = elem.text
            text = _compact_inline(raw_text or "")

            is_interactive_state = bool(
                states & {"focusable", "focused", "clickable", "editable", "selectable", "checked"}
                or _parse_bool_attr(attrs, "focusable") is True
                or _parse_bool_attr(attrs, "editable") is True
            )
            if raw_role in _CONTAINER_ROLES and not name and not text and not is_interactive_state:
                continue
            if (
                raw_role not in _INTERACTIVE_ROLES
                and not name
                and not text
                and not is_interactive_state
            ):
                continue

            ncx = nx + nw / 2.0
            ncy = ny + nh / 2.0
            if geometry is not None:
                sx = geometry.model_visible.width / geometry.native.width
                sy = geometry.model_visible.height / geometry.native.height
                pt = geometry.native_to_model(ncx, ncy)
                cx, cy = pt.x, pt.y
                mw = max(1, round(nw * sx))
                mh = max(1, round(nh * sy))
                mx0, my0 = nx * sx, ny * sy
                mx1, my1 = (nx + nw) * sx, (ny + nh) * sy
            else:
                cx, cy = round(ncx), round(ncy)
                mw, mh = max(1, round(nw)), max(1, round(nh))
                mx0, my0 = nx, ny
                mx1, my1 = nx + nw, ny + nh

            if (name or text) and len(cached_nodes) < MAX_CACHED_UI_NODES:
                cached_nodes.append(
                    CachedUiNode(
                        x0=mx0,
                        y0=my0,
                        x1=mx1,
                        y1=my1,
                        role=raw_role,
                        name=name,
                        text=text,
                    )
                )

            parts = [f"[{raw_role}]"]
            if name:
                parts.append(json.dumps(name, ensure_ascii=False))
            if text and text != name:
                parts.append(f"text={json.dumps(text, ensure_ascii=False)}")
            parts.append(f"@ ({cx},{cy}) [{mw}×{mh}]")
            lines.append(" ".join(parts))

    scope_label = (
        "active_window"
        if used_active_filter
        else ("all_fallback_no_active_window" if active_window_only else "all_windows")
    )
    if geometry is not None:
        coord_label = (
            f"model_visible {geometry.model_visible.width}×{geometry.model_visible.height} "
            f"(native {geometry.native.width}×{geometry.native.height})"
        )
    else:
        coord_label = "native (unscaled)"

    header = f"UI tree ({scope_label}, coords={coord_label}, nodes={len(lines)}):"
    if not lines:
        return _enforce_max_chars(f"{header}\n(no visible interactive nodes)", max_chars), tuple(
            cached_nodes
        )

    full = header + "\n" + "\n".join(lines)
    return _enforce_max_chars(full, max_chars), tuple(cached_nodes)


def format_ui_tree(
    xml_text: str,
    *,
    geometry: FrameGeometry | None,
    active_window_only: bool = True,
    max_chars: int = DEFAULT_UI_TREE_MAX_CHARS,
) -> str:
    """Parse AT-SPI XML into a compact, coordinate-scaled accessibility listing.

    Strictly enforces ``len(result) <= max_chars`` for every positive ``max_chars``.
    """
    rendered, _nodes = _parse_ui_tree_formatted_and_nodes(
        xml_text,
        geometry=geometry,
        active_window_only=active_window_only,
        max_chars=max_chars,
    )
    return rendered


def _enforce_max_chars(text: str, max_chars: int) -> str:
    """Strictly bound ``text`` to ``max_chars`` characters, adding a suffix when room allows."""
    if len(text) <= max_chars:
        return text
    suffix = "\n[... truncated]"
    if max_chars <= len(suffix):
        return text[:max_chars]
    cutoff = max_chars - len(suffix)
    # Trim cleanly to the last newline if one falls in the latter half of the budget.
    nl = text.rfind("\n", 0, cutoff)
    if nl >= cutoff // 2:
        cutoff = nl
    return text[:cutoff] + suffix


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_coord(
    action: Mapping[str, Any],
    key: str,
    *,
    limit: int,
    fallback_key: str | None = None,
) -> float:
    raw = action.get(key)
    if raw is None and fallback_key is not None:
        raw = action.get(fallback_key)
    if not _is_finite_number(raw):
        raise ValueError(f"missing or invalid numeric coordinate '{key}'")
    value = float(raw)
    if value < 0 or value > limit:
        raise ValueError(
            f"coordinate '{key}'={value:g} is out of model_visible bounds [0, {limit}]"
        )
    return value


class DesktopMcpRuntime:
    """Stateful desktop tool engine wired to pluggable capture/a11y/action backends."""

    def __init__(
        self,
        *,
        capture_screen: ScreenCaptureFn | None = None,
        a11y_fetcher: A11yFetchFn | None = None,
        action_executor: ActionExecutor | None = None,
        service_launcher: ServiceLauncher | None = None,
        ask_dir: Path | None = None,
        service_prefix: str = DEFAULT_SERVICE_PREFIX,
        settle_s: float = DEFAULT_SETTLE_S,
        ask_timeout_s: float = DEFAULT_ASK_TIMEOUT_S,
        ask_poll_s: float = DEFAULT_ASK_POLL_S,
        user_prompt: str | None = None,
    ) -> None:
        if settle_s < 0 or not math.isfinite(settle_s):
            raise ValueError("settle_s must be a non-negative finite number")
        if ask_timeout_s <= 0 or not math.isfinite(ask_timeout_s):
            raise ValueError("ask_timeout_s must be positive")
        if ask_poll_s <= 0 or not math.isfinite(ask_poll_s):
            raise ValueError("ask_poll_s must be positive")
        validated_prefix = validate_service_prefix(service_prefix)

        self._capture_screen: ScreenCaptureFn = capture_screen or capture_screen_local
        self._a11y_fetcher: A11yFetchFn | None = a11y_fetcher
        self._executor: ActionExecutor = action_executor or PyAutoGUIActionExecutor()
        self._service_launcher: ServiceLauncher = service_launcher or DefaultServiceLauncher()
        self._ask_dir: Path | None = Path(ask_dir) if ask_dir is not None else None
        self._service_prefix: str = validated_prefix
        self._settle_s: float = float(settle_s)
        self._ask_timeout_s: float = float(ask_timeout_s)
        self._ask_poll_s: float = float(ask_poll_s)
        self._user_prompt: str | None = user_prompt

        self._cached_frame: _CachedFrame | None = None
        self._cached_ui_tree_sha: str | None = None
        self._cached_ui_nodes: tuple[CachedUiNode, ...] = ()
        self._frame_seq: int = 0
        self._crop_seq: int = 0

    @property
    def ask_enabled(self) -> bool:
        return self._ask_dir is not None

    @property
    def cached_frame(self) -> _CachedFrame | None:
        return self._cached_frame

    @property
    def cached_ui_nodes(self) -> tuple[CachedUiNode, ...]:
        """Return cached UI nodes iff they belong to the current cached screen revision."""
        if (
            not self._cached_ui_nodes
            or self._cached_frame is None
            or self._cached_frame.sha256 != self._cached_ui_tree_sha
        ):
            return ()
        return self._cached_ui_nodes

    def set_user_prompt(self, user_prompt: str | None) -> None:
        """Update the optional active user prompt used by the cached UI-tree click guard."""
        self._user_prompt = user_prompt

    def hit_test_cached_ui_node(self, mx: float, my: float) -> CachedUiNode | None:
        """Return the smallest cached clickable node containing ``(mx, my)`` (zero IPC)."""
        nodes = self.cached_ui_nodes
        if not nodes:
            return None
        best: CachedUiNode | None = None
        best_area: float | None = None
        for node in nodes:
            if node.role not in _CLICK_GUARD_ROLES:
                continue
            if not (node.x0 - 1.0 <= mx <= node.x1 + 1.0 and node.y0 - 1.0 <= my <= node.y1 + 1.0):
                continue
            area = max(1.0, (node.x1 - node.x0) * (node.y1 - node.y0))
            if best_area is None or area < best_area:
                best_area = area
                best = node
        return best

    def _check_cached_ui_click_guard(self, raw_actions: Sequence[Any]) -> str | None:
        """Refuse left-clicking a cached destructive button against a reversible prompt."""
        if not self._user_prompt or not self.cached_ui_nodes:
            return None
        for raw in raw_actions:
            if not isinstance(raw, Mapping):
                return None
            action_type = str(raw.get("type") or "").strip().lower()
            if action_type in {"move", "wait", "screenshot"}:
                continue
            if action_type in {"click", "double_click", "triple_click"}:
                button = str(raw.get("button", "left")).strip().lower()
                if button != "left":
                    return None
                mx = raw.get("x")
                my = raw.get("y")
                if not (_is_finite_number(mx) and _is_finite_number(my)):
                    return None
                node = self.hit_test_cached_ui_node(float(mx), float(my))
                if node is None or not node.label:
                    return None
                from local_operator.guardrails.verb_guard import (
                    check_irreversible_ui_verb_mismatch,
                )

                hit = check_irreversible_ui_verb_mismatch(node.label, user_prompt=self._user_prompt)
                if hit is not None:
                    return hit[0]
            # Stop after the first screen-mutating action; later actions target a new screen.
            return None
        return None

    def _capture_and_cache(self) -> tuple[_CachedFrame, bool]:
        """Capture a fresh screenshot, bound it for the model, and update the cache."""
        prev_sha = self._cached_frame.sha256 if self._cached_frame is not None else None
        raw_png = self._capture_screen()
        native_size = _native_dimensions(raw_png)
        bound = bound_screen_frame(raw_png)
        geometry = FrameGeometry(native=native_size, model_visible=bound.model_visible)
        digest = hashlib.sha256(raw_png).hexdigest()
        changed = prev_sha is None or digest != prev_sha
        if changed:
            self._cached_ui_tree_sha = None
            self._cached_ui_nodes = ()
        self._frame_seq += 1
        frame = _CachedFrame(
            raw_png=raw_png,
            sha256=digest,
            geometry=geometry,
            bound_bytes=bound.payload,
            bound_media_type=bound.media_type,
            seq=self._frame_seq,
        )
        self._cached_frame = frame
        return frame, changed

    def _ensure_cached_frame(self) -> _CachedFrame:
        if self._cached_frame is not None:
            return self._cached_frame
        frame, _ = self._capture_and_cache()
        return frame

    async def desktop_actions(
        self, arguments: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], bool]:
        """Execute a validated sequence of GUI actions and return a fresh bounded frame."""
        actions = arguments.get("actions")
        if not isinstance(actions, list) or not actions:
            return _error_blocks("'actions' must be a non-empty list of action objects"), True
        if len(actions) > MAX_ACTION_BATCH_SIZE:
            return (
                _error_blocks(f"too many actions ({len(actions)} > max {MAX_ACTION_BATCH_SIZE})"),
                True,
            )

        # Ensure we know real display geometry before validating/scaling any coordinates.
        needs_geometry = any(
            isinstance(item, Mapping)
            and item.get("type")
            in {
                "click",
                "double_click",
                "triple_click",
                "right_click",
                "middle_click",
                "move",
                "drag",
                "scroll",
            }
            for item in actions
        )
        geometry: FrameGeometry | None = (
            self._cached_frame.geometry if self._cached_frame is not None else None
        )
        if needs_geometry and geometry is None:
            try:
                geometry = self._ensure_cached_frame().geometry
            except Exception as error:  # noqa: BLE001 — surfaced as tool error
                return _error_blocks(f"failed to capture baseline screen geometry: {error}"), True

        # Validate the entire batch upfront so a malformed later step never leaves
        # earlier actions half-applied.
        validated: list[tuple[str, dict[str, Any]]] = []
        try:
            for index, raw_action in enumerate(actions, start=1):
                validated.append(self._validate_action(raw_action, index=index, geometry=geometry))
        except ValueError as error:
            return _error_blocks(str(error)), True

        # Zero-IPC cached accessibility-tree click guard: if ``desktop_ui_tree``
        # cached interactive nodes for the current screen revision and the active
        # user prompt requested a reversible verb only, refuse destructive clicks.
        guard_refusal = self._check_cached_ui_click_guard(actions)
        if guard_refusal is not None:
            return _error_blocks(guard_refusal), True

        mutated = False
        executed = 0
        try:
            for index, (action_type, params) in enumerate(validated, start=1):
                if action_type == "screenshot":
                    executed += 1
                    continue
                if action_type == "wait":
                    await asyncio.sleep(params["seconds"])
                    executed += 1
                    continue

                mutated = True
                self._dispatch_action(action_type, params)
                executed += 1
        except Exception as error:  # noqa: BLE001 — tool result reports exact step failure
            return (
                _error_blocks(
                    f"action {executed + 1}/{len(validated)} failed: "
                    f"{type(error).__name__}: {error}"
                ),
                True,
            )

        if mutated and self._settle_s > 0:
            await asyncio.sleep(self._settle_s)

        try:
            frame, changed = self._capture_and_cache()
        except Exception as error:  # noqa: BLE001 — capture error reported cleanly
            return (
                _error_blocks(
                    f"executed {executed} action(s), but screenshot capture failed: "
                    f"{type(error).__name__}: {error}"
                ),
                True,
            )

        geom = frame.geometry
        revision_id = f"frame-{frame.seq:06d}-{frame.sha256[:12]}"
        summary = (
            f"Executed {executed} action(s). "
            f"model_visible={geom.model_visible.width}×{geom.model_visible.height}, "
            f"native={geom.native.width}×{geom.native.height}, "
            f"screen_changed={'true' if changed else 'false'}, "
            f"sha256={frame.sha256[:12]}."
        )
        blocks = [
            {"type": "text", "text": summary},
            {
                "type": "image",
                "data": base64.b64encode(frame.bound_bytes).decode("ascii"),
                "mime_type": frame.bound_media_type,
                "meta": {
                    CAPTURE_CLAIM_META_KEY: {
                        "stream_id": DESKTOP_STREAM_ID,
                        "revision_id": revision_id,
                    }
                },
            },
        ]
        return blocks, False

    def _validate_action(
        self,
        raw: Any,
        *,
        index: int,
        geometry: FrameGeometry | None,
    ) -> tuple[str, dict[str, Any]]:
        if not isinstance(raw, Mapping):
            raise ValueError(f"action #{index}: must be a JSON object")
        action_type = raw.get("type")
        if not isinstance(action_type, str) or action_type not in _SUPPORTED_ACTIONS:
            raise ValueError(
                f"action #{index}: unsupported action type {action_type!r}; "
                f"expected one of {sorted(_SUPPORTED_ACTIONS)}"
            )

        if action_type == "screenshot":
            return action_type, {}

        if action_type == "wait":
            seconds = raw.get("seconds", 1.0)
            if (
                not _is_finite_number(seconds)
                or float(seconds) < 0
                or float(seconds) > MAX_WAIT_SECONDS
            ):
                raise ValueError(
                    f"action #{index} (wait): 'seconds' must be between 0 and {MAX_WAIT_SECONDS}"
                )
            return action_type, {"seconds": float(seconds)}

        if action_type in {
            "click",
            "double_click",
            "triple_click",
            "right_click",
            "middle_click",
            "move",
        }:
            assert geometry is not None
            try:
                mx = _require_coord(raw, "x", limit=geometry.model_visible.width)
                my = _require_coord(raw, "y", limit=geometry.model_visible.height)
            except ValueError as error:
                raise ValueError(f"action #{index} ({action_type}): {error}") from error
            pt = geometry.model_to_native(mx, my)
            params: dict[str, Any] = {"x": pt.x, "y": pt.y}
            if action_type in {"click", "double_click", "triple_click"}:
                button = raw.get("button", "left")
                if not isinstance(button, str) or button not in _MOUSE_BUTTONS:
                    raise ValueError(
                        f"action #{index} ({action_type}): 'button' must be left, right, or middle"
                    )
                params["button"] = button
            if action_type == "click":
                clicks = raw.get("clicks", 1)
                if (
                    isinstance(clicks, bool)
                    or not isinstance(clicks, int)
                    or not (1 <= clicks <= 3)
                ):
                    raise ValueError(
                        f"action #{index} (click): 'clicks' must be an integer between 1 and 3"
                    )
                params["clicks"] = clicks
            return action_type, params

        if action_type == "drag":
            assert geometry is not None
            try:
                sx = _require_coord(
                    raw, "x", limit=geometry.model_visible.width, fallback_key="start_x"
                )
                sy = _require_coord(
                    raw, "y", limit=geometry.model_visible.height, fallback_key="start_y"
                )
                ex = _require_coord(
                    raw, "end_x", limit=geometry.model_visible.width, fallback_key="to_x"
                )
                ey = _require_coord(
                    raw, "end_y", limit=geometry.model_visible.height, fallback_key="to_y"
                )
            except ValueError as error:
                raise ValueError(f"action #{index} (drag): {error}") from error
            start_pt = geometry.model_to_native(sx, sy)
            end_pt = geometry.model_to_native(ex, ey)
            button = raw.get("button", "left")
            if not isinstance(button, str) or button not in _MOUSE_BUTTONS:
                raise ValueError(f"action #{index} (drag): 'button' must be left, right, or middle")
            duration = raw.get("duration", 0.3)
            if (
                not _is_finite_number(duration)
                or float(duration) < 0
                or float(duration) > MAX_DRAG_DURATION_S
            ):
                raise ValueError(
                    f"action #{index} (drag): 'duration' must be between 0 and "
                    f"{MAX_DRAG_DURATION_S}"
                )
            return action_type, {
                "start_x": start_pt.x,
                "start_y": start_pt.y,
                "end_x": end_pt.x,
                "end_y": end_pt.y,
                "button": button,
                "duration": float(duration),
            }

        if action_type == "scroll":
            assert geometry is not None
            nx: int | None = None
            ny: int | None = None
            if raw.get("x") is not None or raw.get("y") is not None:
                try:
                    mx = _require_coord(raw, "x", limit=geometry.model_visible.width)
                    my = _require_coord(raw, "y", limit=geometry.model_visible.height)
                except ValueError as error:
                    raise ValueError(f"action #{index} (scroll): {error}") from error
                pt = geometry.model_to_native(mx, my)
                nx, ny = pt.x, pt.y
            dx = raw.get("delta_x", 0)
            dy = raw.get("delta_y", 0)
            if not _is_finite_number(dx) or not _is_finite_number(dy):
                raise ValueError(
                    f"action #{index} (scroll): 'delta_x' and 'delta_y' must be finite numbers"
                )
            dx_i = int(round(float(dx)))
            dy_i = int(round(float(dy)))
            if dx_i == 0 and dy_i == 0:
                raise ValueError(
                    f"action #{index} (scroll): at least one of 'delta_x' or 'delta_y' "
                    "must be non-zero"
                )
            if abs(dx_i) > MAX_SCROLL_DELTA or abs(dy_i) > MAX_SCROLL_DELTA:
                raise ValueError(
                    f"action #{index} (scroll): |delta_x| and |delta_y| must be <= "
                    f"{MAX_SCROLL_DELTA} (got delta_x={dx_i}, delta_y={dy_i})"
                )
            return action_type, {"x": nx, "y": ny, "delta_x": dx_i, "delta_y": dy_i}

        if action_type == "type":
            text = raw.get("text")
            if not isinstance(text, str) or not text:
                raise ValueError(f"action #{index} (type): 'text' must be a non-empty string")
            if len(text) > MAX_TYPE_CHARS:
                raise ValueError(
                    f"action #{index} (type): 'text' length {len(text)} exceeds max "
                    f"{MAX_TYPE_CHARS} characters; use 'paste_text' or split into smaller chunks"
                )
            interval = raw.get("interval", 0.02)
            if (
                not _is_finite_number(interval)
                or float(interval) < 0
                or float(interval) > MAX_TYPE_INTERVAL_S
            ):
                raise ValueError(
                    f"action #{index} (type): 'interval' must be between 0 and "
                    f"{MAX_TYPE_INTERVAL_S}"
                )
            if len(text) * float(interval) > MAX_TYPE_DURATION_S:
                raise ValueError(
                    f"action #{index} (type): estimated typing duration "
                    f"({len(text) * float(interval):.1f}s) exceeds max {MAX_TYPE_DURATION_S:g}s; "
                    "reduce 'interval' or use 'paste_text'"
                )
            return action_type, {"text": text, "interval": float(interval)}

        if action_type == "paste_text":
            text = raw.get("text")
            if not isinstance(text, str) or not text:
                raise ValueError(f"action #{index} (paste_text): 'text' must be a non-empty string")
            if len(text) > MAX_PASTE_CHARS:
                raise ValueError(
                    f"action #{index} (paste_text): 'text' length {len(text)} exceeds max "
                    f"{MAX_PASTE_CHARS} characters"
                )
            return action_type, {"text": text}

        if action_type == "key":
            key = raw.get("key")
            if not isinstance(key, str) or (key != " " and not key.strip()):
                raise ValueError(f"action #{index} (key): 'key' must be a non-empty string")
            try:
                normalized = normalize_key_name(key)
            except ValueError as error:
                raise ValueError(f"action #{index} (key): {error}") from error
            return action_type, {"key": normalized}

        if action_type == "hotkey":
            keys = raw.get("keys")
            if (
                not isinstance(keys, list)
                or not keys
                or not all(isinstance(k, str) and (k == " " or k.strip()) for k in keys)
            ):
                raise ValueError(
                    f"action #{index} (hotkey): 'keys' must be a non-empty list of key strings"
                )
            if len(keys) > MAX_HOTKEY_KEYS:
                raise ValueError(
                    f"action #{index} (hotkey): too many keys ({len(keys)} > max "
                    f"{MAX_HOTKEY_KEYS})"
                )
            try:
                normalized_keys = [normalize_key_name(k) for k in keys]
            except ValueError as error:
                raise ValueError(f"action #{index} (hotkey): {error}") from error
            return action_type, {"keys": normalized_keys}

        raise ValueError(f"action #{index}: unhandled action type {action_type!r}")

    def _dispatch_action(self, action_type: str, params: Mapping[str, Any]) -> None:
        if action_type == "click":
            self._executor.click(
                params["x"], params["y"], button=params["button"], clicks=params["clicks"]
            )
        elif action_type == "double_click":
            self._executor.click(params["x"], params["y"], button=params["button"], clicks=2)
        elif action_type == "triple_click":
            self._executor.click(params["x"], params["y"], button=params["button"], clicks=3)
        elif action_type == "right_click":
            self._executor.click(params["x"], params["y"], button="right", clicks=1)
        elif action_type == "middle_click":
            self._executor.click(params["x"], params["y"], button="middle", clicks=1)
        elif action_type == "move":
            self._executor.move_pointer(params["x"], params["y"])
        elif action_type == "drag":
            self._executor.drag(
                params["start_x"],
                params["start_y"],
                params["end_x"],
                params["end_y"],
                button=params["button"],
                duration=params["duration"],
            )
        elif action_type == "scroll":
            self._executor.scroll(
                params["x"],
                params["y"],
                delta_x=params["delta_x"],
                delta_y=params["delta_y"],
            )
        elif action_type == "type":
            text = params["text"]
            # pyautogui.write silently drops non-ASCII characters on X11; route
            # non-ASCII strings cleanly through clipboard paste instead.
            if text.isascii():
                self._executor.type_text(text, interval=params["interval"])
            else:
                self._executor.paste_text(text)
        elif action_type == "paste_text":
            self._executor.paste_text(params["text"])
        elif action_type == "key":
            self._executor.press_key(params["key"])
        elif action_type == "hotkey":
            self._executor.hotkey(params["keys"])
        else:
            raise ValueError(f"unknown action type {action_type!r}")

    def desktop_inspect_region(
        self, arguments: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], bool]:
        """Crop a 1:1 native-pixel region from the cached raw PNG (capturing once if empty)."""
        for field in ("x", "y", "width", "height"):
            if not _is_finite_number(arguments.get(field)):
                return _error_blocks(f"'{field}' must be a finite number"), True

        req_x = float(arguments["x"])
        req_y = float(arguments["y"])
        req_w = float(arguments["width"])
        req_h = float(arguments["height"])
        if req_w <= 0 or req_h <= 0:
            return _error_blocks("'width' and 'height' must both be > 0"), True

        try:
            frame = self._ensure_cached_frame()
        except Exception as error:  # noqa: BLE001 — capture error reported cleanly
            return (
                _error_blocks(f"failed to capture screen for region inspection: {error}"),
                True,
            )

        geom = frame.geometry
        scale_x = geom.native.width / geom.model_visible.width
        scale_y = geom.native.height / geom.model_visible.height

        # Clamp mapped rectangle inside native display bounds with at least 1×1 px.
        left = max(0, min(geom.native.width - 1, math.floor(req_x * scale_x)))
        top = max(0, min(geom.native.height - 1, math.floor(req_y * scale_y)))
        right = max(left + 1, min(geom.native.width, math.ceil((req_x + req_w) * scale_x)))
        bottom = max(top + 1, min(geom.native.height, math.ceil((req_y + req_h) * scale_y)))

        from PIL import Image

        with Image.open(io.BytesIO(frame.raw_png)) as source:
            crop = source.crop((left, top, right, bottom))
            native_crop_w, native_crop_h = crop.size
            capped = False
            if max(native_crop_w, native_crop_h) > IMAGE_SCREEN_MAX_EDGE:
                ratio = IMAGE_SCREEN_MAX_EDGE / float(max(native_crop_w, native_crop_h))
                target_w = max(1, round(native_crop_w * ratio))
                target_h = max(1, round(native_crop_h * ratio))
                crop = crop.resize((target_w, target_h), Image.Resampling.LANCZOS)
                capped = True
            crop_bytes, media_type, out_w, out_h, byte_capped = _encode_crop_within_max_bytes(crop)
            capped = capped or byte_capped

        crop_sha = hashlib.sha256(crop_bytes).hexdigest()
        self._crop_seq += 1
        revision_id = f"crop-{self._crop_seq:06d}-{crop_sha[:12]}"
        scale_note = (
            f"capped to max edge {IMAGE_SCREEN_MAX_EDGE}" if capped else "1:1 native pixels"
        )
        summary = (
            f"Region crop: requested model_visible=({req_x:g},{req_y:g},{req_w:g}×{req_h:g}) "
            f"-> native=({left},{top},{native_crop_w}×{native_crop_h}), "
            f"output={out_w}×{out_h} ({scale_note}, {media_type}, {len(crop_bytes)} bytes), "
            f"frame model_visible={geom.model_visible.width}×{geom.model_visible.height}, "
            f"native={geom.native.width}×{geom.native.height}."
        )
        blocks = [
            {"type": "text", "text": summary},
            {
                "type": "image",
                "data": base64.b64encode(crop_bytes).decode("ascii"),
                "mime_type": media_type,
                "meta": {
                    CAPTURE_CLAIM_META_KEY: {
                        "stream_id": DESKTOP_CROP_STREAM_ID,
                        "revision_id": revision_id,
                    }
                },
            },
        ]
        return blocks, False

    def desktop_ui_tree(self, arguments: Mapping[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        """Fetch and format the structured AT-SPI UI tree in ``model_visible`` coordinates."""
        if self._a11y_fetcher is None:
            return (
                [
                    {
                        "type": "text",
                        "text": (
                            "Accessibility UI tree is not configured on this server "
                            "(--a11y-url was not provided). Use screenshots and "
                            "desktop_inspect_region instead."
                        ),
                    }
                ],
                False,
            )

        active_window_only = arguments.get("active_window_only", True)
        if not isinstance(active_window_only, bool):
            return _error_blocks("'active_window_only' must be a boolean"), True

        max_chars = arguments.get("max_chars", DEFAULT_UI_TREE_MAX_CHARS)
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            return _error_blocks("'max_chars' must be a positive integer"), True

        try:
            xml_text = self._a11y_fetcher()
        except Exception as error:  # noqa: BLE001 — non-fatal tool error
            return (
                _error_blocks(
                    f"failed to fetch accessibility tree: {type(error).__name__}: {error}"
                ),
                True,
            )

        geometry: FrameGeometry | None = (
            self._cached_frame.geometry if self._cached_frame is not None else None
        )
        if geometry is None:
            try:
                geometry = self._ensure_cached_frame().geometry
            except Exception:  # noqa: BLE001 — degrade gracefully to native coords
                geometry = None

        try:
            rendered, cached_nodes = _parse_ui_tree_formatted_and_nodes(
                xml_text,
                geometry=geometry,
                active_window_only=active_window_only,
                max_chars=max_chars,
            )
        except ValueError as error:
            return _error_blocks(f"invalid accessibility XML: {error}"), True
        if self._cached_frame is not None:
            self._cached_ui_tree_sha = self._cached_frame.sha256
            self._cached_ui_nodes = cached_nodes
        else:
            self._cached_ui_tree_sha = None
            self._cached_ui_nodes = ()
        return [{"type": "text", "text": rendered}], False

    def start_service(self, arguments: Mapping[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        """Start a detached background service that outlives the worker process."""
        name = arguments.get("name")
        cwd = arguments.get("cwd")
        command = arguments.get("command")

        if not isinstance(name, str) or not _SERVICE_NAME_RE.match(name):
            return (
                _error_blocks("'name' must match ^[A-Za-z0-9_-]{1,40}$ " f"(got {name!r})"),
                True,
            )
        if not isinstance(cwd, str) or not cwd or not os.path.isabs(cwd):
            return _error_blocks(f"'cwd' must be an absolute directory path (got {cwd!r})"), True
        if not Path(cwd).is_dir():
            return _error_blocks(f"'cwd' directory does not exist: {cwd!r}"), True
        if not isinstance(command, str) or not command.strip():
            return _error_blocks("'command' must be a non-empty string"), True

        unit_name = f"{self._service_prefix}-{name}"
        try:
            status = self._service_launcher.launch(unit_name=unit_name, cwd=cwd, command=command)
        except Exception as error:  # noqa: BLE001 — report launch failure cleanly
            return (
                [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "ok": False,
                                "name": name,
                                "unit": unit_name,
                                "error": f"{type(error).__name__}: {error}",
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                True,
            )

        payload = {"name": name, **status}
        return [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], False

    async def ask_user(self, arguments: Mapping[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        """Bridge a clarification question through ``<ask_dir>/questions`` & ``answers``."""
        if self._ask_dir is None:
            return _error_blocks("ask_user is not enabled on this server"), True

        question = arguments.get("question")
        if not isinstance(question, str):
            return _error_blocks("'question' must be a string"), True
        stripped = question.strip()
        if not (1 <= len(stripped) <= MAX_ASK_QUESTION_CHARS):
            return (
                _error_blocks(
                    f"'question' length must be between 1 and {MAX_ASK_QUESTION_CHARS} characters"
                ),
                True,
            )

        questions_dir = self._ask_dir / "questions"
        answers_dir = self._ask_dir / "answers"
        questions_dir.mkdir(parents=True, exist_ok=True)
        answers_dir.mkdir(parents=True, exist_ok=True)

        qid = uuid.uuid4().hex
        question_path = questions_dir / f"{qid}.json"
        answer_path = answers_dir / f"{qid}.json"
        tmp_path = questions_dir / f".{qid}.{uuid.uuid4().hex[:8]}.tmp"

        envelope = {
            "id": qid,
            "question": stripped,
            "created_at": time.time(),
        }
        tmp_path.write_text(json.dumps(envelope, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, question_path)

        deadline = time.monotonic() + self._ask_timeout_s
        while True:
            if answer_path.exists():
                try:
                    raw = answer_path.read_text(encoding="utf-8")
                    data = json.loads(raw)
                except (OSError, json.JSONDecodeError):
                    # Answer file may still be mid-write if writer was non-atomic.
                    pass
                else:
                    if not isinstance(data, dict):
                        return _error_blocks(f"malformed answer payload for question {qid}"), True
                    err = data.get("error")
                    if err:
                        return _error_blocks(f"ask_user error: {err}"), True
                    answer = data.get("answer")
                    if not isinstance(answer, str):
                        return (
                            _error_blocks(
                                f"answer payload for question {qid} missing 'answer' string"
                            ),
                            True,
                        )
                    return [{"type": "text", "text": answer}], False

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return (
                    _error_blocks(
                        f"ask_user timed out after {self._ask_timeout_s:g}s waiting for "
                        f"answer to question {qid}"
                    ),
                    True,
                )
            await asyncio.sleep(min(self._ask_poll_s, remaining))


def _encode_crop_within_max_bytes(crop: Any) -> tuple[bytes, str, int, int, bool]:
    """Encode a Pillow crop strictly within ``IMAGE_MAX_BYTES`` so ``tool_bridge`` keeps it.

    Preserves lossless 1:1 PNG whenever it already fits ``IMAGE_MAX_BYTES``;
    otherwise steps down through :func:`bound_image_for_model` (JPEG quality 85),
    then lower JPEG quality rungs, and finally gentle downscaling for worst-case
    high-entropy crops.
    """
    from PIL import Image

    out_buf = io.BytesIO()
    crop.save(out_buf, format="PNG")
    raw_png = out_buf.getvalue()
    out_w, out_h = crop.size
    if len(raw_png) <= IMAGE_MAX_BYTES:
        return raw_png, "image/png", int(out_w), int(out_h), False

    info = sniff_image(raw_png)
    if info is not None:
        payload, media_type, _ = bound_image_for_model(
            raw_png, info, max_edge=IMAGE_SCREEN_MAX_EDGE
        )
        if len(payload) <= IMAGE_MAX_BYTES:
            bound_info = sniff_image(payload)
            bw = bound_info.width if bound_info and bound_info.width else out_w
            bh = bound_info.height if bound_info and bound_info.height else out_h
            return payload, media_type, int(bw), int(bh), (bw, bh) != (out_w, out_h)

    # Pathological dense noise: flatten alpha if needed, step down JPEG quality,
    # then shrink dimensions until strictly <= IMAGE_MAX_BYTES.
    working = crop
    if working.mode in ("RGBA", "LA"):
        flat_mode = "RGB" if working.mode == "RGBA" else "L"
        fill = (255, 255, 255) if flat_mode == "RGB" else 255
        flat = Image.new(flat_mode, working.size, fill)
        flat.paste(working, mask=working.getchannel("A"))
        working = flat
    elif working.mode not in ("RGB", "L"):
        working = working.convert("RGB")

    for quality in (75, 65, 55, 45, 35):
        buf = io.BytesIO()
        working.save(buf, format="JPEG", quality=quality)
        candidate = buf.getvalue()
        if len(candidate) <= IMAGE_MAX_BYTES:
            return candidate, "image/jpeg", int(working.width), int(working.height), False

    resized = working
    while max(resized.size) > 64:
        next_w = max(1, round(resized.width * 0.8))
        next_h = max(1, round(resized.height * 0.8))
        resized = resized.resize((next_w, next_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=65)
        candidate = buf.getvalue()
        if len(candidate) <= IMAGE_MAX_BYTES:
            return candidate, "image/jpeg", int(resized.width), int(resized.height), True

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=35)
    return buf.getvalue(), "image/jpeg", int(resized.width), int(resized.height), True


def _error_blocks(message: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": message}]


# ---------------------------------------------------------------------------
# Tool JSON Schemas (flat & provider-safe: no $ref / anyOf)
# ---------------------------------------------------------------------------


def desktop_actions_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_ACTION_BATCH_SIZE,
                "description": (
                    "Ordered sequence of GUI actions to execute. Coordinates are in "
                    "model_visible pixel space (the exact pixel dimensions of the "
                    "screenshot shown to you). Scroll delta_y > 0 scrolls UP, "
                    "delta_y < 0 scrolls DOWN."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": sorted(_SUPPORTED_ACTIONS),
                            "description": "Action kind.",
                        },
                        "x": {
                            "type": "number",
                            "description": (
                                "X coordinate in model_visible pixels (start X for drag)."
                            ),
                        },
                        "y": {
                            "type": "number",
                            "description": (
                                "Y coordinate in model_visible pixels (start Y for drag)."
                            ),
                        },
                        "end_x": {
                            "type": "number",
                            "description": "Target X coordinate for drag in model_visible pixels.",
                        },
                        "end_y": {
                            "type": "number",
                            "description": "Target Y coordinate for drag in model_visible pixels.",
                        },
                        "button": {
                            "type": "string",
                            "enum": ["left", "right", "middle"],
                            "description": "Mouse button for click/drag (default 'left').",
                        },
                        "clicks": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 3,
                            "description": "Click count for 'click' (default 1).",
                        },
                        "delta_x": {
                            "type": "number",
                            "description": "Horizontal scroll delta.",
                        },
                        "delta_y": {
                            "type": "number",
                            "description": "Vertical scroll delta (> 0 up, < 0 down).",
                        },
                        "text": {
                            "type": "string",
                            "description": "Text payload for 'type' or 'paste_text'.",
                        },
                        "key": {
                            "type": "string",
                            "description": (
                                "Single key name for 'key' (e.g. 'enter', 'tab', 'esc')."
                            ),
                        },
                        "keys": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Chord keys pressed together for 'hotkey' (e.g. ['ctrl', 's'])."
                            ),
                        },
                        "seconds": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": MAX_WAIT_SECONDS,
                            "description": "Duration in seconds for 'wait'.",
                        },
                        "duration": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": MAX_DRAG_DURATION_S,
                            "description": "Drag duration in seconds (default 0.3).",
                        },
                        "interval": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": MAX_TYPE_INTERVAL_S,
                            "description": (
                                "Per-character delay in seconds for 'type' (default 0.02)."
                            ),
                        },
                    },
                    "required": ["type"],
                },
            }
        },
        "required": ["actions"],
        "additionalProperties": False,
    }


def desktop_inspect_region_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "x": {
                "type": "number",
                "description": "Left edge in model_visible pixels.",
            },
            "y": {
                "type": "number",
                "description": "Top edge in model_visible pixels.",
            },
            "width": {
                "type": "number",
                "description": "Region width in model_visible pixels (> 0).",
            },
            "height": {
                "type": "number",
                "description": "Region height in model_visible pixels (> 0).",
            },
        },
        "required": ["x", "y", "width", "height"],
        "additionalProperties": False,
    }


def desktop_ui_tree_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "active_window_only": {
                "type": "boolean",
                "description": (
                    "When true (default), filter to the active window/dialog; falls back "
                    "to all visible interactive nodes if no window is tagged active."
                ),
            },
            "max_chars": {
                "type": "integer",
                "minimum": 1,
                "description": f"Maximum output characters (default {DEFAULT_UI_TREE_MAX_CHARS}).",
            },
        },
        "additionalProperties": False,
    }


def start_service_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Short service identifier matching ^[A-Za-z0-9_-]{1,40}$.",
            },
            "cwd": {
                "type": "string",
                "description": "Absolute working directory for the service.",
            },
            "command": {
                "type": "string",
                "description": "Shell command line to run in the background.",
            },
        },
        "required": ["name", "cwd", "command"],
        "additionalProperties": False,
    }


def ask_user_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "Clarifying question to send to the operator/user.",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    }


def offered_tool_names(*, ask_enabled: bool) -> tuple[str, ...]:
    """Return the exact MCP tool names exported for a given configuration."""
    names = [
        DESKTOP_ACTIONS_TOOL,
        DESKTOP_INSPECT_REGION_TOOL,
        DESKTOP_UI_TREE_TOOL,
        START_SERVICE_TOOL,
    ]
    if ask_enabled:
        names.append(ASK_USER_TOOL)
    return tuple(names)


# ---------------------------------------------------------------------------
# Low-level MCP server wiring
# ---------------------------------------------------------------------------


def _blocks_to_mcp_result(blocks: Sequence[Mapping[str, Any]], *, is_error: bool) -> Any:
    import mcp.types as types

    content: list[Any] = []
    for block in blocks:
        if block["type"] == "text":
            content.append(types.TextContent(type="text", text=str(block["text"])))
        elif block["type"] == "image":
            meta = block.get("meta")
            payload: dict[str, Any] = {
                "type": "image",
                "data": str(block["data"]),
                "mimeType": str(block["mime_type"]),
            }
            if isinstance(meta, Mapping):
                payload["_meta"] = dict(meta)
            content.append(types.ImageContent.model_validate(payload))
    return types.CallToolResult(content=content, is_error=is_error)


def build_mcp_server(runtime: DesktopMcpRuntime) -> Any:
    """Build the low-level stdio MCP ``Server`` bound to ``runtime``."""
    import mcp.types as types
    from mcp.server.lowlevel import Server

    server = Server(SERVER_NAME)

    async def on_list_tools(
        ctx: Any, params: types.PaginatedRequestParams
    ) -> types.ListToolsResult:
        del ctx, params
        tools = [
            types.Tool(
                name=DESKTOP_ACTIONS_TOOL,
                description=(
                    "Execute one or more GUI actions (click, double_click, triple_click, "
                    "right_click, middle_click, move, drag, scroll, type, key, hotkey, "
                    "paste_text, wait, screenshot) in model_visible coordinates and return "
                    "a fresh screenshot. For hotkey pass keys pressed together; for scroll "
                    "delta_y > 0 is up and delta_y < 0 is down."
                ),
                input_schema=desktop_actions_schema(),
            ),
            types.Tool(
                name=DESKTOP_INSPECT_REGION_TOOL,
                description=(
                    "Read-only 1:1 native-pixel zoom of a rectangular region from the "
                    "latest cached screenshot (coordinates in model_visible space). "
                    "Use this to read small text, icons, or dense UI controls clearly."
                ),
                input_schema=desktop_inspect_region_schema(),
            ),
            types.Tool(
                name=DESKTOP_UI_TREE_TOOL,
                description=(
                    "Inspect the live desktop accessibility tree (AT-SPI) on demand and "
                    "return visible interactive UI nodes with exact model_visible center "
                    "coordinates and dimensions."
                ),
                input_schema=desktop_ui_tree_schema(),
            ),
            types.Tool(
                name=START_SERVICE_TOOL,
                description=(
                    "Start a persistent background service (via systemd-run --user, or "
                    "detached session fallback) that keeps running after this worker exits."
                ),
                input_schema=start_service_schema(),
            ),
        ]
        if runtime.ask_enabled:
            tools.append(
                types.Tool(
                    name=ASK_USER_TOOL,
                    description=(
                        "Ask the user a clarifying question when the request is ambiguous "
                        "or missing required information, and wait for their reply."
                    ),
                    input_schema=ask_user_schema(),
                )
            )
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        del ctx
        arguments = params.arguments or {}
        if params.name == DESKTOP_ACTIONS_TOOL:
            blocks, is_error = await runtime.desktop_actions(arguments)
            return _blocks_to_mcp_result(blocks, is_error=is_error)
        if params.name == DESKTOP_INSPECT_REGION_TOOL:
            blocks, is_error = runtime.desktop_inspect_region(arguments)
            return _blocks_to_mcp_result(blocks, is_error=is_error)
        if params.name == DESKTOP_UI_TREE_TOOL:
            blocks, is_error = runtime.desktop_ui_tree(arguments)
            return _blocks_to_mcp_result(blocks, is_error=is_error)
        if params.name == START_SERVICE_TOOL:
            blocks, is_error = runtime.start_service(arguments)
            return _blocks_to_mcp_result(blocks, is_error=is_error)
        if params.name == ASK_USER_TOOL and runtime.ask_enabled:
            blocks, is_error = await runtime.ask_user(arguments)
            return _blocks_to_mcp_result(blocks, is_error=is_error)
        return _blocks_to_mcp_result(_error_blocks(f"Unknown tool {params.name!r}"), is_error=True)

    server.add_request_handler("tools/list", types.PaginatedRequestParams, on_list_tools)
    server.add_request_handler("tools/call", types.CallToolRequestParams, on_call_tool)
    return server


def build_runtime_from_args(args: argparse.Namespace) -> DesktopMcpRuntime:
    """Construct a :class:`DesktopMcpRuntime` from parsed CLI arguments."""
    screenshot_url: str | None = args.screenshot_url
    a11y_url: str | None = args.a11y_url
    ask_dir = Path(args.ask_dir) if args.ask_dir else None

    capture_fn: ScreenCaptureFn = (
        (lambda: capture_screen_http(screenshot_url)) if screenshot_url else capture_screen_local
    )
    a11y_fn: A11yFetchFn | None = (lambda: fetch_a11y_http(a11y_url)) if a11y_url else None
    return DesktopMcpRuntime(
        capture_screen=capture_fn,
        a11y_fetcher=a11y_fn,
        ask_dir=ask_dir,
        service_prefix=args.service_prefix,
        settle_s=args.settle_s,
    )


async def serve(runtime: DesktopMcpRuntime) -> None:
    """Serve desktop MCP tools over stdio until stdin closes."""
    from mcp.server.stdio import stdio_server

    server = build_mcp_server(runtime)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve target-resident desktop control tools over MCP (stdio)."
    )
    parser.add_argument(
        "--screenshot-url",
        default=None,
        help=(
            "Optional HTTP GET endpoint returning raw PNG bytes "
            "(falls back to local PIL.ImageGrab / scrot when omitted)."
        ),
    )
    parser.add_argument(
        "--a11y-url",
        default=None,
        help="Optional HTTP GET endpoint returning JSON {'AT': '<xml>'} for desktop_ui_tree.",
    )
    parser.add_argument(
        "--ask-dir",
        default=None,
        help="Optional directory for file-bridged ask_user questions and answers.",
    )
    parser.add_argument(
        "--service-prefix",
        default=DEFAULT_SERVICE_PREFIX,
        help=f"Unit name prefix for start_service (default: {DEFAULT_SERVICE_PREFIX}).",
    )
    parser.add_argument(
        "--settle-s",
        type=float,
        default=DEFAULT_SETTLE_S,
        help=(
            "Seconds to pause after mutating GUI actions before capturing "
            f"(default: {DEFAULT_SETTLE_S})."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        runtime = build_runtime_from_args(args)
    except ValueError as error:
        print(f"desktop_mcp: invalid configuration: {error}", file=sys.stderr)
        return 2
    try:
        asyncio.run(serve(runtime))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
