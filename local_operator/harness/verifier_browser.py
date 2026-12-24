"""Strictly read-only, loopback-only Chrome DevTools Protocol (CDP) inspection.

Used by the verifier's ``inspect_target(browser_inspect=...)`` mode so Critic
v2.1 can verify deliverables living inside an open local browser/web app (e.g.
form values, table contents, confirmation pages, rendered UI screenshots)
without mutating page state or executing caller-supplied JavaScript.

Security & safety invariants:

* **Loopback-only:** Probes ONLY ``127.0.0.1`` via direct
  :class:`http.client.HTTPConnection` (bypassing HTTP proxies) and refuses any
  ``webSocketDebuggerUrl`` whose host is not ``127.0.0.1``, ``localhost``, or
  ``::1`` or whose scheme is not ``ws``.
* **Hardcoded read-only CDP calls only:** Calls ONLY ``Page.captureScreenshot``
  and ``Runtime.evaluate`` with the fixed module constant
  :data:`_READ_ONLY_DOM_SNAPSHOT_JS`. Never evaluates caller-supplied JS, never
  clicks, types, submits, navigates, or mutates the DOM, and never reads
  ``document.cookie``, ``localStorage``, or ``sessionStorage``.
* **Secret scrubbing:** Password/secret inputs are redacted in-DOM before
  leaving the browser, sensitive URL query parameters/userinfo are stripped,
  and all text/URLs pass through :func:`local_operator.redaction_shapes.scrub_secrets`.
* **Graceful degradation:** Returns ``not_dispatched=True`` whenever no local
  CDP browser is listening so non-browser tasks never burn a verifier command
  slot.
"""

from __future__ import annotations

import asyncio
import base64
import http.client
import json
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from local_operator.harness.types import ImageContent
from local_operator.redaction_shapes import scrub_secrets

#: Default Chromium remote-debugging port probed first on 127.0.0.1.
DEFAULT_CDP_PORT = 9222
#: Hard upper bound on candidate local loopback ports probed per call.
MAX_DISCOVERED_CDP_PORTS = 6
#: Short timeout for loopback HTTP ``/json/list`` discovery probes.
DEFAULT_CDP_DISCOVERY_TIMEOUT_S = 3.0
#: Fast timeout cap for lightweight turn-end manifest tab listing.
DEFAULT_MANIFEST_CDP_TIMEOUT_S = 1.0
#: Maximum non-blank tabs returned by :func:`fetch_loopback_cdp_tabs`.
MAX_MANIFEST_CDP_TABS = 8
#: Overall timeout for one read-only CDP WebSocket snapshot + screenshot.
DEFAULT_CDP_INSPECT_TIMEOUT_S = 10.0
#: Bounded timeout for the read-only ``Runtime.evaluate`` DOM snapshot step.
DEFAULT_CDP_DOM_TIMEOUT_S = 4.0
#: Short bounded timeout for ``Page.captureScreenshot`` so inactive/background
#: Chromium tabs that refuse to paint never discard the fast DOM snapshot.
DEFAULT_CDP_SCREENSHOT_TIMEOUT_S = 2.5
#: Upper bound on formatted DOM text summary returned to the verifier.
MAX_BROWSER_TEXT_CHARS = 14_000
#: Maximum non-blank tabs snapshotted concurrently in ``target="all"`` mode.
MAX_MULTI_TAB_SNAPSHOTS = 4
#: Maximum formatted characters per tab in ``target="all"`` multi-tab mode.
MULTI_TAB_PER_TAB_TEXT_CHARS = 1_500
#: Overall wall timeout for ``target="all"`` multi-tab batch snapshots.
DEFAULT_MULTI_TAB_TIMEOUT_S = 5.0
#: Maximum tab PNG screenshots pre-captured into ``RO_SCRATCH_DIR`` for visual audit.
MAX_PRECATURED_BROWSER_SCREENSHOTS = 2
#: Upper bound on CDP WebSocket frame size (handles crisp desktop PNGs safely).
MAX_CDP_WS_FRAME_BYTES = 25 * 1024 * 1024

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_ALLOWED_BIND_ADDRESSES: frozenset[str] = frozenset(
    {"127.0.0.1", "localhost", "::1", "0.0.0.0", "::"}
)
_BROWSER_PROC_RE = re.compile(
    r"(?:chrom(?:e|ium)|msedge|brave|vivaldi|opera|electron|playwright|headless_shell)",
    re.IGNORECASE,
)
_DEBUG_PORT_RE = re.compile(r"--remote-debugging-port(?:=|\s+)(\d{1,5})\b")
_DEBUG_ADDR_RE = re.compile(r"--remote-debugging-address(?:=|\s+)([^\s\"']+)")
_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "token",
        "access_token",
        "access-token",
        "id_token",
        "refresh_token",
        "auth",
        "auth_token",
        "authorization",
        "api_key",
        "api-key",
        "x-api-key",
        "apikey",
        "key",
        "secret",
        "client_secret",
        "private_token",
        "bearer",
        "password",
        "passwd",
        "pwd",
        "session",
        "session_id",
        "sid",
        "jwt",
        "code",
        "sig",
        "signature",
        "credential",
        "credentials",
    }
)
_BLANK_TAB_URLS: frozenset[str] = frozenset(
    {
        "",
        "about:blank",
        "chrome://newtab",
        "chrome://blank",
        "edge://newtab",
        "brave://newtab",
    }
)

#: Fixed, non-caller-editable read-only DOM snapshot script.
#: Deliberately NEVER reads ``document.cookie``, ``localStorage``, or
#: ``sessionStorage``, NEVER triggers clicks/submits/navigation/fetches, and
#: redacts password/secret inputs before values ever leave the browser.
_READ_ONLY_DOM_SNAPSHOT_JS = r"""
(() => {
  const MAX_TEXT = 12000;
  const MAX_HEADINGS = 40;
  const MAX_FORMS = 80;
  const MAX_TABLES = 10;
  const MAX_TABLE_ROWS = 25;
  const MAX_TABLE_COLS = 12;
  const MAX_SHADOW_DEPTH = 4;
  const MAX_IFRAME_DEPTH = 2;
  const MAX_ROOTS = 40;
  const MAX_EDITORS = 20;
  const SENSITIVE_RE = /passw|pwd|secret|token|api[\s_-]?key|cvv|cvc|card[\s_-]?num|ssn/i;

  const isVisible = (el, viewWin) => {
    if (!el || el.nodeType !== 1) return false;
    try {
      const w = viewWin || window;
      const style = w.getComputedStyle ? w.getComputedStyle(el) : window.getComputedStyle(el);
      if (!style || style.display === "none" || style.visibility === "hidden") return false;
      const rect = el.getBoundingClientRect();
      return rect.width > 0 || rect.height > 0 || el.tagName === "INPUT";
    } catch (_e) {
      return true;
    }
  };

  const clean = (s, cap = 240) => {
    const t = String(s == null ? "" : s).replace(/\s+/g, " ").trim();
    return t.length > cap ? t.slice(0, cap - 3) + "..." : t;
  };

  const roots = [];
  const visitedRoots = new Set();
  const collectRoots = (root, shadowDepth, iframeDepth, viewWin, kind) => {
    if (!root || visitedRoots.has(root) || roots.length >= MAX_ROOTS) return;
    visitedRoots.add(root);
    roots.push({ root, win: viewWin || window, kind });
    let all = [];
    try {
      all = root.querySelectorAll ? root.querySelectorAll("*") : [];
    } catch (_e) {
      return;
    }
    for (const el of all) {
      if (roots.length >= MAX_ROOTS) break;
      if (shadowDepth < MAX_SHADOW_DEPTH && el.shadowRoot) {
        collectRoots(el.shadowRoot, shadowDepth + 1, iframeDepth, viewWin, "shadow");
      }
      if (iframeDepth < MAX_IFRAME_DEPTH && el.tagName === "IFRAME") {
        try {
          const doc = el.contentDocument;
          const cw = el.contentWindow || viewWin || window;
          if (doc) {
            collectRoots(doc, 0, iframeDepth + 1, cw, "iframe");
          }
        } catch (_e) {
          // Cross-origin iframe: skip safely without throwing.
        }
      }
    }
  };
  collectRoots(document, 0, 0, window, "document");

  const headings = [];
  const seenHeadings = new Set();
  for (const { root, win } of roots) {
    if (headings.length >= MAX_HEADINGS) break;
    let nodes = [];
    try {
      nodes = root.querySelectorAll('h1, h2, h3, h4, [role="heading"]');
    } catch (_e) {
      continue;
    }
    for (const el of nodes) {
      if (headings.length >= MAX_HEADINGS) break;
      if (seenHeadings.has(el) || !isVisible(el, win)) continue;
      seenHeadings.add(el);
      const tag = String(el.tagName || "").toLowerCase();
      const ariaLvl = el.getAttribute ? el.getAttribute("aria-level") : "";
      const level = /^h[1-6]$/.test(tag) ? tag : ariaLvl ? `h${ariaLvl}` : "heading";
      const text = clean(el.innerText || el.textContent || "", 200);
      if (text) headings.push({ level, text });
    }
  }

  const labelFor = (el) => {
    if (el.labels && el.labels.length > 0) {
      const joined = Array.from(el.labels)
        .map((l) => clean(l.innerText || l.textContent || "", 120))
        .filter(Boolean)
        .join(" / ");
      if (joined) return joined;
    }
    const aria = el.getAttribute ? el.getAttribute("aria-label") : "";
    if (aria) return clean(aria, 120);
    const placeholder = el.getAttribute ? el.getAttribute("placeholder") : "";
    if (placeholder) return clean(placeholder, 120);
    const titleAttr = el.getAttribute ? el.getAttribute("title") : "";
    if (titleAttr) return clean(titleAttr, 120);
    return clean(el.name || el.id || "", 120);
  };

  const forms = [];
  for (const { root } of roots) {
    if (forms.length >= MAX_FORMS) break;
    let controls = [];
    try {
      controls = root.querySelectorAll("input, textarea, select");
    } catch (_e) {
      continue;
    }
    for (const el of controls) {
      if (forms.length >= MAX_FORMS) break;
      const tag = el.tagName.toLowerCase();
      const type = tag === "input" ? String(el.type || "text").toLowerCase() : tag;
      if (type === "hidden") continue;
      const name = clean(el.name || el.id || "", 100);
      const label = labelFor(el);
      const auto = String((el.getAttribute && el.getAttribute("autocomplete")) || "").toLowerCase();
      const isSensitive =
        type === "password" ||
        auto.includes("password") ||
        auto.includes("cc-") ||
        SENSITIVE_RE.test(name) ||
        SENSITIVE_RE.test(label);

      let value = "";
      let checked = null;
      if (isSensitive) {
        value = el.value ? "[REDACTED]" : "";
      } else if (type === "checkbox" || type === "radio") {
        checked = Boolean(el.checked);
        value = clean(el.value || "", 120);
      } else if (tag === "select") {
        const selected = Array.from(el.selectedOptions || [])
          .map((opt) => clean(opt.textContent || opt.value || "", 120))
          .filter(Boolean);
        value = selected.join(", ");
      } else {
        value = clean(el.value || "", 240);
      }

      forms.push({
        tag,
        type,
        name,
        label,
        value,
        checked,
        disabled: Boolean(el.disabled),
      });
    }
  }

  // Capture [contenteditable], CodeMirror (.cm-editor/.CodeMirror), and Monaco (.monaco-editor).
  const capturedEditors = [];
  let editorCount = 0;
  const isInsideCapturedEditor = (el) => {
    for (const parent of capturedEditors) {
      if (parent === el) return true;
      try {
        if (parent.contains && parent.contains(el)) return true;
      } catch (_e) {
        // Ignore cross-boundary containment errors.
      }
    }
    return false;
  };
  for (const { root, win } of roots) {
    if (forms.length >= MAX_FORMS || editorCount >= MAX_EDITORS) break;
    let editors = [];
    try {
      editors = root.querySelectorAll(
        '.monaco-editor, .cm-editor, .CodeMirror, ' +
        '[contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]'
      );
    } catch (_e) {
      continue;
    }
    for (const el of editors) {
      if (forms.length >= MAX_FORMS || editorCount >= MAX_EDITORS) break;
      if (isInsideCapturedEditor(el) || !isVisible(el, win)) continue;
      capturedEditors.push(el);
      const cls = String(el.className || "");
      let edType = "contenteditable";
      let contentNode = el;
      if (cls.includes("monaco-editor")) {
        edType = "monaco";
        contentNode = (el.querySelector && el.querySelector(".view-lines")) || el;
      } else if (cls.includes("cm-editor")) {
        edType = "codemirror";
        contentNode = (el.querySelector && el.querySelector(".cm-content")) || el;
      } else if (cls.includes("CodeMirror")) {
        edType = "codemirror";
        contentNode = (el.querySelector && el.querySelector(".CodeMirror-code")) || el;
      }
      const name = clean(
        el.id ||
          (el.getAttribute && (el.getAttribute("data-testid") || el.getAttribute("name"))) ||
          "",
        100
      );
      const label = labelFor(el) || edType;
      const isSensitive = SENSITIVE_RE.test(name) || SENSITIVE_RE.test(label);
      const rawVal = String(contentNode.innerText || contentNode.textContent || "");
      const value = isSensitive ? (rawVal.trim() ? "[REDACTED]" : "") : clean(rawVal, 480);
      forms.push({
        tag: "editor",
        type: edType,
        name,
        label,
        value,
        checked: null,
        disabled: Boolean(el.getAttribute && el.getAttribute("aria-disabled") === "true"),
      });
      editorCount += 1;
    }
  }

  const tables = [];
  const seenTables = new Set();
  for (const { root, win } of roots) {
    if (tables.length >= MAX_TABLES) break;
    let htmlTables = [];
    try {
      htmlTables = root.querySelectorAll("table");
    } catch (_e) {
      htmlTables = [];
    }
    for (const tbl of htmlTables) {
      if (tables.length >= MAX_TABLES) break;
      if (seenTables.has(tbl) || !isVisible(tbl, win)) continue;
      seenTables.add(tbl);
      const rows = [];
      for (const tr of tbl.querySelectorAll("tr")) {
        if (rows.length >= MAX_TABLE_ROWS) break;
        const cells = [];
        for (const cell of tr.querySelectorAll("th, td")) {
          if (cells.length >= MAX_TABLE_COLS) break;
          cells.push(clean(cell.innerText || cell.textContent || "", 120));
        }
        if (cells.some(Boolean)) rows.push(cells);
      }
      if (rows.length > 0) tables.push(rows);
    }

    // ARIA role="grid", role="table", and role="treegrid" structures.
    let ariaTables = [];
    try {
      ariaTables = root.querySelectorAll('[role="grid"], [role="table"], [role="treegrid"]');
    } catch (_e) {
      ariaTables = [];
    }
    for (const grid of ariaTables) {
      if (tables.length >= MAX_TABLES) break;
      if (seenTables.has(grid) || String(grid.tagName || "").toLowerCase() === "table") continue;
      if (!isVisible(grid, win)) continue;
      seenTables.add(grid);
      const rows = [];
      let rowEls = [];
      try {
        rowEls = grid.querySelectorAll('[role="row"]');
      } catch (_e) {
        continue;
      }
      for (const tr of rowEls) {
        if (rows.length >= MAX_TABLE_ROWS) break;
        const cells = [];
        let cellEls = [];
        try {
          cellEls = tr.querySelectorAll(
            '[role="columnheader"], [role="rowheader"], [role="gridcell"], [role="cell"]'
          );
        } catch (_e) {
          continue;
        }
        for (const cell of cellEls) {
          if (cells.length >= MAX_TABLE_COLS) break;
          cells.push(clean(cell.innerText || cell.textContent || "", 120));
        }
        if (cells.some(Boolean)) rows.push(cells);
      }
      if (rows.length > 0) tables.push(rows);
    }
  }

  const textChunks = [];
  try {
    const mainText = document.body ? String(document.body.innerText || "") : "";
    const trimmedMain = mainText.replace(/\r\n/g, "\n").trim();
    if (trimmedMain) textChunks.push(trimmedMain);
  } catch (_e) {
    // Ignore body read failures.
  }
  const SKIP_TEXT_TAGS = new Set(["STYLE", "SCRIPT", "NOSCRIPT", "TEMPLATE"]);
  function extractVisibleText(node, win, budget) {
    if (!node || budget.left <= 0) return "";
    // Real browser ShadowRoot (DocumentFragment) has no .innerText; walk child
    // nodes and skip STYLE/SCRIPT/NOSCRIPT/TEMPLATE so raw shadow CSS never
    // floods bodyText.
    const kids =
      node.childNodes && node.childNodes.length ? node.childNodes : node.children;
    if (kids && kids.length) {
      const parts = [];
      for (const child of kids) {
        if (budget.left <= 0) break;
        if (!child) continue;
        if (child.nodeType === 3) {
          const txt = String(child.nodeValue || child.textContent || "").trim();
          if (txt) {
            parts.push(txt);
            budget.left -= txt.length + 1;
          }
          continue;
        }
        if (child.nodeType === 8) continue;
        const tag = String(child.tagName || "").toUpperCase();
        if (SKIP_TEXT_TAGS.has(tag)) continue;
        if (tag && !isVisible(child, win)) continue;
        let sub = "";
        if (typeof child.innerText === "string") {
          sub = child.innerText.replace(/\r\n/g, "\n").trim();
          if (sub) budget.left -= sub.length + 1;
        } else {
          sub = extractVisibleText(child, win, budget);
        }
        if (sub) parts.push(sub);
      }
      return parts.join("\n").trim();
    }
    const tag = String(node.tagName || "").toUpperCase();
    if (SKIP_TEXT_TAGS.has(tag)) return "";
    if (typeof node.innerText === "string") {
      const txt = node.innerText.replace(/\r\n/g, "\n").trim();
      if (txt) budget.left -= txt.length + 1;
      return txt;
    }
    const raw =
      node.nodeType === 3
        ? String(node.nodeValue || node.textContent || "")
        : String(node.textContent || "");
    const txt = raw.replace(/\r\n/g, "\n").trim();
    if (txt) budget.left -= txt.length + 1;
    return txt;
  }

  let totalTextLen = textChunks.reduce((acc, s) => acc + s.length, 0);
  for (const { root, win, kind } of roots) {
    if (kind === "document" || totalTextLen >= MAX_TEXT) continue;
    try {
      const target = kind === "iframe" ? root.body : root;
      if (!target) continue;
      let chunk = "";
      if (typeof target.innerText === "string") {
        chunk = target.innerText.replace(/\r\n/g, "\n").trim();
      } else {
        chunk = extractVisibleText(target, win, { left: MAX_TEXT - totalTextLen });
      }
      if (!chunk) continue;
      if (textChunks.some((existing) => existing.includes(chunk))) continue;
      const prefix = kind === "iframe" ? "[iframe] " : "[shadow] ";
      const piece = prefix + chunk;
      textChunks.push(piece);
      totalTextLen += piece.length + 1;
    } catch (_e) {
      // Skip unreadable root cleanly.
    }
  }
  let bodyText = textChunks.join("\n").trim();
  if (bodyText.length > MAX_TEXT) {
    bodyText = bodyText.slice(0, MAX_TEXT) + "\n[...DOM text truncated...]";
  }

  let timezone = "";
  let tzOffsetMinutes = null;
  try {
    timezone = String(Intl.DateTimeFormat().resolvedOptions().timeZone || "");
    tzOffsetMinutes = -new Date().getTimezoneOffset();
  } catch (_e) {}

  return {
    title: clean(document.title || "", 300),
    url: String(window.location && window.location.href ? window.location.href : ""),
    timezone,
    tzOffsetMinutes,
    headings,
    forms,
    tables,
    text: bodyText,
  };
})()
"""


@dataclass(frozen=True)
class CdpTabInfo:
    """One discovered local loopback CDP page tab."""

    index: int
    port: int
    title: str
    url: str
    ws_url: str


@dataclass(frozen=True)
class BrowserInspectResult:
    """Outcome of :func:`inspect_local_browser`."""

    images: list[ImageContent]
    summary: str
    tabs: tuple[CdpTabInfo, ...] = ()
    error: str | None = None
    not_dispatched: bool = False
    snapshot_data: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def is_loopback_url(url: str, *, allowed_schemes: frozenset[str]) -> bool:
    """Return True iff ``url`` uses an allowed scheme targeting loopback ONLY."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in allowed_schemes:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = (parsed.hostname or "").strip().lower()
    if host not in _LOOPBACK_HOSTS:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    return True


def validate_loopback_cdp_ws_url(ws_url: str) -> str:
    """Validate that a CDP WebSocket debugger URL targets loopback ``ws://`` ONLY."""
    cleaned = (ws_url or "").strip()
    if not is_loopback_url(cleaned, allowed_schemes=frozenset({"ws"})):
        raise ValueError(
            "Refused non-loopback or non-ws CDP debugger URL: only ws://127.0.0.1, "
            "ws://localhost, or ws://[::1] endpoints are permitted."
        )
    return cleaned


def _scrub_kv_pairs(raw: str) -> str:
    """Redact sensitive key=value query/fragment parameters."""
    pairs = parse_qsl(raw, keep_blank_values=True)
    redacted_pairs: list[tuple[str, str]] = []
    for key, val in pairs:
        if key.lower() in _SENSITIVE_QUERY_KEYS:
            redacted_pairs.append((key, "[redacted]"))
        else:
            redacted_pairs.append((key, val))
    return urlencode(redacted_pairs, doseq=True, safe="[]")


_MALFORMED_USERINFO_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)([^/@\s]+)@")
_MALFORMED_SENSITIVE_KV_RE = re.compile(
    r"(?i)([?&#])("
    + "|".join(re.escape(k) for k in sorted(_SENSITIVE_QUERY_KEYS, key=len, reverse=True))
    + r")=([^&#\s]*)"
)


def scrub_url(url: str, secrets: Sequence[str] = ()) -> str:
    """Redact userinfo, sensitive query/fragment params, and secret values from a URL."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    try:
        parsed = urlparse(cleaned)
        netloc = parsed.netloc
        if "@" in netloc:
            _userinfo, hostport = netloc.rsplit("@", 1)
            netloc = f"[redacted]@{hostport}"
        query = _scrub_kv_pairs(parsed.query) if parsed.query else ""
        fragment = parsed.fragment
        if fragment:
            if "?" in fragment:
                frag_path, frag_qs = fragment.split("?", 1)
                if "=" in frag_path:
                    frag_path = _scrub_kv_pairs(frag_path)
                fragment = f"{frag_path}?{_scrub_kv_pairs(frag_qs)}"
            elif "=" in fragment:
                fragment = _scrub_kv_pairs(fragment)
        cleaned = urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, query, fragment))
    except ValueError:
        # Fallback for malformed URLs (e.g. broken IPv6 brackets) that raise in urlparse:
        # still strip userinfo and sensitive query/fragment key=value secrets.
        cleaned = _MALFORMED_USERINFO_RE.sub(r"\1[redacted]@", cleaned)
        cleaned = _MALFORMED_SENSITIVE_KV_RE.sub(r"\1\2=[redacted]", cleaned)
    return scrub_secrets(cleaned, secrets)


#: Backward-compatible internal alias for :func:`scrub_url`.
_scrub_url = scrub_url


def _is_blank_browser_tab_url(url: str) -> bool:
    """Return True when ``url`` is empty or a browser new-tab/blank placeholder."""
    return (url or "").strip().lower().rstrip("/") in _BLANK_TAB_URLS


def _extract_cdp_ports_from_command_lines(lines: Sequence[str]) -> list[int]:
    """Extract valid loopback-reachable ``--remote-debugging-port`` values from cmdlines."""
    found: list[int] = []
    seen: set[int] = set()
    for line in lines:
        if not line or not _BROWSER_PROC_RE.search(line):
            continue
        port_match = _DEBUG_PORT_RE.search(line)
        if port_match is None:
            continue
        addr_match = _DEBUG_ADDR_RE.search(line)
        if addr_match is not None:
            addr = addr_match.group(1).strip().strip("[]").lower()
            if addr not in _ALLOWED_BIND_ADDRESSES:
                continue
        try:
            port = int(port_match.group(1))
        except ValueError:
            continue
        if 1 <= port <= 65535 and port not in seen:
            seen.add(port)
            found.append(port)
    return found


def discover_local_cdp_ports(
    *,
    extra_ports: Sequence[int] = (),
) -> tuple[int, ...]:
    """Return candidate local loopback CDP ports (default 9222 + active local Chromium)."""
    candidates: list[int] = []
    seen: set[int] = set()

    def _add(port: int) -> None:
        if 1 <= port <= 65535 and port not in seen and len(candidates) < MAX_DISCOVERED_CDP_PORTS:
            seen.add(port)
            candidates.append(port)

    for raw in extra_ports:
        if not isinstance(raw, bool) and isinstance(raw, int):
            _add(raw)
    _add(DEFAULT_CDP_PORT)

    cmdlines: list[str] = []
    proc_root = Path("/proc")
    if sys.platform.startswith("linux") and proc_root.is_dir():
        try:
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    raw = (entry / "cmdline").read_bytes()
                except OSError:
                    continue
                if raw:
                    cmdlines.append(raw.replace(b"\x00", b" ").decode("utf-8", errors="replace"))
        except OSError:
            pass
    elif sys.platform != "win32":
        try:
            completed = subprocess.run(
                ["ps", "-eo", "command"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
            if completed.returncode == 0 and completed.stdout:
                cmdlines.extend(completed.stdout.decode("utf-8", errors="replace").splitlines())
        except (OSError, subprocess.SubprocessError):
            pass

    for port in _extract_cdp_ports_from_command_lines(cmdlines):
        _add(port)
    return tuple(candidates)


def _fetch_json_list_loopback(port: int, timeout_s: float) -> list[dict[str, Any]] | None:
    """Query ``GET http://127.0.0.1:<port>/json/list`` directly (bypassing proxies)."""
    if not (1 <= port <= 65535):
        return None
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=max(0.1, float(timeout_s)))
    try:
        conn.request("GET", "/json/list", headers={"Host": f"127.0.0.1:{port}"})
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        raw = resp.read(2 * 1024 * 1024)
    except (OSError, http.client.HTTPException):
        return None
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(parsed, list):
        return None
    return [row for row in parsed if isinstance(row, dict)]


def _discover_loopback_cdp_tabs(
    *,
    ports: Sequence[int] | None = None,
    timeout_s: float = DEFAULT_CDP_DISCOVERY_TIMEOUT_S,
) -> tuple[tuple[CdpTabInfo, ...], tuple[int, ...], str | None]:
    """Probe local loopback CDP ports and return discovered page tabs.

    Returns ``(tabs, probed_ports, security_error)``.
    """
    candidate_ports = (
        tuple(
            p for p in ports if not isinstance(p, bool) and isinstance(p, int) and 1 <= p <= 65535
        )
        if ports is not None
        else discover_local_cdp_ports()
    )
    if not candidate_ports:
        return (), (), None

    bounded_timeout = max(0.1, float(timeout_s))
    deadline = time.monotonic() + bounded_timeout
    per_port_cap = max(0.1, min(1.5, bounded_timeout))
    security_refusal: str | None = None

    for port in candidate_ports:
        remaining = deadline - time.monotonic()
        if remaining <= 0.02:
            break
        rows = _fetch_json_list_loopback(port, min(per_port_cap, remaining))
        if rows is None:
            continue
        tabs: list[CdpTabInfo] = []
        for row in rows:
            if str(row.get("type") or "").lower() != "page":
                continue
            ws_url = str(row.get("webSocketDebuggerUrl") or "").strip()
            if ws_url:
                try:
                    ws_url = validate_loopback_cdp_ws_url(ws_url)
                except ValueError as err:
                    security_refusal = str(err)
                    continue
            tabs.append(
                CdpTabInfo(
                    index=len(tabs),
                    port=port,
                    title=str(row.get("title") or "").strip(),
                    url=str(row.get("url") or "").strip(),
                    ws_url=ws_url,
                )
            )
        if tabs:
            return tuple(tabs), candidate_ports, None
        if security_refusal is not None:
            return (), candidate_ports, security_refusal
    return (), candidate_ports, security_refusal


def fetch_loopback_cdp_tabs(
    timeout_s: float = DEFAULT_MANIFEST_CDP_TIMEOUT_S,
    *,
    ports: Sequence[int] | None = None,
    secrets: Sequence[str] = (),
    max_tabs: int = MAX_MANIFEST_CDP_TABS,
) -> list[dict[str, str]]:
    """Return up to ``max_tabs`` non-blank, secret-scrubbed local CDP page tabs.

    Strictly read-only and loopback-only (``127.0.0.1`` direct HTTP, no proxies,
    no WebSocket evaluation). Clamps timeout to ``<= 1.0s`` and returns ``[]``
    immediately when no local CDP port is listening or on any security refusal.
    Preserves each tab's true 0-based CDP ``index`` so ``browser_inspect=<idx>``
    addresses the exact same page tab.
    """
    cap = max(0, int(max_tabs))
    if cap == 0:
        return []
    bounded_timeout = max(0.1, min(float(timeout_s), DEFAULT_MANIFEST_CDP_TIMEOUT_S))
    try:
        tabs, _probed_ports, security_error = _discover_loopback_cdp_tabs(
            ports=ports,
            timeout_s=bounded_timeout,
        )
    except Exception:  # noqa: BLE001 — manifest enrichment degrades silently
        return []
    if security_error is not None or not tabs:
        return []

    results: list[dict[str, str]] = []
    for tab in tabs:
        if _is_blank_browser_tab_url(tab.url):
            continue
        safe_title = scrub_secrets(tab.title or "(untitled)", secrets)
        safe_url = scrub_url(tab.url, secrets)
        if not safe_url:
            continue
        results.append(
            {
                "index": str(tab.index),
                "title": safe_title,
                "url": safe_url,
            }
        )
        if len(results) >= cap:
            break
    return results


def _format_tab_list(tabs: Sequence[CdpTabInfo], secrets: Sequence[str] = ()) -> str:
    lines = [f"Open local browser tabs ({len(tabs)} page tab(s) on 127.0.0.1:{tabs[0].port}):"]
    for tab in tabs:
        safe_title = scrub_secrets(tab.title or "(untitled)", secrets)
        safe_url = scrub_url(tab.url or "(blank)", secrets)
        lines.append(f"[{tab.index}] {safe_title} — {safe_url}")
    return "\n".join(lines)


def _select_tab(tabs: Sequence[CdpTabInfo], selector: str) -> CdpTabInfo | None:
    cleaned = selector.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        idx = int(cleaned)
        if 0 <= idx < len(tabs):
            return tabs[idx]
        return None
    needle = cleaned.lower()
    for tab in tabs:
        if needle in tab.title.lower() or needle in tab.url.lower():
            return tab
    return None


async def _cdp_request(ws: Any, msg_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Send one CDP JSON-RPC command and await its matching response frame."""
    await ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
    while True:
        raw = await ws.recv()
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except ValueError:
            continue
        if isinstance(payload, dict) and payload.get("id") == msg_id:
            return payload


def _format_utc_offset(tz_offset_minutes: Any) -> str:
    """Format minutes-east-of-UTC (e.g. ``-420``) as ``UTC-07:00``."""
    if isinstance(tz_offset_minutes, bool) or not isinstance(tz_offset_minutes, (int, float)):
        return ""
    total_min = int(round(float(tz_offset_minutes)))
    sign = "+" if total_min >= 0 else "-"
    abs_min = abs(total_min)
    hours, mins = divmod(abs_min, 60)
    return f"UTC{sign}{hours:02d}:{mins:02d}"


def _format_browser_timezone_line(snapshot: Mapping[str, Any]) -> str:
    """Format ``Browser timezone: <tz> (UTC±HH:MM)`` from a DOM snapshot dict, or ``""``."""
    tz_name = str(snapshot.get("timezone") or "").strip()
    offset_str = _format_utc_offset(snapshot.get("tzOffsetMinutes"))
    if tz_name and offset_str:
        return f"Browser timezone: {tz_name} ({offset_str})"
    if tz_name:
        return f"Browser timezone: {tz_name}"
    if offset_str:
        return f"Browser timezone: {offset_str}"
    return ""


def _scrub_snapshot_tab_payload(
    snapshot: Mapping[str, Any],
    *,
    tab: CdpTabInfo,
    secrets: Sequence[str] = (),
    max_body_chars: int = MAX_BROWSER_TEXT_CHARS,
) -> dict[str, Any]:
    """Build a secret-scrubbed structured JSON dictionary for one browser tab."""
    title = scrub_secrets(str(snapshot.get("title") or tab.title or "(untitled)"), secrets)
    url = scrub_url(str(snapshot.get("url") or tab.url or ""), secrets)
    tz_name = scrub_secrets(str(snapshot.get("timezone") or "").strip(), secrets)
    raw_offset = snapshot.get("tzOffsetMinutes")
    tz_offset = (
        int(round(float(raw_offset)))
        if isinstance(raw_offset, (int, float)) and not isinstance(raw_offset, bool)
        else None
    )

    headings_out: list[dict[str, str]] = []
    raw_headings = snapshot.get("headings")
    if isinstance(raw_headings, list):
        for row in raw_headings[:30]:
            if isinstance(row, dict):
                txt = scrub_secrets(str(row.get("text") or "").strip(), secrets)
                if txt:
                    headings_out.append({"level": str(row.get("level") or "h"), "text": txt})

    forms_out: list[dict[str, Any]] = []
    raw_forms = snapshot.get("forms")
    if isinstance(raw_forms, list):
        for row in raw_forms[:60]:
            if not isinstance(row, dict):
                continue
            forms_out.append(
                {
                    "tag": str(row.get("tag") or ""),
                    "type": str(row.get("type") or ""),
                    "name": scrub_secrets(str(row.get("name") or ""), secrets),
                    "label": scrub_secrets(str(row.get("label") or ""), secrets),
                    "value": scrub_secrets(str(row.get("value") or ""), secrets),
                    "checked": row.get("checked") if isinstance(row.get("checked"), bool) else None,
                    "disabled": bool(row.get("disabled")),
                }
            )

    tables_out: list[list[list[str]]] = []
    raw_tables = snapshot.get("tables")
    if isinstance(raw_tables, list):
        for tbl in raw_tables[:6]:
            if not isinstance(tbl, list):
                continue
            cleaned_rows: list[list[str]] = []
            for row in tbl[:20]:
                if isinstance(row, list):
                    cleaned_rows.append([scrub_secrets(str(c), secrets) for c in row[:12]])
            if cleaned_rows:
                tables_out.append(cleaned_rows)

    body_text = scrub_secrets(str(snapshot.get("text") or "").strip(), secrets)
    if len(body_text) > max_body_chars:
        body_text = body_text[:max_body_chars] + "\n[...DOM text truncated...]"

    return {
        "index": tab.index,
        "title": title,
        "url": url,
        "timezone": tz_name,
        "tz_offset_minutes": tz_offset,
        "tz_offset_label": _format_utc_offset(tz_offset),
        "headings": headings_out,
        "forms": forms_out,
        "tables": tables_out,
        "body_text": body_text,
    }


def _format_dom_snapshot(
    snapshot: dict[str, Any],
    *,
    tab: CdpTabInfo,
    secrets: Sequence[str] = (),
    max_chars: int = MAX_BROWSER_TEXT_CHARS,
) -> str:
    """Format a compact, secret-scrubbed read-only DOM text summary."""
    title = scrub_secrets(str(snapshot.get("title") or tab.title or "(untitled)"), secrets)
    url = scrub_url(str(snapshot.get("url") or tab.url or ""), secrets)
    parts: list[str] = [
        f"Browser tab [{tab.index}] (read-only CDP snapshot):",
        f"Title: {title}",
        f"URL: {url}",
    ]
    tz_line = _format_browser_timezone_line(snapshot)
    if tz_line:
        parts.append(scrub_secrets(tz_line, secrets))

    headings = snapshot.get("headings")
    if isinstance(headings, list) and headings:
        h_lines = ["Headings:"]
        for row in headings[:30]:
            if isinstance(row, dict):
                lvl = str(row.get("level") or "h")
                txt = scrub_secrets(str(row.get("text") or "").strip(), secrets)
                if txt:
                    h_lines.append(f"- {lvl}: {txt}")
        if len(h_lines) > 1:
            parts.append("\n".join(h_lines))

    forms = snapshot.get("forms")
    if isinstance(forms, list) and forms:
        f_lines = ["Form fields:"]
        for row in forms[:60]:
            if not isinstance(row, dict):
                continue
            ftype = str(row.get("type") or row.get("tag") or "field")
            label = scrub_secrets(str(row.get("label") or row.get("name") or "(unnamed)"), secrets)
            val = scrub_secrets(str(row.get("value") or ""), secrets)
            checked = row.get("checked")
            disabled = " [disabled]" if row.get("disabled") else ""
            if isinstance(checked, bool):
                state = f"checked={str(checked).lower()}"
                if val:
                    state += f" value={val!r}"
            else:
                state = f"value={val!r}"
            f_lines.append(f"- [{ftype}] {label}: {state}{disabled}")
        if len(f_lines) > 1:
            parts.append("\n".join(f_lines))

    tables = snapshot.get("tables")
    if isinstance(tables, list) and tables:
        t_lines = ["Tables:"]
        for t_idx, rows in enumerate(tables[:6], 1):
            if not isinstance(rows, list) or not rows:
                continue
            t_lines.append(f"Table {t_idx}:")
            for row in rows[:20]:
                if isinstance(row, list):
                    cells = [scrub_secrets(str(c), secrets) for c in row[:12]]
                    t_lines.append("  | " + " | ".join(cells) + " |")
        if len(t_lines) > 1:
            parts.append("\n".join(t_lines))

    body_text = scrub_secrets(str(snapshot.get("text") or "").strip(), secrets)
    if body_text:
        parts.append("Visible text:\n" + body_text)

    combined = "\n\n".join(parts)
    if len(combined) > max_chars:
        combined = (
            combined[:max_chars]
            + f"\n[... browser snapshot truncated: {len(combined)} chars total]"
        )
    return combined


def _screenshot_omitted_timeout_note(timeout_s: float) -> str:
    return (
        f"Screenshot omitted (tab did not paint within {timeout_s:.1f}s; "
        "likely background tab); read-only DOM text captured above."
    )


async def _inspect_tab_via_cdp(
    tab: CdpTabInfo,
    *,
    timeout_s: float,
    dom_timeout_s: float = DEFAULT_CDP_DOM_TIMEOUT_S,
    screenshot_timeout_s: float = DEFAULT_CDP_SCREENSHOT_TIMEOUT_S,
    secrets: Sequence[str] = (),
    capture_screenshot: bool = True,
    max_text_chars: int = MAX_BROWSER_TEXT_CHARS,
) -> BrowserInspectResult:
    """Connect to a loopback CDP WebSocket and capture read-only DOM + screenshot.

    Always runs ``Runtime.evaluate`` first with its own bounded timeout, then
    runs ``Page.captureScreenshot`` with a short bounded timeout (default 2.5 s).
    Background/inactive Chromium tabs often stall ``Page.captureScreenshot``
    until timeout; when that happens (or screenshot data is empty/malformed),
    the already-captured DOM snapshot is preserved with an explicit omission
    note rather than failing the whole inspection.
    """
    from websockets.asyncio.client import connect as ws_connect

    from local_operator.harness.verifier_preview import bound_preview_image

    try:
        ws_url = validate_loopback_cdp_ws_url(tab.ws_url)
    except ValueError as err:
        return BrowserInspectResult(
            images=[],
            summary=str(err),
            tabs=(tab,),
            error=str(err),
            not_dispatched=True,
        )

    parsed_ws = urlparse(ws_url)
    pinned_host = parsed_ws.hostname
    pinned_port = parsed_ws.port or 80
    effective_timeout = max(0.5, float(timeout_s))
    effective_dom_timeout = max(0.2, min(float(dom_timeout_s), effective_timeout))
    effective_shot_timeout = max(0.2, min(float(screenshot_timeout_s), effective_timeout))
    overall_deadline = time.monotonic() + effective_timeout

    snapshot: dict[str, Any] = {}
    dom_captured = False
    raw_b64: str | None = None
    screenshot_note: str | None = None

    try:
        open_remaining = overall_deadline - time.monotonic()
        if open_remaining <= 0:
            raise asyncio.TimeoutError
        # Pinning explicit ``host`` and ``port`` forces ``websockets`` to refuse
        # any cross-origin HTTP 3xx redirect before opening a socket (preventing
        # loopback -> non-loopback SSRF via 302 Location headers).
        async with ws_connect(
            ws_url,
            host=pinned_host,
            port=pinned_port,
            open_timeout=min(3.0, open_remaining),
            close_timeout=0.5,
            proxy=None,
            max_size=MAX_CDP_WS_FRAME_BYTES,
        ) as ws:
            # Step 1 (DOM-first): run the hardcoded read-only DOM extractor with
            # its own bounded timeout before touching Page.captureScreenshot.
            dom_remaining = overall_deadline - time.monotonic()
            if dom_remaining <= 0:
                raise asyncio.TimeoutError
            dom_resp = await asyncio.wait_for(
                _cdp_request(
                    ws,
                    1,
                    "Runtime.evaluate",
                    {
                        "expression": _READ_ONLY_DOM_SNAPSHOT_JS,
                        "returnByValue": True,
                        "awaitPromise": False,
                    },
                ),
                timeout=min(effective_dom_timeout, dom_remaining),
            )
            res_obj = dom_resp.get("result")
            if isinstance(res_obj, dict):
                inner = res_obj.get("result")
                if isinstance(inner, dict) and isinstance(inner.get("value"), dict):
                    snapshot = inner["value"]
            dom_captured = True

            # Step 2 (Bounded screenshot): skipped in multi-tab batch mode
            # (``capture_screenshot=False``) so inactive background tabs never
            # stall. Otherwise bounded tightly and degrades cleanly on timeout.
            if not capture_screenshot:
                screenshot_note = None
            else:
                shot_remaining = overall_deadline - time.monotonic()
                if shot_remaining <= 0.05:
                    screenshot_note = (
                        "Screenshot omitted (inspection time budget exhausted before screenshot); "
                        "read-only DOM text captured above."
                    )
                else:
                    shot_budget = min(effective_shot_timeout, shot_remaining)
                    try:
                        shot_resp = await asyncio.wait_for(
                            _cdp_request(
                                ws,
                                2,
                                "Page.captureScreenshot",
                                {"format": "png"},
                            ),
                            timeout=shot_budget,
                        )
                    except (TimeoutError, asyncio.TimeoutError):
                        screenshot_note = _screenshot_omitted_timeout_note(shot_budget)
                    except Exception:  # noqa: BLE001 — preserve DOM text if screenshot call errors
                        screenshot_note = (
                            "Screenshot omitted (screenshot capture failed on tab); "
                            "read-only DOM text captured above."
                        )
                    else:
                        shot_res = shot_resp.get("result")
                        if (
                            isinstance(shot_res, dict)
                            and isinstance(shot_res.get("data"), str)
                            and shot_res["data"]
                        ):
                            raw_b64 = shot_res["data"]
                        else:
                            screenshot_note = (
                                "Screenshot omitted (tab returned no screenshot image); "
                                "read-only DOM text captured above."
                            )
    except (TimeoutError, asyncio.TimeoutError):
        if not dom_captured:
            msg = (
                f"Timed out inspecting local browser tab [{tab.index}] via CDP "
                f"({effective_dom_timeout:.1f}s)."
            )
            return BrowserInspectResult(images=[], summary=msg, tabs=(tab,), error=msg)
        if screenshot_note is None and raw_b64 is None:
            screenshot_note = _screenshot_omitted_timeout_note(effective_shot_timeout)
    except Exception as err:  # noqa: BLE001 — degrade cleanly on closed tab / WS errors
        if not dom_captured:
            msg = scrub_secrets(
                f"Unable to inspect local browser tab [{tab.index}] via CDP: "
                f"{type(err).__name__}: {err}",
                secrets,
            )
            return BrowserInspectResult(
                images=[], summary=msg, tabs=(tab,), error=msg, not_dispatched=True
            )
        if screenshot_note is None and raw_b64 is None:
            screenshot_note = (
                "Screenshot omitted (tab closed during screenshot capture); "
                "read-only DOM text captured above."
            )

    images: list[ImageContent] = []
    if raw_b64:
        try:
            png_bytes = base64.b64decode(raw_b64)
            bounded_img, _w, _h = await asyncio.to_thread(bound_preview_image, png_bytes)
            images.append(bounded_img)
        except (
            Exception
        ):  # noqa: BLE001 — DOM text remains valuable even if screenshot decode fails
            screenshot_note = (
                "Screenshot omitted (malformed screenshot image data); "
                "read-only DOM text captured above."
            )

    summary = _format_dom_snapshot(snapshot, tab=tab, secrets=secrets, max_chars=max_text_chars)
    if screenshot_note and not images:
        summary = f"{summary}\n\n{screenshot_note}"
    tab_payload = _scrub_snapshot_tab_payload(
        snapshot,
        tab=tab,
        secrets=secrets,
        max_body_chars=max_text_chars,
    )
    return BrowserInspectResult(
        images=images,
        summary=summary,
        tabs=(tab,),
        snapshot_data=tab_payload,
    )


async def inspect_local_browser(
    target: str,
    *,
    secrets: Sequence[str] = (),
    ports: Sequence[int] | None = None,
    discovery_timeout_s: float = DEFAULT_CDP_DISCOVERY_TIMEOUT_S,
    inspect_timeout_s: float = DEFAULT_CDP_INSPECT_TIMEOUT_S,
    dom_timeout_s: float = DEFAULT_CDP_DOM_TIMEOUT_S,
    screenshot_timeout_s: float = DEFAULT_CDP_SCREENSHOT_TIMEOUT_S,
) -> BrowserInspectResult:
    """Strictly read-only loopback CDP browser inspection.

    ``target="list"`` returns open page tabs; ``target="all"`` concurrently
    snapshots up to :data:`MAX_MULTI_TAB_SNAPSHOTS` (4) non-blank tabs without
    screenshots (bounded to :data:`MULTI_TAB_PER_TAB_TEXT_CHARS` per tab and
    :data:`DEFAULT_MULTI_TAB_TIMEOUT_S` total); any other non-empty string
    selects a tab by 0-based index or case-insensitive title/URL substring and
    returns its read-only DOM text/form/table snapshot plus a bounded PNG
    screenshot.
    """
    cleaned = (target or "").strip()
    if not cleaned:
        msg = (
            "'browser_inspect' must be 'list', 'all', a tab index (e.g. '0'), "
            "or a title/URL substring."
        )
        return BrowserInspectResult(images=[], summary=msg, error=msg, not_dispatched=True)

    tabs, probed_ports, security_error = await asyncio.to_thread(
        _discover_loopback_cdp_tabs,
        ports=ports,
        timeout_s=discovery_timeout_s,
    )
    if security_error is not None and not tabs:
        return BrowserInspectResult(
            images=[],
            summary=security_error,
            error=security_error,
            not_dispatched=True,
        )
    if not tabs:
        ports_desc = ", ".join(str(p) for p in probed_ports) or str(DEFAULT_CDP_PORT)
        msg = (
            f"No local loopback CDP browser detected on 127.0.0.1 (checked port(s): {ports_desc}). "
            "Use 'command', 'image_path', or 'render_preview' instead."
        )
        return BrowserInspectResult(images=[], summary=msg, error=msg, not_dispatched=True)

    if cleaned.lower() == "list":
        return BrowserInspectResult(
            images=[],
            summary=_format_tab_list(tabs, secrets=secrets),
            tabs=tabs,
        )

    if cleaned.lower() == "all":
        non_blank = [tab for tab in tabs if tab.ws_url and not _is_blank_browser_tab_url(tab.url)][
            :MAX_MULTI_TAB_SNAPSHOTS
        ]
        if not non_blank:
            return BrowserInspectResult(
                images=[],
                summary=_format_tab_list(tabs, secrets=secrets),
                tabs=tabs,
                snapshot_data={"timezone": "", "tz_offset_minutes": None, "tabs": []},
            )
        batch_timeout = max(0.5, min(float(inspect_timeout_s), DEFAULT_MULTI_TAB_TIMEOUT_S))
        per_tab_dom_timeout = max(0.5, min(float(dom_timeout_s), batch_timeout))
        tasks = [
            _inspect_tab_via_cdp(
                tab,
                timeout_s=batch_timeout,
                dom_timeout_s=per_tab_dom_timeout,
                screenshot_timeout_s=0.5,
                secrets=secrets,
                capture_screenshot=False,
                max_text_chars=MULTI_TAB_PER_TAB_TEXT_CHARS,
            )
            for tab in non_blank
        ]
        try:
            raw_results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=batch_timeout + 0.25,
            )
        except (TimeoutError, asyncio.TimeoutError):
            raw_results = []

        tab_payloads: list[dict[str, Any]] = []
        summary_chunks: list[str] = []
        detected_tz = ""
        detected_offset: int | None = None
        for tab, res in zip(non_blank, raw_results):
            if isinstance(res, BrowserInspectResult) and res.ok:
                summary_chunks.append(res.summary)
                if isinstance(res.snapshot_data, dict):
                    tab_payloads.append(res.snapshot_data)
                    if not detected_tz and res.snapshot_data.get("timezone"):
                        detected_tz = str(res.snapshot_data["timezone"])
                    if (
                        detected_offset is None
                        and res.snapshot_data.get("tz_offset_minutes") is not None
                    ):
                        detected_offset = int(res.snapshot_data["tz_offset_minutes"])
            else:
                safe_title = scrub_secrets(tab.title or "(untitled)", secrets)
                safe_url = scrub_url(tab.url or "", secrets)
                err_msg = (
                    res.error
                    if isinstance(res, BrowserInspectResult) and res.error
                    else "snapshot timed out or failed"
                )
                summary_chunks.append(
                    f"Browser tab [{tab.index}] ({safe_title} — {safe_url}): {err_msg}"
                )
                tab_payloads.append(
                    {
                        "index": tab.index,
                        "title": safe_title,
                        "url": safe_url,
                        "error": scrub_secrets(str(err_msg), secrets),
                    }
                )
        tz_header = _format_browser_timezone_line(
            {"timezone": detected_tz, "tzOffsetMinutes": detected_offset}
        )
        header_lines = [
            f"Multi-tab browser snapshot ({len(tab_payloads)}/{len(tabs)} page tab(s)):"
        ]
        if tz_header:
            header_lines.append(scrub_secrets(tz_header, secrets))
        combined_summary = "\n".join(header_lines) + "\n\n" + "\n\n---\n\n".join(summary_chunks)
        return BrowserInspectResult(
            images=[],
            summary=combined_summary,
            tabs=tuple(non_blank),
            snapshot_data={
                "timezone": detected_tz,
                "tz_offset_minutes": detected_offset,
                "tz_offset_label": _format_utc_offset(detected_offset),
                "tabs": tab_payloads,
            },
        )

    matched = _select_tab(tabs, cleaned)
    if matched is None:
        listing = _format_tab_list(tabs, secrets=secrets)
        msg = f"No browser tab matched {cleaned!r}.\n{listing}"
        return BrowserInspectResult(
            images=[],
            summary=msg,
            tabs=tabs,
            error=msg,
            not_dispatched=True,
        )
    if not matched.ws_url:
        msg = (
            f"Browser tab [{matched.index}] has no local loopback webSocketDebuggerUrl "
            "(it may already have DevTools attached)."
        )
        return BrowserInspectResult(
            images=[],
            summary=msg,
            tabs=tabs,
            error=msg,
            not_dispatched=True,
        )

    return await _inspect_tab_via_cdp(
        matched,
        timeout_s=inspect_timeout_s,
        dom_timeout_s=dom_timeout_s,
        screenshot_timeout_s=screenshot_timeout_s,
        secrets=secrets,
    )


async def pre_capture_browser_snapshot_to_dir(
    verify_dir: Path,
    *,
    open_browser_tabs: Sequence[dict[str, str]] | Sequence[Any] = (),
    needs_visual_audit: bool = False,
    secrets: Sequence[str] = (),
    ports: Sequence[int] | None = None,
) -> tuple[Path | None, str, list[Path]]:
    """Host-side pre-capture of open local browser tabs into ``verify_dir``.

    Materializes ``verify_dir / "browser_snapshot.json"`` (multi-tab scrubbed
    DOM + timezone) and, when ``needs_visual_audit=True``, up to 2 bounded PNG
    screenshots (``browser_tab_<idx>.png``) before Turn 1 of the warm-prefix
    verifier so Turn 1 ``ro-eval`` can inspect live browser state with ZERO
    extra wire tool schemas and ZERO extra LLM round-trips.

    Returns ``(snapshot_json_path, compact_summary_text, screenshot_paths)``.
    Degrades cleanly to ``(None, "", [])`` whenever no CDP browser is active.
    """
    if not open_browser_tabs:
        return None, "", []
    try:
        batch = await inspect_local_browser(
            "all",
            secrets=secrets,
            ports=ports,
            discovery_timeout_s=1.5,
            inspect_timeout_s=DEFAULT_MULTI_TAB_TIMEOUT_S,
        )
    except Exception:  # noqa: BLE001 — browser pre-capture degrades silently
        return None, "", []

    if not batch.ok or not isinstance(batch.snapshot_data, dict):
        return None, "", []

    snapshot_path = verify_dir / "browser_snapshot.json"
    try:
        snapshot_path.write_text(
            json.dumps(batch.snapshot_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        snapshot_path = None

    tz_line = _format_browser_timezone_line(
        {
            "timezone": batch.snapshot_data.get("timezone", ""),
            "tzOffsetMinutes": batch.snapshot_data.get("tz_offset_minutes"),
        }
    )
    summary_lines: list[str] = []
    if tz_line:
        summary_lines.append(scrub_secrets(tz_line, secrets))
    if snapshot_path is not None:
        summary_lines.append(
            f"Pre-captured multi-tab DOM JSON: RO_SCRATCH_DIR / {snapshot_path.name!r}"
        )
    raw_tabs = batch.snapshot_data.get("tabs")
    if isinstance(raw_tabs, list):
        for tab_row in raw_tabs[:MAX_MULTI_TAB_SNAPSHOTS]:
            if not isinstance(tab_row, dict):
                continue
            t_idx = tab_row.get("index", "?")
            t_title = scrub_secrets(str(tab_row.get("title") or "(untitled)"), secrets)[:80]
            t_url = scrub_url(str(tab_row.get("url") or ""), secrets)[:120]
            summary_lines.append(f"- tab[{t_idx}] {t_title} — {t_url}")

    saved_pngs: list[Path] = []
    if needs_visual_audit and batch.tabs:
        for tab in batch.tabs[:MAX_PRECATURED_BROWSER_SCREENSHOTS]:
            try:
                shot_res = await _inspect_tab_via_cdp(
                    tab,
                    timeout_s=3.5,
                    dom_timeout_s=1.5,
                    screenshot_timeout_s=2.0,
                    secrets=secrets,
                    capture_screenshot=True,
                )
            except Exception:  # noqa: BLE001 — best-effort visual pre-capture
                continue
            if shot_res.images:
                try:
                    raw_img = base64.b64decode(shot_res.images[0].data)
                    ext = ".jpg" if "jpeg" in (shot_res.images[0].mime_type or "") else ".png"
                    png_path = verify_dir / f"browser_tab_{tab.index}{ext}"
                    png_path.write_bytes(raw_img)
                    saved_pngs.append(png_path)
                except Exception:  # noqa: BLE001
                    continue
        if saved_pngs:
            names = ", ".join(f"RO_SCRATCH_DIR / {p.name!r}" for p in saved_pngs)
            summary_lines.append(f"Pre-captured tab screenshots: {names}")

    compact = "\n".join(summary_lines)
    if len(compact) > 1_000:
        compact = compact[:997].rstrip() + "..."
    return snapshot_path, compact, saved_pngs
