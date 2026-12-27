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
import contextlib
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlparse, urlunparse

from local_operator.atomic_files import is_link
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
#: Maximum length of a read-only ``css_selector`` argument passed to ``browser_inspect``.
MAX_CSS_SELECTOR_CHARS = 256
#: Maximum matched elements returned by read-only ``css_selector`` DOM queries.
MAX_CSS_SELECTOR_MATCHES = 40
#: Maximum length of a read-only ``same_origin_get`` URL/path argument.
MAX_SAME_ORIGIN_GET_URL_CHARS = 512
#: Maximum characters retained inline from a read-only ``same_origin_get`` response body.
MAX_SAME_ORIGIN_GET_BODY_CHARS = 3_000
#: Maximum characters captured from CDP before scrubbing and optional spill to RO_SCRATCH_DIR.
MAX_SAME_ORIGIN_GET_CAPTURE_CHARS = 131_072
#: Maximum characters retained from a read-only ``peek_url`` background-tab snapshot.
MAX_PEEK_URL_TEXT_CHARS = 4_096
#: Denylist of state-mutating action tokens strictly forbidden in ``same_origin_get``
#: path segments and query parameters.
_MUTATING_GET_TOKENS: frozenset[str] = frozenset(
    {
        "logout",
        "signout",
        "delete",
        "remove",
        "destroy",
        "cancel",
        "revoke",
        "submit",
        "pay",
        "checkout",
        "confirm",
        "approve",
        "reset",
        "clear",
        "purge",
        "drop",
        "kill",
        "stop",
        "restart",
        "shutdown",
    }
)
_MUTATING_GET_METHOD_KEYS: frozenset[str] = frozenset(
    {"method", "_method", "http_method", "x-http-method-override"}
)
_MUTATING_HTTP_METHODS: frozenset[str] = frozenset({"post", "put", "patch", "delete"})
_UNSAFE_GET_TOKEN_SPLIT_RE = re.compile(r"[/\\._-]+")
_UNSAFE_GET_COMPOUND_RE = re.compile(
    r"(?:^|[/\\._-])(?:sign[-_]?out|log[-_]?out)(?:$|[/\\._-])",
    re.IGNORECASE,
)
_INLINE_AUTH_TOKEN_KEYS = (
    r"(?:authorization|auth[_-]?token|access[_-]?token|refresh[_-]?token|"
    r"id[_-]?token|session[_-]?token|session[_-]?id|"
    r"(?:x[_-])?csrf[_-]?token|(?:x[_-])?xsrf[_-]?token|authenticity[_-]?token|"
    r"private[_-]?token|token|(?:x[_-])?api[_-]?key|apikey|client[_-]?secret|"
    r"set[_-]?cookie|cookie|password|passwd|pwd|secret)"
)
_INLINE_AUTH_TOKEN_RE = re.compile(
    rf"""(?i)(\b{_INLINE_AUTH_TOKEN_KEYS}\b["']?\s*[:=]\s*)"""
    r"""(?:"(?:Bearer\s+)?((?:\\.|[^"\\\n\r])+)"|"""
    r"""'(?:Bearer\s+)?((?:\\.|[^'\\\n\r])+)'|"""
    r"""(?:Bearer\s+)?([^\s,;}\]'"&]+))"""
)
_INLINE_BEARER_RE = re.compile(r"(?i)(\bBearer\s+)([A-Za-z0-9._~+/=-]{6,})")
#: Maximum non-blank tabs snapshotted concurrently in ``target="all"`` mode.
MAX_MULTI_TAB_SNAPSHOTS = 6
#: Maximum formatted characters per tab in ``target="all"`` multi-tab mode.
MULTI_TAB_PER_TAB_TEXT_CHARS = 1_000
#: Combined character cap for ``target="all"`` multi-tab text summaries.
MAX_MULTI_TAB_TOTAL_CHARS = 6 * 1024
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
        "session-id",
        "sid",
        "jwt",
        "code",
        "sig",
        "signature",
        "csrf",
        "csrf_token",
        "csrf-token",
        "xsrf",
        "xsrf_token",
        "xsrf-token",
        "authenticity_token",
        "cookie",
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

#: Fixed, non-caller-editable read-only DOM query script for ``css_selector``.
#: Receives the CSS selector strictly as a JSON-encoded string argument — never
#: executes caller JS, never reads cookies/storage, never mutates the DOM, and
#: redacts password/secret inputs before values leave the browser.
_READ_ONLY_DOM_QUERY_JS_TEMPLATE = r"""
((selector) => {
  const MAX_MATCHES = 40;
  const MAX_SHADOW_DEPTH = 4;
  const MAX_IFRAME_DEPTH = 2;
  const MAX_ROOTS = 40;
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

  const clean = (s, cap = 300) => {
    const t = String(s == null ? "" : s).replace(/\s+/g, " ").trim();
    return t.length > cap ? t.slice(0, cap - 3) + "..." : t;
  };

  const roots = [];
  const visitedRoots = new Set();
  const collectRoots = (root, shadowDepth, iframeDepth, viewWin) => {
    if (!root || visitedRoots.has(root) || roots.length >= MAX_ROOTS) return;
    visitedRoots.add(root);
    roots.push({ root, win: viewWin || window });
    let all = [];
    try {
      all = root.querySelectorAll ? root.querySelectorAll("*") : [];
    } catch (_e) {
      return;
    }
    for (const el of all) {
      if (roots.length >= MAX_ROOTS) break;
      if (shadowDepth < MAX_SHADOW_DEPTH && el.shadowRoot) {
        collectRoots(el.shadowRoot, shadowDepth + 1, iframeDepth, viewWin);
      }
      if (iframeDepth < MAX_IFRAME_DEPTH && el.tagName === "IFRAME") {
        try {
          const doc = el.contentDocument;
          const cw = el.contentWindow || viewWin || window;
          if (doc) collectRoots(doc, 0, iframeDepth + 1, cw);
        } catch (_e) {}
      }
    }
  };
  collectRoots(document, 0, 0, window);

  const matches = [];
  const seen = new Set();
  let totalMatches = 0;
  for (const { root, win } of roots) {
    let nodes;
    try {
      nodes = root.querySelectorAll ? root.querySelectorAll(selector) : [];
    } catch (err) {
      return { error: "Invalid CSS selector: " + String(err && err.message ? err.message : err) };
    }
    for (const el of nodes) {
      if (seen.has(el)) continue;
      seen.add(el);
      totalMatches += 1;
      if (matches.length >= MAX_MATCHES) continue;
      const tag = String(el.tagName || "").toLowerCase();
      const elId = clean(el.id || "", 120);
      const cls = clean(
        typeof el.className === "string"
          ? el.className
          : (el.getAttribute && el.getAttribute("class")) || "",
        160
      );
      const ariaLabel = clean((el.getAttribute && el.getAttribute("aria-label")) || "", 160);
      const nameAttr = clean((el.getAttribute && el.getAttribute("name")) || "", 120);
      const placeholderAttr = clean((el.getAttribute && el.getAttribute("placeholder")) || "", 120);
      const inputType = tag === "input" ? String(el.type || "text").toLowerCase() : "";
      const auto = String((el.getAttribute && el.getAttribute("autocomplete")) || "").toLowerCase();
      const isSensitive =
        inputType === "password" ||
        auto.includes("password") ||
        auto.includes("cc-") ||
        SENSITIVE_RE.test(nameAttr) ||
        SENSITIVE_RE.test(elId) ||
        SENSITIVE_RE.test(ariaLabel) ||
        SENSITIVE_RE.test(placeholderAttr);

      let value = "";
      if (tag === "input" || tag === "textarea" || tag === "select") {
        if (isSensitive) {
          value = el.value ? "[REDACTED]" : "";
        } else if (tag === "select") {
          value = Array.from(el.selectedOptions || [])
            .map((opt) => clean(opt.textContent || opt.value || "", 120))
            .filter(Boolean)
            .join(", ");
        } else {
          value = clean(el.value || "", 240);
        }
      }
      const rawText = isSensitive ? "" : clean(el.innerText || el.textContent || "", 300);
      const href = clean((el.getAttribute && el.getAttribute("href")) || "", 240);
      matches.push({
        tag,
        id: elId,
        className: cls,
        text: rawText,
        value,
        href,
        ariaLabel,
        visible: isVisible(el, win),
      });
    }
  }
  return { total: totalMatches, matches };
})(__SELECTOR_JSON__)
"""

#: Minimal read-only tab header extractor used for targeted ``css_selector`` /
#: ``same_origin_get`` queries so we obtain live ``url`` + ``title`` for
#: same-origin enforcement without walking or dumping the full page DOM.
_READ_ONLY_TAB_HEADER_JS = (
    '(() => ({title: String(document.title || "").slice(0, 300), '
    'url: String(window.location && window.location.href ? window.location.href : "")}))()'
)

#: Fixed, non-caller-editable read-only same-origin GET script.
#: Enforces GET-only, same-origin-only, ``redirect: "manual"``, 3s timeout,
#: path-segment denylist, JSON compaction, and 128 KiB capture cap inside the
#: page (inline output remains bounded to 3,000 chars on the host, with
#: post-scrubbed overflow optionally spilled to ``RO_SCRATCH_DIR``).
_READ_ONLY_SAME_ORIGIN_GET_JS_TEMPLATE = r"""
(async (rawTarget) => {
  const MAX_BODY = 131072;
  const MAX_COMPACT_INPUT = 131072;
  const MUTATING_TOKENS = new Set([
    "logout", "signout", "delete", "remove", "destroy", "cancel", "revoke",
    "submit", "pay", "checkout", "confirm", "approve", "reset", "clear",
    "purge", "drop", "kill", "stop", "restart", "shutdown",
  ]);
  const MUTATING_METHOD_KEYS = new Set([
    "method", "_method", "http_method", "x-http-method-override",
  ]);
  const MUTATING_HTTP_METHODS = new Set(["post", "put", "patch", "delete"]);
  const UNSAFE_COMPOUND_RE = /(?:^|[/\\._-])(?:sign[-_]?out|log[-_]?out)(?:$|[/\\._-])/i;
  const CTRL_RE = /[\x00-\x1f\x7f]/;
  const iterDecode = (val) => {
    let cur = String(val || "");
    for (let i = 0; i < 3; i += 1) {
      try {
        const nxt = decodeURIComponent(cur);
        if (nxt === cur) break;
        cur = nxt;
      } catch (_e) {
        break;
      }
    }
    return cur;
  };
  const hasMutatingToken = (text) => {
    if (!text) return false;
    if (UNSAFE_COMPOUND_RE.test(text)) return true;
    for (const tok of String(text).toLowerCase().split(/[/\\._-]+/)) {
      if (tok && MUTATING_TOKENS.has(tok)) return true;
    }
    return false;
  };
  if (typeof rawTarget !== "string" || CTRL_RE.test(rawTarget) || rawTarget.includes("\\")) {
    return { error: "Refused control character or backslash in same_origin_get URL." };
  }
  const trimmedTarget = rawTarget.trim();
  if (trimmedTarget.startsWith("//")) {
    return { error: "Refused protocol-relative URL in same_origin_get." };
  }
  if (window.location.protocol !== "http:" && window.location.protocol !== "https:") {
    return { error: "Refused same_origin_get on non-http(s) page origin." };
  }
  let targetUrl;
  try {
    targetUrl = new URL(trimmedTarget, window.location.href);
  } catch (err) {
    return { error: "Invalid URL: " + String(err && err.message ? err.message : err) };
  }
  if (targetUrl.protocol !== "http:" && targetUrl.protocol !== "https:") {
    return { error: "Only http/https same-origin GET URLs are allowed." };
  }
  if (targetUrl.username || targetUrl.password) {
    return { error: "Credentials in URL are forbidden." };
  }
  if (targetUrl.origin !== window.location.origin) {
    return {
      error:
        "Refused cross-origin GET (" + targetUrl.origin + " != " + window.location.origin + ").",
    };
  }
  const decodedPath = iterDecode(targetUrl.pathname);
  if (CTRL_RE.test(decodedPath) || decodedPath.includes("\\")) {
    return { error: "Refused encoded control character or backslash in same_origin_get path." };
  }
  if (hasMutatingToken(targetUrl.pathname) || hasMutatingToken(decodedPath)) {
    return { error: "Refused potentially mutating GET path: " + targetUrl.pathname };
  }
  const paramSets = [targetUrl.searchParams];
  if (targetUrl.search && targetUrl.search.length > 1) {
    const decodedSearch = iterDecode(targetUrl.search.slice(1));
    if (decodedSearch !== targetUrl.search.slice(1)) {
      paramSets.push(new URLSearchParams(decodedSearch));
    }
  }
  for (const params of paramSets) {
    for (const [k, v] of params.entries()) {
      const dk = iterDecode(k).trim();
      const dv = iterDecode(v).trim();
      if (CTRL_RE.test(dk) || CTRL_RE.test(dv)) {
        return { error: "Refused control character in same_origin_get query." };
      }
      if (
        hasMutatingToken(dk) ||
        hasMutatingToken(dv) ||
        (MUTATING_METHOD_KEYS.has(dk.toLowerCase()) &&
          MUTATING_HTTP_METHODS.has(dv.toLowerCase()))
      ) {
        return { error: "Refused potentially mutating GET query parameter: " + k };
      }
    }
  }
  try {
    const resp = await fetch(targetUrl.href, {
      method: "GET",
      credentials: "same-origin",
      redirect: "manual",
      signal: typeof AbortSignal !== "undefined" && AbortSignal.timeout
        ? AbortSignal.timeout(3000)
        : undefined,
    });
    const contentType = resp.headers ? String(resp.headers.get("content-type") || "") : "";
    if (resp.type === "opaqueredirect" || (resp.status >= 300 && resp.status < 400)) {
      const loc = resp.headers ? String(resp.headers.get("location") || "") : "";
      return {
        status: resp.status,
        contentType,
        redirected: true,
        location: loc.slice(0, 240),
        body: "",
        truncated: false,
      };
    }
    let bodyText = await resp.text();
    const trimmedBody = bodyText.trim();
    if (
      bodyText.length <= MAX_COMPACT_INPUT &&
      (trimmedBody.startsWith("{") || trimmedBody.startsWith("["))
    ) {
      try {
        bodyText = JSON.stringify(JSON.parse(trimmedBody));
      } catch (_e) {
        // Malformed or non-JSON body: retain original text.
      }
    }
    const truncated = bodyText.length > MAX_BODY;
    return {
      status: resp.status,
      contentType,
      redirected: false,
      body: truncated ? bodyText.slice(0, MAX_BODY) : bodyText,
      truncated,
    };
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    return { error: "same_origin_get fetch failed: " + msg };
  }
})(__URL_JSON__)
"""


def _origin_tuple(url: str) -> tuple[str, str, int] | None:
    """Return canonical ``(scheme, hostname, port)`` for an http(s) URL, or ``None``."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, host, port)


def validate_css_selector(raw: str | None) -> tuple[str | None, str | None]:
    """Validate optional read-only ``css_selector``; return ``(cleaned, error)``."""
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return None, "css_selector must be a string."
    cleaned = raw.strip()
    if not cleaned:
        return None, None
    if len(cleaned) > MAX_CSS_SELECTOR_CHARS:
        return None, f"css_selector exceeds {MAX_CSS_SELECTOR_CHARS} character limit."
    if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
        return None, "css_selector must not contain control characters."
    return cleaned, None


def _iterative_unquote(value: str, *, max_passes: int = 3) -> str:
    """Percent-decode up to ``max_passes`` iterations until fixed-point."""
    cur = value
    for _ in range(max_passes):
        nxt = unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _has_ascii_control_char(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _text_has_mutating_get_token(text: str) -> bool:
    if not text:
        return False
    if _UNSAFE_GET_COMPOUND_RE.search(text):
        return True
    for tok in _UNSAFE_GET_TOKEN_SPLIT_RE.split(text.lower()):
        if tok in _MUTATING_GET_TOKENS:
            return True
    return False


def validate_same_origin_get_url(
    raw: str | None,
    *,
    page_url: str | None = None,
) -> tuple[str | None, str | None]:
    """Host-side validation for strictly read-only ``same_origin_get`` targets.

    Allows ONLY relative ``/...`` paths (rejecting ``//...``, backslashes, and
    control chars) OR absolute ``http(s)`` URLs matching ``page_url``'s exact
    ``http(s)`` origin, and rejects credentials-in-URL, non-http(s) page/target
    schemes, and mutating tokens in path segments or query parameters.
    """
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return None, "same_origin_get must be a string."
    if _has_ascii_control_char(raw):
        return None, "same_origin_get must not contain control characters."
    cleaned = raw.strip()
    if not cleaned:
        return None, None
    if len(cleaned) > MAX_SAME_ORIGIN_GET_URL_CHARS:
        return None, f"same_origin_get exceeds {MAX_SAME_ORIGIN_GET_URL_CHARS} character limit."
    if "\\" in cleaned:
        return None, "Refused backslash in same_origin_get URL."
    if cleaned.startswith("//"):
        return None, "Refused protocol-relative URL in same_origin_get."

    page_origin: tuple[str, str, int] | None = None
    if page_url is not None and page_url.strip():
        page_origin = _origin_tuple(page_url)
        if page_origin is None:
            return (
                None,
                "Refused same_origin_get on non-http(s) page origin.",
            )

    if cleaned.startswith("/"):
        try:
            parsed_rel = urlparse(cleaned)
        except ValueError:
            return None, "Malformed relative path in same_origin_get."
        if parsed_rel.scheme or parsed_rel.netloc:
            return None, "Refused non-relative URL in same_origin_get."
        path_to_check = parsed_rel.path or cleaned
        query_to_check = parsed_rel.query or ""
    else:
        try:
            parsed = urlparse(cleaned)
        except ValueError:
            return None, "Malformed URL in same_origin_get."
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            bad_scheme = scheme or "(relative without leading /)"
            return (
                None,
                f"Refused non-http(s) scheme {bad_scheme!r} in same_origin_get.",
            )
        if parsed.username is not None or parsed.password is not None:
            return None, "Refused credentials in same_origin_get URL."
        target_origin = _origin_tuple(cleaned)
        if target_origin is None:
            return None, "Invalid host/port in same_origin_get URL."
        if page_origin is not None and target_origin != page_origin:
            return (
                None,
                "Refused cross-origin URL in same_origin_get (must match active tab origin).",
            )
        path_to_check = parsed.path or "/"
        query_to_check = parsed.query or ""

    decoded_path = _iterative_unquote(path_to_check)
    if _has_ascii_control_char(decoded_path) or "\\" in decoded_path:
        return (
            None,
            "Refused encoded control character or backslash in same_origin_get path.",
        )
    if _text_has_mutating_get_token(path_to_check) or _text_has_mutating_get_token(decoded_path):
        return (
            None,
            f"Refused potentially state-mutating path in same_origin_get: {path_to_check!r}.",
        )

    if query_to_check:
        decoded_query = _iterative_unquote(query_to_check)
        pair_batches = [parse_qsl(query_to_check, keep_blank_values=True)]
        if decoded_query != query_to_check:
            pair_batches.append(parse_qsl(decoded_query, keep_blank_values=True))
        for pairs in pair_batches:
            for raw_k, raw_v in pairs:
                dk = _iterative_unquote(raw_k).strip()
                dv = _iterative_unquote(raw_v).strip()
                if _has_ascii_control_char(dk) or _has_ascii_control_char(dv):
                    return None, "Refused control character in same_origin_get query."
                if (
                    _text_has_mutating_get_token(dk)
                    or _text_has_mutating_get_token(dv)
                    or (
                        dk.lower() in _MUTATING_GET_METHOD_KEYS
                        and dv.lower() in _MUTATING_HTTP_METHODS
                    )
                ):
                    return (
                        None,
                        "Refused potentially state-mutating query parameter "
                        f"in same_origin_get: {dk!r}.",
                    )
    return cleaned, None


def _build_readonly_dom_query_js(selector: str) -> str:
    return _READ_ONLY_DOM_QUERY_JS_TEMPLATE.replace(
        "__SELECTOR_JSON__", json.dumps(selector, ensure_ascii=True)
    )


def _build_readonly_same_origin_get_js(url: str) -> str:
    return _READ_ONLY_SAME_ORIGIN_GET_JS_TEMPLATE.replace(
        "__URL_JSON__", json.dumps(url, ensure_ascii=True)
    )


def _redact_inline_auth_match(match: re.Match[str]) -> str:
    prefix = match.group(1)
    if match.group(2) is not None:
        return f'{prefix}"[REDACTED]"'
    if match.group(3) is not None:
        return f"{prefix}'[REDACTED]'"
    return f"{prefix}[REDACTED]"


def _scrub_compact_same_origin_full(
    text: str, *, secrets: Sequence[str] = ()
) -> tuple[str, str, bool, bool]:
    """Scrub secrets/inline auth across up to 128 KiB, compact JSON, and slice inline cap.

    Returns ``(inline_body, full_scrubbed, truncated, is_json)`` where
    ``full_scrubbed`` is strictly post-scrubbed before any optional spill.
    """
    exceeded_capture = len(text) > MAX_SAME_ORIGIN_GET_CAPTURE_CHARS
    capped = text[:MAX_SAME_ORIGIN_GET_CAPTURE_CHARS]
    scrubbed = scrub_secrets(capped, secrets)
    scrubbed = _INLINE_AUTH_TOKEN_RE.sub(_redact_inline_auth_match, scrubbed)
    scrubbed = _INLINE_BEARER_RE.sub(r"\1[REDACTED]", scrubbed)
    stripped = scrubbed.strip()
    is_json = False
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            is_json = True
            compacted = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            # Re-scrub after JSON re-serialization as defense-in-depth.
            compacted = scrub_secrets(compacted, secrets)
            compacted = _INLINE_AUTH_TOKEN_RE.sub(_redact_inline_auth_match, compacted)
            compacted = _INLINE_BEARER_RE.sub(r"\1[REDACTED]", compacted)
            scrubbed = compacted
    truncated = exceeded_capture or len(scrubbed) > MAX_SAME_ORIGIN_GET_BODY_CHARS
    return scrubbed[:MAX_SAME_ORIGIN_GET_BODY_CHARS], scrubbed, truncated, is_json


def _scrub_and_compact_same_origin_body(
    text: str, *, secrets: Sequence[str] = ()
) -> tuple[str, bool]:
    """Scrub secrets/inline auth, compact JSON, and bound to MAX_SAME_ORIGIN_GET_BODY_CHARS."""
    inline_body, _full_scrubbed, truncated, _is_json = _scrub_compact_same_origin_full(
        text, secrets=secrets
    )
    return inline_body, truncated


def _write_same_origin_spill(
    spill_dir: Path | None,
    full_scrubbed: str,
    *,
    is_json: bool,
) -> Path | None:
    """Atomically spill post-scrubbed full body to ``spill_dir`` with ``0o600`` mode."""
    if spill_dir is None or not full_scrubbed:
        return None
    try:
        target_dir = Path(spill_dir)
        if is_link(target_dir) or not target_dir.is_dir():
            return None
        ext = "json" if is_json else "txt"
        fname = f"same_origin_get_{uuid.uuid4().hex[:8]}.{ext}"
        dest = target_dir / fname
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target_dir),
                prefix=".same_origin_get_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(full_scrubbed)
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, dest)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
        return dest
    except OSError:
        return None


def _scrub_same_origin_body(text: str, *, secrets: Sequence[str] = ()) -> str:
    safe_body, _truncated = _scrub_and_compact_same_origin_body(text, secrets=secrets)
    return safe_body


def _format_css_selector_result(
    selector: str,
    raw_result: Mapping[str, Any],
    *,
    secrets: Sequence[str] = (),
    compact: bool = False,
) -> tuple[str, dict[str, Any]]:
    safe_sel = scrub_secrets(selector, secrets)
    if raw_result.get("error"):
        err_str = scrub_secrets(str(raw_result["error"]), secrets)
        return (
            f"CSS selector query ({safe_sel!r}) error: {err_str}",
            {"selector": safe_sel, "error": err_str, "total": 0, "matches": []},
        )
    raw_matches = raw_result.get("matches")
    matches_list = raw_matches if isinstance(raw_matches, list) else []
    total = int(raw_result.get("total", len(matches_list)) or 0)
    txt_cap = 160 if compact else 300
    val_cap = 160 if compact else 240
    href_cap = 160 if compact else 240
    aria_cap = 120 if compact else 160
    cleaned_matches: list[dict[str, Any]] = []
    lines = [
        f"CSS selector matches for {safe_sel!r} "
        f"({len(matches_list)}/{total} shown, max {MAX_CSS_SELECTOR_MATCHES}):"
    ]
    for idx, row in enumerate(matches_list[:MAX_CSS_SELECTOR_MATCHES], start=1):
        if not isinstance(row, Mapping):
            continue
        tag = str(row.get("tag") or "")
        el_id = scrub_secrets(str(row.get("id") or ""), secrets)
        cls = scrub_secrets(str(row.get("className") or ""), secrets)
        txt = scrub_secrets(str(row.get("text") or ""), secrets)[:txt_cap]
        val = scrub_secrets(str(row.get("value") or ""), secrets)[:val_cap]
        href = scrub_url(str(row.get("href") or ""), secrets)[:href_cap] if row.get("href") else ""
        aria = scrub_secrets(str(row.get("ariaLabel") or ""), secrets)[:aria_cap]
        visible = bool(row.get("visible", True))
        item = {
            "tag": tag,
            "id": el_id,
            "className": cls,
            "text": txt,
            "value": val,
            "href": href,
            "ariaLabel": aria,
            "visible": visible,
        }
        cleaned_matches.append(item)
        ident = tag
        if el_id:
            ident += f"#{el_id}"
        if cls:
            ident += "." + ".".join(cls.split()[:3])
        bits: list[str] = []
        if not visible:
            bits.append("hidden")
        if txt:
            bits.append(f"text={txt!r}")
        if val:
            bits.append(f"value={val!r}")
        if href:
            bits.append(f"href={href!r}")
        if aria:
            bits.append(f"aria={aria!r}")
        lines.append(f"- [{idx}] <{ident}> " + (", ".join(bits) if bits else "(empty)"))
    if not cleaned_matches:
        lines.append("- (no matching elements)")
    return (
        "\n".join(lines),
        {"selector": safe_sel, "total": total, "matches": cleaned_matches},
    )


def _format_same_origin_get_result(
    url: str,
    raw_result: Mapping[str, Any],
    *,
    secrets: Sequence[str] = (),
    spill_dir: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    safe_url = scrub_url(url, secrets)
    if raw_result.get("error"):
        err_str = scrub_secrets(str(raw_result["error"]), secrets)
        return (
            f"Same-origin GET ({safe_url}) error: {err_str}",
            {"url": safe_url, "error": err_str},
        )
    status = raw_result.get("status")
    ctype = scrub_secrets(str(raw_result.get("contentType") or ""), secrets)[:120]
    redirected = bool(raw_result.get("redirected"))
    if redirected:
        loc = scrub_url(str(raw_result.get("location") or ""), secrets)
        return (
            f"Same-origin GET ({safe_url}): HTTP {status} redirect not followed (location={loc!r})",
            {
                "url": safe_url,
                "status": status,
                "content_type": ctype,
                "redirected": True,
                "location": loc,
                "body": "",
            },
        )
    raw_body = str(raw_result.get("body") or "")
    safe_body, full_scrubbed, body_truncated, is_json = _scrub_compact_same_origin_full(
        raw_body, secrets=secrets
    )
    truncated = bool(raw_result.get("truncated")) or body_truncated
    spill_path: Path | None = None
    spill_note = ""
    if truncated and spill_dir is not None:
        spill_path = _write_same_origin_spill(spill_dir, full_scrubbed, is_json=is_json)
        if spill_path is not None:
            spill_note = (
                f"\n[Full scrubbed body ({len(full_scrubbed)} chars) saved to "
                f"RO_SCRATCH_DIR / '{spill_path.name}' — parse with eval]"
            )
    trunc_note = f" [truncated to {MAX_SAME_ORIGIN_GET_BODY_CHARS} chars]" if truncated else ""
    header = f"Same-origin GET ({safe_url}) -> HTTP {status} ({ctype or 'unknown'}){trunc_note}:"
    inline_text_body = safe_body
    if spill_note:
        # Place the spill pointer immediately after the header AND reserve
        # header + spill_note + tab-header headroom against _inspect_tab_via_cdp's
        # 3,500-char targeted_cap so the pointer always survives truncation even
        # on long API URLs.
        tab_header_headroom = 384
        targeted_get_cap = 3_500
        available = targeted_get_cap - tab_header_headroom - len(header) - len(spill_note) - 4
        max_inline_for_note = max(256, min(MAX_SAME_ORIGIN_GET_BODY_CHARS, available))
        inline_text_body = safe_body[:max_inline_for_note]
    formatted = (
        f"{header}{spill_note}\n{inline_text_body}"
        if inline_text_body
        else f"{header} (empty body){spill_note}"
    )
    payload: dict[str, Any] = {
        "url": safe_url,
        "status": status,
        "content_type": ctype,
        "redirected": False,
        "truncated": truncated,
        "body": safe_body,
    }
    if spill_path is not None:
        payload["spill_path"] = str(spill_path)
    return formatted, payload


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


def _fetch_browser_ws_url_loopback(port: int, timeout_s: float) -> tuple[str | None, str | None]:
    """Query ``GET http://127.0.0.1:<port>/json/version`` for the browser-level CDP WS URL."""
    if not (1 <= port <= 65535):
        return None, "Invalid loopback CDP port."
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=max(0.1, float(timeout_s)))
    try:
        conn.request("GET", "/json/version", headers={"Host": f"127.0.0.1:{port}"})
        resp = conn.getresponse()
        if resp.status != 200:
            return None, f"CDP /json/version returned HTTP {resp.status}."
        raw = resp.read(256 * 1024)
    except (OSError, http.client.HTTPException) as exc:
        return None, f"Failed to query CDP /json/version: {type(exc).__name__}: {exc}"
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None, "Malformed JSON from CDP /json/version."
    if not isinstance(parsed, dict):
        return None, "Unexpected non-object JSON from CDP /json/version."
    raw_ws = str(parsed.get("webSocketDebuggerUrl") or "").strip()
    if not raw_ws:
        return None, "CDP /json/version did not expose a webSocketDebuggerUrl."
    try:
        validated = validate_loopback_cdp_ws_url(raw_ws)
    except ValueError as err:
        return None, str(err)
    return validated, None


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


async def _cdp_request(
    ws: Any,
    msg_id: int,
    method: str,
    params: dict[str, Any],
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Send one CDP JSON-RPC command and await its matching response frame."""
    frame: dict[str, Any] = {"id": msg_id, "method": method, "params": params}
    if session_id:
        frame["sessionId"] = session_id
    await ws.send(json.dumps(frame))
    while True:
        raw = await ws.recv()
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except ValueError:
            continue
        if isinstance(payload, dict) and payload.get("id") == msg_id:
            if session_id is None or payload.get("sessionId") in (None, session_id):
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
    css_selector: str | None = None,
    same_origin_get: str | None = None,
    targeted_only: bool = False,
    spill_dir: Path | None = None,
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
    css_query_raw: dict[str, Any] | None = None
    same_origin_raw: dict[str, Any] | None = None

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
            # Step 1 (DOM-first): run the hardcoded read-only extractor with
            # its own bounded timeout before touching Page.captureScreenshot.
            # Targeted css_selector / same_origin_get queries fetch ONLY live
            # title+url via _READ_ONLY_TAB_HEADER_JS to avoid dumping full-page
            # DOM/headings/forms/tables/bodyText.
            dom_remaining = overall_deadline - time.monotonic()
            if dom_remaining <= 0:
                raise asyncio.TimeoutError
            dom_resp = await asyncio.wait_for(
                _cdp_request(
                    ws,
                    1,
                    "Runtime.evaluate",
                    {
                        "expression": (
                            _READ_ONLY_TAB_HEADER_JS
                            if targeted_only
                            else _READ_ONLY_DOM_SNAPSHOT_JS
                        ),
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

            # Optional Step 1b: fixed read-only CSS selector query.
            if css_selector:
                q_remaining = overall_deadline - time.monotonic()
                if q_remaining > 0.1:
                    try:
                        q_resp = await asyncio.wait_for(
                            _cdp_request(
                                ws,
                                3,
                                "Runtime.evaluate",
                                {
                                    "expression": _build_readonly_dom_query_js(css_selector),
                                    "returnByValue": True,
                                    "awaitPromise": False,
                                },
                            ),
                            timeout=min(effective_dom_timeout, q_remaining),
                        )
                        q_obj = q_resp.get("result")
                        if isinstance(q_obj, dict):
                            q_inner = q_obj.get("result")
                            if isinstance(q_inner, dict) and isinstance(q_inner.get("value"), dict):
                                css_query_raw = q_inner["value"]
                    except Exception as exc:  # noqa: BLE001
                        css_query_raw = {"error": f"{type(exc).__name__}: {exc}"}

            # Optional Step 1c: fixed read-only same-origin GET fetch.
            if same_origin_get:
                active_page_url = str(snapshot.get("url") or tab.url or "")
                validated_get, get_err = validate_same_origin_get_url(
                    same_origin_get, page_url=active_page_url or None
                )
                if get_err is not None or not validated_get:
                    same_origin_raw = {"error": get_err or "Invalid same_origin_get URL."}
                else:
                    g_remaining = overall_deadline - time.monotonic()
                    if g_remaining > 0.1:
                        try:
                            g_resp = await asyncio.wait_for(
                                _cdp_request(
                                    ws,
                                    4,
                                    "Runtime.evaluate",
                                    {
                                        "expression": _build_readonly_same_origin_get_js(
                                            validated_get
                                        ),
                                        "returnByValue": True,
                                        "awaitPromise": True,
                                    },
                                ),
                                timeout=min(4.0, g_remaining),
                            )
                            g_obj = g_resp.get("result")
                            if isinstance(g_obj, dict):
                                g_inner = g_obj.get("result")
                                if isinstance(g_inner, dict) and isinstance(
                                    g_inner.get("value"), dict
                                ):
                                    same_origin_raw = g_inner["value"]
                        except Exception as exc:  # noqa: BLE001
                            same_origin_raw = {"error": f"{type(exc).__name__}: {exc}"}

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

    if targeted_only:
        safe_title = scrub_secrets(
            str(snapshot.get("title") or tab.title or "(untitled)"), secrets
        )[:240]
        safe_url = scrub_url(str(snapshot.get("url") or tab.url or ""), secrets)[:500]
        summary = (
            f"Browser tab [{tab.index}] (read-only targeted CDP query):\n"
            f"Title: {safe_title}\n"
            f"URL: {safe_url}"
        )
        tab_payload: dict[str, Any] = {
            "index": tab.index,
            "title": safe_title,
            "url": safe_url,
            "targeted_only": True,
        }
    else:
        summary = _format_dom_snapshot(snapshot, tab=tab, secrets=secrets, max_chars=max_text_chars)
        tab_payload = _scrub_snapshot_tab_payload(
            snapshot,
            tab=tab,
            secrets=secrets,
            max_body_chars=max_text_chars,
        )
    if css_selector and css_query_raw is not None:
        css_text, css_payload = _format_css_selector_result(
            css_selector, css_query_raw, secrets=secrets, compact=targeted_only
        )
        summary = f"{summary}\n\n{css_text}"
        tab_payload["css_selector_result"] = css_payload
    if same_origin_get and same_origin_raw is not None:
        get_text, get_payload = _format_same_origin_get_result(
            same_origin_get, same_origin_raw, secrets=secrets, spill_dir=spill_dir
        )
        summary = f"{summary}\n\n{get_text}"
        tab_payload["same_origin_get_result"] = get_payload
    if screenshot_note and not images:
        summary = f"{summary}\n\n{screenshot_note}"
    if targeted_only:
        # Enforce compact ceiling on targeted queries (<=3.5 KiB for same_origin_get
        # alone; <=4.5 KiB when paired with css_selector) to cap vision/prompt tokens.
        targeted_cap = 3_500 if (same_origin_get and not css_selector) else 4_500
        if len(summary) > targeted_cap:
            summary = summary[: targeted_cap - 15].rstrip() + "\n...[truncated]"
    return BrowserInspectResult(
        images=images,
        summary=summary,
        tabs=(tab,),
        snapshot_data=tab_payload,
    )


async def _peek_url_via_cdp(
    tab: CdpTabInfo,
    *,
    peek_url: str,
    timeout_s: float = DEFAULT_CDP_INSPECT_TIMEOUT_S,
    secrets: Sequence[str] = (),
) -> BrowserInspectResult:
    """Inspect a strictly read-only same-origin URL in a temporary background tab.

    Opens an isolated background target via browser-level CDP ``Target.createTarget``
    (never focusing or mutating the user's open tabs), validates same-origin both
    before and after navigation (discarding DOM text if a 3xx redirected off-origin),
    captures bounded DOM text (<= :data:`MAX_PEEK_URL_TEXT_CHARS`, zero screenshots),
    scrubs secrets and inline auth tokens, and unconditionally closes the temporary
    target in ``finally``.
    """
    from websockets.asyncio.client import connect as ws_connect

    if not tab.url or not tab.url.strip():
        msg = "Selected browser tab has no active http(s) URL to anchor same-origin peek_url."
        return BrowserInspectResult(
            images=[], summary=msg, tabs=(tab,), error=msg, not_dispatched=True
        )

    validated_peek, peek_err = validate_same_origin_get_url(peek_url, page_url=tab.url)
    if peek_err is not None or not validated_peek:
        msg = (peek_err or "Invalid peek_url.").replace("same_origin_get", "peek_url")
        return BrowserInspectResult(
            images=[], summary=msg, tabs=(tab,), error=msg, not_dispatched=True
        )

    matched_origin = _origin_tuple(tab.url)
    if matched_origin is None:
        msg = "Refused peek_url on non-http(s) page origin."
        return BrowserInspectResult(
            images=[], summary=msg, tabs=(tab,), error=msg, not_dispatched=True
        )

    resolved_url = urljoin(tab.url, validated_peek)
    if _origin_tuple(resolved_url) != matched_origin:
        msg = "Refused cross-origin URL in peek_url (must match active tab origin)."
        return BrowserInspectResult(
            images=[], summary=msg, tabs=(tab,), error=msg, not_dispatched=True
        )

    effective_timeout = max(1.0, float(timeout_s))
    overall_deadline = time.monotonic() + effective_timeout

    browser_ws_url, ver_err = await asyncio.to_thread(
        _fetch_browser_ws_url_loopback,
        tab.port,
        min(2.0, effective_timeout),
    )
    if ver_err is not None or not browser_ws_url:
        msg = scrub_secrets(ver_err or "Unable to discover browser-level CDP endpoint.", secrets)
        return BrowserInspectResult(
            images=[], summary=msg, tabs=(tab,), error=msg, not_dispatched=True
        )

    try:
        browser_ws_url = validate_loopback_cdp_ws_url(browser_ws_url)
    except ValueError as err:
        return BrowserInspectResult(
            images=[], summary=str(err), tabs=(tab,), error=str(err), not_dispatched=True
        )

    parsed_ws = urlparse(browser_ws_url)
    pinned_host = parsed_ws.hostname
    pinned_port = parsed_ws.port or 80

    snapshot: dict[str, Any] = {}
    msg_id = 0

    def _next_id() -> int:
        nonlocal msg_id
        msg_id += 1
        return msg_id

    try:
        open_remaining = overall_deadline - time.monotonic()
        if open_remaining <= 0:
            raise asyncio.TimeoutError
        async with ws_connect(
            browser_ws_url,
            host=pinned_host,
            port=pinned_port,
            open_timeout=min(3.0, open_remaining),
            close_timeout=0.5,
            proxy=None,
            max_size=MAX_CDP_WS_FRAME_BYTES,
        ) as ws:
            target_id: str | None = None
            try:
                rem = overall_deadline - time.monotonic()
                if rem <= 0:
                    raise asyncio.TimeoutError
                create_resp = await asyncio.wait_for(
                    _cdp_request(
                        ws,
                        _next_id(),
                        "Target.createTarget",
                        {"url": "about:blank", "background": True},
                    ),
                    timeout=min(2.0, rem),
                )
                create_res = create_resp.get("result")
                if isinstance(create_res, dict) and isinstance(create_res.get("targetId"), str):
                    target_id = create_res["targetId"]
                if not target_id:
                    raise RuntimeError("Target.createTarget did not return targetId")

                rem = overall_deadline - time.monotonic()
                if rem <= 0:
                    raise asyncio.TimeoutError
                attach_resp = await asyncio.wait_for(
                    _cdp_request(
                        ws,
                        _next_id(),
                        "Target.attachToTarget",
                        {"targetId": target_id, "flatten": True},
                    ),
                    timeout=min(2.0, rem),
                )
                attach_res = attach_resp.get("result")
                session_id = (
                    attach_res.get("sessionId")
                    if isinstance(attach_res, dict) and isinstance(attach_res.get("sessionId"), str)
                    else None
                )
                if not session_id:
                    raise RuntimeError("Target.attachToTarget did not return sessionId")

                rem = overall_deadline - time.monotonic()
                if rem <= 0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(
                    _cdp_request(ws, _next_id(), "Page.enable", {}, session_id=session_id),
                    timeout=min(1.5, rem),
                )

                rem = overall_deadline - time.monotonic()
                if rem <= 0:
                    raise asyncio.TimeoutError
                nav_resp = await asyncio.wait_for(
                    _cdp_request(
                        ws,
                        _next_id(),
                        "Page.navigate",
                        {"url": resolved_url},
                        session_id=session_id,
                    ),
                    timeout=min(3.0, rem),
                )
                nav_err_obj = nav_resp.get("error") if isinstance(nav_resp, dict) else None
                nav_res_obj = nav_resp.get("result") if isinstance(nav_resp, dict) else None
                nav_error_text = (
                    str(nav_res_obj.get("errorText") or "").strip()
                    if isinstance(nav_res_obj, dict)
                    else ""
                )
                if nav_err_obj or nav_error_text:
                    safe_requested = scrub_url(resolved_url, secrets)
                    detail = nav_error_text or (
                        str(nav_err_obj.get("message") or nav_err_obj)
                        if isinstance(nav_err_obj, dict)
                        else str(nav_err_obj)
                    )
                    detail = scrub_secrets(detail, secrets)
                    msg = f"Peek URL ({safe_requested}) navigation failed: {detail}"
                    return BrowserInspectResult(
                        images=[],
                        summary=msg,
                        tabs=(tab,),
                        error=msg,
                    )

                # Bounded readiness poll (<=3.0s) verifying BOTH ``readyState === "complete"``
                # AND navigation commit past ``about:blank`` (plus immediate abort on
                # Chromium ``chrome-error://`` error pages), followed by brief SPA settle.
                _peek_ready_js = (
                    "(() => ({"
                    "ready: String(document.readyState || ''), "
                    "href: String((window.location && window.location.href) || '')"
                    "}))()"
                )
                nav_deadline = min(overall_deadline - 0.5, time.monotonic() + 3.0)
                while time.monotonic() < nav_deadline:
                    poll_rem = max(0.05, nav_deadline - time.monotonic())
                    try:
                        ready_resp = await asyncio.wait_for(
                            _cdp_request(
                                ws,
                                _next_id(),
                                "Runtime.evaluate",
                                {
                                    "expression": _peek_ready_js,
                                    "returnByValue": True,
                                    "awaitPromise": False,
                                },
                                session_id=session_id,
                            ),
                            timeout=min(1.0, poll_rem),
                        )
                        r_val = (
                            ready_resp.get("result", {}).get("result", {}).get("value")
                            if isinstance(ready_resp.get("result"), dict)
                            else None
                        )
                        if isinstance(r_val, dict):
                            r_state = str(r_val.get("ready") or "").strip().lower()
                            r_href = str(r_val.get("href") or "").strip()
                            r_href_low = r_href.lower()
                            if r_href_low.startswith("chrome-error://"):
                                safe_requested = scrub_url(resolved_url, secrets)
                                safe_err_url = scrub_url(r_href, secrets)
                                msg = (
                                    f"Peek URL ({safe_requested}) failed to load "
                                    f"(browser error page: {safe_err_url})."
                                )
                                return BrowserInspectResult(
                                    images=[],
                                    summary=msg,
                                    tabs=(tab,),
                                    error=msg,
                                )
                            still_blank = (
                                not r_href
                                or r_href_low == "about:blank"
                                or r_href_low.startswith("about:blank#")
                                or r_href_low.startswith("about:blank?")
                                or _is_blank_browser_tab_url(r_href)
                            )
                            if r_state == "complete" and not still_blank:
                                break
                    except (TimeoutError, asyncio.TimeoutError):
                        break
                    await asyncio.sleep(min(0.15, max(0.0, nav_deadline - time.monotonic())))

                settle_rem = overall_deadline - time.monotonic() - 0.5
                if settle_rem > 0.02:
                    await asyncio.sleep(min(0.35, settle_rem))

                dom_rem = overall_deadline - time.monotonic()
                if dom_rem <= 0:
                    raise asyncio.TimeoutError
                dom_resp = await asyncio.wait_for(
                    _cdp_request(
                        ws,
                        _next_id(),
                        "Runtime.evaluate",
                        {
                            "expression": _READ_ONLY_DOM_SNAPSHOT_JS,
                            "returnByValue": True,
                            "awaitPromise": False,
                        },
                        session_id=session_id,
                    ),
                    timeout=min(DEFAULT_CDP_DOM_TIMEOUT_S, dom_rem),
                )
                dom_obj = dom_resp.get("result")
                if isinstance(dom_obj, dict):
                    inner = dom_obj.get("result")
                    if isinstance(inner, dict) and isinstance(inner.get("value"), dict):
                        snapshot = inner["value"]
            finally:
                if target_id:
                    try:
                        await asyncio.wait_for(
                            _cdp_request(
                                ws,
                                _next_id(),
                                "Target.closeTarget",
                                {"targetId": target_id},
                            ),
                            timeout=1.5,
                        )
                    except BaseException:  # noqa: BLE001 — cleanup must never mask or leak
                        pass
    except (TimeoutError, asyncio.TimeoutError):
        msg = (
            "Timed out peeking same-origin URL via temporary background tab "
            f"({effective_timeout:.1f}s)."
        )
        return BrowserInspectResult(images=[], summary=msg, tabs=(tab,), error=msg)
    except Exception as err:  # noqa: BLE001
        msg = scrub_secrets(
            f"Unable to peek same-origin URL via CDP: {type(err).__name__}: {err}",
            secrets,
        )
        return BrowserInspectResult(
            images=[], summary=msg, tabs=(tab,), error=msg, not_dispatched=True
        )

    # Post-navigation error-page / uncommitted-navigation / same-origin guards.
    # Reject Chromium error pages and uncommitted ``about:blank`` with an
    # explicit error before checking cross-origin redirects so network failures
    # are never misreported as off-origin redirects.
    final_url = str(snapshot.get("url") or "").strip()
    final_url_low = final_url.lower()
    if final_url_low.startswith("chrome-error://"):
        safe_requested = scrub_url(resolved_url, secrets)
        safe_final = scrub_url(final_url, secrets)
        msg = f"Peek URL ({safe_requested}) failed to load " f"(browser error page: {safe_final})."
        return BrowserInspectResult(images=[], summary=msg, tabs=(tab,), error=msg)
    if (
        not final_url
        or final_url_low == "about:blank"
        or final_url_low.startswith("about:blank#")
        or final_url_low.startswith("about:blank?")
        or _is_blank_browser_tab_url(final_url)
    ):
        safe_requested = scrub_url(resolved_url, secrets)
        safe_final = scrub_url(final_url, secrets) if final_url else "(unknown)"
        msg = (
            f"Peek URL ({safe_requested}) did not commit navigation "
            f"(page remained on {safe_final})."
        )
        return BrowserInspectResult(images=[], summary=msg, tabs=(tab,), error=msg)

    # Post-navigation same-origin guard: discard DOM completely if server 3xx
    # redirected to a different origin (zero cross-origin exfiltration).
    final_origin = _origin_tuple(final_url) if final_url else None
    if final_origin != matched_origin:
        safe_requested = scrub_url(resolved_url, secrets)
        safe_final = scrub_url(final_url, secrets) if final_url else "(unknown)"
        msg = (
            f"Peek URL ({safe_requested}) redirected off-origin to {safe_final}; "
            "page content discarded for read-only same-origin safety."
        )
        return BrowserInspectResult(
            images=[],
            summary=msg,
            tabs=(tab,),
            snapshot_data={
                "peek_url": safe_requested,
                "final_url": safe_final,
                "redirected_cross_origin": True,
            },
        )

    peek_tab = CdpTabInfo(
        index=tab.index,
        port=tab.port,
        title=str(snapshot.get("title") or "").strip(),
        url=final_url,
        ws_url="",
    )
    summary = _format_dom_snapshot(
        snapshot,
        tab=peek_tab,
        secrets=secrets,
        max_chars=MAX_PEEK_URL_TEXT_CHARS,
    )
    summary = summary.replace(
        f"Browser tab [{tab.index}] (read-only CDP snapshot):",
        f"Browser peek_url from tab [{tab.index}] (temporary background tab closed):",
        1,
    )
    summary = scrub_secrets(summary, secrets)
    summary = _INLINE_AUTH_TOKEN_RE.sub(_redact_inline_auth_match, summary)
    summary = _INLINE_BEARER_RE.sub(r"\1[REDACTED]", summary)
    if len(summary) > MAX_PEEK_URL_TEXT_CHARS:
        summary = summary[: MAX_PEEK_URL_TEXT_CHARS - 15].rstrip() + "\n...[truncated]"

    tab_payload = _scrub_snapshot_tab_payload(
        snapshot,
        tab=peek_tab,
        secrets=secrets,
        max_body_chars=MAX_PEEK_URL_TEXT_CHARS,
    )
    tab_payload["peek_url"] = scrub_url(resolved_url, secrets)
    if isinstance(tab_payload.get("body_text"), str):
        body_redacted = _INLINE_AUTH_TOKEN_RE.sub(
            _redact_inline_auth_match, tab_payload["body_text"]
        )
        tab_payload["body_text"] = _INLINE_BEARER_RE.sub(r"\1[REDACTED]", body_redacted)

    return BrowserInspectResult(
        images=[],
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
    css_selector: str | None = None,
    same_origin_get: str | None = None,
    peek_url: str | None = None,
    capture_screenshot: bool | None = None,
    spill_dir: Path | None = None,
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

    clean_selector, sel_err = validate_css_selector(css_selector)
    if sel_err is not None:
        return BrowserInspectResult(images=[], summary=sel_err, error=sel_err, not_dispatched=True)
    clean_get_url, get_err = validate_same_origin_get_url(same_origin_get)
    if get_err is not None:
        return BrowserInspectResult(images=[], summary=get_err, error=get_err, not_dispatched=True)
    clean_peek_url, peek_err = validate_same_origin_get_url(peek_url)
    if peek_err is not None:
        msg = peek_err.replace("same_origin_get", "peek_url")
        return BrowserInspectResult(images=[], summary=msg, error=msg, not_dispatched=True)
    if clean_peek_url and (clean_selector or clean_get_url):
        msg = (
            "peek_url is mutually exclusive with css_selector and same_origin_get; "
            "pass peek_url alone to inspect a same-origin page in a temporary tab."
        )
        return BrowserInspectResult(images=[], summary=msg, error=msg, not_dispatched=True)
    if (clean_selector or clean_get_url or clean_peek_url) and cleaned.lower() in ("list", "all"):
        msg = (
            "css_selector, same_origin_get, and peek_url require a specific tab index "
            "or title/URL target."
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
        if len(combined_summary) > MAX_MULTI_TAB_TOTAL_CHARS:
            combined_summary = (
                combined_summary[: MAX_MULTI_TAB_TOTAL_CHARS - 32].rstrip()
                + "\n[...multi-tab snapshot capped]"
            )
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
    if clean_peek_url:
        return await _peek_url_via_cdp(
            matched,
            peek_url=clean_peek_url,
            timeout_s=inspect_timeout_s,
            secrets=secrets,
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

    if clean_get_url and matched.url:
        _validated, origin_err = validate_same_origin_get_url(clean_get_url, page_url=matched.url)
        if origin_err is not None:
            return BrowserInspectResult(
                images=[],
                summary=origin_err,
                tabs=(matched,),
                error=origin_err,
                not_dispatched=True,
            )

    is_targeted_query = bool(clean_selector or clean_get_url)
    effective_capture_screenshot = (
        (not is_targeted_query) if capture_screenshot is None else bool(capture_screenshot)
    )
    return await _inspect_tab_via_cdp(
        matched,
        timeout_s=inspect_timeout_s,
        dom_timeout_s=dom_timeout_s,
        screenshot_timeout_s=screenshot_timeout_s,
        secrets=secrets,
        capture_screenshot=effective_capture_screenshot,
        css_selector=clean_selector,
        same_origin_get=clean_get_url,
        targeted_only=is_targeted_query,
        spill_dir=spill_dir,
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
