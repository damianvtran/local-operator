"""Lazy-loaded curated plugin and connector catalog.

Loads ``catalog_data.json`` from package resources once on first access via
:func:`functools.lru_cache` so startup paths never parse the catalog. All
curated entries are release-owned (``release_owned=True``), allowing packaged
``routing_hint`` / ``routing_objects`` metadata to remain intact.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

from local_operator.plugins.manifest import (
    PluginCategory,
    PluginKind,
    PluginManifest,
    parse_plugin_manifest,
)

_PACKAGE_VERSION_RE = re.compile(r"@(?:\d[^\s]*|latest|next|canary|beta|alpha)$")
_TEMPLATE_VAR_RE = re.compile(r"\$\{[^}]+\}")
_SEP_RE = re.compile(r"[-_\s]+")


def _read_catalog_json() -> list[dict[str, object]]:
    try:
        resource = files("local_operator.plugins").joinpath("catalog_data.json")
        raw_text = resource.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        raw_text = Path(__file__).with_name("catalog_data.json").read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if isinstance(payload, dict) and isinstance(payload.get("plugins"), list):
        return [item for item in payload["plugins"] if isinstance(item, dict)]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    raise ValueError("catalog_data.json must contain a list or {'plugins': [...]} mapping")


@lru_cache(maxsize=1)
def load_curated_catalog() -> tuple[PluginManifest, ...]:
    """Return all curated plugins parsed from the packaged ``catalog_data.json``."""
    entries = _read_catalog_json()
    return tuple(parse_plugin_manifest(entry, release_owned=True) for entry in entries)


@lru_cache(maxsize=1)
def _catalog_by_id() -> dict[str, PluginManifest]:
    return {plugin.id: plugin for plugin in load_curated_catalog()}


def get_curated_plugin(plugin_id: str) -> PluginManifest | None:
    """Look up a curated plugin by its canonical slug (case-insensitive)."""
    key = plugin_id.strip().lower()
    if not key:
        return None
    return _catalog_by_id().get(key)


def search_curated_catalog(
    *,
    query: str | None = None,
    category: PluginCategory | None = None,
    featured: bool | None = None,
    kind: PluginKind | None = None,
) -> list[PluginManifest]:
    """Filter and rank curated plugins by query, category, featured flag, or kind."""
    items = list(load_curated_catalog())
    if category is not None:
        items = [p for p in items if p.category == category]
    if featured is not None:
        items = [p for p in items if p.featured is featured]
    if kind is not None:
        items = [p for p in items if p.kind == kind]

    if query is None or not query.strip():
        return sorted(items, key=lambda p: (not p.featured, p.kind != "builtin", p.name.casefold()))

    terms = [t for t in query.strip().casefold().split() if t]
    full_q = query.strip().casefold()
    scored: list[tuple[int, bool, str, PluginManifest]] = []
    for plugin in items:
        pid = plugin.id.casefold()
        pname = plugin.name.casefold()
        tags_str = " ".join(plugin.tags).casefold()
        haystack = " ".join(
            (
                pid,
                pname,
                plugin.tagline.casefold(),
                plugin.description.casefold(),
                plugin.publisher.casefold(),
                plugin.category.casefold(),
                tags_str,
            )
        )
        if not all(term in haystack for term in terms):
            continue
        score = 0
        if pid == full_q or pname == full_q:
            score += 100
        elif pid.startswith(full_q) or pname.startswith(full_q):
            score += 60
        elif full_q in pid or full_q in pname:
            score += 40
        if any(t.casefold() == full_q for t in plugin.tags):
            score += 30
        elif any(term in tags_str for term in terms):
            score += 15
        if plugin.featured:
            score += 10
        scored.append((-score, not plugin.featured, pname, plugin))

    scored.sort(key=lambda row: (row[0], row[1], row[2]))
    return [row[3] for row in scored]


def _normalize_host(url: str | None) -> str | None:
    if not url or not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned or _TEMPLATE_VAR_RE.search(cleaned):
        return None
    try:
        host = urlsplit(cleaned).hostname
    except ValueError:
        return None
    return host.lower() if host else None


def _extract_package_tokens(command: str | None, args: Sequence[str] | None) -> set[str]:
    tokens: set[str] = set()
    parts: list[str] = []
    if command:
        parts.append(command)
    if args:
        parts.extend(str(a) for a in args if a)
    for raw in parts:
        cleaned = raw.strip()
        if not cleaned or cleaned.startswith("-"):
            continue
        lower = cleaned.lower()
        tokens.add(lower)
        stripped = _PACKAGE_VERSION_RE.sub("", lower)
        tokens.add(stripped)
        if "/" in stripped and not stripped.startswith("@"):
            tokens.add(Path(stripped).name)
    return tokens


def _normalize_slug_key(value: str) -> str:
    return _SEP_RE.sub("-", value.strip().lower()).strip("-")


@lru_cache(maxsize=1)
def _match_indexes() -> tuple[
    dict[str, PluginManifest],
    dict[str, PluginManifest],
    dict[str, PluginManifest],
    dict[str, PluginManifest],
]:
    by_endpoint: dict[str, PluginManifest] = {}
    by_host: dict[str, PluginManifest] = {}
    by_package: dict[str, PluginManifest] = {}
    by_name: dict[str, PluginManifest] = {}

    for plugin in load_curated_catalog():
        endpoint = plugin.mcp.url if plugin.mcp is not None else None
        host = _normalize_host(endpoint)
        # A shared website domain is not a dedicated MCP host. If requested,
        # infer OAuth only for the actual endpoint, not an unrelated URL or name.
        if endpoint and plugin.match_exact_endpoint:
            by_endpoint.setdefault(endpoint.rstrip("/"), plugin)
        else:
            by_name[_normalize_slug_key(plugin.id)] = plugin
            if plugin.mcp is not None:
                by_name.setdefault(_normalize_slug_key(plugin.mcp.server_name), plugin)
                if host:
                    by_host.setdefault(host, plugin)
        for host in plugin.match_hosts:
            h = host.strip().lower()
            if h:
                by_host.setdefault(h, plugin)
        for pkg in plugin.match_packages:
            p = pkg.strip().lower()
            if p:
                by_package.setdefault(p, plugin)
    return by_endpoint, by_host, by_package, by_name


def match_server_to_catalog(
    *,
    name: str | None = None,
    url: str | None = None,
    command: str | None = None,
    args: Sequence[str] | None = None,
) -> PluginManifest | None:
    """Match an external or existing MCP server config against the curated catalog.

    Match precedence:
    1. Exact URL for manifests that opt out of host-wide and name matching.
    2. Exact hostname match against ``match_hosts`` / dedicated MCP endpoint host.
    3. Exact package token match against ``match_packages`` (ignoring ``@version``).
    4. Normalized server name match against ``plugin.id`` or ``mcp.server_name``.
    """
    by_endpoint, by_host, by_package, by_name = _match_indexes()
    if url and (plugin := by_endpoint.get(url.strip().rstrip("/"))) is not None:
        return plugin

    host = _normalize_host(url)
    if host is not None:
        if host in by_host:
            return by_host[host]
        # Suffix match for regional hosts (e.g. ``mcp.datadoghq.eu`` -> ``datadoghq.eu``).
        for known_host, plugin in by_host.items():
            if known_host.startswith("*.") and host.endswith(known_host[1:]):
                return plugin

    pkg_tokens = _extract_package_tokens(command, args)
    for token in pkg_tokens:
        if token in by_package:
            return by_package[token]

    if name:
        norm = _normalize_slug_key(name)
        if norm in by_name:
            return by_name[norm]

    return None
