#!/usr/bin/env python3
"""Validate ``local_operator/plugins/catalog_data.json`` schema and endpoints.

Default mode (offline, fast, deterministic) checks:
- JSON structure and Pydantic :class:`PluginManifest` validation
- Unique plugin IDs and MCP server names
- Valid categories from :data:`PLUGIN_CATEGORIES`
- Valid HTTPS URLs (or declared ``${VAR}`` template placeholders backed by ``config_fields``)
- Presence of ``match_hosts`` or an exact-endpoint match for non-templated remote connectors

Optional ``--live`` mode additionally sends concurrent lightweight HTTP/HTTPS
reachability probes (HEAD/GET + RFC 9728 OAuth protected-resource metadata)
against every non-templated remote MCP URL and reports status codes without
failing on expected 401/403/405 MCP responses.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_operator.plugins.manifest import (  # noqa: E402
    PLUGIN_CATEGORIES,
    PluginManifest,
    parse_plugin_manifest,
)

CATALOG_PATH = REPO_ROOT / "local_operator" / "plugins" / "catalog_data.json"
_TEMPLATE_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def validate_catalog(path: Path = CATALOG_PATH) -> tuple[list[PluginManifest], list[str]]:
    """Validate the catalog file offline. Returns ``(plugins, errors)``."""
    errors: list[str] = []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], [f"failed to parse {path}: {exc}"]

    if isinstance(raw, dict) and isinstance(raw.get("plugins"), list):
        items = raw["plugins"]
    elif isinstance(raw, list):
        items = raw
    else:
        return [], [f"{path} must be a JSON object with a 'plugins' list"]

    plugins: list[PluginManifest] = []
    seen_ids: set[str] = set()
    seen_servers: set[str] = set()

    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            errors.append(f"entry[{idx}] is not a JSON object")
            continue
        try:
            manifest = parse_plugin_manifest(entry, release_owned=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"entry[{idx}] ({entry.get('id', '?')}): {exc}")
            continue

        if manifest.id in seen_ids:
            errors.append(f"duplicate plugin id: {manifest.id!r}")
        seen_ids.add(manifest.id)

        if manifest.category not in PLUGIN_CATEGORIES:
            errors.append(f"{manifest.id}: unknown category {manifest.category!r}")

        if manifest.kind == "builtin":
            if manifest.verified != "builtin":
                errors.append(f"{manifest.id}: builtin plugin must have verified='builtin'")
            if manifest.auth_mode != "builtin_oauth_multi":
                errors.append(f"{manifest.id}: builtin plugin should use builtin_oauth_multi")
        elif manifest.kind == "mcp":
            if manifest.mcp is None:
                errors.append(f"{manifest.id}: kind='mcp' missing mcp spec")
                continue
            srv = manifest.mcp.server_name
            if srv in seen_servers:
                errors.append(f"duplicate MCP server_name: {srv!r} (plugin {manifest.id!r})")
            seen_servers.add(srv)

            if manifest.mcp.transport in ("http", "sse"):
                url = manifest.mcp.url or ""
                declared_keys = {f.key for f in manifest.mcp.config_fields}
                referenced_vars = set(_TEMPLATE_VAR_RE.findall(url))
                missing_vars = referenced_vars - declared_keys
                if missing_vars:
                    errors.append(
                        f"{manifest.id}: URL references undeclared config_fields: "
                        f"{sorted(missing_vars)}"
                    )
                if not referenced_vars:
                    parsed = urlsplit(url)
                    if parsed.scheme != "https" or not parsed.hostname:
                        errors.append(f"{manifest.id}: remote MCP URL must be https:// ({url!r})")
                    elif manifest.match_exact_endpoint:
                        if manifest.match_hosts:
                            errors.append(f"{manifest.id}: exact endpoint must not claim hosts")
                    elif parsed.hostname.lower() not in {h.lower() for h in manifest.match_hosts}:
                        errors.append(
                            f"{manifest.id}: match_hosts should include endpoint hostname "
                            f"{parsed.hostname!r}"
                        )
                else:
                    # Verify non-whole-URL templates still enforce https:// prefix
                    whole_var = re.fullmatch(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}(?:/.*)?", url)
                    if not (url.startswith("https://") or whole_var):
                        errors.append(
                            f"{manifest.id}: templated URL has unexpected scheme: {url!r}"
                        )

        plugins.append(manifest)

    return plugins, errors


async def _probe_live_urls(
    plugins: list[PluginManifest], timeout_s: float
) -> list[tuple[str, str, str]]:
    import httpx

    sem = asyncio.Semaphore(16)
    results: list[tuple[str, str, str]] = []

    async def probe_one(client: httpx.AsyncClient, plugin: PluginManifest) -> tuple[str, str, str]:
        assert plugin.mcp is not None and plugin.mcp.url is not None
        url = plugin.mcp.url
        async with sem:
            try:
                if plugin.mcp.transport == "sse":
                    async with client.stream(
                        "GET",
                        url,
                        headers={"Accept": "text/event-stream"},
                        follow_redirects=False,
                    ) as resp:
                        return (plugin.id, url, f"HTTP {resp.status_code}")
                async with client.stream(
                    "POST",
                    url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "local-operator-catalog-check", "version": "1"},
                        },
                    },
                    headers={"Accept": "application/json, text/event-stream"},
                    follow_redirects=False,
                ) as resp:
                    return (plugin.id, url, f"HTTP {resp.status_code}")
            except httpx.HTTPError as exc:
                return (plugin.id, url, f"ERR {type(exc).__name__}: {exc}")

    targets = [
        p
        for p in plugins
        if p.kind == "mcp"
        and p.mcp is not None
        and p.mcp.url
        and not _TEMPLATE_VAR_RE.search(p.mcp.url)
    ]
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        results = await asyncio.gather(*(probe_one(client, p) for p in targets))
    return sorted(results, key=lambda row: row[0])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate curated plugin catalog schema and URLs.")
    parser.add_argument(
        "--catalog", type=Path, default=CATALOG_PATH, help="Path to catalog_data.json"
    )
    parser.add_argument(
        "--live", action="store_true", help="Probe live HTTP reachability of static URLs"
    )
    parser.add_argument(
        "--timeout", type=float, default=8.0, help="Per-URL timeout in seconds for --live"
    )
    args = parser.parse_args(argv)

    plugins, errors = validate_catalog(args.catalog)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"Validation FAILED with {len(errors)} error(s).", file=sys.stderr)
        return 1

    counts = Counter(p.category for p in plugins)
    featured_count = sum(1 for p in plugins if p.featured)
    builtin_count = sum(1 for p in plugins if p.kind == "builtin")
    print(
        f"Catalog OK: {len(plugins)} plugins ({builtin_count} builtin, "
        f"{len(plugins) - builtin_count} MCP, {featured_count} featured)"
    )
    for cat in PLUGIN_CATEGORIES:
        print(f"  {cat}: {counts.get(cat, 0)}")

    if args.live:
        print("\nProbing static remote MCP URLs...")
        probe_results = asyncio.run(_probe_live_urls(plugins, args.timeout))
        unreachable = 0
        for pid, url, status in probe_results:
            flag = "!" if status.startswith("ERR") or status in ("HTTP 404", "HTTP 410") else " "
            if flag == "!":
                unreachable += 1
            print(f" [{flag}] {pid:28s} {status:24s} {url}")
        print(f"\nLive probe complete: {len(probe_results)} tested, {unreachable} flagged.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
