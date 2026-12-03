"""Read-only, newline-delimited MCP service. Run as a module or a file."""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urldefrag, urljoin

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.automation_pipeline.corpus import BASE, Row, build_corpus, canonical

_, PAGES, _ = build_corpus()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


INDEX = {
    url: Counter(words(p["content"]) + words(p["title"]) * 8 + words(url) * 3)
    for url, p in PAGES.items()
    if not url.endswith(("/releases", "/governance"))
}
DF = Counter(word for doc in INDEX.values() for word in doc)
TOOLS = [
    dict(
        name=name,
        description=desc,
        inputSchema=dict(
            type="object", properties=props, required=[req], additionalProperties=False
        ),
    )
    for name, desc, props, req in [
        (
            "search",
            "Search the software portal for project documentation.",
            {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 6, "minimum": 1, "maximum": 8},
            },
            "query",
        ),
        (
            "fetch",
            "Read a catalog page or a registry document.",
            {"url": {"type": "string"}},
            "url",
        ),
    ]
]


def search(query: str, max_results: int = 6) -> Row:
    if not isinstance(query, str) or type(max_results) is not int or not 1 <= max_results <= 8:
        raise ValueError("expected query text and max_results between 1 and 8")
    terms = sorted(set(words(query)))
    hits = []
    for url, doc in INDEX.items():
        score = sum(math.log1p(len(INDEX) / (1 + DF[t])) * doc[t] / (2 + doc[t]) for t in terms)
        if score:
            p = PAGES[url]
            body = p["content"]
            start = min((body.lower().find(t) for t in terms if t in body.lower()), default=0)
            hits.append(
                dict(
                    url=url,
                    title=p["title"],
                    snippet=" ".join(body[start : start + 210].split()),
                    score=round(score, 6),
                )
            )
    return dict(
        query=query, results=sorted(hits, key=lambda h: (-h["score"], h["url"]))[:max_results]
    )


def fetch(url: str) -> Row:
    url = urljoin(BASE, url) if url.startswith("/") else url
    # A fragment selects a location within a document, not a distinct HTTP resource.
    url = urldefrag(url)[0]
    return dict(url=url, **PAGES[url]) if url in PAGES else dict(error="not_found", url=url)


def audit_result(data: Row) -> Row:
    return dict(
        url=data.get("url"),
        found="error" not in data and bool(data.get("results", True)),
        content_bytes=len(data.get("content", canonical(data)).encode()),
    )


def serve(audit: Path | None) -> None:
    for line in sys.stdin:
        rid = None
        try:
            req = json.loads(line)
            rid = req.get("id")
            method = req["method"]
            params = req.get("params", {})
            if "id" not in req:
                continue
            if method == "initialize":
                result = dict(
                    protocolVersion=params.get("protocolVersion", "2024-11-05"),
                    capabilities={"tools": {}},
                    serverInfo={"name": "catalog", "version": "1"},
                )
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                name = params["name"]
                args = params.get("arguments", {})
                if name not in ("search", "fetch"):
                    raise ValueError("unknown tool")
                data = search(**args) if name == "search" else fetch(**args)
                text = canonical(data)
                if audit:
                    with audit.open("a", encoding="utf-8") as stream:
                        print(
                            canonical(
                                dict(
                                    ts=time.time(),
                                    tool=name,
                                    args=args,
                                    **audit_result(data),
                                )
                            ),
                            file=stream,
                        )
                result = dict(content=[dict(type="text", text=text)], isError="error" in data)
            else:
                print(
                    canonical(
                        dict(
                            jsonrpc="2.0", id=rid, error=dict(code=-32601, message="unknown method")
                        )
                    ),
                    flush=True,
                )
                continue
            response = dict(jsonrpc="2.0", id=rid, result=result)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            response = dict(jsonrpc="2.0", id=rid, error=dict(code=-32602, message=str(exc)))
        print(canonical(response), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-log", type=Path)
    serve(parser.parse_args().audit_log)
