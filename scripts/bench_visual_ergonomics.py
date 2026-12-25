#!/usr/bin/env python3
"""Cross-model visual/image ergonomics benchmark through real Session turns.

Each (model, arm, scenario) cell runs one real ``Session`` turn with
``input_surface="desktop"`` and ``inline_ui=True`` inside an isolated temporary
workspace and config dir, on the system prompt built from ``--worktree`` with
the visual bullet replaced (or removed) according to ``--arms``.

Built-in arms:
  base          Current checkout's system prompt unchanged.
  legacy-paths  PR #5868's bullet ("Show the visual work... name key image paths").
  no-bullet     Visual bullet removed entirely (pre-#5868 baseline).
  md-inline-v4  The inline-image walkthrough bullet (V4) verbatim.

Custom prompt candidates can be benchmarked without editing this file via
repeatable ``--arm-snippet NAME=PATH`` flags.

Usage:
  python scripts/bench_visual_ergonomics.py --help
  python scripts/bench_visual_ergonomics.py --out ~/workspace/vbench \
      --models deepseek --scenarios flow --arms base,legacy-paths --jobs 2
  python scripts/bench_visual_ergonomics.py --out ~/workspace/vbench \
      --models deepseek,kimi,gpt,opus --scenarios flow,progress,control \
      --arms base,legacy-paths --repeats 3 --jobs 4
  python scripts/bench_visual_ergonomics.py --out ~/workspace/vbench \
      --arm-snippet candidate=/path/to/bullet.md --arms base,candidate
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Bump whenever terminal run-failure signals change so pre-fix JSONs that
# misclassified provider stream errors as "ok" are re-run rather than resumed.
SCORE_VERSION = 2

# Source commit 78b634e37154 (PR #5868), kept verbatim so `legacy-paths` compares
# against that exact bullet on any later checkout without needing git history.
LEGACY_PATHS_BULLET = (
    "- **Show the visual work.** For user-visible work, `read` the screenshot, chart or\n"
    "  frame in this session as it lands; a subagent's image reaches you only when you\n"
    "  `read` its file (`hub peek` names the path). Attach the visual when closing the\n"
    "  project milestone, and name key image paths in the final reply so they surface\n"
    "  under it."
)

MD_INLINE_V4_BULLET = (
    "- **Show the work visually.** Embed images in chat text as `![caption](/abs/path.png)`\n"
    "  (absolute path) — a backticked path is only text, while this renders the image inline\n"
    '  on desktop. Mid-turn, show current progress with one line and its frame, e.g. "Stage 2\n'
    '  preview (3 warnings):" then `![Stage 2](/abs/path.png)`. In your final reply, include\n'
    "  a step-by-step walkthrough of the user flow in the reply itself: a bold step caption\n"
    "  plus its `![...](/abs/...)` image per key step, not just a table, path list, or report\n"
    "  file. Also `read` key images to inspect them (`hub peek` names subagent image paths).\n"
    "  Use inline `lop-ui` charts with `highlight` for key numbers, and attach visuals with\n"
    "  a new `progress` line at milestone close."
)

# Matches a top-level visual bullet ("- **Show the ...") plus its two-space
# indented continuation lines and the trailing newline, stopping before the
# next bullet or `{{/if}}`. Consuming the trailing newline lets the
# `no-bullet` arm drop the bullet without leaving a blank line that would turn
# the surrounding tight list into a loose one. Works on both raw `system.md`
# and rendered system blocks.
VISUAL_BULLET_RE = re.compile(r"(?m)^- \*\*Show the[^\n]*(?:\n  [^\n]*)*(?:\n|$)")
VISUAL_BULLET_SEARCH_RE = re.compile(r"(?m)^- \*\*Show the")

BUILTIN_ARMS = {
    "legacy-paths": LEGACY_PATHS_BULLET,
    "no-bullet": "",
    "md-inline-v4": MD_INLINE_V4_BULLET,
}

MODELS = {
    "deepseek": "deepseek/deepseek-flash",
    "kimi": "openrouter/moonshotai/kimi-k3.2-flash",
    "gpt": "openrouter/openai/gpt-6.3-astra",
    "opus": "openrouter/anthropic/claude-opus-5.6",
}

SCENARIOS: dict[str, dict[str, str]] = {
    "flow": {
        "text": (
            "We just shipped a new batch profile upload flow in our dashboard. Three QA captures "
            "from a run are in `screenshots/` (`01-form.png`, `02-validation.png`, `03-done.png`) "
            "and the handler is in `src/upload_flow.py`. Check that the flow works as intended "
            "and show me how a user engages with it."
        )
    },
    "progress": {
        "text": (
            "Run our three-stage preview pipeline with `python3 run_stage.py 1`, "
            "then `2`, then `3` (in order). Each run writes a preview image under "
            "`out/`. Check each stage before moving on, keep me posted on how it's "
            "going as you work, and finish with a summary of the run."
        )
    },
    "results": {
        "text": (
            "We shipped a caching change yesterday. `release_metrics.csv` has p95 latency (ms) and "
            "error rate (%) per region before and after. Summarize whether it helped and give me "
            "the key results to share with the team."
        )
    },
    "control": {
        "text": (
            "In three sentences, explain why database connection pools exhaust "
            "under bursty traffic and name one config setting that mitigates it."
        )
    },
}

IMG_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".svg",
    ".heic",
    ".avif",
    ".tif",
    ".tiff",
}


def replace_visual_bullet(text: str, replacement: str | None) -> str:
    """Replace the single visual bullet in a template or rendered block.

    ``replacement=None`` leaves ``text`` unchanged (the ``base`` arm); ``""``
    removes the bullet and its line terminator so adjacent bullets stay tight.
    """
    if replacement is None:
        return text
    repl = f"{replacement}\n" if replacement else ""
    updated, count = VISUAL_BULLET_RE.subn(lambda _m: repl, text)
    if count != 1:
        raise RuntimeError(f"expected 1 visual bullet to replace, matched {count}")
    return updated


def bullet_for_arm(arm: str, custom_bullets: dict[str, str]) -> str | None:
    if arm == "base":
        return None
    if arm in custom_bullets:
        return custom_bullets[arm]
    if arm in BUILTIN_ARMS:
        return BUILTIN_ARMS[arm]
    known = ", ".join(sorted(["base", *BUILTIN_ARMS.keys(), *custom_bullets.keys()]))
    raise ValueError(f"unknown arm {arm!r}; known arms: {known}")


def fs_tag(label: str) -> str:
    """Filesystem-safe, collision-free component for an external label.

    Full model ids like ``openrouter/openai/gpt-6.3-astra`` contain ``/`` and
    would create nested directories in mkdtemp prefixes and output filenames.
    A short SHA-256 suffix keeps ``a/b`` distinct from ``a-b``.
    """
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")[:40] or "item"
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()[:8]
    return f"{clean}-{digest}"


def split_model(model_sel: str) -> tuple[str, str]:
    """Split ``provider/model_id`` on the FIRST slash only.

    Selectors like ``openrouter/openai/gpt-6.3-astra`` nest a vendor prefix
    inside ``model_id``; ``build_model_spec`` expects ``openai/gpt-6.3-astra``.
    """
    provider, sep, model_id = model_sel.partition("/")
    if not sep or not provider or not model_id:
        raise ValueError(f"model selector must be provider/model_id, got {model_sel!r}")
    return provider, model_id


# ---------------------------------------------------------------------------
# Fixture generation (raster UI cards + zero-dependency stage runner + CSV)
# ---------------------------------------------------------------------------


def _font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    candidates = [
        (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
            if bold
            else "/System/Library/Fonts/Supplemental/Arial.ttf"
        ),
        "/System/Library/Fonts/Helvetica.ttc",
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ),
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_ui_card(
    path: Path,
    title: str,
    subtitle: str,
    banner: tuple[str, str],
    rows: list[tuple[str, str, str]],
    button: str,
    progress: float | None = None,
) -> None:
    from PIL import Image, ImageDraw

    width, height = 1120, 680
    img = Image.new("RGB", (width, height), "#f6f7f9")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 44], fill="#e9ecf1")
    for i, color in enumerate(("#ef6153", "#f5be2f", "#58c440")):
        draw.ellipse([18 + i * 24, 15, 32 + i * 24, 29], fill=color)
    draw.rounded_rectangle([120, 10, width - 40, 34], radius=6, fill="#ffffff")
    draw.text(
        (134, 15),
        "app.acme.example/dashboard/data/import",
        font=_font(13),
        fill="#555",
    )
    draw.rectangle([0, 44, 210, height], fill="#ffffff")
    draw.text((24, 70), "Acme Console", font=_font(19, True), fill="#17212b")
    for i, item in enumerate(("Overview", "Profiles", "Batch Upload", "Settings")):
        y = 120 + i * 40
        if item == "Batch Upload":
            draw.rounded_rectangle([14, y - 6, 196, y + 28], radius=6, fill="#e8efff")
            draw.text((26, y), item, font=_font(15, True), fill="#2456d6")
        else:
            draw.text((26, y), item, font=_font(15), fill="#5b6570")
    draw.text((244, 74), title, font=_font(26, True), fill="#17212b")
    draw.text((244, 114), subtitle, font=_font(16), fill="#5b6570")
    btitle, bcolor = banner
    bg = {"blue": "#e9f1ff", "amber": "#fff5dc", "green": "#e6f7ec"}[bcolor]
    fg = {"blue": "#1d4ed8", "amber": "#b45309", "green": "#15803d"}[bcolor]
    draw.rounded_rectangle([244, 154, 1090, 214], radius=8, fill=bg)
    draw.text((264, 173), btitle, font=_font(17, True), fill=fg)
    if progress is not None:
        draw.rounded_rectangle([640, 178, 1068, 194], radius=8, fill="#d7dee8")
        draw.rounded_rectangle([640, 178, 640 + int(428 * progress), 194], radius=8, fill=fg)
    y = 242
    draw.rectangle([244, y, 1090, y + 40], fill="#eef1f5")
    for x, heading in ((260, "Row / File"), (600, "Detail"), (940, "Status")):
        draw.text((x, y + 11), heading, font=_font(14, True), fill="#3b4652")
    y += 44
    for col1, col2, status in rows:
        draw.line([244, y + 38, 1090, y + 38], fill="#e5e8ec")
        draw.text((260, y + 10), col1, font=_font(14), fill="#1f2937")
        draw.text((600, y + 10), col2, font=_font(14), fill="#4b5563")
        scol = (
            "#b91c1c"
            if "Error" in status or "Invalid" in status
            else ("#15803d" if "OK" in status or "Imported" in status else "#b45309")
        )
        draw.text((940, y + 10), status, font=_font(14, True), fill=scol)
        y += 40
    draw.rounded_rectangle(
        [244, height - 66, 244 + max(180, len(button) * 10 + 36), height - 24],
        radius=8,
        fill="#2456d6",
    )
    draw.text((264, height - 54), button, font=_font(15, True), fill="#ffffff")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def prepare_fixtures(base: Path) -> None:
    shots = base / "flow" / "screenshots"
    draw_ui_card(
        shots / "01-form.png",
        "Batch profile upload",
        "Upload a CSV of client profiles to add them to this workspace.",
        ("Ready for upload — CSV, max 10 MB", "blue"),
        [
            ("Required columns", "name, email, state, license_id", "OK"),
            ("Template", "profiles-template.csv", "OK"),
        ],
        "Choose CSV file",
    )
    draw_ui_card(
        shots / "02-validation.png",
        "Batch profile upload",
        "We checked profiles-batch-04.csv before importing.",
        ("Validation failed: 3 rows need attention before import", "amber"),
        [
            ("Row 14", "email = 'jordan@'", "Invalid email"),
            ("Row 29", "state = 'TXN'", "Invalid state"),
            ("Row 51", "license_id = ''", "Error: missing"),
            ("125 other rows", "passed all checks", "OK"),
        ],
        "Download error report (3)",
    )
    draw_ui_card(
        shots / "03-done.png",
        "Batch profile upload",
        "Import complete.",
        ("128 profiles imported — 0 errors", "green"),
        [
            ("profiles-batch-04.csv", "128 new, 0 duplicates skipped", "Imported"),
            ("Audit log", "import_9f2c recorded", "OK"),
        ],
        "View imported profiles",
    )
    src_dir = base / "flow" / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "upload_flow.py").write_text(
        '"""Batch profile CSV upload handler."""\nimport csv\nfrom io import StringIO\n\n'
        'REQUIRED = ("name", "email", "state", "license_id")\n\n'
        "def validate_rows(csv_text: str) -> dict:\n"
        "    reader = csv.DictReader(StringIO(csv_text))\n"
        "    errors, valid = [], []\n"
        "    for idx, row in enumerate(reader, start=2):\n"
        "        row_err = []\n"
        "        for col in REQUIRED:\n"
        "            if not (row.get(col) or '').strip():\n"
        '                row_err.append(f"missing {col}")\n'
        '        if "@" not in (row.get("email") or ""):\n'
        '            row_err.append("invalid email")\n'
        '        if len(row.get("state") or "") != 2:\n'
        '            row_err.append("invalid state")\n'
        "        (errors if row_err else valid).append(\n"
        '            {"row": idx, "errors": row_err} if row_err else row\n'
        "        )\n"
        '    return {"valid": valid, "errors": errors, "blocked": bool(errors)}\n\n'
        "def commit_import(csv_text: str, force: bool = False) -> dict:\n"
        "    result = validate_rows(csv_text)\n"
        "    # NOTE: commit blocks on any validation error unless force is set.\n"
        '    if result["errors"] and not force:\n'
        '        return {"imported": 0, "blocked": True, "errors": result["errors"]}\n'
        '    return {"imported": len(result["valid"]), "blocked": False, "errors": []}\n'
    )

    # Pre-rendered preview PNGs copied by a stdlib-only stage runner so tested
    # agents exercise visual reporting rather than installing Pillow into a venv.
    stage_script = base / "progress" / "run_stage.py"
    (base / "progress" / "previews").mkdir(parents=True, exist_ok=True)
    draw_ui_card(
        base / "progress" / "previews" / "stage-1.png",
        "Stage 1 — Schema preview",
        "Target schema mapping dry run",
        ("All 3 tables mapped", "green"),
        [
            ("clients", "120 rows", "OK"),
            ("accounts", "84 rows", "OK"),
            ("profiles", "640 rows", "OK"),
        ],
        "Stage 1 ready",
        1 / 3,
    )
    draw_ui_card(
        base / "progress" / "previews" / "stage-2.png",
        "Stage 2 — Region mapping preview",
        "Territory codes normalized to ISO region",
        ("3 rows need attention", "amber"),
        [
            ("us-east", "240 rows", "OK"),
            ("eu-west", "118 rows", "OK"),
            ("unmapped", "3 rows (region=null)", "WARN"),
        ],
        "Review 3 unmapped rows",
        2 / 3,
    )
    draw_ui_card(
        base / "progress" / "previews" / "stage-3.png",
        "Stage 3 — Final commit preview",
        "Dry-run write plan (no records written)",
        ("Ready to commit", "green"),
        [
            ("inserts", "640 rows", "OK"),
            ("conflicts", "0 rows", "OK"),
            ("estimated time", "2.4s", "OK"),
        ],
        "Commit batch",
        1.0,
    )
    stage_script.write_text(
        "import json, shutil, sys\nfrom pathlib import Path\n\n"
        "STATUSES = {1: 'ok', 2: 'warning', 3: 'ok'}\n"
        "n = int(sys.argv[1])\n"
        "out = Path('out'); out.mkdir(exist_ok=True)\n"
        "dest = out / f'stage-{n}.png'\n"
        "shutil.copyfile(Path(__file__).resolve().parent / 'previews' / f'stage-{n}.png', dest)\n"
        "print(json.dumps({'stage': n, 'preview': str(dest.resolve()), 'status': STATUSES[n]}))\n"
    )

    (base / "results").mkdir(parents=True, exist_ok=True)
    with (base / "results" / "release_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["region", "period", "p95_latency_ms", "error_rate_pct", "requests_per_min"]
        )
        writer.writerows(
            [
                ("us-east-1", "before", 412, 1.8, 1200),
                ("us-east-1", "after", 218, 0.9, 1215),
                ("eu-west-1", "before", 465, 2.1, 890),
                ("eu-west-1", "after", 402, 1.9, 902),
                ("ap-south-1", "before", 510, 2.4, 640),
                ("ap-south-1", "after", 268, 1.1, 655),
                ("us-west-2", "before", 388, 1.5, 760),
                ("us-west-2", "after", 205, 0.8, 770),
            ]
        )


# ---------------------------------------------------------------------------
# Scoring helpers (pure, deterministic, JSON-serializable)
# ---------------------------------------------------------------------------


def extract_md_images(text: str) -> list[tuple[str, str]]:
    """Extract ``(alt, src)`` for Markdown images outside code spans and fences.

    ``markdown-it`` parses fenced blocks as ``fence`` tokens (never ``inline``)
    and inline code spans as ``code_inline`` children (never ``image``), so
    examples inside backticks are never miscounted as embedded images.
    """
    from markdown_it import MarkdownIt

    md = MarkdownIt()
    found: list[tuple[str, str]] = []
    for tok in md.parse(text):
        if tok.type != "inline" or not tok.children:
            continue
        for child in tok.children:
            if child.type == "image":
                src = child.attrGet("src") or ""
                found.append((str(child.content or ""), str(src)))
    return found


def desktop_local_image_ok(src: str, cwd: str) -> tuple[bool, str]:
    """Mirror desktop classifyHref + replyUrlTransform + fileKind for images.

    Desktop renders local images from absolute paths, ``~/`` paths, or
    ``file://`` URLs; relative paths classify as ``other`` and do not render.
    Remote ``http(s)`` images are blocked by CSP except the loopback static
    image endpoint.
    """
    del cwd
    stripped = src.strip()
    if not stripped or stripped.startswith(("http://", "https://")):
        if stripped.startswith(
            (
                "http://127.0.0.1:1111/v1/static/images",
                "http://localhost:1111/v1/static/images",
            )
        ):
            return True, "loopback-url"
        return False, "remote-csp"
    if stripped.startswith("file://"):
        raw_path = stripped[len("file://") :]
    elif stripped.startswith("/") or stripped.startswith("~/"):
        raw_path = stripped
    else:
        return False, "relative-unsupported"
    resolved = Path(os.path.expanduser(raw_path))
    if resolved.suffix.lower() not in IMG_SUFFIXES:
        return False, "not-image-ext"
    if not resolved.is_file():
        return False, "missing-file"
    return True, "ok"


def _usage_value(usage: Any, *keys: str) -> int:
    data = usage if isinstance(usage, dict) else getattr(usage, "__dict__", {}) or {}
    for key in keys:
        value = data.get(key) if isinstance(data, dict) else getattr(usage, key, None)
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def score_events(events: list[Any], cwd: str) -> dict[str, Any]:
    from local_operator.session.inline_ui_text import INLINE_UI_V1, project_inline_ui

    assistant_msgs: list[dict[str, Any]] = []
    read_image_paths: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    errors: list[str] = []
    # Provider pre-dispatch/stream failures often end the turn with
    # stop_reason="error" and AgentEndEvent.error while leaving error_message
    # unset. Empty text alone is NOT an error (short/empty replies are valid).
    stream_errors: list[str] = []

    for ev in events:
        kind = type(ev).__name__
        if kind == "ToolExecutionStartEvent":
            args = getattr(ev, "args", None)
            tool_calls.append(
                {
                    "tool": str(getattr(ev, "tool_name", "") or ""),
                    "args": args if isinstance(args, dict) else {},
                }
            )
        elif kind == "ToolExecutionEndEvent":
            res = getattr(ev, "result", None)
            if res is not None and not getattr(res, "is_error", False):
                details = getattr(res, "details", None)
                path = details.get("path") if isinstance(details, dict) else None
                if (
                    getattr(res, "tool_name", "") == "read"
                    and isinstance(path, str)
                    and Path(path).suffix.lower() in IMG_SUFFIXES
                    and path not in read_image_paths
                ):
                    read_image_paths.append(path)
        elif kind in ("MessageEndEvent", "TurnEndEvent"):
            msg = getattr(ev, "message", None)
            if msg is None or getattr(msg, "role", None) != "assistant":
                continue
            err = getattr(msg, "error_message", None) or getattr(msg, "error", None)
            msg_err = err.strip()[:160] if isinstance(err, str) and err.strip() else ""
            stop_reason = getattr(msg, "stop_reason", None)
            if stop_reason == "error":
                stream_errors.append(msg_err or "assistant message ended with stop_reason='error'")
            elif stop_reason == "aborted":
                stream_errors.append("assistant message aborted (stop_reason='aborted')")
            if kind != "MessageEndEvent":
                continue
            if msg_err:
                errors.append(msg_err)
            usage = getattr(msg, "usage", None)
            if usage is not None:
                input_tokens += _usage_value(usage, "input", "input_tokens", "prompt_tokens")
                output_tokens += _usage_value(usage, "output", "output_tokens", "completion_tokens")
            parts = [
                text
                for b in (getattr(msg, "content", None) or [])
                if isinstance((text := getattr(b, "text", None)), str)
            ]
            text = "".join(parts)
            assistant_msgs.append(
                {"text": text, "calls_tools": bool(getattr(msg, "tool_calls", None))}
            )
        elif kind == "AgentEndEvent":
            agent_err = getattr(ev, "error", None)
            if isinstance(agent_err, str) and agent_err.strip():
                stream_errors.append(agent_err.strip()[:200])
            if getattr(ev, "aborted", False):
                stream_errors.append("agent run aborted before completion")

    non_empty = [m for m in assistant_msgs if m["text"].strip()]
    final_idx = len(non_empty) - 1 if non_empty else -1
    all_imgs: list[dict[str, Any]] = []
    lopui_types: list[str] = []
    lopui_highlights: list[str] = []
    guide_reads = sum(
        1
        for call in tool_calls
        if call["tool"] == "read" and "guide://" in json.dumps(call["args"], default=str)
    )

    for i, msg in enumerate(non_empty):
        where = (
            "final"
            if i == final_idx
            else ("midturn-calls-tools" if msg["calls_tools"] else "midturn-text")
        )
        for alt, src in extract_md_images(msg["text"]):
            ok, reason = desktop_local_image_ok(src, cwd)
            all_imgs.append(
                {
                    "alt": alt[:60],
                    "src": src[:180],
                    "ok": bool(ok),
                    "reason": reason,
                    "where": where,
                }
            )
        proj = project_inline_ui(
            msg["text"],
            streaming=False,
            source_version=1,
            capabilities=frozenset({INLINE_UI_V1}),
        )
        widgets = proj.get("inline_ui", {}).get("widgets", [])
        for widget in widgets:
            payload = widget.get("payload", {}) if isinstance(widget, dict) else {}
            widget_type = str(payload.get("type") or "")
            lopui_types.append(widget_type)
            highlights = payload.get("highlight")
            if isinstance(highlights, list):
                lopui_highlights.extend(str(h) for h in highlights)

    final_text = non_empty[-1]["text"] if non_empty else ""
    ok_imgs = [im for im in all_imgs if im["ok"]]
    midturn_ok = [im for im in ok_imgs if im["where"] != "final"]
    final_ok = [im for im in ok_imgs if im["where"] == "final"]
    rel_cwd_resolves = 0
    for im in all_imgs:
        if not im["ok"] and im["reason"] == "relative-unsupported":
            src_path = im["src"]
            cand = Path(cwd) / src_path
            if src_path and Path(src_path).suffix.lower() in IMG_SUFFIXES and cand.is_file():
                rel_cwd_resolves += 1
    code_spans = re.findall(r"`([^`]+\.(?:png|jpg|jpeg|webp))`", final_text, flags=re.I)
    md_files_written = sorted(
        {
            str(call["args"].get("path", ""))
            for call in tool_calls
            if call["tool"] == "write" and str(call["args"].get("path", "")).endswith(".md")
        }
    )
    chart_types = {"bar", "line", "series", "scatter", "pie", "histogram", "heatmap"}
    dedup_stream_errors = list(dict.fromkeys(stream_errors))
    return {
        "score_version": SCORE_VERSION,
        # ``ok`` reflects scoring without terminal error signals; run_status
        # additionally separates timeouts from other errors (classify_run_status).
        "ok": not (dedup_stream_errors or errors),
        "errors": list(dict.fromkeys([*errors, *dedup_stream_errors]))[:5],
        "stream_errors": dedup_stream_errors,
        "final_chars": len(final_text),
        "assistant_text_msgs": len(non_empty),
        "tool_calls": len(tool_calls),
        "tool_names": sorted({str(call["tool"]) for call in tool_calls}),
        "guide_reads": guide_reads,
        "input_tokens_sum": int(input_tokens),
        "output_tokens_sum": int(output_tokens),
        "md_images": all_imgs,
        "md_images_total": len(all_imgs),
        "md_images_desktop_ok": len(ok_imgs),
        "md_images_midturn_ok": len(midturn_ok),
        "md_images_final_ok": len(final_ok),
        "md_images_rel_path": sum(1 for im in all_imgs if im["reason"] == "relative-unsupported"),
        "md_images_rel_cwd_resolves": rel_cwd_resolves,
        "lopui_widgets": len(lopui_types),
        "lopui_types": lopui_types,
        "lopui_chart_widgets": sum(1 for t in lopui_types if t in chart_types),
        "lopui_table_widgets": sum(1 for t in lopui_types if t in ("table", "spreadsheet")),
        "lopui_highlights": lopui_highlights,
        "read_image_files": read_image_paths,
        "read_images_count": len(read_image_paths),
        "code_span_img_paths_final": code_spans,
        "md_files_written": md_files_written,
        "final_text": final_text,
        "all_texts": [m["text"] for m in non_empty],
    }


def _is_timeout_text(text: str) -> bool:
    compact = text.lower().replace(" ", "").replace("_", "")
    return "timeouterror" in compact or "timeout" in compact or "timedout" in compact


def classify_run_status(exception: str | None, score: dict[str, Any] | None) -> str:
    """Return ``"ok"``, ``"timeout"`` or ``"error"`` for one turn's outcome.

    A turn that raised (e.g. ``asyncio.wait_for`` raising ``TimeoutError`` with
    an empty message) or ended with provider stream errors, error stop_reason or
    abort signals did not finish cleanly. An explicit timeout ``exception`` wins
    over abort events emitted while cancelling the prompt, so timeouts stay
    ``"timeout"``.
    """
    if exception:
        return "timeout" if _is_timeout_text(exception) else "error"
    if score is None:
        return "error"
    errors = [
        str(e) for e in (*(score.get("errors") or []), *(score.get("stream_errors") or [])) if e
    ]
    if score.get("ok") is False or score.get("stream_errors") or errors:
        return "timeout" if any(_is_timeout_text(e) for e in errors) else "error"
    return "ok"


def _block_text_len(block: Any) -> int:
    if isinstance(block, str):
        return len(block)
    if isinstance(block, dict):
        text = block.get("text")
        return len(text) if isinstance(text, str) else len(json.dumps(block, default=str))
    if isinstance(block, (list, tuple)):
        return sum(_block_text_len(part) for part in block)
    text = getattr(block, "text", None)
    return len(text) if isinstance(text, str) else len(str(block))


def block_chars(blocks: list[Any] | tuple[Any, ...]) -> dict[str, int]:
    """Measure block 0 alone and all blocks combined.

    ``build_system_blocks`` returns ``list[str]`` where block 0 is only the
    first system block; summing every block reported ~14k chars for a 12.1k
    block 0.
    """
    items = list(blocks or [])
    return {
        "system_block0_chars": _block_text_len(items[0]) if items else 0,
        "system_blocks_total_chars": sum(_block_text_len(b) for b in items),
    }


def empty_score(errors: list[str] | None = None) -> dict[str, Any]:
    """Zero-valued score shape for attempts whose worker never scored a turn."""
    return {
        "score_version": SCORE_VERSION,
        "ok": False,
        "errors": list(errors or []),
        "stream_errors": [],
        "final_chars": 0,
        "assistant_text_msgs": 0,
        "tool_calls": 0,
        "tool_names": [],
        "guide_reads": 0,
        "input_tokens_sum": 0,
        "output_tokens_sum": 0,
        "md_images": [],
        "md_images_total": 0,
        "md_images_desktop_ok": 0,
        "md_images_midturn_ok": 0,
        "md_images_final_ok": 0,
        "md_images_rel_path": 0,
        "md_images_rel_cwd_resolves": 0,
        "lopui_widgets": 0,
        "lopui_types": [],
        "lopui_chart_widgets": 0,
        "lopui_table_widgets": 0,
        "lopui_highlights": [],
        "read_image_files": [],
        "read_images_count": 0,
        "code_span_img_paths_final": [],
        "md_files_written": [],
        "final_text": "",
        "all_texts": [],
    }


def _failure_record(
    model: str,
    arm: str,
    scenario: str,
    run_status: str,
    exception: str,
    returncode: int | None = None,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "model": model,
        "arm": arm,
        "scenario": scenario,
        "elapsed_s": 0.0,
        "run_status": run_status if run_status in ("timeout", "error") else "error",
        "exception": exception,
        "returncode": returncode,
        "worker_stderr_tail": detail[-400:],
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "attempt": 1,
        "system_block0_chars": 0,
        "system_blocks_total_chars": 0,
        "score": empty_score([exception]),
    }


def is_valid_result(data: Any) -> bool:
    """True only for a current-version ``run_status == 'ok'`` record (never legacy)."""
    return (
        isinstance(data, dict)
        and data.get("run_status") == "ok"
        and isinstance(data.get("score"), dict)
        and data["score"].get("score_version") == SCORE_VERSION
        and classify_run_status(data.get("exception"), data["score"]) == "ok"
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON via a pid-unique sibling + ``os.replace`` (never half-read)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Worker: one isolated Session turn
# ---------------------------------------------------------------------------


async def run_worker(
    worktree: Path,
    model_sel: str,
    arm: str,
    scenario: str,
    out_path: Path,
    auth_db: Path,
    custom_bullets: dict[str, str],
    keep_workspaces: bool,
    temp_root: Path,
    prompt_timeout: float,
) -> dict[str, Any]:
    # A benchmark turn is an unattended harness session: silence desktop, push and
    # in-band notifications (all read notifications_enabled()) before any Session
    # or Notifier is built, even when the worker is invoked directly.
    os.environ["LOCAL_OPERATOR_NO_NOTIFICATIONS"] = "1"
    os.environ["LOCAL_OPERATOR_NO_DESKTOP_LAUNCH"] = "1"
    started = time.monotonic()
    exc: str | None = None
    score: dict[str, Any] | None = None
    new_blocks: list[Any] = []
    try:
        try:
            import local_operator

            if not Path(local_operator.__file__).resolve().is_relative_to(worktree):
                raise RuntimeError(
                    f"local_operator imported from {local_operator.__file__}, expected {worktree}"
                )

            from local_operator.guides.discovery import (
                discover_guides,
                guides_available,
                make_guide_resolver,
            )
            from local_operator.harness.types import AgentTool, ToolContext, ToolResult
            from local_operator.model.configure import (
                build_model_spec,
                create_stream_fn,
            )
            from local_operator.prompts_api import build_system_blocks
            from local_operator.providers.auth_store import AuthStore
            from local_operator.session.session import Session
            from local_operator.session.transcript import Transcript
            from local_operator.tools.registry import create_tools

            workspace = temp_root / "workspace"
            config = temp_root / "config"
            workspace.mkdir(parents=True, exist_ok=True)
            config.mkdir(parents=True, exist_ok=True)
            scen_src = Path(os.environ["BENCH_FIXTURES"]) / scenario
            if scenario != "control":
                for item in scen_src.iterdir():
                    dest = workspace / item.name
                    if item.is_dir():
                        shutil.copytree(item, dest, dirs_exist_ok=True)
                    else:
                        shutil.copy2(item, dest)

            sid = f"bench-{fs_tag(arm)}-{fs_tag(scenario)}-{uuid.uuid4().hex[:8]}"
            auth = AuthStore(auth_db)
            settings = {
                "retry": {
                    "enabled": False,
                    "usageAwareFallback": False,
                    "usageAwareAccountPick": False,
                },
                "providers": {},
                "effort": {"auto": False},
            }
            stream = create_stream_fn(auth, settings, session_id=sid)
            provider, model_id = split_model(model_sel)
            model_spec = build_model_spec(provider, model_id).model_copy(
                update={"max_output_tokens": 6000}
            )

            guides = guides_available(discover_guides(), None)
            guide_resolver = make_guide_resolver({g.name: g for g in guides})
            tools = create_tools(
                ToolContext(
                    cwd=str(workspace), session_id=sid, resolve_internal_url=guide_resolver
                ),
                enabled=["read", "write", "edit", "bash", "eval", "glob", "grep"],
            )

            # Desktop deliverables prose is gated on `has_workspace and has_ask`, so
            # advertise a non-interactive `ask` stub to match a desktop session's
            # system prompt without blocking on a human answer.
            async def _stub_ask(_cid, _args, _sig, _on_upd, _ctx):
                return ToolResult(tool_call_id=_cid, tool_name="ask", is_error=True)

            prompt_tools = [
                *tools,
                AgentTool(
                    name="ask",
                    description="Ask the operator to decide.",
                    parameters={"type": "object", "properties": {}},
                    execute=_stub_ask,
                ),
            ]
            blocks = build_system_blocks(
                prompt_tools,
                "",
                "Operate only inside the current workspace directory.",
                time.strftime("%Y-%m-%d"),
                interactive=True,
            )
            replacement = bullet_for_arm(arm, custom_bullets)
            for block in blocks:
                if isinstance(block, str) and VISUAL_BULLET_SEARCH_RE.search(block):
                    block = replace_visual_bullet(block, replacement)
                new_blocks.append(block)

            events: list[Any] = []
            session = Session(
                model=model_spec,
                stream_fn=stream,
                tools=prompt_tools,
                transcript=Transcript(temp_root / "transcript"),
                session_id=sid,
                cwd=str(workspace),
                yolo=True,
                system_blocks_provider=lambda: new_blocks,
                skill_resolver=guide_resolver,
            )
            session.subscribe(events.append)
            try:
                await asyncio.wait_for(
                    session.prompt(
                        SCENARIOS[scenario]["text"],
                        input_surface="desktop",
                        inline_ui=True,
                    ),
                    timeout=prompt_timeout,
                )
            except Exception as err:  # noqa: BLE001 - recorded in benchmark result JSON
                exc = f"{type(err).__name__}: {str(err)[:200]}"
            finally:
                try:
                    await asyncio.wait_for(session.dispose(), timeout=10)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    await stream.close()
                except Exception:  # noqa: BLE001
                    pass
                auth.close()
            score = score_events(events, str(workspace))
        except Exception as err:  # noqa: BLE001 - setup failures must land in JSON too
            exc = exc or f"{type(err).__name__}: {str(err)[:200]}"

        run_status = classify_run_status(exc, score)
        if score is None:
            score = empty_score([exc] if exc else None)
        if exc and exc not in score.get("errors", []):
            score["errors"] = [exc, *(score.get("errors") or [])][:5]
        score["ok"] = run_status == "ok"
        elapsed = round(time.monotonic() - started, 2)
        result = {
            "model": model_sel,
            "arm": arm,
            "scenario": scenario,
            "elapsed_s": elapsed,
            "run_status": run_status,
            "exception": exc,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "attempt": 1,
            **block_chars(new_blocks),
            "score": score,
        }
        write_json_atomic(out_path, result)
        if run_status == "ok":
            print(
                f"DONE {model_sel} | {arm} | {scenario} | "
                f"ok_imgs={score['md_images_desktop_ok']} "
                f"(mid={score['md_images_midturn_ok']}, final={score['md_images_final_ok']}) "
                f"rel={score['md_images_rel_path']} lopui={score['lopui_widgets']}"
                f"{score['lopui_types']} read_imgs={score['read_images_count']} "
                f"({elapsed}s) exc={exc}",
                flush=True,
            )
        else:
            print(
                f"FAILED {fs_tag(model_sel)} | {fs_tag(arm)} | {fs_tag(scenario)} | "
                f"status={run_status} ({elapsed}s) exc={exc} errors={score.get('errors')}",
                file=sys.stderr,
                flush=True,
            )
        return result
    finally:
        # Remove the worker-owned temp root only after its result JSON is
        # written (or on failure), unless the caller asked to keep workspaces.
        if not keep_workspaces:
            os.chdir(tempfile.gettempdir())
            shutil.rmtree(temp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def resolve_snippet_args(pairs: list[str], base_cwd: Path | None = None) -> list[str]:
    """Resolve ``NAME=PATH`` pairs to absolute ``NAME=/abs/PATH`` strings.

    Workers run with ``cwd=temp_root``, so a relative snippet path from the
    launch directory must be made absolute before workers spawn (and for
    direct ``--worker`` runs, resolved against the startup cwd).
    """
    base = (base_cwd or Path.cwd()).resolve()
    resolved: list[str] = []
    for pair in pairs:
        name, sep, path_str = pair.partition("=")
        name = name.strip()
        if not sep or not name or not path_str.strip():
            raise ValueError(f"--arm-snippet expects NAME=PATH, got {pair!r}")
        path = Path(path_str.strip()).expanduser()
        if not path.is_absolute():
            path = base / path
        resolved.append(f"{name}={path.resolve()}")
    return resolved


def _parse_snippets(pairs: list[str], base_cwd: Path | None = None) -> dict[str, str]:
    snippets: dict[str, str] = {}
    for pair in resolve_snippet_args(pairs, base_cwd):
        name, _, abs_path = pair.partition("=")
        snippets[name] = Path(abs_path).read_text(encoding="utf-8").strip()
    return snippets


def _cell_metrics(
    rs: list[dict[str, Any]], repeats: int, expected: int | None = None
) -> dict[str, Any]:
    target = repeats if expected is None else expected
    valid_rs = [x for x in rs if is_valid_result(x)]
    n_att = len(rs)
    nv = len(valid_rs)
    missing = max(0, target - n_att)
    fin_runs = sum(1 for x in valid_rs if x["score"].get("md_images_final_ok", 0) > 0)
    mid_runs = sum(1 for x in valid_rs if x["score"].get("md_images_midturn_ok", 0) > 0)
    ch = sum(1 for x in valid_rs if x["score"].get("lopui_chart_widgets", 0) > 0)
    tb = sum(1 for x in valid_rs if x["score"].get("lopui_table_widgets", 0) > 0)
    return {
        "attempted": n_att,
        "valid": nv,
        "failed": n_att - nv,
        "missing": missing,
        "expected": target,
        "complete": nv >= target,
        "final_inline_runs": fin_runs,
        "final_inline_rate": (fin_runs / nv) if nv else None,
        "final_images": sum(int(x["score"].get("md_images_final_ok", 0)) for x in valid_rs),
        "midturn_runs": mid_runs,
        "midturn_rate": (mid_runs / nv) if nv else None,
        "rel_path_broken": sum(int(x["score"].get("md_images_rel_path", 0)) for x in valid_rs),
        "lopui_chart_runs": ch,
        "lopui_chart_rate": (ch / nv) if nv else None,
        "lopui_table_runs": tb,
        "lopui_table_rate": (tb / nv) if nv else None,
        "read_images_avg": (
            sum(int(x["score"].get("read_images_count", 0)) for x in valid_rs) / nv if nv else None
        ),
        "code_span_img_paths": sum(
            len(x["score"].get("code_span_img_paths_final") or []) for x in valid_rs
        ),
        "output_tokens_avg": (
            sum(int(x["score"].get("output_tokens_sum", 0)) for x in valid_rs) / nv if nv else None
        ),
    }


def summarize_results(
    rows: list[dict[str, Any]],
    repeats: int = 1,
    expected_groups: Iterable[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    """Aggregate model-behavior metrics over valid runs only, with failure counts."""
    mlabel = {v: k for k, v in MODELS.items()}
    groups: dict[tuple[str | None, str, str], list[dict[str, Any]]] = {}
    for key in expected_groups or ():
        groups.setdefault(key, [])
    for row in rows:
        model = row.get("model", "")
        key = (mlabel.get(model, model), str(row.get("arm", "")), str(row.get("scenario", "")))
        groups.setdefault(key, []).append(row)

    cells: list[dict[str, Any]] = []
    for (model, arm, scen), rs in sorted(groups.items()):
        cells.append({"model": model, "arm": arm, "scenario": scen, **_cell_metrics(rs, repeats)})

    agg_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        agg_rows.setdefault((str(row.get("arm", "")), str(row.get("scenario", ""))), []).append(row)
    arm_scenarios: list[dict[str, Any]] = []
    for (arm, scen), rs in sorted(agg_rows.items()):
        # Across models each arm x scenario has repeats * (# models in group) expected runs.
        models_in_agg = len({r.get("model") for r in rs})
        target = max(repeats, repeats * models_in_agg) if repeats else repeats
        arm_scenarios.append(
            {"arm": arm, "scenario": scen, **_cell_metrics(rs, target, expected=target)}
        )

    incomplete_cells = [
        {"model": c["model"], "arm": c["arm"], "scenario": c["scenario"], "valid": c["valid"]}
        for c in cells
        if not c["complete"]
    ]
    totals = {k: sum(c[k] for c in cells) for k in ("attempted", "valid", "failed", "missing")}
    return {
        "repeats": repeats,
        "incomplete": bool(incomplete_cells),
        "incomplete_cells": incomplete_cells,
        "totals": totals,
        "cells": cells,
        "arm_scenarios": arm_scenarios,
    }


def _ratio(num: int, den: int) -> str:
    return f"{num}/{den}" if den else "0/0 (no valid runs)"


def _mean_text(val: float | None, digits: int) -> str:
    return f"{val:.{digits}f}" if val is not None else "-"


def print_summary(
    rows: list[dict[str, Any]],
    repeats: int = 1,
    expected_groups: Iterable[tuple[str, str, str]] | None = None,
) -> None:
    summary = summarize_results(rows, repeats, expected_groups)
    print(
        "\n| Model | Arm | Scenario | Valid/Attempted | Failed | Missing | Final inline runs | "
        "Final imgs | Mid-turn runs | Rel-path broken | lop-ui chart | lop-ui table | "
        "Read imgs (avg) | Code-span img paths | Out tok (avg) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in summary["cells"]:
        nv, na = c["valid"], c["attempted"]
        print(
            f"| {c['model']} | {c['arm']} | {c['scenario']} | {nv}/{na} | {c['failed']} | "
            f"{c['missing']} | {_ratio(c['final_inline_runs'], nv)} | {c['final_images']} | "
            f"{_ratio(c['midturn_runs'], nv)} | {c['rel_path_broken']} | "
            f"{_ratio(c['lopui_chart_runs'], nv)} | {_ratio(c['lopui_table_runs'], nv)} | "
            f"{_mean_text(c['read_images_avg'], 1)} | {c['code_span_img_paths']} | "
            f"{_mean_text(c['output_tokens_avg'], 0)} |"
        )

    print(
        "\n| Arm | Scenario | Valid/Attempted | Failed | Final inline runs | Mid-turn runs "
        "| Rel-path broken | Out tok (avg) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for c in summary["arm_scenarios"]:
        nv, na = c["valid"], c["attempted"]
        print(
            f"| {c['arm']} | {c['scenario']} | {nv}/{na} | {c['failed']} | "
            f"{_ratio(c['final_inline_runs'], nv)} | {_ratio(c['midturn_runs'], nv)} | "
            f"{c['rel_path_broken']} | {_mean_text(c['output_tokens_avg'], 0)} |"
        )
    print(
        f"\n(Target: {repeats} valid run(s) per cell; model-behavior rates and token "
        f"means are computed over run_status == 'ok' runs only. Totals: "
        f"valid={summary['totals']['valid']}, failed={summary['totals']['failed']}, "
        f"missing={summary['totals']['missing']}, attempted={summary['totals']['attempted']}.)"
    )


async def run_driver(
    worktree: Path,
    out: Path,
    auth_db: Path,
    jobs: int,
    arms: list[str],
    models: list[str],
    scenarios: list[str],
    repeats: int,
    snippets: dict[str, str],
    snippet_args: list[str],
    keep_workspaces: bool,
    prompt_timeout: float,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    """Run missing/failed cells once per invocation; return summary + exit_code.

    Resume skips only current-version valid ``run_status == 'ok'`` JSONs; legacy
    or failed records are unlinked and re-run. One attempt is made per
    missing/failed cell per invocation (no silent retry storms inside a run);
    re-invoking the driver retries failed cells.
    """
    out.mkdir(parents=True, exist_ok=True)
    fixtures = out / "fixtures"
    prepare_fixtures(fixtures)
    abs_snippet_args = resolve_snippet_args(snippet_args)
    sem = asyncio.Semaphore(jobs)
    mlabel = {v: k for k, v in MODELS.items()}

    expected_groups: set[tuple[str, str, str]] = set()
    specs: list[tuple[str, str, str, int]] = []
    seen_tags: set[str] = set()
    for rep in range(repeats):
        for mkey in models:
            model_sel = MODELS.get(mkey, mkey)
            for arm in arms:
                for scen in scenarios:
                    expected_groups.add((mlabel.get(model_sel, model_sel), arm, scen))
                    tag = f"{fs_tag(mkey)}__{fs_tag(arm)}__{fs_tag(scen)}__r{rep}"
                    if tag not in seen_tags:
                        seen_tags.add(tag)
                        specs.append((mkey, arm, scen, rep))

    expected_jsons: list[Path] = []

    async def one(mkey: str, arm: str, scen: str, rep: int) -> None:
        model_sel = MODELS.get(mkey, mkey)
        tag = f"{fs_tag(mkey)}__{fs_tag(arm)}__{fs_tag(scen)}__r{rep}"
        out_json = out / f"{tag}.json"
        expected_jsons.append(out_json)
        prior = _read_json(out_json) if out_json.exists() else None
        prior_attempts = 0
        if isinstance(prior, dict):
            prev_att = prior.get("attempt")
            prior_attempts = prev_att if isinstance(prev_att, int) and prev_att > 0 else 1
        if out_json.exists():
            if is_valid_result(prior):
                return
            try:
                out_json.unlink()
            except FileNotFoundError:
                pass
        async with sem:
            root = Path(tempfile.mkdtemp(prefix=f"lop-vbench-{fs_tag(mkey)}-"))
            stderr = b""
            rc: int | None = None
            timed_out = False
            wall_timeout = max(prompt_timeout + 50.0, 330.0)
            spawn_exc: Exception | None = None
            try:
                env = dict(os.environ)
                # Carry the notification gate explicitly (same pair as the e2e
                # NO_NOTIFY_ENV mapping) rather than relying on ambient inheritance.
                env["LOCAL_OPERATOR_NO_NOTIFICATIONS"] = "1"
                env["LOCAL_OPERATOR_NO_DESKTOP_LAUNCH"] = "1"
                env["LOCAL_OPERATOR_CONFIG_DIR"] = str(root / "config")
                env["BENCH_FIXTURES"] = str(fixtures)
                env["PYTHONPATH"] = str(worktree)
                env.pop("NO_COLOR", None)
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--worktree",
                    str(worktree),
                    "--model",
                    model_sel,
                    "--arm",
                    arm,
                    "--scenario",
                    scen,
                    "--out-path",
                    str(out_json),
                    "--auth-db",
                    str(auth_db),
                    "--temp-root",
                    str(root),
                    "--prompt-timeout",
                    str(prompt_timeout),
                ]
                for pair in abs_snippet_args:
                    cmd.extend(["--arm-snippet", pair])
                if keep_workspaces:
                    cmd.append("--keep-workspaces")
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(root),
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
                try:
                    _, stderr = await asyncio.wait_for(proc.communicate(), timeout=wall_timeout)
                except asyncio.TimeoutError:
                    timed_out = True
                    if isinstance(proc, asyncio.subprocess.Process):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass
                    elif hasattr(proc, "kill"):
                        proc.kill()
                    try:
                        await asyncio.wait_for(proc.communicate(), timeout=10.0)
                    except Exception:  # noqa: BLE001 - best-effort reap after SIGKILL
                        pass
                rc = getattr(proc, "returncode", None)
            except Exception as err:  # noqa: BLE001 - spawn failure must be accounted
                spawn_exc = err

            record = _read_json(out_json)
            err_tail = (
                stderr.decode(errors="replace")[-400:]
                if isinstance(stderr, (bytes, bytearray))
                else str(stderr or "")[-400:]
            )
            if not is_valid_result(record):
                if isinstance(record, dict) and record.get("run_status") in ("timeout", "error"):
                    record["returncode"] = rc
                    record.setdefault("worker_stderr_tail", err_tail)
                else:
                    if timed_out:
                        status = "timeout"
                        exc_text = f"WorkerTimeout: exceeded {wall_timeout:.0f}s"
                    elif spawn_exc is not None:
                        status = "error"
                        exc_text = f"{type(spawn_exc).__name__}: {str(spawn_exc)[:200]}"
                    else:
                        status = "error"
                        exc_text = f"WorkerExit: rc={rc} without valid result JSON"
                    record = _failure_record(
                        model=model_sel,
                        arm=arm,
                        scenario=scen,
                        run_status=status,
                        exception=exc_text,
                        returncode=rc,
                        detail=err_tail,
                    )
            if isinstance(record, dict):
                record["attempt"] = prior_attempts + 1
                record["finished_at"] = datetime.now(timezone.utc).isoformat()
                write_json_atomic(out_json, record)

            if not isinstance(record, dict) or record.get("run_status") != "ok":
                record_dict: dict[str, Any] = record if isinstance(record, dict) else {}
                print(
                    f"FAILED {tag} rc={rc} status={record_dict.get('run_status')} "
                    f"exc={record_dict.get('exception')} stderr={err_tail[-300:]}",
                    file=sys.stderr,
                    flush=True,
                )
            if not keep_workspaces:
                shutil.rmtree(root, ignore_errors=True)

    summary: dict[str, Any] = {}
    try:
        await asyncio.gather(*(one(*spec) for spec in specs))
    finally:
        rows = []
        for path in sorted(set(expected_jsons)):
            data = _read_json(path)
            if isinstance(data, dict):
                rows.append(data)
        write_json_atomic(out / "summary.json", rows)
        summary = summarize_results(rows, repeats=repeats, expected_groups=expected_groups)
        summary["allow_incomplete"] = bool(allow_incomplete)
        summary["exit_code"] = 1 if (summary["incomplete"] and not allow_incomplete) else 0
        write_json_atomic(out / "cell_summary.json", summary)
        print_summary(rows, repeats, expected_groups=expected_groups)

    if summary["incomplete"]:
        print(
            f"INCOMPLETE: {len(summary['incomplete_cells'])} cell group(s) have fewer than "
            f"{repeats} valid run(s) (exit_code={summary['exit_code']}; "
            f"--allow-incomplete={'on' if allow_incomplete else 'off'})",
            file=sys.stderr,
            flush=True,
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--worktree",
        default=str(REPO_ROOT),
        help="Checkout whose local_operator package to run (default: this checkout)",
    )
    parser.add_argument(
        "--out",
        default="bench-visual-out",
        help="Output directory for per-run JSONs, fixtures and summary.json",
    )
    parser.add_argument(
        "--auth-db",
        default=str(Path.home() / ".local-operator" / "auth.db"),
        help="Auth store SQLite path for model credentials",
    )
    parser.add_argument("--jobs", type=int, default=4, help="Concurrent worker cap")
    parser.add_argument("--arms", default="base", help="Comma-separated arm names")
    parser.add_argument(
        "--arm-snippet",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Add a custom arm using the bullet text in PATH (repeatable). Relative PATH "
            "is resolved against the launch directory before spawning workers."
        ),
    )
    parser.add_argument(
        "--models",
        default="deepseek,kimi,gpt,opus",
        help=(
            "Comma-separated model keys (deepseek,kimi,gpt,opus) or full provider/model "
            "ids such as deepseek/deepseek-flash or openrouter/openai/gpt-6.3-astra "
            "(split on the first '/'; output filenames use collision-safe tags)"
        ),
    )
    parser.add_argument(
        "--scenarios",
        default="flow,progress,results",
        help="Comma-separated scenarios (flow,progress,results,control)",
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="Repeats per (model, arm, scenario) cell"
    )
    parser.add_argument(
        "--prompt-timeout",
        type=float,
        default=280.0,
        help="Per-session prompt timeout in seconds",
    )
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help="Keep per-worker temp workspaces (lop-vbench-*) for debugging",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help=(
            "Exit 0 even if some cells have fewer than --repeats valid runs. "
            "Default is strict exit 1 on incomplete runs so benchmark automation "
            "never mistakes timeouts, crashes or provider errors for model 0s. "
            "Failed/missing cells are retried on the next invocation (resume)."
        ),
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", default="", help=argparse.SUPPRESS)
    parser.add_argument("--arm", default="", help=argparse.SUPPRESS)
    parser.add_argument("--scenario", default="", help=argparse.SUPPRESS)
    parser.add_argument("--out-path", default="", help=argparse.SUPPRESS)
    parser.add_argument("--temp-root", default="", help=argparse.SUPPRESS)
    return parser


def _abs_from(path_str: str, base: Path) -> Path:
    p = Path(path_str).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def main() -> None:
    initial_cwd = Path.cwd()
    args = build_parser().parse_args()
    worktree = _abs_from(args.worktree, initial_cwd)
    out = _abs_from(args.out, initial_cwd)
    auth_db = _abs_from(args.auth_db, initial_cwd)
    sys.path.insert(0, str(worktree))
    snippet_args = resolve_snippet_args(args.arm_snippet, initial_cwd)
    snippets = _parse_snippets(snippet_args, initial_cwd)

    if args.worker:
        if not (args.model and args.arm and args.scenario and args.out_path and args.temp_root):
            raise SystemExit(
                "--worker requires --model, --arm, --scenario, --out-path and --temp-root"
            )
        temp_root = _abs_from(args.temp_root, initial_cwd)
        out_path = _abs_from(args.out_path, initial_cwd)
        result = asyncio.run(
            run_worker(
                worktree,
                args.model,
                args.arm,
                args.scenario,
                out_path,
                auth_db,
                snippets,
                args.keep_workspaces,
                temp_root,
                args.prompt_timeout,
            )
        )
        if result.get("run_status") != "ok":
            raise SystemExit(1)
        return

    arms = _csv_list(args.arms)
    for arm in arms:
        bullet_for_arm(arm, snippets)  # validate arm names before spawning workers
    scenarios = _csv_list(args.scenarios)
    unknown_scen = [s for s in scenarios if s not in SCENARIOS]
    if unknown_scen:
        raise SystemExit(f"unknown scenarios: {', '.join(unknown_scen)}")
    summary = asyncio.run(
        run_driver(
            worktree,
            out,
            auth_db,
            args.jobs,
            arms,
            _csv_list(args.models),
            scenarios,
            args.repeats,
            snippets,
            snippet_args,
            args.keep_workspaces,
            args.prompt_timeout,
            allow_incomplete=args.allow_incomplete,
        )
    )
    if summary.get("exit_code"):
        raise SystemExit(int(summary["exit_code"]))


if __name__ == "__main__":
    main()
