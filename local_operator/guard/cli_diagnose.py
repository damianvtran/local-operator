"""``lop guard diagnose-asks``: offline local ask & repo/guidance poisoning diagnostic.

Registration (:func:`add_parser`) stays stdlib + i18n-keys only so ``lop --version``
and ``lop --help`` never pull pydantic, registries, or ask-log readers onto the CLI
startup path (pinned by ``tests/unit/test_import_graph.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from local_operator.i18n.keys import cli_guard as _g
from local_operator.i18n.keys import cli_guard_help as _gh
from local_operator.i18n.text import tr

_t = tr("cli.guard")

_MIN_DAYS = 1
_MAX_DAYS = 90
_DEFAULT_DAYS = 14
_MIN_FINDINGS = 1
_MAX_FINDINGS = 200
_DEFAULT_FINDINGS = 15
_MAX_CLI_BUCKETS = 10


def _help(msg: Any, help_locale: str | None) -> str:
    return msg.envelope(locale=help_locale)["text"] if help_locale else msg.envelope()["text"]


def add_parser(
    subparsers: Any,
    *,
    parent_parser: Any,
    help_locale: str | None = None,
) -> None:
    """Register the ``lop guard`` subcommand group with ``diagnose-asks``."""

    guard_parser = subparsers.add_parser(
        "guard",
        help=_help(_gh.guard(), help_locale),
        parents=[parent_parser],
    )
    actions = guard_parser.add_subparsers(dest="guard_command")

    diag_help = _help(_gh.diagnose_asks(), help_locale)
    diag = actions.add_parser(
        "diagnose-asks",
        help=diag_help,
        description=diag_help,
        parents=[parent_parser],
    )
    diag.add_argument(
        "--days",
        type=int,
        default=_DEFAULT_DAYS,
        help=_help(_gh.days(), help_locale),
    )
    diag.add_argument(
        "--repo",
        dest="repo",
        default=None,
        help=_help(_gh.repo(), help_locale),
    )
    diag.add_argument(
        "--team",
        dest="team",
        default=None,
        help=_help(_gh.team(), help_locale),
    )
    diag.add_argument(
        "--json",
        action="store_true",
        help=_help(_gh.json(), help_locale),
    )
    diag.add_argument(
        "--max-findings",
        type=int,
        default=_DEFAULT_FINDINGS,
        dest="max_findings",
        help=_help(_gh.max_findings(), help_locale),
    )


def _render_human_report(report: Any, format_duration: Any, sanitize_text: Any) -> str:
    ov = report.history.overall
    lines: list[str] = [
        _t(_g.header(days=report.days)),
        _t(_g.privacy_notice()),
        "",
        _t(
            _g.summary_sessions(
                scanned=str(report.sessions_scanned),
                with_asks=str(report.sessions_with_asks),
                files=str(report.files_scanned),
            )
        ),
        _t(
            _g.summary_asks(
                total=str(ov.total_asks),
                legitimate=str(ov.legitimate_gates),
                secret=str(ov.secret_asks_excluded),
                friction=str(ov.friction_asks),
            )
        ),
        _t(
            _g.summary_rates(
                rubber_stamp_pct=f"{ov.rubber_stamp_pct:.1f}",
                rubber_stamp=str(ov.rubber_stamp_count),
                single_select=str(ov.single_select_answered),
                passive_pct=f"{ov.passive_confirm_pct:.1f}",
                passive=str(ov.passive_confirm_count),
                pushbacks=str(ov.pushback_count),
                offloads=str(ov.command_offload_count),
            )
        ),
        _t(
            _g.summary_wait(
                total_wait=format_duration(ov.total_wait_ms),
                median_wait=format_duration(ov.median_wait_ms),
            )
        ),
    ]

    for section_msg, buckets in (
        (_g.section_repos(), report.history.sorted_repos()[:_MAX_CLI_BUCKETS]),
        (_g.section_teams(), report.history.sorted_teams()[:_MAX_CLI_BUCKETS]),
        (_g.section_agents(), report.history.sorted_agents()[:_MAX_CLI_BUCKETS]),
    ):
        if not buckets:
            continue
        lines.append("")
        lines.append(_t(section_msg))
        for bucket in buckets:
            lines.append(
                _t(
                    _g.bucket_row(
                        name=sanitize_text(bucket.name, max_chars=240),
                        friction=str(bucket.friction_asks),
                        total=str(bucket.total_asks),
                        rubber_stamp_pct=f"{bucket.rubber_stamp_pct:.1f}",
                        wait=format_duration(bucket.total_wait_ms),
                    )
                )
            )

    lines.append("")
    lines.append(
        _t(_g.section_findings(shown=str(len(report.findings)), total=str(report.total_findings)))
    )
    if not report.findings:
        lines.append(_t(_g.no_findings()))
    else:
        for finding in report.findings:
            safe_file = sanitize_text(finding.file, max_chars=240)
            safe_target = sanitize_text(finding.correlated_repo_or_team, max_chars=240)
            safe_excerpt = sanitize_text(finding.redacted_excerpt, max_chars=180)
            lines.append(
                _t(
                    _g.finding_header(
                        rank=str(finding.rank),
                        severity=finding.severity.upper(),
                        location=f"{safe_file}:{finding.line}",
                        surface=finding.surface,
                        rule_id=finding.rule_id,
                    )
                )
            )
            lines.append(
                _t(
                    _g.finding_correlation(
                        target=safe_target,
                        asks=str(finding.correlated_asks),
                        rubber_stamp_pct=f"{finding.rubber_stamp_pct:.1f}",
                    )
                )
            )
            lines.append(_t(_g.finding_excerpt(excerpt=safe_excerpt)))
            lines.append(_t(_g.finding_fix(fix=finding.suggested_fix)))

    lines.append("")
    lines.append(_t(_g.checklist_title()))
    lines.append(_t(_g.checklist_item_1()))
    lines.append(_t(_g.checklist_item_2()))
    return "\n".join(lines)


def main(args: argparse.Namespace) -> int:
    """Execute ``lop guard <subcommand>``."""

    command = getattr(args, "guard_command", None)
    if command != "diagnose-asks":
        print(_t(_g.usage()), file=sys.stderr)
        return 2

    days = getattr(args, "days", _DEFAULT_DAYS)
    if isinstance(days, bool) or not isinstance(days, int) or not (_MIN_DAYS <= days <= _MAX_DAYS):
        print(_t(_g.invalid_days(min=str(_MIN_DAYS), max=str(_MAX_DAYS))), file=sys.stderr)
        return 2

    max_findings = getattr(args, "max_findings", _DEFAULT_FINDINGS)
    if (
        isinstance(max_findings, bool)
        or not isinstance(max_findings, int)
        or not (_MIN_FINDINGS <= max_findings <= _MAX_FINDINGS)
    ):
        print(
            _t(_g.invalid_max_findings(min=str(_MIN_FINDINGS), max=str(_MAX_FINDINGS))),
            file=sys.stderr,
        )
        return 2

    repo = getattr(args, "repo", None)
    if repo is not None:
        if not Path(repo).expanduser().is_dir():
            print(_t(_g.invalid_repo(path=repo)), file=sys.stderr)
            return 2

    team = getattr(args, "team", None)

    from local_operator.guard import ask_diagnosis
    from local_operator.paths import config_dir

    report = ask_diagnosis.diagnose_asks(
        config_dir(),
        days=days,
        repo_path=repo,
        team=team,
        max_findings=max_findings,
    )
    if getattr(args, "json", False):
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            _render_human_report(
                report,
                ask_diagnosis.format_human_duration_ms,
                ask_diagnosis.sanitize_display_text,
            )
        )
    return 0


__all__ = ["add_parser", "main"]
