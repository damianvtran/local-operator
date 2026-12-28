"""``lop computer`` CLI subcommand group.

Subcommands:
* ``lop computer status [--json]`` — strictly read-only host discovery & health
  status (never launches the companion or triggers permission prompts).
* ``lop computer start [--path ...]`` — verify and launch the staged companion.
* ``lop computer stop`` — gracefully terminate the discovered companion PID.
* ``lop computer permissions [--json] [--wizard]`` — read-only permission
  status, or open the native drag-to-System-Settings wizard on ``--wizard``.
* ``lop computer observe --app <app_id> [--window ...] [--mode ...] [--json]``
* ``lop computer run --app <app_id> --action <json> [--settle none|change|idle] [--json]``
* ``lop computer blocklist list|add|remove ...`` — manage the optional user app
  block list.

Module-level imports stay strictly stdlib-only so ``build_cli_parser()`` can
register ``lop computer`` without pulling ``pydantic``, ``httpx``, ``asyncio``,
or ``harness.types`` onto the CLI startup path.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

#: Human phrasing for companion locations discovered outside the staged default.
_STAGED_SOURCE_NOTES: dict[str, str] = {
    "env": "from LOCAL_OPERATOR_COMPUTER_BIN",
    "appimage": "bundled with the desktop AppImage",
    "install": "bundled with the installed desktop app",
}


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _status_snapshot(root: Path | None = None) -> dict[str, Any]:
    """Read-only status summary combining host.json liveness, staged probe, and live /status."""
    import asyncio

    from local_operator.computer_use import state as state_store
    from local_operator.computer_use.backend import (
        ComputerHostClient,
        ComputerHostError,
        ComputerHostUnreachable,
        companion_path_candidates,
        discover_companion_path,
        verify_staged_companion,
    )

    liv, record = state_store.liveness(root)
    candidates = companion_path_candidates()
    staged_path = discover_companion_path()
    staged_source = next(
        (candidate.source for candidate in candidates if candidate.path == staged_path),
        "staged",
    )
    staged_exists = staged_path.exists()
    probe = verify_staged_companion(staged_path) if staged_exists else None
    result: dict[str, Any] = {
        "liveness": liv.value,
        "state_path": str(state_store.state_path(root)),
        "host": record.model_dump(mode="json") if record is not None else None,
        "staged": {
            "path": str(staged_path),
            "exists": staged_exists,
            "source": staged_source,
            "searched": [str(candidate.path) for candidate in candidates],
            "verified": probe.ok if probe is not None else False,
            "version": probe.version if probe is not None else "",
            "bundle_id": probe.bundle_id if probe is not None else "",
            "cdhash": probe.cdhash if probe is not None else None,
            "error": probe.error if (probe is not None and not probe.ok) else "",
        },
        "live_status": None,
    }
    # Never print session_key in CLI status output!
    if isinstance(result["host"], dict):
        result["host"].pop("session_key", None)

    if liv is not state_store.Liveness.ABSENT:

        async def _fetch_status() -> dict[str, Any]:
            async with ComputerHostClient(root) as client:
                live = await client.status(session_id="cli-status", timeout_s=3.0)
                return live.model_dump(mode="json")

        try:
            result["live_status"] = asyncio.run(_fetch_status())
        except (ComputerHostUnreachable, ComputerHostError) as exc:
            result["live_error"] = str(exc)
    return result


def _cmd_status(args: argparse.Namespace) -> int:
    snap = _status_snapshot()
    if getattr(args, "json", False):
        _print_json(snap)
        return 0
    print(f"Local Operator Computer status: {snap['liveness']}")
    staged = snap["staged"]
    if staged["exists"]:
        status_str = (
            f"verified (v{staged['version']})"
            if staged["verified"]
            else f"unverified ({staged['error']})"
        )
        print(f"Staged companion: {staged['path']} [{status_str}]")
        source_note = _STAGED_SOURCE_NOTES.get(str(staged.get("source", "")))
        if source_note:
            print(f"Companion source: {source_note}")
        if staged.get("cdhash"):
            print(f"Code hash (cdhash): {staged['cdhash']}")
    else:
        print(f"Staged companion: not installed ({staged['path']})")
        other_locations = [path for path in staged.get("searched", []) if path != staged["path"]]
        if other_locations:
            print(f"  Also searched: {', '.join(other_locations)}")
        print(
            "  Launch the Local Operator desktop app so it stages the companion here, "
            "or set LOCAL_OPERATOR_COMPUTER_BIN to point at one directly."
        )

    host = snap.get("host")
    if host:
        print(
            f"Host record: pid={host['pid']} port={host['port']} "
            f"instance={host['instance_id']} proto={host['proto']}"
        )
    live = snap.get("live_status")
    if live:
        perms = live.get("permissions", {})
        print(
            "Permissions: "
            f"accessibility={perms.get('accessibility', 'unknown')}, "
            f"screen_recording={perms.get('screen_recording', 'unknown')}, "
            f"microphone={perms.get('microphone', 'unknown')}, "
            f"input={perms.get('input', 'unknown')}"
        )
        print(
            f"Capture tier: {live.get('capture_tier', 0)} · "
            f"Listening: {live.get('listening', False)} · "
            f"Active lease: {(live.get('active_lease') or {}).get('lease_id', 'none')}"
        )
    elif snap.get("live_error"):
        print(f"Live probe: {snap['live_error']}")
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    import asyncio

    from local_operator.computer_use.backend import (
        ComputerHostClient,
        ComputerHostUnreachable,
        discover_companion_path,
    )

    companion_path = Path(args.path) if getattr(args, "path", None) else discover_companion_path()

    async def _launch() -> Any:
        async with ComputerHostClient(staged_path=companion_path) as client:
            return await client.launch_verified_companion()

    try:
        state = asyncio.run(_launch())
    except ComputerHostUnreachable as exc:
        print(f"Failed to start Local Operator Computer: {exc}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        out = state.model_dump(mode="json")
        out.pop("session_key", None)
        _print_json({"ok": True, "host": out})
    else:
        print(
            f"Local Operator Computer started (pid={state.pid}, port={state.port}, "
            f"instance={state.instance_id})."
        )
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    from local_operator.computer_use import state as state_store
    from local_operator.computer_use.backend import (
        find_companion_pids_for_root,
        is_companion_process,
        stop_companion_pids,
    )

    record = state_store.read()
    had_record = record is not None
    record_pid_verified = False
    target_pids: list[int] = []
    # Verify record.pid is actually a LocalOperatorComputer process before
    # signaling so a stale/recycled host.json PID never kills an unrelated app.
    if (
        record is not None
        and state_store.pid_alive(record.pid)
        and is_companion_process(record.pid)
    ):
        record_pid_verified = True
        target_pids.append(record.pid)
    for orphan_pid in find_companion_pids_for_root():
        if orphan_pid not in target_pids:
            target_pids.append(orphan_pid)

    if not target_pids:
        state_store.remove()
        reason = "stale_record_cleared" if had_record else "not_running"
        if getattr(args, "json", False):
            _print_json(
                {
                    "ok": True,
                    "stopped": False,
                    "reason": reason,
                    "stopped_pids": [],
                }
            )
        else:
            if had_record:
                print("Local Operator Computer is not running (cleared stale host record).")
            else:
                print("Local Operator Computer is not running.")
        return 0

    stopped_pids, remaining_pids = stop_companion_pids(target_pids, timeout_s=5.0)
    all_stopped = not remaining_pids
    if all_stopped:
        state_store.remove()

    if getattr(args, "json", False):
        payload: dict[str, Any] = {
            "ok": all_stopped,
            "stopped": all_stopped,
            "stopped_pids": stopped_pids,
        }
        if record is not None and record_pid_verified:
            payload["pid"] = record.pid
        if remaining_pids:
            payload["remaining_pids"] = remaining_pids
        _print_json(payload)
    else:
        if remaining_pids:
            rem_str = ", ".join(str(p) for p in remaining_pids)
            print(f"Sent SIGTERM to pid(s) {rem_str}, but process(es) are still exiting.")
        else:
            pid_str = ", ".join(str(p) for p in stopped_pids)
            print(f"Stopped Local Operator Computer (pid={pid_str}).")
    return 0 if all_stopped else 1


def launch_permissions_wizard(companion_path: Path | None = None) -> tuple[bool, str]:
    """Verify and open the native companion permissions wizard.

    Returns ``(ok, message)`` so both ``lop computer permissions --wizard`` and
    ``lop permissions wizard`` share one deterministic return contract. The
    drag-to-Settings wizard is a macOS TCC affordance: the Linux/Windows
    companion has no wizard flag and would start a daemon instead, so those
    platforms refuse truthfully and point at the live permission status.
    """
    if sys.platform != "darwin":
        return (
            False,
            "The permissions wizard is macOS-only: this platform has no OS permission "
            "prompts to grant. Run 'lop computer permissions' for the live permission "
            "status and 'lop computer start' to launch the companion.",
        )
    from local_operator.computer_use.backend import (
        companion_executable_for,
        discover_companion_path,
        should_launch_via_macos_open,
        verify_staged_companion,
    )

    target = companion_path or discover_companion_path()
    probe = verify_staged_companion(target)
    if not probe.ok:
        return (False, f"Cannot open permissions wizard: {probe.error} ({target})")
    try:
        if should_launch_via_macos_open(target, root=None):
            subprocess.Popen(
                ["/usr/bin/open", "-n", "-a", str(target), "--args", "--permissions-wizard"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            exe = companion_executable_for(target)
            subprocess.Popen(
                [str(exe), "--permissions-wizard"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except OSError as exc:
        return (False, f"Failed to launch permissions wizard: {exc}")
    return (True, "Opened Local Operator Computer permissions wizard.")


def _cmd_permissions(args: argparse.Namespace) -> int:
    if getattr(args, "wizard", False):
        companion = Path(args.path) if getattr(args, "path", None) else None
        ok, message = launch_permissions_wizard(companion)
        if not ok:
            print(message, file=sys.stderr)
            return 1
        print(message)
        return 0
    snap = _status_snapshot()
    live = snap.get("live_status") or {}
    perms = live.get("permissions") or {
        "accessibility": "unknown",
        "screen_recording": "unknown",
        "microphone": "unknown",
        "input": "unknown",
    }
    payload = {
        "liveness": snap["liveness"],
        "staged": snap["staged"],
        "permissions": perms,
    }
    if getattr(args, "json", False):
        _print_json(payload)
        return 0
    print(f"Local Operator Computer permissions (host={snap['liveness']}):")
    for key in ("accessibility", "screen_recording", "microphone", "input"):
        print(f"  {key}: {perms.get(key, 'unknown')}")
    return 0


def _cmd_observe(args: argparse.Namespace) -> int:
    import asyncio

    from pydantic import ValidationError

    from local_operator.computer_use.backend import (
        ComputerHostClient,
        ComputerHostError,
        ComputerHostUnreachable,
    )
    from local_operator.computer_use.policy import ComputerPolicyStore
    from local_operator.computer_use.protocol import Target
    from local_operator.computer_use.tool import format_ax_tree

    policy = ComputerPolicyStore()
    try:
        target = Target(app_id=args.app, window_id=getattr(args, "window", None))
    except ValidationError as exc:
        print(f"Invalid target: {exc}", file=sys.stderr)
        return 2
    decision = policy.evaluate_target(target, session_id="cli-observe")
    if not decision.allowed:
        print(f"Policy denied: {decision.reason}", file=sys.stderr)
        return 1

    async def _observe() -> Any:
        async with ComputerHostClient() as client:
            return await client.observe(
                target=target,
                mode=args.mode,
                session_id="cli-observe",
                base_observation_id=getattr(args, "base_observation_id", None),
                max_depth=getattr(args, "max_depth", None),
                line_budget=getattr(args, "line_budget", None),
            )

    try:
        obs = asyncio.run(_observe())
    except (ComputerHostUnreachable, ComputerHostError) as exc:
        print(f"Observe failed: {exc}", file=sys.stderr)
        return 1

    obs_app = obs.target.app_id if obs.target is not None else target.app_id
    post_decision = policy.evaluate_target(
        obs_app,
        session_id="cli-observe",
        window_title=obs.window_title,
    )
    if not post_decision.allowed:
        print(f"Policy denied: {post_decision.reason}", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        out = obs.model_dump(mode="json")
        if isinstance(out.get("frame"), dict):
            out["frame"].pop("data_b64", None)
        _print_json(out)
    else:
        print(f"Observation {obs.observation_id} ({obs_app}, mode={obs.mode})")
        if obs.tree is not None:
            print(format_ax_tree(obs.tree, max_lines=getattr(args, "line_budget", None) or 120))
        if obs.frame is not None:
            mv = obs.frame.geometry.model_visible
            nat = obs.frame.geometry.native
            print(
                f"Frame {obs.frame.frame_id}: {mv.width}x{mv.height} "
                f"(native {nat.width}x{nat.height})"
            )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    import asyncio

    from pydantic import ValidationError

    from local_operator.computer_use.backend import (
        ComputerHostClient,
        ComputerHostError,
        ComputerHostUnreachable,
    )
    from local_operator.computer_use.policy import ComputerPolicyStore
    from local_operator.computer_use.protocol import Target, validate_action

    policy = ComputerPolicyStore()
    try:
        target = Target(app_id=args.app, window_id=getattr(args, "window", None))
    except ValidationError as exc:
        print(f"Invalid target: {exc}", file=sys.stderr)
        return 2
    decision = policy.evaluate_target(target, session_id="cli-run")
    if not decision.allowed:
        print(f"Policy denied: {decision.reason}", file=sys.stderr)
        return 1
    try:
        raw = json.loads(args.action)
        parsed = validate_action(raw)
    except Exception as exc:  # noqa: BLE001
        print(f"Invalid action JSON: {exc}", file=sys.stderr)
        return 2

    async def _act() -> Any:
        async with ComputerHostClient() as client:
            return await client.act(
                action=parsed,
                target=target,
                settle=args.settle,
                session_id="cli-run",
                lease_id=getattr(args, "lease_id", None),
            )

    try:
        receipt = asyncio.run(_act())
    except (ComputerHostUnreachable, ComputerHostError) as exc:
        print(f"Run failed: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        _print_json(receipt.model_dump(mode="json"))
    else:
        print(
            f"Action {receipt.action_kind}: ok={receipt.ok} ({receipt.elapsed_ms:.1f}ms) "
            f"{receipt.details or ''}".strip()
        )
    return 0 if receipt.ok else 1


def _cmd_blocklist(args: argparse.Namespace) -> int:
    from local_operator.computer_use.policy import (
        ComputerPolicyStore,
        PolicyError,
        normalize_app_id,
    )

    store = ComputerPolicyStore()
    action = getattr(args, "blocklist_action", None) or "list"
    if action == "list":
        try:
            blocked = store.list_blocked_apps()
        except PolicyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            _print_json({"blocked_apps": blocked, "count": len(blocked)})
        else:
            if not blocked:
                print(
                    "No apps on the Computer block list (all non-restricted apps allowed "
                    "once OS permissions are granted)."
                )
            for app_id in blocked:
                print(f"- {app_id}")
        return 0
    if action == "add":
        try:
            blocked = store.block_app(args.app_id, authority="operator_cli")
        except PolicyError as exc:
            print(f"Refused: {exc}", file=sys.stderr)
            return 2
        norm = normalize_app_id(args.app_id)
        if getattr(args, "json", False):
            _print_json(
                {"ok": True, "app_id": norm, "blocked_apps": blocked, "count": len(blocked)}
            )
        else:
            print(f"Blocked {norm}.")
        return 0
    if action == "remove":
        try:
            removed = store.unblock_app(args.app_id, authority="operator_cli")
            blocked = store.list_blocked_apps()
        except PolicyError as exc:
            print(f"Refused: {exc}", file=sys.stderr)
            return 2
        norm = normalize_app_id(args.app_id)
        if getattr(args, "json", False):
            _print_json(
                {
                    "ok": True,
                    "app_id": norm,
                    "removed": removed,
                    "blocked_apps": blocked,
                    "count": len(blocked),
                }
            )
        else:
            if removed:
                print(f"Removed {norm} from the Computer block list.")
            else:
                print(f"{norm} was not on the Computer block list.")
        return 0
    return 2


def register(subparsers: "argparse._SubParsersAction[Any]", help_locale: str | None = None) -> None:
    """Register ``lop computer`` subcommands on the top-level CLI parser."""
    del help_locale
    parser = subparsers.add_parser(
        "computer",
        help="Inspect and control the Local Operator Computer native companion",
    )
    actions = parser.add_subparsers(dest="computer_command")

    p_status = actions.add_parser("status", help="Show companion status (read-only)")
    p_status.add_argument("--json", action="store_true", help="Emit JSON output")

    p_start = actions.add_parser("start", help="Verify and launch the staged companion")
    p_start.add_argument("--path", default=None, help="Override staged companion path")
    p_start.add_argument("--json", action="store_true", help="Emit JSON output")

    p_stop = actions.add_parser("stop", help="Stop the running companion process")
    p_stop.add_argument("--json", action="store_true", help="Emit JSON output")

    p_perms = actions.add_parser(
        "permissions", help="Show companion permissions or launch drag-to-Settings wizard"
    )
    p_perms.add_argument("--wizard", action="store_true", help="Open native permissions wizard")
    p_perms.add_argument("--path", default=None, help="Override staged companion path")
    p_perms.add_argument("--json", action="store_true", help="Emit JSON output")

    p_obs = actions.add_parser("observe", help="Observe a target application")
    p_obs.add_argument("--app", required=True, help="Target app bundle/process id")
    p_obs.add_argument("--window", default=None, help="Optional window id")
    p_obs.add_argument(
        "--mode",
        default="ax",
        choices=("ax", "ax_diff", "window_screenshot", "screenshot"),
        help="Observation mode (default: ax)",
    )
    p_obs.add_argument("--base-observation-id", default=None)
    p_obs.add_argument("--max-depth", type=int, default=None)
    p_obs.add_argument("--line-budget", type=int, default=None)
    p_obs.add_argument("--json", action="store_true", help="Emit JSON output")

    p_run = actions.add_parser("run", help="Execute one validated action on a target app")
    p_run.add_argument("--app", required=True, help="Target app bundle/process id")
    p_run.add_argument("--window", default=None, help="Optional window id")
    p_run.add_argument("--action", required=True, help="Action JSON object")
    p_run.add_argument("--lease-id", default=None, help="Active lease id")
    p_run.add_argument(
        "--settle",
        default="change",
        choices=("none", "change", "idle"),
        help="Settle mode",
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON output")

    p_bl = actions.add_parser(
        "blocklist", help="Manage the user-configured Computer app block list"
    )
    bl_sub = p_bl.add_subparsers(dest="blocklist_action")
    p_bll = bl_sub.add_parser("list", help="List blocked applications")
    p_bll.add_argument("--json", action="store_true")
    p_bla = bl_sub.add_parser("add", help="Block an application from Computer access")
    p_bla.add_argument("app_id", help="Application bundle/process id")
    p_bla.add_argument("--json", action="store_true")
    p_blr = bl_sub.add_parser("remove", help="Remove an application from the block list")
    p_blr.add_argument("app_id", help="Application bundle/process id")
    p_blr.add_argument("--json", action="store_true")


def main(args: argparse.Namespace) -> int:
    """Dispatch ``lop computer <subcommand>``."""
    sub = getattr(args, "computer_command", None) or "status"
    if sub == "status":
        return _cmd_status(args)
    if sub == "start":
        return _cmd_start(args)
    if sub == "stop":
        return _cmd_stop(args)
    if sub == "permissions":
        return _cmd_permissions(args)
    if sub == "observe":
        return _cmd_observe(args)
    if sub == "run":
        return _cmd_run(args)
    if sub == "blocklist":
        return _cmd_blocklist(args)
    print(f"Unknown computer subcommand: {sub}", file=sys.stderr)
    return 2


__all__ = ["launch_permissions_wizard", "main", "register"]
