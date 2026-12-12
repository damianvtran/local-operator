"""Build an offline AWS overlay for a fresh OSWorld-V2 controller image."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

# xlang-ai/OSWorld-V2 3d778a3c9a34a079316f70df023b166700445792
MANAGER_SHA256 = "c648de6dd0756c649e88313ac6b77632e5873bb60a9f93552295a5b08e920a35"
PROVIDER_SHA256 = "d14591834beb94edd10426fa2f2bacf99c9c704834878e137e1e5d8de7d1a9f3"
GUARD = Path(__file__).resolve().parents[1] / "src/lop_osworld_v2_adapter/fleet.py"


def stage(source: Path, output: Path) -> None:
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANAGER_SHA256:
        raise ValueError("unsupported OSWorld AWS manager SHA-256; review the new allocator first")
    provider = source.with_name("provider.py").read_bytes()
    if hashlib.sha256(provider).hexdigest() != PROVIDER_SHA256:
        raise ValueError("unsupported OSWorld AWS provider SHA-256; review the replacement path")
    text = _guard_manager(raw.decode("utf-8"))
    code = _guard_replacement(provider.decode("utf-8"))
    compile(text, "manager.py", "exec")
    compile(code, "provider.py", "exec")
    guard = GUARD.read_bytes()
    compile(guard, "_lop_fleet.py", "exec")
    # Write the dependency first. Never replace an existing file or directory.
    output.mkdir()
    (output / "_lop_fleet.py").write_bytes(guard)
    (output / "provider.py").write_text(code, encoding="utf-8")
    (output / "manager.py").write_text(text, encoding="utf-8")


def _guard_manager(text: str) -> str:
    send = text.index("        response = ec2_client.run_instances(**run_instances_params)")
    schedule = text.index("        # Create TTL schedule", send)
    wait = text.index("        waiter = ec2_client.get_waiter", schedule)
    # Call the same scheduler without the warning-only catch, so errors flow
    # to the original outer cleanup before the guest is handed to the caller.
    return (
        text[:send]
        + "        from desktop_env.providers.aws._lop_fleet import native_launch\n"
        + "        native_launch(run_instances_params, ttl_seconds, ttl_enabled, "
        + "AWS_SCHEDULER_ROLE_ARN)\n"
        + text[send:schedule]
        + "        schedule_instance_termination(region, instance_id, ttl_seconds, "
        + "AWS_SCHEDULER_ROLE_ARN, logger)\n"
        + text[wait:]
    )


def _guard_replacement(text: str) -> str:
    # DesktopEnv.reset may legitimately retry setup. Move the intact old-guest
    # teardown AFTER preflight and reservation; move scheduling BEFORE readiness.
    terminate = text.index("            # Step 2: Terminate the old instance")
    build = text.index("            # Step 3: Launch a new instance", terminate)
    send = text.index("            new_instance = ec2_client.run_instances(", build)
    wait = text.index('            logger.info(f"Waiting for instance', send)
    schedule = text.index("            # Schedule cloud-side termination", wait)
    details = text.index("            try:\n                instance_details =", schedule)
    return (
        text[:terminate]
        + text[build:send]
        + "            from desktop_env.providers.aws._lop_fleet import native_launch\n"
        + "            native_launch(run_instances_params, ttl_seconds, enable_ttl, "
        + "AWS_SCHEDULER_ROLE_ARN, parent=(path_to_vm, instance))\n"
        + text[terminate:build]
        + text[send:wait]
        + "            schedule_instance_termination(self.region, new_instance_id, ttl_seconds, "
        + "AWS_SCHEDULER_ROLE_ARN, logger)\n"
        + text[wait:schedule]
        + text[details:]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manager", type=Path)
    parser.add_argument("new_directory", type=Path)
    args = parser.parse_args()
    stage(args.manager, args.new_directory)
