"""Branded, narrow Linux polkit elevation for operator-anchor installs.

WHY THIS EXISTS. `run_elevated` used to run `[pkexec, "sh", "-c", <shell line>]`, so
polkit showed a generic `sh` authentication dialog and `exec.path` pointed at `sh`.
Polkit's own policy DTD matches `org.freedesktop.policykit.exec.path` by exact
executable path, so giving Local Operator a fixed root-owned helper script plus a
policy bound to THAT helper gives the OS prompt Local Operator's icon and name.

SECURITY INVARIANTS (never weakened for branding):
- The helper accepts ONLY five positional arguments (`staging`, `target`,
  `digest_hex`, `group`, `expected_old_or_dash`) — never a shell command string.
  Every value arrives via `"$1".."$5"`, never interpolated into script text.
- All argument validation runs BEFORE any `install` command: exact arg count,
  non-empty non-dash-leading paths, exact 64 lowercase hex digest (matching
  `trust._POSIX_INSTALL_SCRIPT`'s lowercase `sha256sum` comparison), group in
  `root|wheel`, and `expected_old` in `-` / `trust.EXPECT_ABSENT` / 64 lowercase hex.
- The privileged body is `trust._POSIX_INSTALL_SCRIPT` verbatim (root-owned target
  dir, copy-to-root-temp, sha256 check BEFORE atomic rename, CAS pin check), so the
  staging-swap and TOCTOU protections are identical to the unbranded path.
- Polkit policy keeps `<allow_any>`, `<allow_inactive>` and `<allow_active>` at
  `auth_admin` — NEVER `yes`. No action is granted without administrator auth.
- First-run bootstrap installs helper/policy/icon best-effort INSIDE ONE `pkexec`
  call (so the human sees ONE polkit prompt, not two), each branding write guarded
  by `{ ...; } || true` so a read-only `/usr/share` or `/usr/local` can never block
  the anchor install itself, and runs the original install script on positional args.
"""

from __future__ import annotations

import base64
import json
import shlex
from pathlib import Path
from xml.sax.saxutils import escape

from local_operator.operator import trust

HELPER_PATH = Path("/usr/local/libexec/local-operator/operator-admin")
POLICY_PATH = Path("/usr/share/polkit-1/actions/com.local-operator.operator.admin.policy")
ICON_DEST = Path("/usr/share/icons/hicolor/128x128/apps/local-operator.png")
# Release slim wheels strip `mobile/web/src` once `dist/` exists, which silently dropped
# the polkit icon on PyPI installs while policy XML still named `local-operator`.
# `mobile/static/*` ships in `[tool.setuptools.package-data]` and is exempt from slimming;
# keep this PNG byte-identical to `mobile/web/src/assets/brand-icon.png` (tested).
ICON_SOURCE = Path(__file__).resolve().parent.parent / "mobile" / "static" / "brand-icon.png"

ACTION_ID = "com.local-operator.operator.admin"
EXEC_PATH_KEY = "org.freedesktop.policykit.exec.path"
EXEC_ALLOW_GUI_KEY = "org.freedesktop.policykit.exec.allow_gui"

_DESC_KEY = "operator.pairing.prompt.polkit_policy_description"
_MSG_KEY = "operator.pairing.prompt.polkit_policy_message"
_DESC_EN_FALLBACK = "Manage Local Operator operator security settings on this computer"
_MSG_EN_FALLBACK = (
    "Local Operator needs administrator authorization to install or update its "
    "root-owned operator anchor. This proves a person is at this computer."
)

_DOCTYPE = (
    '<!DOCTYPE policyconfig PUBLIC "-//freedesktop//DTD PolicyKit Policy Configuration 1.0//EN" '
    '"http://www.freedesktop.org/standards/PolicyKit/1.0/policyconfig.dtd">'
)


def _pairing_strings(locale: str) -> tuple[str, str]:
    """`(description, message)` for `locale` from its catalogue, falling back to EN."""
    desc = _DESC_EN_FALLBACK
    msg = _MSG_EN_FALLBACK
    try:
        from local_operator.i18n.catalogues import catalogue_bytes

        data = json.loads(catalogue_bytes(locale, "operator.pairing").decode("utf-8"))
        if isinstance(data, dict):
            d_val = data.get(_DESC_KEY)
            m_val = data.get(_MSG_KEY)
            if isinstance(d_val, str) and d_val.strip():
                desc = d_val
            if isinstance(m_val, str) and m_val.strip():
                msg = m_val
    except Exception:
        pass
    return desc, msg


def build_policy_xml() -> str:
    """Well-formed polkit `.policy` XML for `com.local-operator.operator.admin`.

    English `<description>`/`<message>` plus `xml:lang` variants for every non-en
    locale in `shipped_locales()` (locale catalogue value when present, EN fallback
    otherwise — so translated keys light up automatically once shipped). ALL text
    is XML-escaped with `xml.sax.saxutils.escape`. `exec.path` points at `HELPER_PATH`
    (read at call time so tests overriding the module constant see it reflected).
    """
    from local_operator.i18n.resolve import shipped_locales

    desc_en, msg_en = _pairing_strings("en")
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        _DOCTYPE,
        "<policyconfig>",
        f'  <action id="{escape(ACTION_ID)}">',
        f"    <description>{escape(desc_en)}</description>",
        f"    <message>{escape(msg_en)}</message>",
    ]
    for locale in shipped_locales():
        if locale == "en":
            continue
        loc_desc, loc_msg = _pairing_strings(locale)
        lang = escape(str(locale))
        lines.append(f'    <description xml:lang="{lang}">{escape(loc_desc)}</description>')
        lines.append(f'    <message xml:lang="{lang}">{escape(loc_msg)}</message>')
    lines.extend(
        [
            "    <icon_name>local-operator</icon_name>",
            "    <defaults>",
            "      <allow_any>auth_admin</allow_any>",
            "      <allow_inactive>auth_admin</allow_inactive>",
            "      <allow_active>auth_admin</allow_active>",
            "    </defaults>",
            f'    <annotate key="{EXEC_PATH_KEY}">{escape(str(HELPER_PATH))}</annotate>',
            f'    <annotate key="{EXEC_ALLOW_GUI_KEY}">true</annotate>',
            "  </action>",
            "</policyconfig>",
            "",
        ]
    )
    return "\n".join(lines)


def build_helper_script() -> str:
    """The `#!/bin/sh` helper installed at `HELPER_PATH` and run via `pkexec`.

    Validates five positional arguments strictly, exits 2 BEFORE any `install`
    on any bad input, then executes `trust._POSIX_INSTALL_SCRIPT` with `$1..$5`
    bound to the validated values (`-` mapped to the empty no-pin argument).
    """
    install_body = trust._POSIX_INSTALL_SCRIPT.replace("{hash}", "sha256sum")
    lines = [
        "#!/bin/sh",
        "set -eu",
        "# Fixed 5-arg contract: <staging> <target> <digest_hex> <group> <expected_old_or_dash>.",
        'if [ "$#" -ne 5 ]; then',
        "  exit 2",
        "fi",
        'case "$1" in ""|-*) exit 2 ;; esac',
        'case "$2" in ""|-*) exit 2 ;; esac',
        'if [ "${#3}" -ne 64 ]; then exit 2; fi',
        'case "$3" in *[!0-9a-f]*|"") exit 2 ;; esac',
        'case "$4" in root|wheel) ;; *) exit 2 ;; esac',
        'old=""',
        'if [ "$5" != "-" ]; then',
        f'  if [ "$5" != "{trust.EXPECT_ABSENT}" ]; then',
        '    if [ "${#5}" -ne 64 ]; then exit 2; fi',
        '    case "$5" in *[!0-9a-f]*) exit 2 ;; esac',
        "  fi",
        '  old="$5"',
        "fi",
        "# Bind positional parameters exactly as trust._POSIX_INSTALL_SCRIPT expects.",
        'set -- "$1" "$2" "$3" "$4" "$old"',
        "# Root-owned target directory (same flags as trust.install_commands row 0).",
        'target_dir="$(dirname "$2")"',
        'install -d -m 0755 -o root -g "$4" "$target_dir"',
        install_body,
        "",
    ]
    return "\n".join(lines)


def branding_installed() -> bool:
    """Whether a regular non-symlink helper and a policy file are both in place."""
    return HELPER_PATH.is_file() and not HELPER_PATH.is_symlink() and POLICY_PATH.is_file()


def _bootstrap_branding_block(payload_b64: str, dest: Path, mode: str, label: str) -> list[str]:
    """Shell lines best-effort installing one root-owned file from inline base64.

    Every step that writes to a system directory sits inside `{ ...; } || true` so
    a read-only `/usr/share` or `/usr/local` NEVER fails the anchor install that
    follows. Temp files live in `/tmp` with `umask 077` and are removed right away.
    """
    q_dest = shlex.quote(str(dest))
    q_parent = shlex.quote(str(dest.parent))
    q_label = shlex.quote(label)
    return [
        f"# Install {label} branding payload best-effort.",
        'tmp_brand="$(mktemp /tmp/lop-polkit-brand.XXXXXX 2>/dev/null)" || tmp_brand=""',
        'if [ -n "$tmp_brand" ]; then',
        f"  {{ printf '%s' '{payload_b64}' | base64 -d > \"$tmp_brand\" "
        f"&& install -d -m 0755 -o root -g root {q_parent} "
        f'&& install -m {mode} -o root -g root "$tmp_brand" {q_dest}; }} || true',
        '  rm -f "$tmp_brand"',
        "fi",
        f"# End {label} branding block ({q_label}).",
    ]


def build_bootstrap_script() -> str:
    """One-shot `sh -c` body for first-run pkexec: brand best-effort, then install anchor.

    Runs under `sh -c <script> lop-anchor-install <staging> <target> <digest> <group>
    [<expected_old>]`, so positional `$1..$5` are the anchor install's own arguments
    and reach `_POSIX_INSTALL_SCRIPT` untouched (never interpolated into script text).
    """
    helper_b64 = base64.b64encode(build_helper_script().encode("utf-8")).decode("ascii")
    policy_b64 = base64.b64encode(build_policy_xml().encode("utf-8")).decode("ascii")
    lines = [
        "umask 077",
    ]
    lines.extend(_bootstrap_branding_block(helper_b64, HELPER_PATH, "0755", "helper"))
    lines.extend(_bootstrap_branding_block(policy_b64, POLICY_PATH, "0644", "policy"))
    try:
        icon_bytes = ICON_SOURCE.read_bytes()
    except OSError:
        icon_bytes = b""
    if icon_bytes:
        icon_b64 = base64.b64encode(icon_bytes).decode("ascii")
        lines.extend(_bootstrap_branding_block(icon_b64, ICON_DEST, "0644", "icon"))
    install_body = trust._POSIX_INSTALL_SCRIPT.replace("{hash}", "sha256sum")
    lines.append(
        "# Create root-owned target directory (install_commands row 0), then install anchor."
    )
    lines.append('target_dir="$(dirname "$2")"')
    lines.append('install -d -m 0755 -o root -g "$4" "$target_dir"')
    lines.append("# Run the unchanged verified install logic on positional arguments.")
    lines.append(install_body)
    return "\n".join(lines) + "\n"


def _without_sudo_rows(command: list[list[str]]) -> list[list[str]]:
    return [list(argv[1:]) if argv and argv[0] == "sudo" else list(argv) for argv in command]


def parse_install_command(command: list[list[str]]) -> tuple[str, str, str, str, str] | None:
    """Extract `(staging, target, digest_hex, group, expected_old)` iff `command` is
    the exact two-row shape `trust.install_commands` produces on POSIX; else `None`.

    Matching strictly on BOTH rows (including the verbatim install script, target
    parent in row 0 and matching `group`) ensures arbitrary shell strings never get
    re-routed into the fixed 5-argument helper.
    """
    rows = _without_sudo_rows(command)
    if len(rows) != 2:
        return None
    r0, r1 = rows[0], rows[1]
    if len(r1) not in (8, 9) or r1[:2] != ["sh", "-c"] or r1[3] != "lop-anchor-install":
        return None
    script_linux = trust._POSIX_INSTALL_SCRIPT.replace("{hash}", "sha256sum")
    script_darwin = trust._POSIX_INSTALL_SCRIPT.replace("{hash}", "shasum -a 256")
    if r1[2] not in (script_linux, script_darwin):
        return None
    staging, target, digest_hex, group = r1[4], r1[5], r1[6], r1[7]
    expected_old = r1[8] if len(r1) == 9 else ""
    if not staging or not target or group not in ("root", "wheel"):
        return None
    if target.startswith("-") or staging.startswith("-"):
        return None
    expected_r0 = [
        "install",
        "-d",
        "-m",
        "0755",
        "-o",
        "root",
        "-g",
        group,
        str(Path(target).parent),
    ]
    if r0 != expected_r0:
        return None
    return staging, target, digest_hex, group, expected_old


def pkexec_install_argv(pkexec: str, command: list[list[str]]) -> list[str] | None:
    """Branded or first-run bootstrap `pkexec` argv for an anchor install, or `None`
    to fall back to `run_elevated`'s unchanged generic `pkexec sh -c` invocation."""
    parsed = parse_install_command(command)
    if parsed is None:
        return None
    staging, target, digest_hex, group, expected_old = parsed
    if branding_installed():
        return [
            pkexec,
            str(HELPER_PATH),
            staging,
            target,
            digest_hex,
            group,
            expected_old if expected_old else "-",
        ]
    bootstrap = build_bootstrap_script()
    return [
        pkexec,
        "sh",
        "-c",
        bootstrap,
        "lop-anchor-install",
        staging,
        target,
        digest_hex,
        group,
        *([expected_old] if expected_old else []),
    ]
