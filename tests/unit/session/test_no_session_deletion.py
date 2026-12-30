"""No code outside ``session/cleanup.py`` may remove, rename or replace a
session directory — enforced over the source tree, by AST, naming file:line.

WHY THIS TEST EXISTS. An automatic "unused session" reaper (#576) and an
exit-path ``rmdir`` (#622) both shipped as "safe" and both fired on the
operator's real store; every surviving session directory afterwards had a
birth time hours after its transcript's first row, so directories were also
being recreated — a rename or replace of a session directory is a deletion
of the original by another name. Reading the module docstring that promised
"nothing is ever deleted" did not stop either. A test that fails the build
on the *shape* of the code does.

HOW IT WORKS. Every ``.py`` under ``local_operator/`` is parsed and each call
named in :data:`_NAMES` is checked against :data:`_ALLOWED`, an explicit
allow-list keyed by ``relative/path.py::function::call-label`` — the
FUNCTION and the SPECIFIC CALL SHAPE in it (``os.replace``, ``<path>.unlink``,
``shutil.rmtree``…) — carrying the reason that call cannot reach a session
directory. Keyed by call, not by function, because an excused function is
otherwise a blind surface: review round 2 (R2-1) dropped ``shutil.rmtree``
into an allow-listed ``wakes/store.py::remove_entry`` and the function-keyed
list waved it through. Anything not in the list fails with its
``file:line``. Adding a call site therefore means adding a row HERE with a
reason a reviewer can check — the point is not that the list is short, it
is that every entry was argued for.

BIASED TOWARD FALSE POSITIVES, on purpose. Import aliases are resolved
(``from shutil import rmtree``, ``import shutil as sh``), a call on ANY
receiver counts (``target.rmdir()``, ``Path(...).unlink()``, ``self.path.
rename(x)``), and ``unlink``/``remove`` are in the set because a transcript is
a file. The only exclusions are shapes that are provably not the filesystem:
``.replace(a, b)`` with two positionals is ``str.replace``; ``.remove(x)`` on a
literal container. A ``widget.remove()`` or ``listeners.remove(cb)`` therefore
lands in the allow-list with a one-word reason — that cost is the point, and
review round 1 measured what the cheaper guard missed (R1-2: 5 of 8 mutants).
Two tests at the bottom pin the mutants and the exclusions.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "local_operator"

#: The one module permitted to ``rmtree`` a session directory.
CLEANUP_MODULE = "local_operator/session/cleanup.py"

#: Call names that remove or displace something on disk. ``rmtree``/``rmdir``/
#: ``removedirs`` take directories; ``rename``/``replace``/``renames``/``move``
#: displace either (a moved session directory is a deletion of the original
#: by another name); ``unlink``/``remove`` take files, and a transcript is a
#: file — deleting it empties a session as surely as removing the directory.
_NAMES = frozenset(
    {"rmtree", "rmdir", "removedirs", "rename", "renames", "replace", "move", "unlink", "remove"}
)

#: Modules whose functions of those names hit the filesystem.
_FS_MODULES = frozenset({"os", "shutil", "pathlib"})

#: ``(path::function, call-label, reason[, count])`` — why this call can never
#: touch a directory under ``sessions/``. ``<module>`` is module scope. Keep
#: the reasons honest: a reviewer reading a new row should be able to open
#: the line and agree.
#:
#: ``count`` (default 1) is how many calls of that shape the function holds.
#: A label is a shape, not a site, so without the count a SECOND
#: ``<path>.replace`` added to an excused function matched the existing row
#: silently (review round 3, R3-3). Now the live count must EQUAL the
#: declared one: a new same-shape call fails until a reviewer bumps the
#: count with a reason, and a removed one fails as stale.
_ALLOWED_ROWS: tuple[tuple[str | int, ...], ...] = (
    (
        "local_operator/remote_compute/runner.py::write_runner_config",
        "os.replace",
        "Atomically publishes config.yml in runner config_dir (config/local-operator, never "
        "under sessions/) from this call's mkstemp .config-*.tmp regular file; os.replace "
        "refuses a directory target and never touches session directories or transcripts.",
    ),
    (
        "local_operator/remote_compute/runner.py::write_runner_config",
        "os.unlink",
        "Removes only the O_EXCL mkstemp .config-*.tmp regular file this call created inside "
        "runner config_dir on atomic-replace failure; os.unlink rejects directories.",
    ),
    (
        "local_operator/session/search_store_index.py::_unlink_sidecar_files",
        "<path>.unlink",
        "Unlinks only the derived FTS cache DB cache/chat-search/store-index-v1.sqlite3 "
        "or its -wal/-shm sibling after lstat proved a single-link regular file directly "
        "inside <config_dir>/cache/chat-search; symlinks and session paths are refused.",
    ),
    # -- P3 sealed snapshots: ONE nonce directory INSIDE a session ------------
    # ``sessions/<id>/mentioned-file-versions/<nonce>/`` is a byte copy this op's
    # own establishment wrote (PR #4563 R1-2/S1-3: otherwise one full copy per
    # stat, never reclaimed). It sits in the protected tree, so the argument is
    # the shape, not the location: the nonce must be 32 hex and equal the leaf
    # name, the parent must be named ``mentioned-file-versions``, the parent is
    # opened no-follow from the anchor, the leaf is lstat'ed (a link or non-dir
    # refuses) and, when a seal exists, must match its recorded (dev, ino);
    # otherwise (a failed establishment) the leaf is the exact nonce directory
    # that call minted with ``secrets.token_hex`` and created itself; the unlinks are of
    # that directory's plain entries via its own fd (a subdirectory refuses the
    # whole removal), and the rmdir is non-recursive. It can never name a
    # session directory or anything above the nonce.
    (
        "local_operator/network/mentioned_file_serve.py::_remove_version_directory",
        "os.unlink",
        "Unlinks only plain entries (snapshot, seal.json) of one "
        "mentioned-file-versions/<nonce>/ directory, by dir_fd; identity-checked when "
        "a seal exists, else the exact nonce dir its failed establishment created; "
        "never a directory",
    ),
    (
        "local_operator/network/mentioned_file_serve.py::_remove_version_directory",
        "os.rmdir",
        "Non-recursive rmdir of one mentioned-file-versions/<nonce>/ directory this op "
        "created, by dir_fd; identity-checked when a seal exists, else the exact nonce "
        "dir its failed establishment created; never a session directory",
    ),
    (
        "local_operator/network/file_release_coordinator.py::FileReleaseCoordinator._write",
        "os.replace",
        "Only state.json/initialized.json in the no-follow owner-domain directory: supplied "
        "dir-fd must match a fresh validated domain open; source is its O_EXCL regular "
        "single-link UUID stage, destination metadata rejects directories/symlinks. No session "
        "path accepted; regular-file rename also refuses a raced directory destination.",
    ),
    (
        "local_operator/network/file_release_coordinator.py::FileReleaseCoordinator._write",
        "os.unlink",
        "Only this call's UUID .state.json/.initialized.json stage basename relative to "
        "the freshly identity-checked owner-domain dir-fd, after successful O_EXCL creation; "
        "never accepts a session path, and unlink refuses even a substituted directory.",
    ),
    (
        "local_operator/remote_files/cache.py::evict",
        "os.unlink",
        "Removes only 32-hex digest blobs/sidecars relative to a held cache/remote-files "
        "directory fd, opened no-follow from the config root; never sessions or attachments.",
    ),
    # -- Tiered attachment lifecycle & project attachment optimization --------
    # Every path below is verified non-symlink S_ISREG and containment-checked
    # strictly inside ``<config_dir>/attachments/``, ``<config_dir>/projects/attachments/``,
    # or the fixed config-root ``.attachment-gc-state.json`` sidecar; none can
    # ever target a directory or anything under ``sessions/``.
    (
        "local_operator/session/attachment_gc.py::_unlink_regular_within",
        "<path>.unlink",
        "Unlinks only an lstat-verified S_ISREG non-symlink file strictly inside "
        "allowed_root (<config_dir>/attachments/ or its O_EXCL state temp file); "
        "never touches directories or sessions/.",
    ),
    (
        "local_operator/session/attachment_gc.py::_write_gc_state",
        "os.replace",
        "Atomically replaces only the fixed config-root .attachment-gc-state.json "
        "regular FILE from its O_EXCL sibling temp; os.replace rejects directories "
        "and never touches sessions/.",
    ),
    (
        "local_operator/session/attachment_gc.py::_atomic_publish_blob",
        "os.replace",
        "Atomically swaps O_EXCL sibling .tmp regular files onto existing <digest>.bin "
        "and <digest>.json files strictly inside <config_dir>/attachments/; never "
        "touches directories or sessions/.",
        2,
    ),
    (
        "local_operator/session/attachment_gc.py::_atomic_stamp_skip_tier1",
        "os.replace",
        "Atomically replaces only an existing <digest>.json regular sidecar inside "
        "<config_dir>/attachments/ from its O_EXCL sibling temp; never touches "
        "directories or sessions/.",
    ),
    (
        "local_operator/session/attachments.py::_atomic_write_bytes",
        "os.replace",
        "Atomically replaces a content-addressed <digest>.bin or <digest>.json "
        "regular file inside <config_dir>/attachments/ from its O_EXCL sibling temp; "
        "never touches directories or sessions/.",
    ),
    (
        "local_operator/session/attachments.py::_atomic_write_bytes",
        "<path>.unlink",
        "Cleans up only the O_EXCL sibling .tmp regular file it just created inside "
        "<config_dir>/attachments/ on write/replace failure; never touches directories "
        "or sessions/.",
    ),
    (
        "local_operator/projects.py::_unlink_project_attachment_regular",
        "<path>.unlink",
        "Unlinks only an lstat-verified S_ISREG non-symlink file proven under "
        "<config_dir>/projects/attachments/; never touches directories or sessions/.",
    ),
    (
        "local_operator/projects.py::_write_project_attachment_atomic",
        "os.replace",
        "Atomically replaces an O_EXCL sibling temp regular file onto a compressed "
        "project attachment (.webp/.zst) strictly under <config_dir>/projects/attachments/; "
        "never touches directories or sessions/.",
    ),
    (
        "local_operator/server/utils/remote_session_files.py::land",
        "<path>.unlink",
        "Removes only this call's fixed-prefix, random O_EXCL-created download temp FILE; "
        "creation failure never enters cleanup, and unlink rejects directories.",
    ),
    (
        "local_operator/network/credentials/github.py::use_default_repositories",
        "<path>.unlink",
        "Explicit owner opt-in removes only network/github-designation-delivered.json, "
        "the fixed device-local clear marker, never a session member; unlink refuses directories.",
    ),
    (
        "local_operator/network/credentials/client.py::MeshCredentialClient._bridge_ancestor_hold",
        "<path>.replace",
        "dataclasses.replace copies an in-memory held-grant dataclass; "
        "no filesystem path is involved.",
    ),
    (
        "local_operator/team_bridge/connector/loop.py::_record_crossing_refresh_hint",
        "os.replace",
        "Atomically replaces the fixed regular file <config_dir>/team_bridge/crossing_hint.json "
        "from its sibling temp file under team_bridge/; never touches a session directory.",
    ),
    (
        "local_operator/definition_transaction.py::_durable_json",
        "os.replace",
        "Publishes the O_EXCL-created regular JSON temp file; "
        "os.replace rejects a directory target.",
    ),
    (
        "local_operator/definition_transaction.py::_durable_json",
        "<path>.unlink",
        "Removes only this call's O_EXCL temporary JSON file; unlink rejects directories.",
    ),
    (
        "local_operator/definition_transaction.py::atomic_edit",
        "<path>.unlink",
        "Rearms only a successfully read JSON journal FILE; read_text/unlink reject directories.",
    ),
    # One writer for a new backup and for the later update of one.
    (
        "local_operator/profile_scope.py::_write_backup",
        "os.replace",
        "Publishes only this call's mkstemp regular FILE; replace rejects directory targets.",
    ),
    (
        "local_operator/profile_scope.py::_write_backup",
        "<path>.unlink",
        "Cleans only this call's mkstemp FILE; unlink rejects directories.",
    ),
    # ``spawn_stamp`` reads the filesystem clock off a marker it creates with
    # ``tempfile.mkstemp`` (no ``dir``: the temp dir) and removes it at once;
    # the path is never caller-supplied and is always that regular FILE.
    (
        "local_operator/guardrails/interrupted_worktree_add.py::spawn_stamp",
        "os.unlink",
        "Unlinks only the .lop-spawn-stamp-* mkstemp FILE this call just created in the "
        "temp dir; unlink rejects directories.",
    ),
    # Guard's Windows ``os`` facade. It decides nothing about WHAT to remove: a
    # guard module that calls ``os.remove(x)`` is scanned at its own call site,
    # and this forwards the same call with the path spelled for Win32.
    (
        "local_operator/guardrails/hostpath.py::WindowsOS.remove",
        "<path>.remove",
        "Forwards os.remove for guard modules on Windows with the path respelled; the "
        "deciding call site is scanned itself, and remove rejects directories.",
    ),
    # Build output is the one `lop disk reclaim` category the module deletes
    # itself: no tool owns the removal of a `target`/`.next`/`build`/`dist`
    # tree, and the module docstring documents the single guarded remover that
    # does it. What keeps it away from sessions is ENFORCED, not assumed: a
    # candidate exists only inside an operator-named project root, only when that
    # root holds the shape's manifest, and a named root INSIDE the config dir is
    # refused at plan time and again at removal time
    # (`disk_pressure._in_config_dir`) — so no `sessions/` path can reach this
    # unlink/rmdir. The walk is symlink-aware and never descends a link.
    (
        "local_operator/disk_pressure.py::_remove_tree",
        "os.unlink",
        "Unlinks one file entry, or on Windows first a top-down junction entry, of an "
        "operator-named project's build-output tree; config-dir roots are refused at plan "
        "and removal time.",
        3,
    ),
    (
        "local_operator/disk_pressure.py::_remove_tree",
        "os.rmdir",
        "Removes one already-emptied directory of that same tree; config-dir roots "
        "are refused at plan and removal time.",
        2,
    ),
    # Browser network telemetry keeps its one sensitive artefact in the SESSION
    # SCRATCHPAD, as a mkstemp REGULAR FILE whose name it generated one line
    # earlier (`network-request-*.body`). Unlinking it removes that file and
    # nothing else: the path is never a session directory, never a transcript,
    # and never a caller-supplied name. Two sites, because a write that fails
    # after the file exists and a read that fails after some bodies were written
    # each have to leave no artefact behind (agent review round 1, R1-2).
    (
        "local_operator/tools/builtin.py::_write_network_body",
        "<path>.unlink",
        "Unlinks the mkstemp body file this call just created in the session scratchpad.",
    ),
    (
        "local_operator/tools/builtin.py::_browser_network",
        "<path>.unlink",
        "Rolls back only the network-request-*.body files the same read created.",
    ),
    # The session host's rendezvous and the engage's capture file (design-
    # surface-independence slice 2). ``_bind`` unlinks only the unix SOCKET FILE at
    # ``session_host.socket_path(root)`` -- a corpse a dead host left (after a
    # connect probe proved nobody answers) -- and ``serve`` unlinks that same path
    # on exit, by inode, only if it is still the socket this host bound. The path is
    # ``<root>/run/session-host/host.sock`` (or its short ``lop-session-host-*``
    # fallback under the temp dir): never under ``sessions/``, never a transcript.
    # ``_spawn_runtime_hosted`` unlinks only the ``lop-runtime-*.log`` capture
    # file its own ``mkstemp`` created a few lines earlier, on its two failure arms
    # (host unavailable / any other error), so a refused spawn leaves no tempfile.
    (
        "local_operator/session/runtime/host_service.py::_bind",
        "<path>.unlink",
        "Removes the stale host.sock a dead host left, after a connect probe found no listener.",
    ),
    (
        "local_operator/session/runtime/host_service.py::serve",
        "<path>.unlink",
        "Removes this host's own host.sock on exit, only if the inode is still the one it bound.",
    ),
    (
        "local_operator/session/runtime/launch.py::_spawn_runtime_hosted",
        "<path>.unlink",
        "Unlinks the mkstemp lop-runtime-*.log capture this call created, on its two failure arms.",
        2,
    ),
    (
        "local_operator/session/runtime/launch.py::_spawn_runtime_local",
        "<path>.unlink",
        "Unlinks only this call's mkstemp lop-runtime-*.log file on a refused local spawn, "
        "never a session directory or transcript.",
    ),
    (
        "local_operator/exec_mode.py::_spawn_background",
        "<path>.unlink",
        "Removes only this job's new exec-*.log file in the logs directory when no worker "
        "started; unlink refuses directories and the path never targets a transcript.",
    ),
    # THE LINK-PREVIEW ARTIFACT CACHE. Its root is ``<config_dir>/link_preview_artifacts``
    # (``store.STORE_DIRNAME``) and nothing else: ``PreviewStore`` is constructed
    # either by ``PreviewStore.from_config`` (which joins that fixed name to the
    # config root) or in tests on a ``tmp_path``, so neither receiver below can be a
    # directory under ``sessions/`` nor a transcript. Both are also FILE paths built
    # from a 32-hex scope-derived id, never a caller-supplied name, and the store
    # refuses anything that is not that pattern before a path exists at all.
    (
        "local_operator/team_bridge/link_preview/store.py::PreviewStore.put",
        "<path>.replace",
        (
            "Replaces the temp blob this call wrote (``.incoming-<id>``) with the "
            "cache blob under the config root's artifact dir; both are files named by "
            "a 32-hex id, never a session directory."
        ),
    ),
    (
        "local_operator/team_bridge/link_preview/store.py::PreviewStore.sweep",
        "<path>.unlink",
        (
            "Drops cache blobs from that same artifact dir, only names matching the "
            "artifact-id pattern; a stray file a human left there is skipped."
        ),
    ),
    # The bridge connector's registration file, on all three receivers the
    # cross-platform install added (the original entry covered macOS only). Each
    # path is FIXED by the platform helper, never caller-supplied: ``plist_path()``
    # is ``launchd.plist_path_for(LABEL)`` under ``Path.home()``,
    # ``systemd_unit_path(SYSTEMD_UNIT)`` is the fixed per-user unit name, and
    # ``task_record_path(config_dir)`` is ``<config_dir>/supervisor/<fixed
    # name>.xml``. None can be a session directory or a transcript; the unlink is
    # how an opt-out removes the user's own registration (D2a).
    (
        "local_operator/team_bridge/connector/install.py::_remove_launchd",
        "<path>.unlink",
        "Unlinks the LaunchAgent plist at the fixed per-user label path, never a session path.",
    ),
    (
        "local_operator/team_bridge/connector/install.py::_remove_systemd",
        "<path>.unlink",
        "Unlinks the fixed systemd --user unit file, never a session path.",
    ),
    (
        "local_operator/team_bridge/connector/install.py::_remove_task",
        "<path>.unlink",
        "Unlinks the task record under the config dir's supervisor/ dir, never a session path.",
    ),
    # The VPN supervisor's registration files and config-dir sidecars: every
    # path is FIXED by module constants under ``Path.home()`` (LaunchAgent /
    # systemd --user unit) or ``<config_dir>/vpn/`` (``profiles.json``,
    # ``state.json``, and mkstemp ``.profiles.*.tmp`` / ``.state.*.tmp`` files).
    # None can name a session directory or a transcript.
    (
        "local_operator/vpn/install.py::_remove_launchd",
        "<path>.unlink",
        "Unlinks the LaunchAgent plist at the fixed per-user label path, never a session path.",
    ),
    (
        "local_operator/vpn/install.py::_remove_systemd",
        "<path>.unlink",
        "Unlinks the fixed systemd --user unit file, never a session path.",
    ),
    (
        "local_operator/vpn/settings.py::save_profile_metadata",
        "os.replace",
        (
            "Atomic swap of a mkstemp .profiles.*.tmp FILE onto "
            "<config_dir>/vpn/profiles.json; never a session path."
        ),
    ),
    (
        "local_operator/vpn/settings.py::save_profile_metadata",
        "<path>.unlink",
        (
            "Cleans only this call's mkstemp .profiles.*.tmp FILE on error; "
            "unlink rejects directories."
        ),
    ),
    (
        "local_operator/vpn/state.py::StateStore.save",
        "os.replace",
        (
            "Atomic swap of a mkstemp .state.*.tmp FILE onto "
            "<config_dir>/vpn/state.json; never a session path."
        ),
    ),
    (
        "local_operator/vpn/state.py::StateStore.save",
        "<path>.unlink",
        "Cleans only this call's mkstemp .state.*.tmp FILE on error; unlink rejects directories.",
    ),
    # The receiver's wake-diagnostics counter: a config-dir sidecar published by
    # atomic replace. ``diagnostics_path()`` is ``<config_dir>/team_bridge/
    # wake_diagnostics.json`` and its temp sibling is that same FIXED name plus
    # ``.tmp`` — both are module constants under the config root's team_bridge/
    # directory, so neither can be a session directory or a transcript, and no
    # caller input (conversation id, message id, sender) reaches either path.
    # The file records a count per closed code, never per-session state
    # (QA round 2).
    (
        "local_operator/team_bridge/wake_diagnostics.py::record_woke_nobody",
        "os.replace",
        "Atomic swap of a fixed-name .tmp FILE onto the config dir's team_bridge/ counter",
    ),
    (
        "local_operator/team_bridge/wake_diagnostics.py::record_woke_nobody",
        "<path>.unlink",
        "Clears only that write's own .tmp FILE beside the counter; never a session path",
    ),
    # The excerpt memo's mirror. ``_path`` IS inside a session directory, but it is
    # always ``<session dir>/EXCERPT_MEMO_NAME`` (a fixed FILE name joined by
    # ``Session.__init__``), never the directory, a transcript or a caller-supplied
    # name: clearing the memo (standing refusal, compaction) removes only that file.
    (
        "local_operator/team_bridge/card_projection.py::ExcerptMemo.clear",
        "<path>.unlink",
        "Unlinks the fixed-name FILE sessions/<id>/bridge-excerpt-memo.json; never a directory",
    ),
    # The receiver's runtime record (which build is running): a config-dir
    # sidecar published by atomic replace, the same pattern as the counter above.
    # Every ``_write`` caller passes ``record_path(config_dir)`` =
    # ``<config_dir>/team_bridge/connector_runtime.json`` and publishes it through
    # ``atomic_files.atomic_write_text`` (its replace/cleanup rows are that
    # module's). No caller input reaches the path, so it cannot be a session
    # directory or a transcript.
    (
        "local_operator/team_bridge/connector/runtime_record.py::clear_own_record",
        "<path>.unlink",
        "Removes the fixed team_bridge/connector_runtime.json FILE on exit; never a session path",
    ),
    # The receiver's jam report and the stale-restart kick marker (PR #4174):
    # disposable config-dir sidecars beside the runtime record, same pattern.
    # ``JamTracker._path`` is ``jam_path(config_dir)`` =
    # ``<config_dir>/team_bridge/connector-jam.json``; ``_write_marker`` writes
    # ``marker_path(config_dir)`` = ``<config_dir>/team_bridge/connector-restart.json``.
    # Both publish through ``atomic_files.atomic_write_text``. Every literal
    # component is a module constant and no caller input reaches either path,
    # so none can be a session directory or a transcript.
    (
        "local_operator/team_bridge/connector/jam.py::JamTracker._clear",
        "<path>.unlink",
        "Removes the fixed team_bridge/connector-jam.json FILE on recovery; never a session path",
    ),
    # The reply guard's per-install digest key (#3377, review round 1 S-3) is
    # created atomically: random bytes go to a ``tempfile.mkstemp`` FILE in
    # ``<config_dir>/team_bridge/`` (prefix ``.reply_guard.key.``), published with
    # ``os.link`` onto ``reply_guard.key``, and the temp NAME is then unlinked
    # whether or not this process won the publish race. The unlinked path is only
    # ever the name mkstemp returned a few lines earlier — a regular file the call
    # itself created, beside the guard's own state — never a directory, never a
    # transcript, never under ``sessions/``, and never caller input.
    (
        "local_operator/team_bridge/reply_guard.py::_digest_key",
        "os.unlink",
        "Removes only the mkstemp temp FILE this call created in the config dir's team_bridge/",
    ),
    # Radient Guard's file-backed install key (``LOCAL_OPERATOR_GUARD_KEY_STORE=file``,
    # the fallback when no Keychain exists). Its only path is ``key_file(config_dir)``
    # = ``<config_dir>/guard/install.key`` -- the constant KEY_FILENAME under the
    # fixed ``guard`` component -- plus that name's per-writer temp sibling
    # ``install.key.<16 hex>.tmp``, created O_EXCL by the same ``store`` call. No
    # caller input names either path, ``guard/`` is not ``sessions/``, and both
    # targets are regular FILES: ``os.replace`` publishes the temp file onto the key
    # file (twice: stale-key replace and the no-hard-link fallback), the ``store``
    # unlink drops the temp NAME after the publish, and ``delete`` unlinks the key file.
    (
        "local_operator/guard/install_key.py::FileKeyStore.store",
        "os.replace",
        "Publishes its own O_EXCL temp FILE onto <config>/guard/install.key; never a session path",
        2,
    ),
    (
        "local_operator/guard/install_key.py::FileKeyStore.store",
        "<path>.unlink",
        "Removes only the install.key.<hex>.tmp FILE this call created in <config>/guard/",
    ),
    (
        "local_operator/guard/install_key.py::FileKeyStore.delete",
        "<path>.unlink",
        "Removes the fixed <config>/guard/install.key FILE; never a session path",
    ),
    # Dedicated credential-root cache, never a transcript path: path_for hashes
    # the opaque session id under account-affinity/<auth-db namespace>/*.json.
    # replace takes only a sibling mkstemp REGULAR FILE; cleanup unlinks only
    # that mkstemp file. Neither operation accepts a session directory/name.
    # -- the promotion index: a DEVICE-level store at the config root ---------
    # ``_atomic_write`` publishes the rotated index by renaming a sibling mkstemp
    # REGULAR FILE over ``<config>/role-provenance.jsonl``; the file name is a
    # module constant (PROVENANCE_FILENAME) built on the config ROOT, never on a
    # session id or a path under ``sessions/``. The unlink clears that same
    # mkstemp sibling when the write fails, so neither call can name a session
    # directory or a transcript.
    (
        "local_operator/role_provenance.py::_atomic_write",
        "os.replace",
        "Rotates the device-level index at the config root; both paths are sibling regular files.",
    ),
    (
        "local_operator/role_provenance.py::_atomic_write",
        "<path>.unlink",
        "Clears the failed sibling mkstemp regular file; never a session path.",
    ),
    # -- startup key inventory: a config-root sidecar ------------------------
    # ``_write_key_inventory`` publishes ``<config>/.config-keys.json`` (the
    # per-launch record of setting paths the shrink report compares against) by
    # renaming a sibling mkstemp REGULAR FILE over it, and clears that same temp
    # file when the write fails. Every path is a module constant on the CONFIG
    # ROOT: no session id and no caller input can reach it, and the file records
    # setting names, never conversation content.
    (
        "local_operator/config_migrations.py::_write_key_inventory",
        "os.replace",
        "Atomic swap of a sibling mkstemp FILE onto <config>/.config-keys.json; never a directory",
    ),
    (
        "local_operator/config_migrations.py::_write_key_inventory",
        "os.unlink",
        "Removes only the failed write's own mkstemp temp FILE beside the inventory sidecar",
    ),
    # -- deferred cold-open metadata: a DERIVED cache file, not session state --
    # ``write_cold_metadata`` publishes one session's replay-metadata record at
    # ``<config>/cache/cold_replay/<id>.json`` (through ``atomic_files``).
    # ``_record_absence`` publishes the absence-proof sidecar beside that record:
    # ``<config>/cache/cold_replay/<id>.absence.json``, named by
    # ``absence_proof_path`` (``with_name`` on the record path, so the same
    # directory), from a pid/thread-suffixed temp FILE in that directory. Its
    # only caller passes ``safe_metadata_path`` (config root + a _SESSION_STEM-
    # validated id), so neither side is ever a session directory.
    (
        "local_operator/session/replay_cache.py::_record_absence",
        "<path>.replace",
        "Atomic swap of a sibling pid/thread-temp FILE onto the derived absence-proof "
        "sidecar under <config>/cache/cold_replay; never a session path.",
    ),
    (
        "local_operator/providers/account_affinity.py::AccountAffinityStore._save",
        "os.replace",
        "Atomic local cache JSON only; credential-root namespace + hashed id, not sessions/ paths.",
    ),
    (
        "local_operator/providers/account_affinity.py::AccountAffinityStore._save",
        "os.unlink",
        "Only the failed sibling mkstemp regular file; never a session or transcript.",
    ),
    # The conversation's approvals.json sidecar. `replace` swaps a sibling
    # mkstemp TEMP FILE onto that file, and `unlink` removes only that temp file
    # after a failed write. The session directory is the CONTAINER (the target
    # is <session_dir>/approvals.json), so neither call can rename or remove a
    # directory, and no path here is ever a session directory itself.
    (
        "local_operator/session/approval_policy.py::write_override",
        "os.replace",
        "Atomic swap of a sibling mkstemp temp FILE onto <session>/approvals.json; "
        "never a directory",
    ),
    (
        "local_operator/session/approval_policy.py::write_override",
        "os.unlink",
        "Removes only the failed write's own mkstemp temp FILE beside approvals.json; "
        "never a directory",
    ),
    # The local team-identity binding journal. `directory` IS A SESSION
    # DIRECTORY (callers: move_team.inherit_fork_binding with the fork,
    # require_replica_reauthorization with the recovered replica,
    # bind_runtime_authority with the transcript's directory; fork.py passes
    # the new fork directory), so the argument is about the call SHAPE, not the
    # receiver's neighbourhood: the directory is only the CONTAINER. The temp
    # FILE is created by this same call with NamedTemporaryFile(dir=directory,
    # delete=False); `replace` moves it onto the single fixed basename
    # LOCAL_BINDING_NAME ("local-team-binding.json"), never onto the directory
    # or a transcript; `unlink` runs only on failure and only on that temp.
    (
        "local_operator/network/move_team.py::_write_local_binding",
        "<path>.replace",
        "Renames this call's own NamedTemporaryFile(dir=<session>) temp FILE onto the fixed "
        "<session>/local-team-binding.json; the session directory is the container, never "
        "the source or target, and a transcript name is never the destination",
        1,
    ),
    (
        "local_operator/network/move_team.py::_write_local_binding",
        "<path>.unlink",
        "On a failed write only, removes this call's own NamedTemporaryFile temp FILE "
        "(missing_ok); the receiver is set from temp.name and nothing else, so it can be "
        "neither the session directory nor a transcript",
        1,
    ),
    # -- permissions_cli: the team-signing opt-in record ----------------------
    (
        "local_operator/permissions_cli.py::_restore_optin",
        "<path>.unlink",
        # ``procname._optin_path()``: <passwd home>/.local-operator/
        # runtime-signing.json, a fixed file name under the passwd-derived
        # home, never a directory and never under sessions/.
        "Removes the team-signing opt-in file a failed `lop permissions setup` wrote",
    ),
    # -- procname: the branded interpreter image -----------------------------
    # Every path in this module is built from `sys.prefix` + "bin"/"lib" and a
    # fixed basename (the brand, or the interpreter's own LDLIBRARY name). None
    # of them is derived from a session id, a config dir, or any caller input,
    # so none can name a path under sessions/. `branded_link_path()` refuses
    # outright unless `sys.prefix != sys.base_prefix`, which further pins the
    # target to a venv this project owns.
    (
        "local_operator/procname.py::_plant_hardlink",
        "os.replace",
        "Atomic plant of <venv>/bin/'Local Operator'; both paths are venv-derived",
    ),
    (
        "local_operator/procname.py::_plant_hardlink",
        "os.unlink",
        # THREE calls, and each is the SAME ``tmp`` name (``.<brand>.<pid>.tmp``)
        # in the merged venv's ``bin/``: before the link (a leftover from this
        # pid), after ``os.replace`` (a same-inode replace is a documented no-op
        # and consumes nothing, so the temp would otherwise leak once per replant
        # — 609 leftovers across 16 generations measured on the reporting host),
        # and on the error path. Never ``link`` itself, and never a path derived
        # from a session id or a config dir.
        "Clears this pid's own .tmp link in <venv>/bin before, after and on error",
        3,
    ),
    (
        "local_operator/procname.py::_sweep_orphan_temps",
        "<path>.unlink",
        "Removes <venv>/bin/.'Local Operator'.<dead-pid>.tmp orphans only; glob is venv-scoped",
    ),
    (
        "local_operator/procname.py::_sweep_orphan_plants",
        "shutil.rmtree",
        # Every path this module writes is `<runtime root>/<build key>` or a
        # staging entry beside it, and `<venv>/bin|lib`. The key is the
        # interpreter's own (parent name, resolved path, size, mtime), the root
        # is passwd-home-derived, and the basenames are the brand — no session
        # id, config dir or caller input can reach any of them.
        "Reclaims <runtime root>/<key>.tmp|dead.<pid>.<thread>, a staging or aside tree "
        "this module made",
    ),
    (
        # ``_publish_tree`` is the one publish protocol every runtime tree
        # shape (legacy and both bundle flavors) shares since the bundle
        # identity work; it inherited ``_plant_runtime``'s rename and rmtrees.
        "local_operator/procname.py::_publish_tree",
        "os.rename",
        "Publishes this plant's staging dir as <runtime root>/<key>[-<flavor>]; "
        "both interpreter-derived",
    ),
    (
        "local_operator/procname.py::_publish_tree",
        "shutil.rmtree",
        # Two: the failed-build staging tree (a clone that died on ENOSPC must
        # never be renamed onto the build key) and a staging tree whose rename
        # lost to a healthy concurrent planter. Both are this plant's own entry.
        "Removes this plant's own staging tree",
        2,
    ),
    (
        "local_operator/procname.py::_replace_corrupt",
        "os.rename",
        # Three: a CORRUPT <runtime root>/<key> moved aside to <key>.dead.<pid>.
        # <thread>, that aside put back when it proved healthy after all, and
        # this plant's staging tree published onto the key. Every path is the
        # interpreter-derived key or a private name beside it.
        "Swaps a CORRUPT <runtime root>/<key> aside and publishes staging; interpreter-derived",
        3,
    ),
    (
        "local_operator/procname.py::_replace_corrupt",
        "shutil.rmtree",
        # Three: this plant's staging tree when a concurrent planter repaired
        # the key first, the moved-aside dead tree, and a staging tree whose
        # final rename lost. None is ever the published key itself.
        "Removes <runtime root>/<key>.dead.<pid>.<thread> or this plant's own staging tree",
        3,
    ),
    (
        "local_operator/procname.py::_link_to",
        "os.replace",
        "Atomic replace of <venv>/bin/'Local Operator' with a symlink to the runtime image",
    ),
    (
        "local_operator/procname.py::_link_to",
        "<path>.unlink",
        "Clears this pid's own .tmp symlink in <venv>/bin after the replace",
    ),
    # -- operator/device pairing store (stage D, issue #1310) ----------------
    # Every path in these FOUR is built from `config_dir()/operator/...` plus a
    # device id validated by `_safe_name` (alphanumerics, '-' and '_', at most 128
    # chars) — no session id, no caller-chosen directory component, and nothing
    # that can name a path under `sessions/`. The VALUES they unlink are the
    # pairing code, a pending pairing request, one device certificate, and the
    # revocation record itself: four single files this module itself wrote, never a
    # directory.
    # -- code-request store (derived files, never a session) -----------------
    # All three calls below touch ONLY the two derived files this module owns, both
    # built by ``index_path``/``cache_path`` as ``<config>/code_requests/<stem>.json``
    # and ``<config>/cache/code_requests/<stem>.json``. The stem is not a raw string
    # from the caller: ``_derived_stem`` refuses anything but ``[A-Za-z0-9_-]{1,128}``,
    # so no id can contribute a separator or a ``..`` and none of these can name a path
    # under ``sessions/``. The files are DERIVED — the transcript is the truth, and a
    # deleted index is rebuilt by the next scan.
    # -- notifications inbox store ------------------------------------------------------
    # The quarantine renames a corrupt store ONE DIRECTORY OVER: the target is
    # ``<config>/notifications.db.corrupt-<stamp>``, a sibling of the file it moves, and
    # neither path is derived from a session id or can name anything under ``sessions/``.
    # It runs only after sqlite has refused the file as a database, and the alternative to
    # moving it is leaving a file every later open fails on.
    # moving it is leaving a file every later open fails on (R5-1).
    (
        "local_operator/notifications/store.py::NotificationStore._quarantine",
        "os.replace",
        "Renames a corrupt <config>/notifications.db beside itself; no session path involved",
    ),
    (
        "local_operator/code_requests/ledger.py::write_index",
        "<path>.unlink",
        "Drops <config>/code_requests/<stem>.json when the session has no rows left",
    ),
    (
        "local_operator/code_requests/ledger.py::drop_session",
        "<path>.unlink",
        "Drops both derived files for one session id, on that session's own deletion",
    ),
    # -- session-file index (derived cache + one confined copy) --------------------------
    # ``_write_json``: the cache path is ``<config>/cache/session_files/<stem>.json`` where
    # ``cache_path`` refuses any stem outside ``[A-Za-z0-9_-]{1,128}`` (no separator, no
    # ``..``), and the temp is the same path with a pid/thread suffix. The file is DERIVED -
    # the transcript is the truth, a deleted cache is rebuilt by the next scan.
    (
        "local_operator/session_files/ledger.py::_write_json",
        "<path>.replace",
        "Atomic pid-temp replace of one <config>/cache/session_files/<stem>.json (derived cache)",
    ),
    # The cleanup removes only the leaf THIS copy exclusively created, relative to its pinned
    # generated-directory fd. The sanitized leaf cannot name a directory or transcript; even
    # a concurrent parent swap cannot redirect the cleanup out of that pinned directory.
    (
        "local_operator/session_files/service.py::_copy_artifact",
        "os.unlink",
        "Removes a partial artifact leaf relative to its pinned generated directory fd",
    ),
    # -- the code-request FETCH cache (1b): same derived-store argument as the
    # ledger entries above. Every path here is built from ``fetch_dir()``
    # (``<config>/cache/code_requests``) plus a sanitized host segment and a
    # quoted-filename stem; no caller string can contribute a separator, and the
    # files are cached fetch state, regenerable by the next refresh pass — a
    # deleted entry is one conditional request away from being rebuilt.
    (
        "local_operator/code_requests/cache.py::drop_entry",
        "<path>.unlink",
        "Drops one cached ref entry (memory + this file) on an explicit drop",
    ),
    (
        "local_operator/code_requests/cache.py::clear_dirty",
        "<path>.unlink",
        "Drops one session's dirty marks once its fetch pass consumed them",
        2,
    ),
    (
        "local_operator/code_requests/cache.py::sweep",
        "<path>.unlink",
        "Drops entries untouched for SWEEP_AGE_S — the derived-store age sweep",
    ),
    (
        "local_operator/operator/devices.py::clear_pairing",
        "<path>.unlink",
        "Drops <config>/operator/pairing.json, the code this process minted",
    ),
    (
        "local_operator/operator/devices.py::drop_pending",
        "<path>.unlink",
        "Drops one <config>/operator/pending/<device-id>.json this module wrote",
    ),
    (
        "local_operator/operator/devices.py::record_revocation",
        "<path>.unlink",
        "Drops one <config>/operator/devices/<device-id>.json on revocation",
    ),
    (
        "local_operator/operator/devices.py::forget_revocation",
        "<path>.unlink",
        # The inverse verb's last step (agent review round 10, R10-1). The path is
        # `revoked_path(config_root)` = `operator_root(config_root)/"revoked.json"`
        # — a LITERAL basename joined onto the literal segment "operator" under the
        # config root, so it is a fixed sibling of `sessions/` and no input reaches
        # it: there is no device id, session id or caller path in the expression,
        # and nothing here can name a directory at all. Reached only when the last
        # entry goes, which is why the record does not survive as an empty list.
        "Drops <config>/operator/revoked.json when its last entry is lifted",
    ),
    (
        "local_operator/operator/handlers.py::_admission_install",
        "<path>.unlink",
        # The staged statement after a refused privileged step (agent review round
        # 2, m4): a prompt the operator cancelled and a splint that exited non-zero
        # both have to leave no bytes behind, because the next plain
        # `lop operator install` would otherwise apply what this run did not.
        # The path is `trust.staging_path(config_root)` =
        # `operator_root(config_root)/"anchor.json"` — a LITERAL basename joined
        # onto the literal segment "operator" under the CONFIG root, so it is a
        # fixed sibling of `sessions/` and no input reaches it: no session id, no
        # caller path, and the call can only ever name that one regular file.
        "Drops <config>/operator/anchor.json, the staged statement this run wrote",
        2,
    ),
    (
        "local_operator/operator/authority_setup.py::_run",
        "<path>.unlink",
        # The no-terminal setup's mirror of `_admission_install` above (PR #3950):
        # `staged` is `trust.staging_path(root)` = `root/"operator"/"anchor.json"`,
        # a LITERAL basename under the literal "operator" segment of the CONFIG
        # root — a fixed sibling of `sessions/`. No session id or caller path is in
        # the expression, and unlink refuses a directory.
        "Drops <config>/operator/anchor.json after a cancelled/refused setup prompt",
    ),
    (
        "local_operator/operator/authority_setup.py::_exclusive",
        "<path>.unlink",
        # The in-progress marker the same context manager wrote one block earlier:
        # `root/"operator"/_RUNNING_FILE` with `_RUNNING_FILE` a module literal
        # ("authority-setup.running"). Only reached when `wrote_marker` is set,
        # no input reaches the path, and unlink refuses a directory.
        "Drops <config>/operator/authority-setup.running, the marker this attempt wrote",
    ),
    (
        "local_operator/providers/bedrock/converse.py::project_conversation",
        "<path>.remove",
        # pending_calls is a set[str] built from assistant tool-call IDs; removing
        # a matched ID tracks the in-memory pairing, never a filesystem path.
        "set.remove on the in-memory pending tool-call IDs; no filesystem path",
    ),
    # The effective-access listener registry is a module-level ``list`` of
    # callbacks, so ``.remove`` there is ``list.remove`` on that registry: the
    # guard cannot see a NAME's type, only a literal receiver (PR #3427 R1-2).
    (
        "local_operator/network/credentials/effective.py::add_listener.remove",
        "<path>.remove",
        "list.remove on the in-memory _listeners callback registry; no filesystem path",
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJobs._next",
        "<path>.remove",
        "deque.remove: takes the job that runs next out of its worker's in-memory queue; "
        "no filesystem path",
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJobs._work",
        "<path>.remove",
        "list.remove: takes an ended job out of its worker's in-memory running list; "
        "no filesystem path",
    ),
    (
        # `/sound remove <id>` (C4): `custom_sounds.remove` is the custom-sound
        # store's own entry point, already classified above. It takes an id the
        # store validates by regex and resolves to a FILE under
        # <config>/sounds/custom (resolved containment), never a session path.
        "local_operator/tui/app.py::OperatorApp._sound_store_op",
        "<path>.remove",
        "custom_sounds.remove(sound_id): the sound store's id-validated FILE delete under "
        "<config>/sounds/custom; no session path, no caller path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._release_sidebar_preparation",
        "<path>.remove",
        "Textual TranscriptView.remove unmounts a widget; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._retire_idle_sidebar_source",
        "<path>.remove",
        "Textual TranscriptView.remove unmounts a widget; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._prepare_sidebar_session",
        "<path>.remove",
        "Textual TranscriptView.remove unmounts failed preparation; no filesystem path",
    ),
    (
        # The keys legend drops optional hint segments by `list.remove` on `kept`, a
        # plain list of integer role indexes into the segment tuple; the guard sees
        # only a literal receiver, not the name's type. Two call sites (scroll hint
        # when not scrolled, then the width-fit loop).
        "local_operator/tui/widgets/keys_legend.py::KeysLegend._hint_row",
        "<path>.remove",
        "list.remove on a Python list of int hint-segment indexes; never a filesystem path",
        2,
    ),
    (
        "local_operator/tui/widgets/projects_view.py::ProjectsView._close_send_picker",
        "<path>.remove",
        "Textual SendTargetCard.remove unmounts the widget; no filesystem path",
    ),
    (
        # The start-session card (P5b), one mode over: `card.remove()` tears down
        # a Textual widget, and `_close_start_picker` holds no path at all — the
        # session the create mints lives under a directory this method never
        # names (the create core writes it, and the reader's own `esc` is what
        # runs this).
        "local_operator/tui/widgets/projects_view.py::ProjectsView._close_start_picker",
        "<path>.remove",
        "Textual StartPickerCard.remove unmounts the widget; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._on_steer_undeliverable",
        "<path>.remove",
        "THREE list removals on the app's own bookkeeping — `_held_steer_blocks`, "
        "`_queued_steer_notices` and `_deferred_steer_notices` hold widgets and "
        "Message objects, and none of the three is a path (QA round 2, Q-1)",
        3,
    ),
    # The browser resource sidecar. Both paths are the FILE
    # `<session_dir>/.browser-resource.json` and a `mkstemp` sibling of it, so
    # neither call can name the directory itself: `os.replace` over a regular
    # file never removes or renames its parent, and the unlink targets only the
    # temporary file this same call created. The session directory is written
    # INTO here, never removed — the module holds no directory-removal call at
    # all, which is what this invariant is protecting.
    (
        "local_operator/browser_bridge/resources.py::BrowserResource._save",
        "os.replace",
        "Atomic write of the .browser-resource.json FILE; the parent directory is never named",
    ),
    (
        "local_operator/browser_bridge/resources.py::BrowserResource._save",
        "os.unlink",
        "Removes only this call's own mkstemp sidecar temp file after a failed replace",
    ),
    # The browser file-transfer quarantine. Every path these two calls touch is
    # composed by `browser_files.session_dir()` as
    # `<config_dir>/browser/downloads/<stamp>-<session8>/` — a SIBLING of
    # `sessions/` under the config root, never a descendant of it — and the
    # candidate names are produced by listing THAT directory (`browser_files.
    # snapshot`). The unlink is the refusal's tidy-up of one direct child entry
    # (the entry, never a resolved target: review round 1's R1), and the rename
    # is the content-corrected name of one landed file, with BOTH sides direct
    # children of the same quarantine directory. Neither can name a session
    # directory, and no path here is derived from a session id beyond the eight
    # characters sanitised into the directory's own label.
    # The bash tool's `lop` shim (own_launcher_path_injection) lives in the
    # session scratchpad, i.e. under sessions/<id>/, so this call DOES sit in the
    # protected tree. It is safe because it only renames this call's own per-write
    # staging entry (atomic_files.unique_temp) onto the fixed <scratchpad>/bin/
    # <launcher> name, and _launcher_shim_dir lstat-checks that name and returns
    # before the rename when it is a real directory
    # (test_shell_env.py::test_a_directory_at_the_shim_name_is_never_touched).
    # A failed staging entry is removed by atomic_files.discard_temp (its row).
    (
        "local_operator/tools/builtin.py::_launcher_shim_dir",
        "os.replace",
        "Renames the staged shim symlink/copy over <scratchpad>/bin/<launcher>, only after "
        "an lstat check proved that target is not a directory; never a session directory.",
    ),
    (
        "local_operator/tools/builtin.py::_unlink_quietly",
        "<path>.unlink",
        "Deletes one refused ENTRY inside the browser download quarantine "
        "(<config_dir>/browser/downloads/<stamp>-<session8>/), never a session directory",
    ),
    (
        "local_operator/tools/builtin.py::_browser_download",
        "<path>.rename",
        "Renames one landed file WITHIN that same quarantine directory to its "
        "content-corrected name; both sides are direct children of it",
    ),
    # The same quarantine, reached from `browser_files` itself — the two additions
    # the operator's decision needs and PR A did not have. The proof is a BRANCH,
    # not an assumption: `intake_landed` refuses `is_within(source, config_dir())`
    # BEFORE any of these calls, so a source can never be a session directory (or
    # anything else under the config root), and the destination is composed by
    # `session_dir()` as `<config_dir>/browser/downloads/<stamp>-<session8>/`, a
    # SIBLING of `sessions/`. Same reasoning, one level down: the unlink removes
    # the ENTRY the host named (never a resolved target — review round 1's R1) and
    # the move relocates the file the browser wrote into the user's own download
    # directory, which is outside the config root by definition.
    (
        "local_operator/browser_files.py::_unlink_entry",
        "os.unlink",
        "Removes the single entry intake refused; every caller runs after the "
        "config-root refusal, so the path cannot be under sessions/",
    ),
    (
        "local_operator/browser_files.py::intake_landed",
        "shutil.move",
        "Relocates one landed file into <config_dir>/browser/downloads/<stamp>-<session8>/ "
        "(a sibling of sessions/); the source is outside the config root by the same branch",
    ),
    (
        "local_operator/tui/session_drafts.py::SessionDraftStore._write",
        "os.replace",
        "Atomic file replacement inside this store's private tempfile directory, never sessions/",
    ),
    (
        "local_operator/tui/session_drafts.py::SessionDraftStore._write",
        "os.unlink",
        "Removes only its named temporary draft file after a failed atomic replacement",
    ),
    # `/move`'s recent-directory list, and the same shape as the draft store
    # above: one named FILE at `<config_dir>/move-recents.json`, written to a
    # tempfile in that same directory and replaced over. The destination is a
    # literal filename joined to the config root, so it can never name a
    # directory and never resolve under sessions/ — and the value written is a
    # list of path STRINGS, never a path this code opens or removes.
    (
        "local_operator/tui/move_targets.py::remember_recent",
        "os.replace",
        "Atomic replacement of the single move-recents.json file in the config dir, "
        "never a directory and never under sessions/",
    ),
    (
        "local_operator/tui/move_targets.py::remember_recent",
        "<path>.unlink",
        "Removes only its own named temporary file after a failed atomic replacement",
    ),
    # The desktop delivery lease. Every path here derives from this process's
    # OWN instance id under `<config_dir>/run/desktop/delivery/` -- one of the
    # two run directories this project already owns, beside `run/viewers/`, and
    # created 0700 rather than derived from anything a caller passes. It cannot
    # name a session directory: the parent is the config root, the filename is a
    # generated hex id, and an app that never paired leaves the record absent.
    # Split per process in review round 1 (R6) so a publisher can only ever
    # withdraw its own record; the legacy fixed `delivery.json` is read but no
    # longer written.
    (
        "local_operator/server/loop_watchdog.py::prune_stall_logs",
        "<path>.unlink",
        "Removes only ``serve-stall-<pid>.log`` FILES directly inside <config>/logs "
        "(iterdir + fullmatch); never recurses, never reaches sessions/, and unlink "
        "rejects directories (the OSError is swallowed).",
    ),
    (
        "local_operator/server/utils/desktop_presence.py::DesktopDeliveryPublisher._write",
        "os.replace",
        "Atomic replacement of THIS process's own <instance_id>.json record FILE "
        "in run/desktop/delivery/, never a directory and never under sessions/",
    ),
    (
        "local_operator/server/utils/desktop_presence.py::DesktopDeliveryPublisher._write",
        "<path>.unlink",
        "Withdraws this process's own record in run/desktop/delivery/ when its "
        "last claim leaves, or the tmp FILE of a failed write",
    ),
    (
        "local_operator/server/utils/desktop_presence.py::DesktopDeliveryPublisher._write",
        "os.unlink",
        "Removes only its own named temporary file after a failed atomic replacement",
    ),
    # Desktop settings intents: sessions/<id>/settings-intent.json is written
    # tmp + fsync + replace in the session directory, like desktop.json.
    (
        "local_operator/server/utils/settings_intents.py::IntentStore.save",
        "os.replace",
        "Publishes this call's mkstemp .settings-intent.*.tmp FILE onto the "
        "settings-intent.json FILE; replace rejects a directory target and the "
        "session directory itself is never a source or target",
    ),
    (
        "local_operator/server/utils/settings_intents.py::IntentStore.save",
        "os.unlink",
        "Removes only this call's own mkstemp temporary FILE after a failed write; "
        "unlink rejects directories",
    ),
    # Durable answer intents: <config_dir>/answer-intents/<id>.json is written
    # tmp + fsync + replace in the config-root answer-intents/ directory, a
    # sibling of sessions/ (never inside one), like the settings intent store.
    (
        "local_operator/server/utils/answer_intents.py::AnswerIntentStore.save",
        "os.replace",
        "Publishes this call's mkstemp .answer-intent.*.tmp FILE onto the "
        "answer-intents/<id>.json FILE; replace rejects a directory target and the "
        "session directory itself is never a source or target",
    ),
    (
        "local_operator/server/utils/answer_intents.py::AnswerIntentStore.save",
        "os.unlink",
        "Removes only this call's own mkstemp temporary FILE after a failed write; "
        "unlink refuses directories and never touches sessions/",
    ),
    # Flat derived settings-intents index under <config_dir>/settings-intents/
    # (sibling of sessions/, never inside sessions/): marker files are validated
    # by valid_session_id() and sentinel publication uses a sibling mkstemp FILE.
    (
        "local_operator/server/utils/settings_intents.py::IntentStore._sync_marker",
        "<path>.unlink",
        "Unlinks only the derived <config_dir>/settings-intents/<sid>.active regular "
        "marker FILE after valid_session_id(session_id); never under sessions/",
    ),
    (
        "local_operator/server/utils/settings_intents.py::IntentStore.backfill_index",
        "os.replace",
        "Atomically publishes this call's sibling mkstemp .migrated.*.tmp FILE onto "
        "<config_dir>/settings-intents/.migrated-v1; never under sessions/",
    ),
    (
        "local_operator/server/utils/settings_intents.py::IntentStore.backfill_index",
        "os.unlink",
        "Removes only this call's failed mkstemp .migrated.*.tmp FILE under "
        "<config_dir>/settings-intents/; unlink refuses directories and never touches sessions/",
    ),
    (
        "local_operator/server/utils/desktop_presence.py::DesktopDeliveryPublisher.close",
        "<path>.unlink",
        "Shutdown withdraws only its OWN <instance_id>.json record, so a stopping "
        "server does not leave a lease behind and does not delete a live "
        "sibling's",
    ),
    # The relay's deliberate-stop marker (`network/relay.py`, #3069): one FILE,
    # `<config>/run/relay-stop-requested.json`, beside the relay's own run/peers
    # records, written through `atomic_files` before a stop verb signals the unit
    # and consumed by the relay as it exits (rows below). File operations only,
    # never a directory removal, never anything under sessions/.
    # The owner-side create-key index (`network/create_keys.py`): ONE fixed-name
    # FILE, `<config>/network/create-keys.json`, rewritten atomically from a
    # mkstemp sidecar in the same directory. A sibling of `sessions/`, never a
    # parent of it, and never a directory.
    (
        "local_operator/network/create_keys.py::CreateKeyIndex._save",
        "os.replace",
        "Atomic replacement of the fixed config-root FILE <config>/network/create-keys.json "
        "from this call's own mkstemp sidecar; never a directory and never under sessions/",
    ),
    (
        "local_operator/network/create_keys.py::CreateKeyIndex._save",
        "os.unlink",
        "Removes only this call's own `.create-keys.*.tmp` mkstemp FILE in "
        "<config>/network after a failed write or replace",
    ),
    # The operator binding's private files (`network/operator_binding.py`, PR
    # #4030): every path `_atomic_write` is given is composed under
    # `<config>/network/` (`operator-bindings/<net>/<dev>.json`,
    # `operator-onboarded/<approval>.json`, `operator-binding-links.json`), with
    # ids regex-checked to one path component. The tmp FILE is a sibling of its
    # target, named per write (pid + uuid4, O_EXCL), so neither call can name a
    # directory, let alone one under sessions/.
    (
        "local_operator/network/operator_binding.py::_atomic_write",
        "os.replace",
        "Atomic replacement of one operator-binding FILE under <config>/network/ from this "
        "call's own O_EXCL sibling tmp file; never a directory and never under sessions/",
    ),
    (
        "local_operator/network/operator_binding.py::_atomic_write",
        "<path>.unlink",
        "Removes only this call's own `.<name>.<pid>.<uuid>.tmp` FILE beside an "
        "operator-binding file under <config>/network/ after a failed write or replace",
    ),
    (
        "local_operator/network/relay.py::clear_deliberate_stop",
        "<path>.unlink",
        "Consumes the stop-marker FILE <config>/run/relay-stop-requested.json (at relay "
        "start, at exit, and after a stop that did not happen); never a directory and "
        "never under sessions/",
    ),
    # The local surface keys' per-boot generation counter
    # (`local_operator/server/utils/local_tokens.py`): one FILE at
    # `<config>/run/serve/generation`, beside the serve records the registry
    # publishes. The writer is a local copy of the staged-write shape for
    # `network/identity.py`'s stated reason -- the shared helper is private to
    # the session runtime's module, and this one keeps the boot path from
    # depending on the session plane -- which is exactly why it carries
    # argued rows here: every path it touches is that one sibling of the
    # records the counter belongs to, a FILE never a directory, and never
    # anything under sessions/.
    (
        "local_operator/server/utils/local_tokens.py::_write_staged",
        "os.replace",
        "Atomic replacement of the generation FILE at <config>/run/serve/generation, "
        "beside the serve records; never a directory and never under sessions/",
    ),
    (
        "local_operator/server/utils/local_tokens.py::_write_staged",
        "os.unlink",
        "Removes only its own `.generation.*.tmp` file after a failed replacement",
    ),
    (
        "local_operator/server/utils/desktop_presence.py::"
        "DesktopDeliveryPublisher._prune_dead_records",
        "<path>.unlink",
        "Sweeps a SIBLING publisher's <instance_id>.json record FILE in "
        "run/desktop/delivery/ once it is provably dead (dead pid, or heartbeat "
        "older than DEAD_RECORD_AGE_S), and only after re-identifying the entry "
        "by inode/mtime so a live sibling's staged replace is never raced. The "
        "glob is *.json inside that one directory: never a directory, never "
        "this process's own record, never under sessions/ (review round 2, R15)",
    ),
    # The sidebar's pin store, the same shape and the same argument as
    # `remember_recent` above: both paths are the config ROOT joined with a
    # fixed basename (`sidebar-pins.json`, or a `.sidebar-pins-` temp minted by
    # `mkstemp` in that same directory), so neither is derived from a session id
    # and neither can resolve under sessions/. The value written is a list of
    # session-id STRINGS, never a path this module opens or removes — pruning a
    # stale pin drops the id from that list and touches no directory.
    #
    # Named on `_write_pins`, which is now the SINGLE writer shared by both verbs
    # (`toggle_pin` for the TUI's chord, `set_pin` for the desktop route): the
    # two calls were pinned on `toggle_pin` while it owned them, and naming the
    # shared writer is what keeps this entry correct if a third verb ever
    # appears — it cannot, because there is only one place that writes.
    (
        "local_operator/tui/sidebar_pins.py::_write_pins",
        "os.replace",
        "Atomic replacement of the single sidebar-pins.json file in the config dir, "
        "never a directory and never under sessions/",
    ),
    (
        "local_operator/tui/sidebar_pins.py::_write_pins",
        "<path>.unlink",
        "Removes only its own named temporary file after a failed atomic replacement",
    ),
    # The DESKTOP sidebar layout store (`local_operator/server/sidebar_layout.py`),
    # the same config-root shape as the pin store above and argued the same way:
    # `write_layout` joins the config ROOT with the fixed basename
    # `sidebar-layout.json`, or with a `.sidebar-layout.json.<random>.tmp` name
    # `mkstemp` minted in that same directory. Neither path is derived from a
    # session id, a transcript or any caller-chosen component, so neither can
    # resolve under `sessions/`. The replace target is that one preference FILE;
    # the unlink target is the sibling temp REGULAR FILE this call just created,
    # on the failure path. (Agent review round 2, R2-1a.)
    (
        "local_operator/server/sidebar_layout.py::write_layout",
        "os.replace",
        "Atomic replace of <config_dir>/sidebar-layout.json; a fixed config-root name, "
        "never a directory and never under sessions/",
    ),
    (
        "local_operator/server/sidebar_layout.py::write_layout",
        "os.unlink",
        "Only the sibling mkstemp temp FILE this call created in <config_dir>; "
        "never a session, transcript or directory",
    ),
    # The custom notification-sound store (`notifications/custom_sounds.py`,
    # notification-sounds design §3). Every path it touches is built by
    # `store_root()` = <config>/sounds/custom or `render_root()` =
    # <config>/sounds/rendered (both from `config_dir()`, never a session id or
    # a transcript), joined with a basename that is either a fixed name
    # (`index.json`), an id that matched `^custom-[a-z0-9-]{1,40}$` and passed
    # resolved containment (`_contained`), or a `.<name>.<hex>.tmp` this same
    # call minted. Every replace target and every unlink target is a regular FILE
    # (or a symlink planted in a sound's slot, unlinked as the link itself); no
    # call names a directory, and none can resolve under `sessions/`.
    (
        "local_operator/notifications/custom_sounds.py::_write_index",
        "os.replace",
        "Atomic replace of <config>/sounds/custom/index.json from a sibling tmp FILE; "
        "never a directory and never under sessions/",
    ),
    (
        "local_operator/notifications/custom_sounds.py::_write_index",
        "<path>.unlink",
        "Only the sibling .index.json.<hex>.tmp FILE this call created",
    ),
    (
        "local_operator/notifications/custom_sounds.py::add",
        "os.replace",
        "Atomic replace of <config>/sounds/custom/<custom-id>.wav from a sibling tmp FILE",
    ),
    (
        "local_operator/notifications/custom_sounds.py::add",
        "<path>.unlink",
        "The sibling tmp FILE this call created, or (index write failed) the <id>.wav "
        "it just wrote; both under <config>/sounds/custom/",
        2,
    ),
    (
        "local_operator/notifications/custom_sounds.py::remove",
        "<path>.unlink",
        "The removed sound's <config>/sounds/custom/<custom-id>.wav FILE, or a symlink "
        "planted in that slot (the link itself, never its target)",
        2,
    ),
    # notification-sounds C5: the phone's built-in WAV is decoded through a
    # private temp file (miniaudio writes WAV only to a path), read, then removed.
    (
        "local_operator/notifications/catalog_view.py::_builtin_wav",
        "os.unlink",
        "The tempfile.mkstemp(suffix='.wav') FILE this call created in the system temp "
        "dir; never a directory and never under sessions/",
    ),
    (
        "local_operator/notifications/custom_sounds.py::_drop_renders",
        "<path>.unlink",
        "Rendered-cache FILES <config>/sounds/rendered/<custom-id>-*.wav (symlinks skipped)",
    ),
    (
        "local_operator/notifications/custom_sounds.py::_prune_renders",
        "<path>.unlink",
        "Oldest rendered-cache FILES under <config>/sounds/rendered/ (symlinks skipped)",
    ),
    (
        "local_operator/notifications/custom_sounds.py::render",
        "os.replace",
        "Atomic replace of a <config>/sounds/rendered/<id>-<sha8>-<vol>.wav FILE",
    ),
    (
        "local_operator/notifications/custom_sounds.py::render",
        "<path>.unlink",
        "Only the sibling tmp FILE this call created in <config>/sounds/rendered/",
    ),
    # `lop sound remove`: `custom_sounds.remove(...)` is a module function call
    # whose name happens to be `remove`; it is the store mutation argued above,
    # not a filesystem call on a path.
    (
        "local_operator/sound_cli.py::remove_command",
        "<path>.remove",
        "custom_sounds.remove(sound_id): the store API above, not a path removal",
    ),
    (
        "local_operator/session/session_tags.py::_write",
        "os.replace",
        "Atomic replacement of a sibling mkstemp REGULAR FILE under <config>/tags "
        "(registry) or <config>/tags/<entity_type>/ (assignment); both paths are "
        "under the tags store, never sessions/ and never a session directory.",
    ),
    (
        "local_operator/session/session_tags.py::_write",
        "<path>.unlink",
        "Cleanup of that same sibling mkstemp REGULAR FILE after failure; "
        "never a session or transcript.",
    ),
    (
        "local_operator/session/session_tags.py::_bump_revision",
        "<path>.unlink",
        "Removes the fixed-basename <config>/tags/revision marker after both marker "
        "writes fail, so readers fall back to the stats fingerprint; the path is never "
        "a session directory or transcript.",
    ),
    # The fork auto-tag sidecar is one REGULAR FILE inside the child's own
    # session directory. Both paths are that fixed basename joined onto the
    # directory: the temp is a sibling mkstemp file and the replace target is
    # `auto-tag.json`, so neither call can rename or remove the directory
    # itself. `clear` unlinks that same file. See `session/auto_tag.py`.
    (
        "local_operator/session/auto_tag.py::record_fork",
        "os.replace",
        "Atomic replacement of the fixed-basename auto-tag.json sidecar inside the "
        "child's session directory; the source is its own sibling mkstemp FILE, "
        "never a session directory.",
    ),
    (
        "local_operator/session/auto_tag.py::record_fork",
        "<path>.unlink",
        "Removes only its own named mkstemp FILE after a failed replacement; never a "
        "session directory or transcript.",
    ),
    (
        "local_operator/session/auto_tag.py::clear",
        "<path>.unlink",
        "Removes only the fixed-basename auto-tag.json sidecar FILE after the naming "
        "attempt; never a session directory or transcript.",
    ),
    # -- the archive index: the pins store's row, for the pins store's reasons --
    # One file at the config root with a FIXED basename (`archived-sessions.json`
    # plus a pid-named sibling while it is written). No session id, no caller
    # input and no directory ever reaches either path: the ids the file CONTAINS
    # are guarded by `session_directory_name` on the way in, and the ids it is
    # pruned against are only ever joined onto `config_dir()/sessions` to be
    # stat-ed.
    (
        "local_operator/session/archived.py::_write_archived",
        "os.replace",
        "Atomic replacement of the single archived-sessions.json file in the config "
        "dir, never a directory and never under sessions/",
    ),
    (
        "local_operator/session/archived.py::_write_archived",
        "<path>.unlink",
        "Removes only its own named temporary file after a failed atomic replacement",
    ),
    (
        "local_operator/session/side_conversations.py::promote",
        "<path>.replace",
        "lstat-confirmed regular side-conversation.json FILE -> promoted-side-conversation.json "
        "FILE in that same session; a file cannot replace a directory",
    ),
    # -- the temporary-chat mark: one FILE inside the session's own directory ---
    # The receiver is ``<sessions>/<id>/temporary.json`` and the source is this
    # call's own mkstemp FILE in the same directory; neither can be a directory.
    # "Keep" is a WRITE of ``temporary: false`` for this reason: the only removal
    # in session/temporary.py is of its own temp file.
    (
        "local_operator/session/temporary.py::_write_mark_file",
        "<path>.replace",
        "Atomic replacement of temp FILE -> sessions/<id>/temporary.json; replace "
        "onto a FILE name, never a directory",
    ),
    (
        "local_operator/session/temporary.py::_write_mark_file",
        "<path>.unlink",
        "Removes only its own mkstemp temp FILE after a failed atomic replacement",
    ),
    # -- the mesh package: `<config>/network/` and the session STAMP ----------
    # THE MESH LEGITIMATELY WRITES AND REMOVES PLENTY — network records, invite
    # tokens, outbox queues, parked pairings, the audit log, the identity keypair.
    # Every one of those paths is composed by `network/store.py`'s own helpers on
    # top of `identity.network_root()`: `(root or config_dir()) / "network"`. It is
    # a SIBLING of `sessions/` under the config root and never a parent of it, so
    # no call in this group can name a path under `sessions/` — which is the whole
    # of the argument, and why they are argued in one block rather than one by one.
    #
    # `_stage_private` is the package's single staged-write path ("the only write
    # path in this package"), and it is where the calls actually live: the
    # `os.replace` puts a tmp FILE over its target in the same network/
    # subdirectory, and the unlink removes only that call's own sidecar. It is
    # reached by `_write_private_json` (records, secrets, parked decisions, and
    # `_write_private_text`'s invite token) as well as by `save`, which stages
    # through it directly under the record's own lock — one staged-write path with
    # three callers, not one function per writer. `purge_network_artifacts` is
    # `uninstall --purge`, whose blast radius the design fixes in §12: network
    # records, invite files, queues, parked pairings, the audit log and the
    # network-scoped catalogue — all under
    # `network/`. The ONE session-shaped path in the package is the stamp, and it
    # gets its own block below.
    (
        "local_operator/memory.py::MemoryStore._export",
        "os.replace",
        # Replaces ONE FILE: `<session dir>/memory-session.jsonl`, with the snapshot
        # staged beside it in the same directory. It never removes or renames a
        # directory, and the target is a fixed basename inside a session directory
        # the store was handed; `_session_directory` additionally refuses any path
        # that does not resolve under <config>/sessions/.
        "Atomic replace of the single portable memory-session.jsonl file",
    ),
    (
        "local_operator/memory.py::MemoryStore._export",
        "<path>.unlink",
        # Removes only this call's own `.memory-session.*.tmp` sidecar (a
        # NamedTemporaryFile in the same directory), after the replace or on failure.
        "Removes this call's own staged .tmp sidecar, never a directory",
        2,
    ),
    (
        "local_operator/memory.py::MemoryStore.connection",
        "<path>.unlink",
        # Removes the memory.db / -wal / -shm FILES of a store whose schema never
        # completed on THIS call, under <config>/memory/ — a fixed-basename file set
        # beside the database, never a directory and never anything under sessions/.
        "Removes this call's own half-created memory.db* files under <config>/memory/",
    ),
    (
        "local_operator/network/store.py::_stage_private",
        "os.replace",
        "The package's one staged 0600 write of a network-store FILE under "
        "<config>/network/...; both sides are direct children of the same network/ "
        "subdirectory",
    ),
    (
        "local_operator/network/store.py::_stage_private",
        "<path>.unlink",
        "Removes only this call's own .<name>.<pid>.<tid>.<token>.tmp sidecar after "
        "the replace, in the same directory under <config>/network/",
    ),
    # The session move's working-set transfer (#4245, workset_move.py and
    # workset_transfer.py). Its own state lives under <config>/network/
    # {workset-out,staging,workset-in,workset-consent}/ (ids pinned by
    # workset_move._sid), its temp files are mkstemp/mkdtemp products of the
    # same call, and every repository target it writes or removes passed
    # primary_path_refusal, which refuses dot-components and the config root —
    # so none of these calls can reach a directory under sessions/.
    (
        "local_operator/network/workset_move.py::_write_json",
        "os.replace",
        "Publishes this call's mkstemp .tmp-* regular FILE over a json file under "
        "<config>/network/workset-{out,in,consent}/ or staging/<sid>.workset/; "
        "os.replace rejects a directory target.",
    ),
    (
        "local_operator/network/workset_move.py::_write_json",
        "<path>.unlink",
        "Removes only this call's mkstemp .tmp-* temp FILE after a failed write or "
        "replace; unlink rejects directories.",
    ),
    (
        "local_operator/network/workset_move.py::_remove_tree",
        "<path>.unlink",
        "Unlinks a SYMLINK only (is_symlink branch): never follows it, never a "
        "session directory.",
    ),
    (
        "local_operator/network/workset_move.py::_remove_tree",
        "shutil.rmtree",
        "Every caller passes outgoing_dir/incoming_staging/arrived_dir or a workset- "
        "out/ child: <config>/network/{workset-out,staging,workset- "
        "in}/<sid>[.workset], ids pinned by _sid; never under sessions/.",
    ),
    (
        "local_operator/network/workset_move.py::_prune_artifacts",
        "<path>.unlink",
        "Unlinks only <64 hex>[.json] non-symlink entries directly in "
        "<config>/network/workset-out/<sid>/ (the staged bundle cache).",
    ),
    (
        "local_operator/network/workset_move.py::_fetch_artifact",
        "<path>.unlink",
        "Discards this pull's <hex>.part FILE (opened O_NOFOLLOW, regular) inside "
        "<config>/network/staging/<sid>.workset/; unlink rejects directories.",
        2,
    ),
    (
        "local_operator/network/workset_move.py::_fetch_artifact",
        "os.replace",
        "Publishes the verified <hex>.part FILE as <hex> in the same "
        "<config>/network/staging/<sid>.workset/ directory; os.replace rejects a "
        "directory target.",
    ),
    (
        "local_operator/network/workset_move.py::promote_incoming",
        "os.replace",
        "Moves <config>/network/staging/<sid>.workset/ to <config>/network/workset- "
        "in/<sid>/ (both this module's own trees, ids pinned by _sid); never a path "
        "under sessions/.",
    ),
    (
        "local_operator/network/workset_move.py::restore_arrived",
        "<path>.unlink",
        "Drops only <64 hex> bundles and *.part files inside "
        "<config>/network/workset-in/<sid>/ once restored; unlink rejects "
        "directories.",
    ),
    (
        "local_operator/network/workset_transfer.py::_trees",
        "<path>.unlink",
        "Removes only this call's mkstemp lop-move-index-* temporary index FILE in "
        "the repository's git dir; unlink rejects directories.",
        2,
    ),
    (
        "local_operator/network/workset_transfer.py::_write_json_atomic",
        "os.replace",
        "Publishes this call's mkstemp .tmp-* FILE over a bundle sidecar, a lop- "
        "cloned/lop-arrived marker or a lop-moved.json marker inside a repository's "
        ".git, or a <config>/network/workset-departed/<sid>.json record; os.replace "
        "rejects a directory target.",
    ),
    (
        "local_operator/network/workset_transfer.py::_write_json_atomic",
        "<path>.unlink",
        "Removes only this call's mkstemp .tmp-* temp FILE after a failed write or "
        "replace; unlink rejects directories.",
    ),
    (
        "local_operator/network/workset_transfer.py::stage_bundle",
        "<path>.unlink",
        "Removes only this call's mkstemp .tmp-*.bundle FILE in the move's own "
        "staged-artifact dir (<config>/network/workset-out/<sid>/); unlink rejects "
        "directories.",
        2,
    ),
    (
        "local_operator/network/workset_transfer.py::stage_bundle",
        "os.replace",
        "Publishes this call's bundle temp FILE as <sha256> in the same workset- "
        "out/<sid>/ directory; os.replace rejects a directory target.",
    ),
    (
        "local_operator/network/workset_transfer.py::_rename_noreplace",
        "os.rename",
        "No-replace publish of a freshly built clone/restore staging tree to a target "
        "that must not exist (renameat2 RENAME_NOREPLACE / lexists); cannot replace "
        "or remove an existing directory. The target is a primary that passed "
        "primary_path_refusal (no dot-dirs, not the config root), a path under it, or "
        "a linked worktree git already registers for that primary.",
    ),
    (
        "local_operator/network/workset_transfer.py::_rmdir_quiet",
        "<path>.rmdir",
        "Non-recursive rmdir of restore()'s own mkdtemp .lop-restore-* staging dir "
        "after the publish emptied it.",
    ),
    (
        "local_operator/network/workset_transfer.py::clone_primary",
        "shutil.rmtree",
        "Removes only the mkdtemp .lop-clone-* staging dir this call created beside a "
        "clone target that passed primary_path_refusal (no dot-components, not the "
        "config root).",
    ),
    (
        "local_operator/network/workset_transfer.py::measure_checkout",
        "shutil.rmtree",
        "Removes only its own mkdtemp .measure-* bare probe repository inside the "
        "move's staging dir (<config>/network/staging/<sid>.workset/).",
    ),
    (
        "local_operator/network/workset_transfer.py::remove_own_clone",
        "shutil.rmtree",
        "Rollback of a clone THIS move published: the target must itself pass "
        "primary_path_refusal with the config root forbidden (checked inside, before "
        "any removal), so never under the config root or sessions/, and carry a lop- "
        "cloned.json marker naming this session, lease epoch and path.",
    ),
    (
        "local_operator/network/workset_transfer.py::restore",
        "shutil.rmtree",
        "Removes only restore()'s own mkdtemp .lop-restore-* staging dir beside a "
        "target under a primary that passed primary_path_refusal, or beside a linked "
        "worktree git already registers for it, when the publish did not happen.",
    ),
    (
        "local_operator/network/mobility.py::_arrival_resume_note",
        "os.replace",
        # The once-per-move arrival-note fence: `staged` is the marker's own
        # `.tmp` sibling, written by `write_text` (a regular FILE) one line above,
        # and the target is the fixed FILE name ARRIVAL_NOTE_MARKER inside the
        # session directory — never the directory itself. os.replace refuses a
        # directory target, so the session directory cannot be removed through it.
        "Publishes the just-written move-arrival-note.json.tmp FILE over the fixed "
        "move-arrival-note.json marker inside the session dir; os.replace rejects a "
        "directory target.",
    ),
    (
        "local_operator/network/store.py::_quarantine",
        "os.replace",
        "Sets an unparsable network record or parked decision aside as <name>.corrupt, "
        "in the SAME <config>/network/ subdirectory it was read from",
    ),
    (
        "local_operator/network/store.py::forget",
        "<path>.unlink",
        "`lop network rm`: the record FILE and its .secrets.json FILE under "
        "<config>/network/networks/ (design §12 — local record removal, audit kept)",
    ),
    (
        "local_operator/network/store.py::forget_invite_tokens",
        "<path>.unlink",
        "Residue sweep of dead invites: the token FILE <config>/network/outbox/<id>.invite, "
        "composed by invite_path from safe_component(invite_id) (no separators, so no "
        "traversal) -- a regular file two levels below network/, never under sessions/",
    ),
    (
        "local_operator/network/store.py::clear_pending_pairing",
        "<path>.unlink",
        "The parked pairing FILE <config>/network/pending/<invite>.pending.json, once "
        "its question is answered, declined or timed out",
    ),
    (
        "local_operator/network/store.py::clear_pair_decision",
        "<path>.unlink",
        "The human's recorded answer FILE <config>/network/pending/<invite>.decision.json",
    ),
    (
        "local_operator/network/store.py::clear_pre_approval",
        "<path>.unlink",
        "Onboarding's one-shot pairing pre-approval FILE "
        "<config>/network/pending/<invite>.preapproval.json, once consumed, expired, "
        "released by its run, or purged with its network",
    ),
    (
        "local_operator/network/store.py::clear_pending_join",
        "<path>.unlink",
        "The JOINER's parked ceremony FILE "
        "<config>/network/pending/<invite>.joining.json, once its window closes or its "
        "answer is reported",
    ),
    (
        "local_operator/network/store.py::clear_join_answer",
        "<path>.unlink",
        "The joiner's recorded answer FILE " "<config>/network/pending/<invite>.join-answer.json",
    ),
    (
        "local_operator/network/store.py::queued_frames",
        "<path>.unlink",
        "Deletes one UNPARSABLE <stamp>.frame FILE found by globbing that peer's own "
        "<config>/network/outbox/<device>/ directory; a torn frame must not block a queue",
    ),
    (
        "local_operator/network/store.py::drop_frame",
        "<path>.unlink",
        "Drops one drained frame FILE; the path is handed over by `queued_frames`'s glob "
        "over that peer's <config>/network/outbox/<device>/ directory",
    ),
    (
        "local_operator/network/store.py::purge_network_artifacts",
        "<path>.unlink",
        "`uninstall --purge`: invite FILEs, parked pending/decision FILEs, the network "
        "record and .secrets.json FILEs, audit.jsonl plus its .<n>.gz generations, and "
        "the network-scoped catalog.json — every path built by this module's own "
        "helpers under <config>/network/ (design §12's blast radius, identity kept); "
        "the ninth is the audit writers' audit.jsonl.lock FILE (is_file, not a symlink)",
        9,
    ),
    (
        "local_operator/network/store.py::purge_network_artifacts",
        "shutil.rmtree",
        "The two outbox queue DIRECTORIES: <config>/network/outbox/<device_id>/ for each "
        "member of a purged network, and every remaining queue when the purge covers "
        "every network. Both are children of network/outbox/, a sibling of sessions/; "
        "the third is the literal <config>/network/audit.jsonl.pending/ DIRECTORY of "
        "parked audit rows (is_dir, not a symlink), also a sibling of sessions/",
        3,
    ),
    (
        "local_operator/network/credentials/placement.py::forget_network",
        "shutil.rmtree",
        "`lop network disconnect`/`rm` drops this network's placement and observation "
        "documents: <config>/network/credentials/<network_id>/, a child of network/ and a "
        "sibling of sessions/ — never a session directory. The id is the network record's "
        "own, and the sweep is ignore_errors over a directory this module's "
        "`credentials_dir_for` created",
        1,
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJobs.__init__",
        "shutil.rmtree",
        "Clears <config>/network/forge/jobs, a fixed path under network/ and a sibling of "
        "sessions/: jobs live in memory, so what is there belongs to a relay that is gone.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJobs.close",
        "shutil.rmtree",
        "The same fixed <config>/network/forge/jobs folder, when the relay stops.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJob._discard",
        "shutil.rmtree",
        "One finished job's folder: <config>/network/forge/jobs/<id>, where the id is a "
        "token this module drew itself and never one a borrower sent.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJob.run",
        "<path>.unlink",
        "The command's own input, output and error FILES inside that job folder.",
        3,
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJob._finish",
        "<path>.unlink",
        "Drops a waiting download's own pack FILE in <config>/network/forge/jobs/<id>/, where "
        "the id is a token this module drew; the handler rebuilds it on its next turn.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/jobs.py::ForgeJobs.chunk_get",
        "<path>.unlink",
        "The finished download's own pack FILE in <config>/network/forge/jobs/<id>/ after its "
        "last chunk is read; the id is this module's token, never a borrower path.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/mirror.py::open_mirror",
        "shutil.rmtree",
        "A git mirror whose creation was cut short: "
        "<config>/network/forge/mirrors/<sha256>.git. The name is a hash, so no repository "
        "path can steer it.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/mirror.py::open_mirror",
        "<path>.unlink",
        "The in-use marker FILE inside that mirror.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/mirror.py::evict",
        "shutil.rmtree",
        "The least recently used mirrors over the size cap, listed by globbing "
        "<config>/network/forge/mirrors/*.git.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/mirror.py::_clear_leftovers",
        "<path>.unlink",
        "Lock and temporary FILES a killed git left inside one mirror, whose lock is held.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/agent_cli.py::write_once",
        "<path>.unlink",
        # The path is `_pending_file(...)`: a sha256 of the request, plus `.json`, under the fixed
        # folder network/forge-node/pending. No text of the request reaches the name, and
        # unlink removes one file, never a folder.
        "Drops <config>/network/forge-node/pending/<sha256>.json, the request id of a write, once "
        "the owner has answered it (both exits: refused, and done).",
        2,
    ),
    (
        "local_operator/network/credentials/forge/requests.py::ReplayStore.once",
        "<path>.unlink",
        # Named by a hash like the pending file above, in the store's own folder under network/.
        "Drops the record of one forge write that certainly was not sent, so that the same request "
        "can be tried again. The name is a hash; no session data is under that folder.",
    ),
    (
        "local_operator/network/credentials/forge/requests.py::ReplayStore._prune",
        "<path>.unlink",
        # A glob over the same folder, which only `_save` writes to.
        "Keeps the newest records of forge writes for one device and drops older ones, all "
        "*.json files directly in the store's own folder.",
    ),
    (
        "local_operator/network/credentials/forge/node_env.py::_write",
        "os.replace",
        "Puts a finished temporary FILE over its target under <config>/network/forge-node. "
        "The one part of the name that comes from another device, the worker's, is matched "
        "against letters, digits and hyphens first.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/node_env.py::_write",
        "<path>.unlink",
        "That temporary FILE, when the replace did not happen.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/push.py::_unpack",
        "<path>.unlink",
        "The uploaded pack FILE in the job folder, once unpacked.",
        1,
    ),
    (
        "local_operator/network/credentials/forge/push.py::_check_authors",
        "<path>.unlink",
        "The list of raw commits, a FILE in the job folder.",
        1,
    ),
    (
        "local_operator/network/credentials/lends.py::_set_aside",
        "os.replace",
        "Renames an unparsable lend ledger FILE to lends.json.corrupt beside itself: both "
        "paths are <config>/network/credentials/<network_id>/ (lends_path joins a "
        "safe_component network id under credentials_root), a child of network/ and a "
        "sibling of sessions/ — never a session directory. A rename, never a delete (G9 R1-6)",
    ),
    (
        "local_operator/network/store.py::purge_identity",
        "<path>.unlink",
        "`uninstall --purge-identity`: the keypair FILE <config>/network/identity/"
        "device.json, and only after a TTY confirmation that names every network the "
        "identity is in",
    ),
    (
        "local_operator/network/store.py::purge_identity",
        "<path>.rmdir",
        ".../network/identity/ itself, and only when the filesystem confirms it is "
        "empty — rmdir refuses a non-empty directory, and device.json is the only "
        "content that directory ever holds",
    ),
    (
        "local_operator/network/identity.py::_staged_write",
        "os.replace",
        "Staged write of <config>/network/identity/device.json: a tmp FILE over the "
        "keypair FILE, both direct children of identity/",
    ),
    (
        "local_operator/network/identity.py::_staged_write",
        "<path>.unlink",
        "Removes only this call's own .device.json.<pid>.tmp sidecar in identity/",
    ),
    (
        "local_operator/network/projection.py::_write_tombstones",
        "os.replace",
        "Staged write of the tombstone FILE <config>/network/tombstones.json (the map of "
        "session ids handed to another device, §6.3): a tmp FILE over its target, both "
        "direct children of network/, a sibling of sessions/. Added by #1666's review "
        "round 1, R1-2, which also found the file written 0644 while every sibling in "
        "the plane is 0600",
    ),
    (
        "local_operator/network/projection.py::_write_tombstones",
        "os.unlink",
        "Removes only this call's own .tombstones.json.<rand>.tmp sidecar in "
        "<config>/network/, and only on the failure path",
    ),
    (
        "local_operator/network/audit.py::AuditLog._rotate",
        "<path>.unlink",
        "Closes the live audit FILE (<config>/network/audit.jsonl) into its "
        "audit.jsonl.<n>.gz generation in that same directory; the compression is "
        "why the original is removed",
    ),
    (
        "local_operator/network/audit.py::AuditLog._prune_generations",
        "<path>.unlink",
        "Drops an aged or over-count audit.jsonl.<n>.gz generation FILE in "
        "<config>/network/, oldest first, and logs each deletion in the surviving log",
    ),
    (
        "local_operator/network/audit.py::AuditLog._spill_pending",
        "os.replace",
        "Publishes this call's own <stem>.tmp FILE as <stem>.jsonl inside the lstat-checked "
        "<config>/network/audit.jsonl.pending/ directory; never a sessions/ path",
    ),
    (
        "local_operator/network/audit.py::AuditLog._claim_and_append",
        "os.replace",
        "Renames one parked spill FILE to its .draining claim, and back when nothing was "
        "appended, both inside <config>/network/audit.jsonl.pending/",
        2,
    ),
    (
        "local_operator/network/audit.py::AuditLog._discard_resolved",
        "<path>.unlink",
        "Removes one drained spill/claim FILE from <config>/network/audit.jsonl.pending/ "
        "only once its rows are durably in audit.jsonl",
    ),
    (
        "local_operator/network/audit.py::AuditLog._set_aside",
        "os.replace",
        "Renames one unreadable parked entry to <name>.rejected in the same "
        "<config>/network/audit.jsonl.pending/ directory (kept, never deleted)",
    ),
    (
        "local_operator/network/approvals.py::_sweep_namespace",
        "os.unlink",
        # The retention sweep (remote-onboarding §2.4) prunes a terminal record's
        # FILE and its .lock FILE, both minted by record_path()/lock_path() from
        # a validated approval id in its closed authority namespace:
        # <config>/network/{approvals,enrollment-approvals}/. Both are device-local
        # stores beside sessions/, never inside one; path-safe ap_/apn_ IDs cannot
        # supply session paths, and neither path accepts a session id.
        # Two calls of this shape: the record and the lock. No cleanup-path move is
        # possible or wanted — the store is this device's, not a session's.
        "Prunes a terminal approval's record FILE and its lock FILE under "
        "<config>/network/{approvals,enrollment-approvals}/; validated approval-id-derived "
        "paths, never session-derived",
        2,
    ),
    (
        "local_operator/network/cli.py::_cmd_disconnect",
        "<path>.unlink",
        "`lop network disconnect`: deletes THIS network's <id>.secrets.json FILE under "
        "<config>/network/networks/, so the device can no longer read new traffic; the "
        "record, the membership and the audit trail all stay",
    ),
    (
        "local_operator/network/relay.py::RelayServer._ctl_disconnect",
        "<path>.unlink",
        "The same secrets FILE deletion as `_cmd_disconnect`, reached through the "
        "relay's control socket instead of the CLI process",
    ),
    (
        "local_operator/network/relay.py::uninstall",
        "<path>.unlink",
        "Removes the relay's own service FILE — the LaunchAgent plist "
        "(<home>/Library/LaunchAgents/<label>.plist) on macOS, the systemd user unit "
        "(<home>/.config/systemd/user/local-operator-network.service) on Linux — a "
        "HOME path either way, not a config one, and only when `is_supported()` and "
        "the file is the one this real home owns",
        2,
    ),
    (
        "local_operator/network/tool.py::execute_network",
        "<path>.unlink",
        "Removes the agent tool's own `tempfile.mkstemp` invite-token FILE (system temp, "
        "prefix lop-join-) once the join it was written for has run; a leaked copy is a "
        "live credential until it is redeemed",
    ),
    (
        "local_operator/network/move_queue.py::_write_record_raw",
        "os.replace",
        "Atomic write of the queued move's record FILE <config>/network/queue/"
        "move-<session_id>.json (design note §5.4): a tmp FILE over its target, both "
        "direct children of queue/, a sibling of sessions/ — the record is relay-owned "
        "and never copied",
    ),
    (
        "local_operator/network/move_queue.py::_write_record_raw",
        "os.unlink",
        "Removes only this call's own .move-<id>.<rand>.tmp sidecar in "
        "<config>/network/queue/, and only on the failure path",
    ),
    (
        "local_operator/network/move_queue.py::sweep_terminal",
        "<path>.unlink",
        "Sweeps terminal queue records past the TTL out of <config>/network/queue/ "
        "(the glob's own move-*.json matches); the directory is a sibling of sessions/",
    ),
    # -- the heavy-job line (PR #5654): flocked files in <config>/run/heavy-jobs/queue/ --
    # Reviewed with ``queue/`` pointed at a fake ``sessions/`` tree by symlink: the
    # session directory, its transcript and a DIRECTORY with a ticket's name survived.
    (
        "local_operator/heavy_lease.py::join_line",
        "os.rename",
        "Renames the FILE this call just created with O_EXCL to a sibling name in "
        "<config>/run/heavy-jobs/queue/. The name is time, pid and 8 random hex digits, "
        "with no session id, and renaming a file over a directory fails",
    ),
    (
        "local_operator/heavy_lease.py::join_line",
        "<path>.unlink",
        "Removes only this call's own pending dot-file after a failure; unlink refuses "
        "directories",
    ),
    (
        "local_operator/heavy_lease.py::Ticket.close",
        "<path>.unlink",
        "The path is the ticket `join_line` built, or the name `_put_first` gave it, found "
        "by its pid and random part in the same directory; names are never reused, and "
        "unlink refuses directories",
    ),
    (
        "local_operator/heavy_lease.py::_put_first",
        "os.rename",
        "Renames a waiting job's ticket FILE within <config>/run/heavy-jobs/queue/, from a "
        "listed name that fully matches `_TICKET_NAME` to the same name with an earlier "
        "time; neither can hold a slash or a session id",
    ),
    (
        "local_operator/heavy_lease.py::_note_start",
        "<path>.unlink",
        "The fixed file <config>/run/heavy-jobs/queue/first-starts; unlink refuses directories",
    ),
    (
        "local_operator/heavy_lease.py::_look",
        "<path>.unlink",
        "Only a listed name that fully matches `_TICKET_NAME` and whose lock is free: no "
        "session or transcript file has that form, a name cannot hold a slash, a symlink "
        "loses only the link, and unlink refuses directories",
    ),
    # -- the mesh send queue (PR #4956): every op via a no-follow directory fd --
    # ``network/mailqueue.py`` opens ``<config>/network/mailqueue`` and each
    # ``<device>`` directory with O_DIRECTORY|O_NOFOLLOW (a symlink is refused, so
    # no fd here can be a directory under sessions/) and names entries relative
    # to that fd only.
    (
        "local_operator/network/mailqueue.py::_unlink_record",
        "os.unlink",
        "regular `peer-<hex>.json` only, via a no-follow directory fd under "
        "`<config>/network/mailqueue/<safe device>/`; cannot reach `sessions/` "
        "(lstat-checked regular file, name matched against peer-<32 hex>.json; a link "
        "or directory with that name is skipped, never followed)",
    ),
    (
        "local_operator/network/mailqueue.py::_write_file",
        "os.rename",
        "renames this call's own O_EXCL dot-stage onto one `peer-<hex>.json` record or "
        "the `.flusher` marker, both names relative to the same no-follow directory fd "
        "under `<config>/network/mailqueue/`; cannot reach `sessions/`",
    ),
    (
        "local_operator/network/mailqueue.py::_write_file",
        "os.unlink",
        "removes only this call's own O_EXCL `.<name>.<random>.tmp` stage, relative to "
        "the no-follow directory fd under `<config>/network/mailqueue/`, on the failure "
        "path; cannot reach `sessions/`",
    ),
    (
        "local_operator/network/mailqueue.py::_sweep_stages",
        "os.unlink",
        "removes a crashed write's `.peer-<32 hex>.json.<16 hex>.tmp` stage (exact name "
        "match, lstat-checked regular file; a link or directory is skipped) relative to "
        "the no-follow device directory fd under `<config>/network/mailqueue/`, while "
        "holding that directory's flock; cannot reach `sessions/` (PR #4956 W2-n1)",
    ),
    # -- the onboarding runner's OWN temp dirs -------------------------------
    # Every target below is a `tempfile.mkdtemp` directory this code created
    # moments earlier — a random name under the system temp, held only as long as
    # one run needs it — so none can name a path under sessions/: nothing in
    # these call sites derives from a session id, a config dir, or caller input.
    (
        "local_operator/network/onboard.py::resolve_credential",
        "shutil.rmtree",
        "Both sites are failure paths of the `lop secret get` call around the 0600 "
        'key temp this function JUST created via `tempfile.mkdtemp(prefix="lop-onboard-'
        'key-")`; the material never left the system temp',
        2,
    ),
    (
        "local_operator/network/onboard.py::release_credential",
        "shutil.rmtree",
        "The run's `finally`: removes that same mkdtemp dir (the credential's "
        "`cleanup_dir`, set only by `resolve_credential`) once the transport is done "
        "with it",
    ),
    (
        "local_operator/network/onboard.py::SshTransport.close",
        "shutil.rmtree",
        "Removes the connection's own mkdtemp'd known_hosts seed dir (a random "
        "system-temp name created in `connect()`), which exists only to carry the "
        "pinned host key for this one connection",
    ),
    (
        "local_operator/network/onboard.py::OnboardRun.step_anchor",
        "shutil.rmtree",
        'The anchor step\'s own `tempfile.mkdtemp(prefix="lop-onboard-anchor-")` '
        "staging dir, in a `finally`, after the statement it held was copied to the "
        "peer",
    ),
    # -- the session STAMP: `sessions/<id>/mesh.json` ------------------------
    # THE ONE MESH FILE THAT REALLY IS INSIDE A SESSION DIRECTORY, so it is argued
    # here and not in the block above. `stamp_path` joins the literal
    # `MESH_STAMP_NAME` as the LAST component, so no call can name a session
    # DIRECTORY: `write_stamp_into` publishes the mesh.json FILE through
    # `atomic_files.atomic_write_bytes` (a replace over a regular file never
    # removes or renames its parent), and `remove_stamp` unlinks mesh.json alone —
    # an absence `read_stamp` documents as the ordinary "unplaced" state, which is
    # the pre-mesh behaviour, not a session that lost its transcript or its record.
    # This is the design's own stamp lifecycle (mesh-session-mobility.md §1.2/§5.1):
    # the WRITE is how `net_session_create` records `home_device` on the session the
    # peer just asked for, and the removal belongs to the move/fork path, which is
    # the next slice and not in this build.
    (
        "local_operator/session/placement.py::remove_stamp",
        "<path>.unlink",
        "Unlinks sessions/<id>/mesh.json ONLY — placement metadata whose absence "
        "read_stamp() reads as the supported 'unplaced' state; never the directory, "
        "and never a transcript or a session record",
    ),
    # -- the one legitimate remover -----------------------------------------
    (
        "local_operator/session/cleanup.py::_bounded_rmtree",
        "shutil.rmtree",
        "THE ONE directory remover under sessions/, shared by remove_session_dir "
        "and the scratchpad-content pass (remove_scratchpad_entry): called only "
        "with a target those two already guarded, and its widen/retry phases "
        "touch nothing outside the target itself",
    ),
    (
        "local_operator/session/cleanup.py::remove_scratchpad_entry",
        "os.unlink",
        "The content phase's FILE remover: _scratchpad_refusal has cleared the "
        "target (pre-resolve symlink check, strict containment below "
        "<store>/<session>/scratchpad/, store marker, config dir), the removal "
        "shape is an lstat-confirmed non-directory, and the caller only plans "
        "files whose shape+size+age passed",
    ),
    #
    # Three FILE unlinks, each named by the module that owns the sidecar's path:
    # `session_files.ledger.cache_path` names the scan cache at
    # `<config>/cache/session_files/<id>.json`; `index_prewarm.settled_record_path`
    # names the settlement record at `<config>/cache/prewarm_settled/<id>.json`;
    # `spooled.lock_name` names the spool lock at `<config>/wakes/spooled/.<id>.lock`.
    # All three are OUTSIDE the session directory, and unlink rejects directories.
    # The call runs only after `_bounded_rmtree` has already removed THIS session's
    # directory, and it is keyed by that session's id: a sidecar whose session
    # directory still exists is never touched. The spool lock is unlinked only
    # while held; a busy or unopenable lock remains in place.
    (
        "local_operator/session/cleanup.py::_unlink_cache_file",
        "os.unlink",
        "Unlinks ONLY an lstat-confirmed regular file (S_ISREG, never symlink or "
        "directory) verified to resolve strictly inside <config>/cache/, called only "
        "from _drop_session_sidecars for per-session derived caches after the session "
        "directory has already been removed",
    ),
    (
        "local_operator/session/cleanup.py::_drop_session_sidecars",
        "<path>.unlink",
        "Unlinks the removed session's own file-scan cache entry, prewarm settlement "
        "record, code-request dirty mark (stem validated by cache_path) and held spool "
        "lock — regular files named by the owning modules' path helpers, never a "
        "directory, and only for a session whose directory this removal just deleted",
        4,
    ),
    # -- transcript compression ----------------------------------------------
    # The compression pass RENAMES nothing and REMOVES nothing but the two files
    # it owns, and both call sites are one function each so the argument can be
    # read off the line rather than reconstructed:
    #
    # * `_publish(tmp, destination)` is the ONLY os.replace in the module. Its
    #   destination is always a regular file the module names itself: the
    #   session's own `transcript.jsonl.<suffix>` archive, a cache
    #   `.meta.json`, or `sessions/last-compression.json`. A session DIRECTORY is
    #   never a destination and is never renamed; `os.replace` onto a directory
    #   would fail anyway, which is the belt on the argument.
    # * `_unlink_file(path)` is the ONLY os.unlink. It lstat()s first and refuses
    #   anything that is not a regular file (so a directory cannot be passed in
    #   by a future bug), and it has exactly four callers, all in this module:
    #   the just-written `.tmp`, the original transcript AFTER the verified
    #   archive is published and re-stat confirms it did not change, the archive
    #   itself when that re-stat fails (rollback), and an archive after a
    #   verified restore. A session directory is never unlinked anywhere.
    (
        "local_operator/session/compression.py::_publish",
        "os.replace",
        "os.replace(tmp FILE, destination FILE): transcript archive (new or seekable-upgraded), "
        "in-place folded transcript.jsonl, cache meta, cache/.fold-checked.json, "
        "compacted subagent-roster.v1.json, .compression-cooldown, sweep state, or "
        "sessions/last-compression.json; a session directory is never a destination.",
    ),
    (
        "local_operator/session/tail_anchor.py::drop_anchor",
        "<path>.unlink",
        "Removes only <session>/tail-anchor.v1.json — the sidecar this module owns, "
        "named by its own ANCHOR_FILENAME constant. A stale anchor can never validate "
        "once the journal is stored compressed, so leaving it would make the prewarm "
        "selector call the journal warm forever. Never a session directory.",
    ),
    (
        "local_operator/session/compression.py::_unlink_file",
        "os.unlink",
        "Single os.unlink, lstat-guarded to regular files (S_ISREG) only: the pass's "
        "own .tmp, the original transcript only after a verified archive exists, that "
        "archive on rollback, an archive after a verified restore, invalidated plain-inode "
        "derived caches (transcript_prefix, transcript_index, read-models, cold_replay, "
        "tail-anchor, .compression-cooldown), and offset-invalidated <32hex>.json proof "
        "files inside .file-provenance/ on folded archives (preserving meta.json and "
        ".file-provenance.initialized.json). Never a session directory.",
    ),
    (
        "local_operator/session/cleanup.py::_write_record",
        "os.replace",
        "tmp FILE -> last-cleanup.json FILE beside the session dirs (R3-4)",
    ),
    (
        "local_operator/session/cleanup.py::_write_holds",
        "os.replace",
        "tmp FILE -> .session-holds.json FILE beside the session dirs; never a session",
    ),
    (
        "local_operator/session/cleanup.py::_write_holds",
        "<path>.unlink",
        "the tmp FILE of a failed holds write",
    ),
    (
        "local_operator/session/census.py::_write_census",
        "os.replace",
        "tmp FILE -> .session-census.json FILE beside the session dirs; never a session",
    ),
    (
        "local_operator/session/census.py::_write_census",
        "<path>.unlink",
        "the tmp FILE of a failed census write",
    ),
    (
        "local_operator/session/cleanup.py::_write_record",
        "<path>.unlink",
        "the tmp FILE of a failed record write",
    ),
    # The content pass's per-pad manifest. BOTH sides are regular FILES under
    # `sessions/.cleanup-manifests/`: the target is `<UTC>-<session>.json` and
    # the temporary is the same name with a leading `.` and a `.tmp` suffix,
    # renamed in the manifest directory. Neither is a session directory, and
    # the session's own content goes through `remove_scratchpad_entry`, not
    # through this call.
    (
        "local_operator/session/delegated_retention.py::_write_cleanup_manifest",
        "os.replace",
        "tmp FILE -> manifest FILE under sessions/.cleanup-manifests; never a session dir",
    ),
    (
        "local_operator/session/delegated_retention.py::_write_cleanup_manifest",
        "<path>.unlink",
        "Only this call's own .<name>.tmp regular FILE after a failed manifest write",
    ),
    # Store-maintenance completion metadata (2026-09-23). Startup passes the
    # AgentRegistry config root to this worker; session directories are its
    # separate `sessions/<id>` children. The target uses a fixed stamp basename
    # at that root, and mkstemp creates the temporary FILE beside it in the same
    # config root, so neither replace nor failure cleanup can displace a session.
    (
        "local_operator/session_factory.py::_write_store_maintenance_stamp",
        "os.replace",
        "atomically publishes only the fixed config-root .store-maintenance.json FILE; "
        "its tmp FILE is created in that same root, outside sessions/<id>",
    ),
    (
        "local_operator/session_factory.py::_write_store_maintenance_stamp",
        "<path>.unlink",
        "removes only the same-root temporary FILE after stamp publication fails; "
        "config_dir is the store root, not a session directory",
    ),
    # -- agent / team storage (agents/<id>/, teams/<name>/), never sessions/ --
    ("local_operator/agents.py::AgentRegistry.delete_agent", "shutil.rmtree", "agents/<id>"),
    (
        "local_operator/agents.py::AgentRegistry.save_agent",
        "shutil.rmtree",
        "Two calls, both confined to agents/: (1) rollback of a fresh mkdtemp "
        "dot-prefixed staging directory under agents/ if staged create fails; "
        "(2) agents/<id> rollback of a failed existing-dir save",
        2,
    ),
    (
        "local_operator/agents.py::AgentRegistry.save_agent",
        "os.replace",
        "atomically publishes a fresh dot-prefixed mkdtemp staging directory "
        "to a validated new agents/<id> path under agents/, never sessions/",
    ),
    (
        "local_operator/agents.py::AgentRegistry.import_agent",
        "shutil.rmtree",
        "agents/<id> rollback, failed import",
    ),
    (
        "local_operator/agents.py::AgentRegistry.migrate_agents_dir",
        "shutil.rmtree",
        "Two calls, both confined to agents/: (1) the drained source under the "
        "legacy agents/agents/ layout, removed only after every file was copied "
        "out; (2) rollback of a target this same attempt created, guarded by "
        "created_target so a pre-existing agent directory is never reachable -- "
        "mkdir() without exist_ok is what proves ownership. Without the rollback "
        "a torn copy strands the agent behind the target_dir.exists() skip",
        2,
    ),
    (
        "local_operator/agents.py::AgentRegistry.migrate_agents_dir",
        "<path>.rmdir",
        "The drained legacy agents/agents/ directory itself, and only when the "
        "filesystem confirms it is empty -- rmdir refuses a non-empty directory, "
        "so no agent data (and nothing under sessions/, which is a sibling of "
        "agents/ and never reachable from this fixed path) can be removed",
    ),
    (
        "local_operator/agents.py::AgentRegistry.export_agent_archive",
        "shutil.rmtree",
        "mkdtemp staging dir",
    ),
    (
        "local_operator/agents.py::AgentRegistry.exported_agent_archive",
        "shutil.rmtree",
        "mkdtemp staging dir",
    ),
    ("local_operator/teams.py::_atomic_write_text", "os.replace", "temp FILE -> teams/ json"),
    ("local_operator/teams.py::_atomic_write_text", "<path>.unlink", "temp FILE -> teams/ json"),
    (
        "local_operator/teams.py::TeamRegistry._save_team_locked",
        "os.replace",
        "teams/<name> staging swap",
    ),
    (
        "local_operator/teams.py::TeamRegistry._save_team_locked",
        "shutil.rmtree",
        "teams/<name> staging swap",
        2,
    ),
    (
        "local_operator/teams.py::TeamRegistry._swap_row_directory_locked",
        "<path>.rmdir",
        "teams/<name> staging swap",
    ),
    (
        "local_operator/teams.py::TeamRegistry._swap_row_directory_locked",
        "shutil.rmtree",
        "teams/<name> staging swap",
        2,
    ),
    (
        "local_operator/teams.py::TeamRegistry._swap_row_directory_locked",
        "os.replace",
        "teams/<name> staging swap",
        3,
    ),
    (
        "local_operator/teams.py::TeamRegistry._recover_interrupted_swap_locked",
        "shutil.rmtree",
        "teams/<name> staging swap recovery",
    ),
    (
        "local_operator/teams.py::TeamRegistry._recover_interrupted_swap_locked",
        "os.replace",
        "teams/<name> staging swap recovery",
    ),
    ("local_operator/teams.py::TeamRegistry.delete_team", "shutil.rmtree", "teams/<name>"),
    (
        "local_operator/server/routes/transcription.py::create_transcription_endpoint",
        "shutil.rmtree",
        "mkdtemp upload dir",
        2,
    ),
    (
        "local_operator/session/creation.py::ensure_session_created_at",
        "os.unlink",
        "Only the fresh NamedTemporaryFile path owned by this call; never a journal or directory",
    ),
    # -- file-level atomic writes: temp FILE -> its final FILE name ---------
    # These write a file that may live INSIDE a session directory (transcript,
    # roster sidecar, inbox, lease, origin/title sidecars) but never move or
    # remove the directory itself, and os.replace of a file onto a directory
    # fails with EISDIR/ENOTDIR by construction.
    (
        "local_operator/config.py::ConfigManager._handle_bad_config",
        "<path>.replace",
        "config.yml -> .bad backup FILE",
    ),
    (
        "local_operator/config.py::ConfigManager._write_config",
        "os.replace",
        "temp FILE -> config.yml",
    ),
    (
        "local_operator/config.py::ConfigManager._write_config",
        "os.unlink",
        "temp FILE -> config.yml",
    ),
    # The definition mirror's own two writers, both added by the mesh parity slice
    # (``agents._write_text_atomically`` is that slice's torn-``agent.yml`` fix).
    # Neither destination can name a session path: ``_write_text_atomically`` is
    # called with ``agents/<id>/agent.yml`` and ``agents/<id>/system_prompt.md``,
    # where the id is validated as one path segment at the write boundary before
    # either call, and ``write_index`` writes the config root's own
    # ``network/definitions.json``. Each stages a unique temp FILE beside its
    # target and replaces a FILE with it — ``os.replace`` onto a file cannot
    # displace a directory — and each ``finally`` unlink removes only the temp
    # sibling that this same call created.
    (
        "local_operator/agents.py::_write_text_atomically",
        "os.replace",
        "temp FILE -> config/agents/<id>/agent.yml or system_prompt.md; never sessions/",
    ),
    (
        "local_operator/agents.py::_write_text_atomically",
        "<path>.unlink",
        "only the same-directory temp FILE this write created",
    ),
    # -- agent pictures: agents/<id>/avatar.{png,jpg}, never sessions/ ---------
    # ``agent_avatar`` owns two fixed basenames (``avatar.png`` / ``avatar.jpg``)
    # joined onto an agent directory the REGISTRY resolved from a known agent id;
    # no session id, no caller-supplied name and no directory is ever removed.
    (
        "local_operator/agent_avatar.py::_write_bytes_atomically",
        "os.replace",
        "temp FILE -> agents/<id>/avatar.png|jpg (os.replace onto a file); never sessions/",
    ),
    (
        "local_operator/agent_avatar.py::_write_bytes_atomically",
        "<path>.unlink",
        "only the same-directory temp FILE this write created",
    ),
    (
        "local_operator/agent_avatar.py::remove_siblings",
        "<path>.unlink",
        "the stale avatar.png|jpg FILE beside agent.yml (one of two fixed names); never sessions/",
    ),
    (
        "local_operator/agent_avatar.py::remove",
        "<path>.unlink",
        "both fixed avatar.png|jpg FILEs in an agent dir, absent is fine; never sessions/",
    ),
    # The picture's size-variant cache (``.avatar.<sha12>.<size>.<ext>``) lives
    # beside it in the same agent directory: built from verified original bytes,
    # swept on set/clear. Names are derived from the sha and a fixed size set.
    (
        "local_operator/agent_avatar.py::_sized",
        "os.replace",
        "staging temp FILE -> agents/<id>/.avatar.<sha12>.<size>.<ext> variant; never sessions/",
    ),
    (
        "local_operator/agent_avatar.py::_sized",
        "<path>.unlink",
        "only the same-directory variant staging temp FILE this write created",
    ),
    (
        "local_operator/agent_avatar.py::remove_derivatives",
        "<path>.unlink",
        "cached .avatar.<sha12>.<size>.<ext> variant FILEs (and their staging temps) "
        "in agents/<id>/, matched by _is_derivative_name; never sessions/",
    ),
    (
        "local_operator/agent_avatar.py::subscribe._unsubscribe",
        "<path>.remove",
        "list.remove of a callback from the in-process subscriber list; not the filesystem",
    ),
    (
        "local_operator/agents.py::AgentRegistry.set_agent_avatar",
        "<path>.unlink",
        "rollback drops only the new agents/<id>/avatar.png|jpg FILE after a failed "
        "agent.yml write",
    ),
    (
        "local_operator/agents.py::AgentRegistry.clear_agent_avatar",
        "<path>.remove",
        "calls agent_avatar.remove, which unlinks the two fixed avatar FILEs in agents/<id>/",
    ),
    (
        "local_operator/network/definitions.py::write_index",
        "os.replace",
        "temp FILE -> config/network/definitions.json",
    ),
    (
        "local_operator/network/definitions.py::write_index",
        "<path>.unlink",
        "only the same-directory temp FILE this write created",
    ),
    # Mesh skill sync (network/skillsync.py). Every path below is built from the
    # fixed roots `<config>/skills` and `<config>/network/skill-stage` plus either
    # a `validate_name` kebab-case name (no `/`, no `..`) or a fresh uuid4 hex, and
    # each is checked by `_assert_inside_root` AND `_assert_not_sessions` before the
    # call — the latter refuses a `skills/` or `network/` link resolving into
    # `sessions/` (pinned by test_skillsync's
    # `test_an_apply_never_writes_through_a_skills_link_into_sessions`).
    (
        "local_operator/network/skillsync.py::_apply_locked",
        "os.replace",
        "the swap: skills/<name> -> skill-stage/<uuid>/previous, then the extracted "
        "skill-stage/<uuid>/tree -> skills/<name>; both guarded off sessions/",
        2,
    ),
    (
        "local_operator/network/skillsync.py::_apply_locked",
        "shutil.rmtree",
        "only this apply's own skill-stage/<uuid> dir, created fresh (mkdir without "
        "exist_ok) by the same call and guarded off sessions/",
    ),
    (
        "local_operator/network/skillsync.py::_record_receipt",
        "os.replace",
        "temp FILE -> config/network/skills-sync.json; replace rejects a directory target",
    ),
    (
        "local_operator/network/skillsync.py::_sweep_stage",
        "shutil.rmtree",
        "aged entries of config/network/skill-stage only; refuses a linked stage or "
        "network/ dir and a stage resolving into sessions/",
    ),
    (
        "local_operator/network/skillsync.py::_sweep_stage",
        "os.unlink",
        "aged non-dir entries of config/network/skill-stage (a link itself, never its "
        "target); same refusals as the rmtree row",
    ),
    (
        "local_operator/network/definitions.py::_write_instructions_file",
        "os.replace",
        "mkstemp-created temp FILE -> <config>/system_prompt.md (the only caller "
        "passes aida.profile.instruction_file(root)); os.replace rejects a "
        "directory target",
    ),
    (
        "local_operator/network/definitions.py::_write_instructions_file",
        "<path>.unlink",
        "only the mkstemp temp FILE this write created, on a failed write",
    ),
    # The move route's own rollback. It removes `<sessions>/<id>/desktop.json`:
    # the marker FILE beside the transcript, whose name is the fixed
    # `DESKTOP_MARKER_NAME` basename joined onto the session directory the bridge
    # already holds — and only in the case where the refused move found no marker
    # there at all, so the unlink restores that absence. No caller input becomes
    # part of the path, and the target is that one FILE, never a directory.
    #
    # The qualified owner is the CURRENT nested name. The move transaction was
    # refactored under the per-session lock, which renamed `move_session`'s body
    # to `_move_session`; the entry kept naming the pre-refactor function and both
    # deletion guards then failed as stale (review R5 / QA Q1). The permission it
    # grants is unchanged and deliberately still exactly one FILE.
    (
        "local_operator/server/utils/desktop_sessions.py::_move_session.restore_marker",
        "<path>.unlink",
        "the <sessions>/<id>/desktop.json FILE this call's own move created",
    ),
    # The atomic marker writer's own staging cleanup and publication, in the
    # ONE ``_stage_and_replace`` both halves of the marker contract share (the
    # forward write and the rollback). The unlink removes the TEMP STAGE this
    # call created one line earlier, in the same directory as the marker it is
    # publishing; the receiver is a local `Path` for a unique
    # `.desktop.json.<uuid>.tmp` name, so no caller input and no session
    # directory can reach it, and the staged file is a FILE by construction and
    # is removed only on the failure path — the success path consumes it
    # through `os.replace`. The replace is same-directory temp onto the marker
    # FILE: `os.replace` onto a FILE path cannot remove a directory, and the
    # destination is the fixed `DESKTOP_MARKER_NAME` basename joined onto the
    # session directory the caller already holds.
    (
        "local_operator/server/utils/desktop_sessions.py::_stage_and_replace",
        "<path>.unlink",
        "the .desktop.json.<uuid>.tmp staging FILE this write created",
    ),
    (
        "local_operator/server/utils/desktop_sessions.py::_stage_and_replace",
        "os.replace",
        "the .desktop.json.<uuid>.tmp staging FILE -> desktop.json FILE",
    ),
    # The pre-move facade warm-set handoff (`server/reload.py` writes it just
    # before an in-place serve exec; the next image consumes it at boot). ONE
    # fixed-name FILE under `<config>/run/serve/`, the same sibling-of-records
    # shape as the `generation` counter above. Session ids in the payload are
    # validated 12-hex JSON DATA only, never joined onto a path; the target is
    # the literal `PREWARM_HANDOFF_FILENAME` under the run namespace, a FILE by
    # construction, never a directory and never under sessions/.
    (
        "local_operator/server/utils/desktop_sessions.py::write_prewarm_handoff",
        "os.replace",
        "same-directory `.prewarm-handoff.*.tmp` FILE -> run/serve/prewarm-handoff "
        "FILE; fixed run-namespace name, never a directory and never under sessions/",
    ),
    (
        "local_operator/server/utils/desktop_sessions.py::write_prewarm_handoff",
        "os.unlink",
        "removes only the `.prewarm-handoff.*.tmp` staging FILE this call created "
        "on a failed write",
    ),
    (
        "local_operator/server/utils/desktop_sessions.py::consume_prewarm_handoff",
        "<path>.unlink",
        "one-shot removal of the fixed run/serve/prewarm-handoff FILE this call "
        "just read; never a directory and never under sessions/",
    ),
    (
        "local_operator/server/utils/desktop_sessions.py::_write_prewarm_handoff_record",
        "os.replace",
        "same-directory `.prewarm-handoff-record.*.tmp` FILE -> "
        "run/serve/prewarm-handoff-record FILE; fixed run-namespace name beside the "
        "handoff marker, never a directory and never under sessions/",
    ),
    (
        "local_operator/server/utils/desktop_sessions.py::_write_prewarm_handoff_record",
        "os.unlink",
        "removes only the `.prewarm-handoff-record.*.tmp` staging FILE this call created "
        "on a failed write",
    ),
    (
        "local_operator/server/reload.py::_discard_handoff",
        "<path>.unlink",
        "removes the fixed run/serve/prewarm-handoff FILE capture_move_handoff "
        "returned when the exec failed or returned; never a directory, never under sessions/",
    ),
    # The local publication's in-memory store swap. `<path>.replace` is this
    # guard's heuristic reading of `store.replace(state)` — the receiver is a
    # FrontendStateStore, not a path, and this function's only directory-ish
    # input is a plain string it never opens. Adding the entry here keeps the
    # allow-list's shape key honest while the `_NEAR_DISPLACERS` entry below
    # records the same reading for the neighbourhood test.
    (
        "local_operator/session/attached.py::AttachedSession._publish_working_directory",
        "<path>.replace",
        "FrontendStateStore.replace(state) — an in-memory paint swap, not a path",
    ),
    # The refresh-retire drop's version of the row above, and the same reading:
    # its one `.replace` is `store.replace(state)` on the session's in-memory
    # FrontendStateStore (it clears the canonical mirror's stale streaming bit),
    # and the function takes no path at all — it reads `self._frontend_store`
    # and the session id it logs, nothing else.
    (
        "local_operator/session/attached.py::AttachedSession._drop_liveness_claim",
        "<path>.replace",
        "FrontendStateStore.replace(state) — an in-memory claim drop, not a path",
    ),
    # Same shape as the browser-bridge/keys writers below: a temp FILE inside
    # the secrets directory replacing master.key in that same directory. Both
    # paths come from `keys.key_path()`, which is `config_dir()/secrets/` plus
    # a fixed basename — no caller input and no session id reaches either, so
    # neither can name a path under sessions/.
    (
        "local_operator/secrets/keys.py::replace_master_key",
        "os.replace",
        "temp FILE -> master.key, both under config_dir()/secrets",
    ),
    # The same temp file, unlinked when the rename fails. The name is
    # `master.key.new.<pid>.<random>` next to `master.key`; it is per-process precisely
    # so concurrent rotations cannot consume each other's, and no caller input
    # reaches it.
    (
        "local_operator/secrets/keys.py::replace_master_key",
        "<path>.unlink",
        "the master.key.new.<pid>.<random> temp FILE this call just wrote",
    ),
    # Removing a rotation's staged key. The paths come from
    # `keys.staged_key_paths()`, which globs `master.key.incoming*` inside
    # config_dir()/secrets -- no caller input reaches the pattern or the
    # directory, so it cannot name anything under sessions/. The unlink is
    # additionally gated on the file holding THIS caller's key, which is what
    # stops one rotation deleting another's only on-disk copy.
    (
        "local_operator/secrets/keys.py::discard_staged_master_key",
        "<path>.unlink",
        "master.key.incoming* under config_dir()/secrets, holding this call's own key",
    ),
    # Same shape as `replace_master_key` below: a temp FILE inside the secrets
    # directory renamed onto the staged-key FILE beside it. Both names are
    # built from `keys.secrets_dir()` plus fixed prefixes and this process's
    # pid/random suffix; no caller input reaches either, so neither can name a
    # path under sessions/. The rename replaces only the temporary this call
    # just wrote.
    (
        "local_operator/secrets/keys.py::stage_master_key",
        "os.replace",
        "temp FILE -> master.key.incoming.<pid>.<random>, both under config_dir()/secrets",
    ),
    # The same staging temporary, unlinked when its rename fails. Named
    # `master.stage.<pid>.<random>.tmp` under config_dir()/secrets and never
    # derived from caller input.
    (
        "local_operator/secrets/keys.py::stage_master_key",
        "<path>.unlink",
        "the master.stage.<pid>.<random>.tmp temp FILE this call just wrote",
    ),
    # Exclusive creation of master.key on concurrent first use: the payload is
    # written to `master.key.new.<pid>.<random>` and hardlinked onto
    # `master.key`, so only a complete file is ever published and only one
    # caller can publish it. This unlink clears that temporary on EVERY exit —
    # the lost race included, where the link left the target untouched. Both
    # names come from `keys.key_path()` (config_dir()/secrets plus a fixed
    # basename) and this process's own pid/random suffix; no caller input and
    # no session id reaches either, so neither can name a path under sessions/.
    (
        "local_operator/secrets/keys.py::create_private_file",
        "<path>.unlink",
        "the master.key.new.<pid>.<random> temp FILE this call just wrote",
    ),
    # `lop secret file` materialises a file-shaped secret for the lifetime of
    # one command. The directory removed is the one `tempfile.mkdtemp()`
    # returned to this same function moments earlier, under $TMPDIR — it is
    # never derived from a session id, a config dir or any caller input, so it
    # cannot name a session directory. Removing it is the point: it holds
    # decrypted plaintext that must not outlive the command (design §7).
    (
        "local_operator/secrets/handlers.py::_file",
        "shutil.rmtree",
        "the mkdtemp() dir this function just created under $TMPDIR",
    ),
    # The broker's socket FILE. Its path is `protocol.socket_path()`, which is
    # either `config_dir()/secrets/broker.sock` or, when that exceeds the
    # 104-byte sun_path limit, `$TMPDIR/lop-secrets-<uid>-<hash>/broker.sock`.
    # Both are a fixed basename under a directory this module owns; no session
    # id, caller argument or secret name reaches either, so neither can name a
    # path under sessions/. Removing it on shutdown is required: a surviving
    # socket inode makes the next bind() fail EADDRINUSE forever.
    #
    # `stop()` delegates here rather than unlinking inline, because the path is
    # not an identity: a broker still draining in-flight requests would
    # otherwise delete the socket its SUCCESSOR has already bound at the same
    # path. Both unlinks below are guarded by an inode comparison against the
    # inode this broker itself bound.
    (
        "local_operator/secrets/broker.py::SecretBroker._unlink_own_socket",
        "<path>.unlink",
        "the broker's own socket file, at a fixed basename it bound, matched by inode",
    ),
    # Withdrawing a secret-session lineage marker. Both callers pass a path
    # under `session.lineage_dir()` = config_dir()/secrets/live-sessions: the
    # `<pid>-<start>-<hex8>` FILE `_publish_lineage_marker` O_EXCL-created for
    # this registration (on close), or an entry of that same directory whose
    # name starts `<digits>-<digits>` and whose process is gone (stale-marker
    # pruning). Never under sessions/, and unlink refuses directories.
    (
        "local_operator/secrets/session.py::_withdraw_lineage_marker",
        "<path>.unlink",
        "a <pid>-<start>-<hex> marker FILE under config_dir()/secrets/live-sessions",
    ),
    # Same path, same reasoning, opposite direction: a socket left behind by a
    # broker that was SIGKILLed is a corpse, and it is only removed after a
    # connect() probe proves nothing is listening on it.
    (
        "local_operator/secrets/broker.py::SecretBroker._reap_stale_socket",
        "<path>.unlink",
        "a dead broker's socket file, after probing that nothing listens",
    ),
    # The broker roll (PR #4389). All three paths are fixed basenames in the
    # broker's own 0700 runtime dir (`protocol.successor_socket_path`,
    # `rolling_path`, `socket_path`), derived from the config dir alone: no
    # caller input reaches them, so none can name a session directory.
    (
        "local_operator/secrets/roll.py::_kill_successor",
        "<path>.unlink",
        "a failed successor's temp socket `broker.next`, beside the broker socket",
    ),
    (
        "local_operator/secrets/roll.py::_roll_locked",
        "<path>.unlink",
        "the roll sentinel `broker.rolling`, after a roll that moved nothing",
    ),
    (
        "local_operator/secrets/roll.py::_hand_off",
        "os.rename",
        "the successor's temp socket renamed onto `broker.sock`, the roll's commit point",
    ),
    # `lop secret harden` removes the PLAINTEXT master key once the scrypt-
    # wrapped copy is safely on disk. The path is `keys.key_path()` — the same
    # fixed `config_dir()/secrets/master.key` as replace_master_key above — so
    # it takes no caller input and cannot name a session directory. Removing it
    # is the entire point of the tier: in passphrase mode no unwrapped key may
    # remain on disk (design §2.3).
    (
        "local_operator/secrets/keys.py::wrap_master_key",
        "<path>.unlink",
        "the plaintext master.key, after the wrapped copy is written",
    ),
    # The hardened tier's counterparts of the three staging calls above (QA
    # Q10). Every path is built the same way and carries the same argument:
    # `secrets_dir()` joined with a fixed basename plus this process's own
    # pid/random suffix, so no caller input and no session id reaches any of
    # them and none can name a path under sessions/.
    (
        "local_operator/secrets/keys.py::stage_wrapped_master_key",
        "os.replace",
        "temp FILE -> master.wrapped.incoming.<pid>.<random>, both under config_dir()/secrets",
    ),
    (
        "local_operator/secrets/keys.py::stage_wrapped_master_key",
        "<path>.unlink",
        "the master.stage.<pid>.<random>.wrapped.tmp temp FILE this call just wrote",
    ),
    (
        "local_operator/secrets/keys.py::install_staged_wrapped_key",
        "os.replace",
        "staged wrapped FILE -> master.key.wrapped, both under config_dir()/secrets",
    ),
    # The same §2.3 removal `wrap_master_key` performs, at the other place a
    # hardened store's key of record is replaced: a rotation must not leave the
    # plaintext key a pre-fix rotate had written.
    (
        "local_operator/secrets/keys.py::install_staged_wrapped_key",
        "<path>.unlink",
        "the plaintext master.key, after the new wrapped key is in place",
    ),
    (
        "local_operator/secrets/keys.py::discard_staged_wrapped_key",
        "<path>.unlink",
        "master.wrapped.incoming* under config_dir()/secrets, staged by this call",
    ),
    ("local_operator/browser_bridge/daemon.py::_private_write", "os.replace", "temp FILE"),
    ("local_operator/browser_bridge/state.py::publish", "os.replace", "temp FILE"),
    ("local_operator/browser_bridge/state.py::publish", "os.unlink", "temp FILE"),
    ("local_operator/evaluation/adapters/supervisor.py::persist_rescue", "os.replace", "temp FILE"),
    ("local_operator/evaluation/adapters/supervisor.py::persist_rescue", "os.unlink", "temp FILE"),
    (
        "local_operator/evaluation/evidence/store.py::EvidenceWriter._write_state",
        "os.rename",
        "temp FILE -> state, dir_fd-bound to an evidence root",
    ),
    # The mcp config writer: a temp file BESIDE its target and ``os.replace`` onto
    # it. It is EVERY mcp.json write in ``mcp/config.py``: its callers are
    # ``_write_json_atomic`` (add, OAuth set, remove, and the unbind fallback), the
    # ``add_key`` header bind, and the byte-exact rollback of a refused bind. Every
    # one passes the scope FILE ``_scope_path`` resolved — the replaced path is an
    # mcp.json, never a directory, so no session DIRECTORY is removed, renamed or
    # replaced. A new caller with any other path is what this row does not cover.
    (
        "local_operator/mcp/config.py::_write_bytes_atomic",
        "os.replace",
        "temp FILE -> the mcp.json scope file this module resolved",
    ),
    (
        "local_operator/mcp/config.py::_write_bytes_atomic",
        "os.unlink",
        "that temp FILE, only while the write above is failing",
    ),
    (
        "local_operator/mcp/config.py::_McpScopeSavepoint.restore",
        "<path>.unlink",
        "only the new mcp.json FILE named by _scope_path, after matching its published bytes "
        "under the profile lock and proving there was no previous file",
    ),
    # The daemon's file-descriptor limits record (`mobile/fdlimit.py`), read back
    # by `lop mobile doctor`. `record` writes `<path>.tmp` then atomically replaces
    # `limits_path()`, which takes NO arguments and is always
    # `config_dir() / "mobile" / "daemon-limits.json"` — a fixed basename in the
    # mobile config subdirectory, with no session id and no caller input, so
    # neither the temp nor the target can name a path under `sessions/`.
    (
        "local_operator/mobile/fdlimit.py::record",
        "os.replace",
        "temp FILE -> <config_dir>/mobile/daemon-limits.json; both names are "
        "config-root-derived with a fixed basename",
    ),
    ("local_operator/mobile/seen.py::SeenStore._persist_locked", "os.replace", "temp FILE"),
    ("local_operator/mobile/seen.py::SeenStore._persist_locked", "os.unlink", "temp FILE"),
    # The push device registry (`mobile/push_devices.py`): one JSON store at a fixed
    # basename directly under the config root, beside mobile-seen.json. `_save`'s
    # target and its mkstemp temp file both come from `store_path(config_dir)` — no
    # session id and no caller input — so neither can name a path under `sessions/`.
    (
        "local_operator/mobile/push_devices.py::_save",
        "os.replace",
        "temp FILE -> <config_dir>/mobile-push-devices.json; both names are "
        "config-root-derived with a fixed basename",
    ),
    (
        "local_operator/mobile/push_devices.py::_save",
        "os.unlink",
        "that same temp FILE, only while the replace above is failing",
    ),
    # The push handle key (`mobile/push_handles.py`): 32 random bytes at a fixed
    # basename directly under the config root, beside mobile-seen.json and the
    # device registry. `key_path(config_dir)` is config-root-derived with no
    # session id and no caller input, so it cannot name a path under
    # `sessions/`; the unlink runs only on the mint's own error path, clearing
    # the file this call JUST created (O_EXCL create, then write/chmod failed).
    (
        "local_operator/mobile/push_handles.py::_mint_key",
        "<path>.unlink",
        "clears the fixed-basename key file this call JUST created, only on the "
        "mint's error path; never session-derived",
    ),
    # The push worker's cursor file (`mobile/push_worker.py`): one JSON store at a
    # fixed basename directly under the config root, beside mobile-seen.json, the
    # device registry and the handle key. `state_path(config_dir)` is
    # config-root-derived with no session id and no caller input, so neither the
    # target nor the mkstemp temp file beside it can name a path under
    # `sessions/`; the unlink runs only on `_save`'s own error path, clearing the
    # temp this call JUST created.
    (
        "local_operator/mobile/push_worker.py::PushWorker._save",
        "os.replace",
        "temp FILE -> <config_dir>/mobile-push-worker.json; both names are "
        "config-root-derived with a fixed basename",
    ),
    (
        "local_operator/mobile/push_worker.py::PushWorker._save",
        "os.unlink",
        "that same temp FILE, only while the replace above is failing",
    ),
    # The relay transfer's receipt store (`mobile/transfer_receipts.py`): one JSON
    # store at a fixed basename directly under the config root, beside
    # mobile-seen.json and the push registries — machine state about moves, kept
    # OUTSIDE `sessions/`. Its ONE construction site passes `config_dir()`
    # (`mobile/daemon.py`), so no session id and no caller input can name a path
    # under `sessions/`; the unlink runs only on `_write`'s own error path,
    # clearing the mkstemp temp this call JUST created.
    (
        "local_operator/mobile/transfer_receipts.py::TransferReceipts._write",
        "os.replace",
        "temp FILE -> <config_dir>/mobile-transfer-receipts.json; both names are "
        "config-root-derived with a fixed basename",
    ),
    (
        "local_operator/mobile/transfer_receipts.py::TransferReceipts._write",
        "os.unlink",
        "that same temp FILE, only while the replace above is failing",
    ),
    # The phone's remote-session viewer refcount: `RemoteView.queues` is a
    # `set[asyncio.Queue]` of live phone subscribers, so `.remove` is set.remove
    # of one subscriber queue (guarded by `in`), never a filesystem path.
    (
        "local_operator/mobile/remote_sessions.py::RemoteViews.release",
        "<path>.remove",
        "set.remove of a subscriber asyncio.Queue from RemoteView.queues; no filesystem path",
    ),
    (
        "local_operator/multiplexer/markers.py::_FileBackend.publish",
        "os.replace",
        "temp FILE -> pane marker",
    ),
    # -- the queued-ask index (design docs/design/ask-nonblocking.md §2.2) ----
    # Every path here is built from ``config_dir()/asks/`` plus a session id the
    # caller already holds, ending in ``<session_id>.json`` — a FILE, never a
    # directory, and never inside ``sessions/`` (the index deliberately lives
    # outside the session directory so a cross-session read is O(sessions with
    # asks); see ``asks/store.py``'s module docstring). ``_scan_index``'s unlink
    # is the TTL sweep of exactly those stale entry FILES.
    (
        "local_operator/asks/store.py::write_entry",
        "os.replace",
        "temp FILE -> asks/<session_id>.json (index lives outside sessions/)",
    ),
    (
        "local_operator/asks/store.py::write_entry",
        "os.unlink",
        "temp FILE -> asks/<session_id>.json",
    ),
    (
        "local_operator/asks/store.py::remove_entry",
        "<path>.unlink",
        "asks/<session_id>.json FILE (the one cleanup calls beside the rmtree)",
    ),
    (
        "local_operator/asks/store.py::_scan_index",
        "<path>.unlink",
        "stale asks/<session_id>.json FILE, swept from the same directory scan",
    ),
    # -- the app-signature attest listener (asks/app_attest.py) ---------------
    # Both unlinks target ``socket_path(attest_dir, session_id)``, i.e.
    # ``<config>/run/attest/<sid>.sock`` — a unix SOCKET file in a 0700 leaf
    # outside ``sessions/``; unlink refuses directories. ``consume``'s
    # ``.remove`` is ``deque.remove`` on in-memory pending rows, no filesystem.
    (
        "local_operator/asks/app_attest.py::AttestService.start",
        "<path>.unlink",
        "stale run/attest/<sid>.sock SOCKET removed before bind; never under sessions/",
    ),
    (
        "local_operator/asks/app_attest.py::AttestService.close",
        "<path>.unlink",
        "own run/attest/<sid>.sock SOCKET, only when (st_dev, st_ino) still match our bind",
    ),
    (
        "local_operator/asks/app_attest.py::AttestationTable.consume",
        "<path>.remove",
        "deque.remove of an in-memory pending attestation row; touches no filesystem path",
    ),
    (
        "local_operator/skills/index.py::SkillIndex._persist_cache",
        "os.replace",
        "temp FILEs -> index cache",
        2,
    ),
    ("local_operator/tools/spill.py::_atomic_write_bytes", "os.replace", "temp FILE -> spill"),
    ("local_operator/tools/spill.py::_atomic_write_bytes", "<path>.unlink", "temp FILE -> spill"),
    (
        "local_operator/tunnels/config.py::private_write",
        "<path>.unlink",
        "temp FILE -> tunnels/ config",
    ),
    (
        "local_operator/tunnels/config.py::private_write",
        "os.replace",
        "temp FILE -> tunnels/ config",
    ),
    ("local_operator/wakes/store.py::write_entry", "os.replace", "temp FILE -> wakes/<id>.json"),
    ("local_operator/wakes/store.py::write_entry", "os.unlink", "temp FILE -> wakes/<id>.json"),
    # The wake DELIVERY ledger is the supervisor's OWN state beside the index
    # (`local_operator/wakes/deliveries.py`): every path in it is
    # `<config>/wakes/deliveries/<session-id>.json`, built from the config dir
    # plus a FIXED suffix. The id reaches it only as a filename — the ledger's
    # callers take it from an index entry's filename (so it can contain no
    # separator) or from the ledger directory's own listing — and nothing in the
    # module walks, renames or removes a directory, under `sessions/` or
    # anywhere else.
    (
        "local_operator/wakes/deliveries.py::write_delivery",
        "os.replace",
        "temp FILE -> wakes/deliveries/<id>.json",
    ),
    (
        "local_operator/wakes/deliveries.py::write_delivery",
        "os.unlink",
        "temp FILE -> wakes/deliveries/<id>.json",
    ),
    (
        "local_operator/wakes/deliveries.py::remove_delivery",
        "<path>.unlink",
        "wakes/deliveries/<id>.json FILE",
    ),
    # The RESCUE ledger is the same shape one directory over
    # (`local_operator/session/runtime/rescue.py`), and deliberately a local copy
    # of the staged write rather than a call to ``registry._staged_write`` for the
    # reason `network/identity.py`'s writer states: the helper is private to the
    # run-directory's module, and this one keeps the supervisor's rescue module on
    # its stdlib + leaf-module import contract. Every path in it is
    # `<config>/rescue/<session-id>.json`, built from a fixed dirname plus the
    # session id as a FILENAME — the id reaches it from a run record's own
    # ``session_id`` field or from the ledger directory's own listing, so it can
    # contain no separator — and nothing in the module walks, renames or removes a
    # directory, under `sessions/` or anywhere else. The unlink is the staging
    # file this call just wrote, never a record.
    (
        "local_operator/session/runtime/rescue.py::write_ledger",
        "os.replace",
        "temp FILE -> rescue/<id>.json",
    ),
    (
        "local_operator/session/runtime/rescue.py::write_ledger",
        "os.unlink",
        "the rescue/<id>.json staging FILE this call just wrote",
    ),
    # The serving plane's publication latch. `wait_until_published` takes its own
    # waiter back OUT of `_publication_gates` when its bound expires, so a
    # runtime whose boot prologue never settles cannot leave a dead
    # `PublicationGate` behind in a list that every later waiter walks (review
    # round 1, NIT-2). The call is a `list.remove` on an in-memory list of
    # objects authored in this class: no receiver on that line is a path, and
    # nothing in the method is derived from a session id or a transcript.
    (
        "local_operator/session/runtime/server.py::RuntimeServer.wait_until_published",
        "<path>.remove",
        "`_publication_gates.remove(gate)` — a LIST of in-memory PublicationGate "
        "objects, never a path",
    ),
    # The registry's staged write is now ONE helper shared by the discovery
    # record and the durable stop marker, and the reaper MOVES a dead record
    # into the run namespace's `reaped/` sidecar instead of unlinking it (a
    # deleted record was the evidence the death classifier reads). These four
    # rows replace the two the old inline `publish` carried: same shape — a
    # `.tmp` FILE renamed onto a FILE, never a directory. `_staged_write`'s
    # target is `<config>/run/<ns>/<pid>.json` or `<session>/runtime-stop.json`,
    # i.e. a file INSIDE a directory that already exists (the same shape as
    # `resume.py::write_session_title`'s sidecar write), and it never creates or
    # moves that directory; `_reap_dead_record`'s receiver is the run
    # directory's own `reaped/` subdirectory, built from `run_dir()` and the
    # record's pid — nothing here is derived from a session id or a transcript.
    (
        "local_operator/session/runtime/registry.py::_staged_write",
        "os.replace",
        "temp FILE -> runtime/<pid>.json, or <session>/runtime-stop.json FILE",
    ),
    (
        "local_operator/session/runtime/registry.py::_staged_write",
        "os.unlink",
        "clears the .tmp FILE this same call just created, when the write failed",
    ),
    (
        "local_operator/session/runtime/registry.py::_unlink_quietly",
        "<path>.unlink",
        "best-effort delete of a run-namespace FILE (a record, a reaped entry)",
    ),
    (
        "local_operator/session/runtime/registry.py::remove_stop_marker",
        "<path>.unlink",
        "the runtime-stop.json FILE the ladder's own refusal withdraws (never a directory)",
    ),
    # Checkpoints own only fixed receipt FILES and their temporary siblings,
    # never the child directory or its transcript. The two snapshot unlinks
    # cover the empty mkstemp index before read-tree and that same index on exit.
    (
        "local_operator/harness/wip_checkpoint.py::WipCheckpointer._write_payload",
        "os.replace",
        "Sibling mkstemp FILE -> fixed subagent-wip-<job>.v1.json sidecar in the CHILD's "
        "own transcript directory; cannot name a session directory or transcript file.",
    ),
    (
        "local_operator/harness/wip_checkpoint.py::WipCheckpointer._write_payload",
        "os.unlink",
        "Only the sibling mkstemp FILE created for that fixed sidecar write; "
        "cannot name a session directory or transcript file.",
    ),
    (
        "local_operator/harness/wip_checkpoint.py::WipCheckpointer.snapshot",
        "os.unlink",
        "Both calls remove only the same mkstemp alternate-index FILE: before read-tree "
        "and on exit; neither can name a session directory or transcript file.",
        2,
    ),
    (
        "local_operator/harness/wip_checkpoint.py::WipCheckpointer.clear",
        "<path>.unlink",
        "Only the fixed subagent-wip-<job>.v1.json sidecar in the CHILD's own transcript "
        "directory; cannot name a session directory or transcript file.",
    ),
    # The child-attribution ledger (``session/subagent_ledger.py``) is the SAME
    # artifact shape one level in: its staged write puts a temp FILE beside a
    # FILE it then renames onto, inside the CHILD's own transcript directory
    # (``<child session dir>/subagent-lane-<job>.v1.json``). The receiver is a
    # receipt inside a directory that already exists — the module never creates,
    # renames or removes that directory, and the only path it names is the
    # child dir it was handed plus a fixed prefix and the job id.
    (
        "local_operator/session/subagent_ledger.py::_staged_write",
        "os.replace",
        "temp FILE -> <child session dir>/subagent-{lane,stop}-<job>.v1.json FILE",
    ),
    (
        "local_operator/session/subagent_ledger.py::_staged_write",
        "os.unlink",
        "clears the .tmp FILE this same call just created, when the write failed",
    ),
    (
        "local_operator/session/subagent_ledger.py::withdraw_lane_receipt",
        "<path>.unlink",
        "removes the lane-receipt FILE this build wrote on settle (never a directory)",
    ),
    (
        "local_operator/session/subagent_ledger.py::withdraw_stop_receipt",
        "<path>.unlink",
        "removes the stop-receipt FILE this build wrote (never a directory)",
    ),
    (
        "local_operator/harness/comms.py::SubagentComms.abandon_stop",
        "<path>.unlink",
        "withdraws the staged stop-receipt FILE when the cancel it attests to "
        "was refused (the path came from ledger.write_stop_receipt, a file)",
    ),
    (
        "local_operator/session/runtime/stop_ledger.py::_append",
        "os.replace",
        "logs/stop-sweeps.jsonl -> stop-sweeps.jsonl.1: a rotated FILE under "
        "config_dir()/logs, built from a fixed basename; no session id reaches it",
    ),
    (
        "local_operator/session/runtime/registry.py::_reap_dead_record",
        "os.replace",
        "runtime/<pid>.json -> runtime/reaped/<pid>.json; both run_dir()-derived",
    ),
    # The boot-record namespace (``run/host``, see ``journal.HOST_RUN_DIRNAME``)
    # is the one place the runtime's own instrumentation deletes anything, and it
    # is bounded by ``prune_boot_records`` rather than by the session-cleanup
    # guards for a reason the row has to justify: nothing here is derived from a
    # session id. The directory is the FIXED constant joined to the config root,
    # and the glob matches one level of ``*.json`` under it, so the only paths
    # this loop can name are boot records — a session directory is not reachable
    # from it, and a record of a LIVE pid is skipped whatever its age.
    (
        "local_operator/session/runtime/journal.py::prune_boot_records",
        "<path>.unlink",
        "boot records under <config>/run/host only; fixed dirname + one-level "
        "'*.json' glob, never a session path",
    ),
    (
        "local_operator/session/runtime/journal.py::clear_run_record",
        "<path>.unlink",
        "one run record FILE at <session_dir>/runtime-run.json, and only when its "
        "own run key matches the caller's; never a directory and never the transcript",
    ),
    # The viewer registry is the same staged-write shape as the session
    # registry above, one directory over (run/viewers rather than run/mobile)
    # and reaching sessions/ no more than that one does.
    (
        "local_operator/session/runtime/viewers.py::publish_viewer",
        "os.replace",
        "temp FILE -> run/viewers/<pid>.json",
    ),
    (
        "local_operator/session/runtime/viewers.py::publish_viewer",
        "os.unlink",
        "temp FILE -> run/viewers/<pid>.json",
    ),
    (
        "local_operator/session/runtime/inbox.py::_replace_remainder",
        "os.replace",
        "temp FILE -> inbox.jsonl inside the same session directory",
    ),
    (
        "local_operator/session/runtime/inbox.py::_replace_remainder",
        "<path>.unlink",
        "temp FILE -> inbox.jsonl inside the same session directory",
    ),
    (
        "local_operator/session/session.py::_replace_roster_sidecar",
        "os.replace",
        "temp FILE -> roster sidecar inside the same session directory",
    ),
    (
        "local_operator/session/session.py::_write_roster_sidecar",
        "<path>.unlink",
        "temp FILE -> roster sidecar inside the same session directory",
    ),
    (
        "local_operator/session/transcript.py::Transcript._replace_file",
        "os.replace",
        "compaction temp FILE -> transcript.jsonl inside the same session directory",
    ),
    (
        "local_operator/session/transcript.py::Transcript._replace_file",
        "<path>.unlink",
        "removes its own compaction temp FILE (transcript.jsonl.compact, a sibling "
        "of transcript.jsonl) when the prefix copy or replace fails, never a directory",
    ),
    (
        "local_operator/session/transcript.py::Transcript._rewrite_without_lines",
        "os.replace",
        "fold-on-open temp FILE (transcript.jsonl.fold) -> transcript.jsonl inside "
        "the same session directory",
    ),
    (
        "local_operator/session/transcript.py::Transcript._rewrite_without_lines",
        "<path>.unlink",
        "removes its own fold-on-open temp FILE (transcript.jsonl.fold), never a directory",
    ),
    (
        "local_operator/session_lease.py::_publish_claim",
        "os.replace",
        "synced .execution-lease.<generation>.tmp FILE -> .execution-lease FILE in the same "
        "session directory, only under the recovery lock after rechecking the exact dead claim",
    ),
    (
        "local_operator/session_lease.py::_stage_claim",
        "<path>.unlink",
        "unlinks only its O_EXCL-created .execution-lease.<generation>.tmp FILE, never the "
        "session directory or the lease pathname; not called after rename consumes the stage",
    ),
    # -- in-memory .replace(), not the filesystem ---------------------------
    (
        "local_operator/session/attached.py::AttachedSession._install_frontend",
        "<path>.replace",
        "store facade .replace()",
    ),
    (
        "local_operator/session/attached.py::AttachedSession._apply_frontend_facades",
        "<path>.replace",
        "facade .replace() on in-memory state",
        # jobs/comms (one call), wakes, monitors, mcp_servers: the fifth arrived
        # with the band's monitor snapshot, beside the wake scheduler's.
        5,
    ),
    (
        "local_operator/evaluation/runner/provider_client.py::ProviderModelClient._maybe_compact",
        "<path>.replace",
        "in-memory context .replace()",
    ),
    (
        "local_operator/evaluation/runner/provider_client.py"
        "::ProviderModelClient._shed_stale_turns",
        "<path>.replace",
        "in-memory context .replace()",
    ),
    (
        "local_operator/evaluation/runner/provider_client.py"
        "::ProviderModelClient._enforce_wire_fit",
        "<path>.replace",
        "in-memory context .replace()",
    ),
    # -- unlink/remove of FILES the same function owns (locks, caches, sidecars,
    #    temp files, install artefacts). A session directory is never the arg.
    # The pairing/pending files are daemon-owned state under the config root
    # (`browser/pairing.json`, `run/browser/pairing-pending.json`), never a
    # session directory. Since the allow-list landed these three calls replaced
    # the two that used to sit in `BridgeService._try_pair` (which now calls
    # `_drop_pending`) and `reset_pairing` (which now delegates to `revoke_all`),
    # so the keys moved with the code: revoking the last authorised identity
    # removes the pairing FILE, revoking everything removes both, and writing an
    # empty waiting-code map removes the pending FILE. Keyed per call rather than
    # per function, which is why a key that no longer has a call site fails the
    # audit.
    (
        "local_operator/browser_bridge/daemon.py::revoke_identity",
        "<path>.unlink",
        "pairing FILE, when the last identity is removed",
    ),
    (
        "local_operator/browser_bridge/daemon.py::revoke_all",
        "<path>.unlink",
        "pairing + pending-pair FILEs (`pair --reset`)",
    ),
    (
        "local_operator/browser_bridge/daemon.py::_write_pending",
        "<path>.unlink",
        "pending-pair FILE, when the last waiting code is retired",
    ),
    (
        "local_operator/browser_bridge/install.py::uninstall",
        "<path>.unlink",
        # 4, not 2: this root's own plist/unit, PLUS the registration a
        # pre-per-root build left under the shared default name. A config root
        # with a suffixed supervisor name inherits that file, and leaving it
        # behind made `uninstall` report success while the daemon kept running.
        # Both are supervisor config FILEs the user asked to remove — never a
        # session, transcript or state directory. Five calls because this daemon
        # has one registration FILE per platform (LaunchAgent plist, systemd
        # user unit, the recorded Windows task definition), plus the one a
        # pre-per-root build left behind.
        "plist/unit/task FILEs (own + one inherited from a pre-per-root build)",
        5,
    ),
    (
        "local_operator/browser_bridge/install.py::uninstall",
        "<path>.remove",
        "plist/unit FILEs; state_store.remove()",
    ),
    ("local_operator/browser_bridge/state.py::remove", "<path>.unlink", "bridge state FILE"),
    # node_host.py (`lop browser setup/uninstall` on a headless mesh node).
    # Every path it writes or removes is a FILE under `<config>/browser/`,
    # `~/.config/systemd/user/`, or a mkstemp/mkdtemp in the system temp dir —
    # none is derived from a session id or the sessions/ tree.
    (
        "local_operator/browser_bridge/node_host.py::_write_private",
        "os.replace",
        "mkstemp temp FILE onto the node record/unit/update manifest/signing key "
        "(<config>/browser/… or ~/.config/systemd/user/…); os.replace rejects a "
        "directory target",
    ),
    (
        "local_operator/browser_bridge/node_host.py::_write_private",
        "os.unlink",
        "its own mkstemp temp FILE, on a failed write",
    ),
    (
        "local_operator/browser_bridge/node_host.py::_Plan._sudo_install_file",
        "os.unlink",
        "its own NamedTemporaryFile in the system temp dir, after `sudo install`",
    ),
    (
        "local_operator/browser_bridge/node_host.py::setup",
        "shutil.rmtree",
        "the run's own tempfile.mkdtemp(prefix='lop-node-ext-') extension unpack "
        "dirs (plan.scratch), in the system temp dir",
    ),
    (
        "local_operator/browser_bridge/node_host.py::uninstall._remove_unit",
        "<path>.unlink",
        "the node browser's systemd user unit FILE (~/.config/systemd/user/…)",
    ),
    (
        "local_operator/evaluation/adapters/supervisor.py::discard_rescue",
        "os.unlink",
        "rescue FILE",
    ),
    (
        "local_operator/evaluation/evidence/store.py::_OSCalls.unlink",
        "os.unlink",
        "dir_fd-bound FILE unlink",
    ),
    # The orphan sweep (failure-diagnostic recovery). Both calls unlink a name
    # that `os.listdir(artifacts_fd)` returned, resolved with
    # `dir_fd=self._artifacts_fd`: the bundle's OWN `artifacts/` directory,
    # opened with `_DIR_FLAGS` under the bundle root and confined by openat
    # semantics. The two admissible shapes are this writer's staging file
    # (`.artifact.<32 hex>.tmp`) and a 64-hex artifact digest; neither is a
    # session directory or a transcript, both live one level under
    # `artifacts/`, and `unlink` cannot remove a directory at all (EISDIR).
    (
        "local_operator/evaluation/evidence/store.py"
        "::EvidenceWriter.discard_unreferenced_artifacts",
        "os.unlink",
        "dir_fd-confined to the bundle's artifacts/ dir; names are this writer's "
        ".artifact.*.tmp staging file or 64-hex artifact digests, never a session "
        "path, and unlink cannot remove a directory",
        2,
    ),
    (
        "local_operator/fork.py::consume_boot_prompt",
        "<path>.unlink",
        "one-shot boot-prompt sidecar FILE",
    ),
    (
        "local_operator/fork.py::consume_fork_boundary",
        "<path>.unlink",
        "one-shot fork-boundary sidecar FILE",
    ),
    # The failed-fork discard (LOH-9 S3). ``fork_dir`` is the directory THIS
    # call created and claimed one statement earlier, for a fork that does not
    # exist yet; nothing under it is the user's work, and the parent directory
    # is never named by this function. Removing it is how a refused roles copy
    # (over the byte bound, a symlink, an I/O error) avoids leaving a fork whose
    # inherited attachment points at no definitions.
    (
        "local_operator/fork.py::_discard_failed_fork",
        "shutil.rmtree",
        "the just-created, still-claimed destination fork dir only; parent never touched",
    ),
    # Publishing the roles copy: a staging directory inside the fork's OWN
    # directory is renamed onto ``<fork>/roles`` with one atomic os.replace.
    # Neither path can be an existing session: the fork dir was claimed above
    # and the name is the fixed ``roles`` child of it.
    (
        "local_operator/fork.py::_copy_roles_tree",
        "os.replace",
        "staging dir -> <fork>/roles inside the just-created fork; never a session dir",
    ),
    (
        "local_operator/fork.py::_copy_roles_tree",
        "shutil.rmtree",
        "only its own .roles-<hex> staging dir inside the fork dir on failure "
        "(three branches: bound crossed mid-copy, OSError, cancelled copy)",
        3,
    ),
    (
        "local_operator/mobile/install.py::uninstall",
        "<path>.unlink",
        "ONE registration FILE per platform: LaunchAgent plist, systemd user unit, "
        "or the recorded Windows task definition",
        3,
    ),
    (
        "local_operator/model/catalogue.py::_ListingFetchLease.acquire",
        "<path>.unlink",
        "lease FILE under the cache",
    ),
    (
        "local_operator/model/catalogue.py::_ListingFetchLease.release",
        "<path>.unlink",
        "lease FILE under the cache",
    ),
    (
        "local_operator/model/catalogue.py::_write_cache",
        "<path>.replace",
        "temp FILE -> cache FILE",
    ),
    ("local_operator/model/catalogue.py::_write_cache", "<path>.unlink", "temp FILE -> cache FILE"),
    ("local_operator/model/catalogue.py::invalidate", "<path>.unlink", "catalogue cache FILE"),
    (
        "local_operator/model/catalogue.py::invalidate_documents",
        "<path>.unlink",
        "catalogue cache FILEs",
    ),
    (
        "local_operator/model/catalogue.py::purge_legacy_documents",
        "<path>.unlink",
        "catalogue cache FILEs",
    ),
    (
        "local_operator/model/catalogue.py::purge_stranded_temp_files",
        "<path>.unlink",
        "catalogue temp FILEs",
    ),
    (
        "local_operator/multiplexer/markers.py::_FileBackend.retire",
        "<path>.unlink",
        "pane marker FILE",
    ),
    (
        "local_operator/session/retention.py::release_session",
        "<path>.unlink",
        ".session.pid marker FILE",
    ),
    # The update window's handover marker (2026-09-19): the outgoing runtime drops a
    # FILE beside the inbox so its successor can report the move as applied
    # (``types.UPDATING``). Both calls are built from ``update_window_path``, i.e.
    # ``<the passed session dir>/update-window.json`` — one fixed basename, no caller
    # input, no session id, and neither can name a DIRECTORY, so a session directory
    # is not reachable from either: the unlink removes only the marker itself.
    #
    # THE TEMPORARY IS A UNIQUE ``mkstemp`` NAME, not ``update-window.json.tmp``
    # (agent review round 1, MINOR 4): that one shared name measured 59 absent-or-
    # corrupt reads and 2374 failed writes when two runtimes served one session
    # directory, so the temp is now created by ``mkstemp`` with this fixed PREFIX
    # inside the same directory — still a fixed basename plus a random suffix from
    # the kernel, and still unable to name a directory.
    (
        "local_operator/session/runtime/inbox.py::write_update_window",
        "os.replace",
        "temp FILE -> update-window.json, both fixed names inside the session dir",
    ),
    (
        "local_operator/session/runtime/inbox.py::write_update_window",
        "os.unlink",
        "removes only this call's own mkstemp sidecar temp file",
    ),
    (
        "local_operator/session/runtime/inbox.py::clear_update_window",
        "<path>.unlink",
        "update-window.json marker FILE",
    ),
    (
        "local_operator/session/runtime/registry.py::scan",
        "<path>.unlink",
        "torn runtime/<pid>.json FILE; a DEAD record is moved to reaped/, not unlinked",
    ),
    (
        "local_operator/session/runtime/registry.py::unpublish",
        "<path>.unlink",
        "own runtime/<pid>.json FILE",
    ),
    (
        "local_operator/session/runtime/viewers.py::scan_viewers",
        "<path>.unlink",
        "stale or unparseable run/viewers/<pid>.json FILE",
        2,
    ),
    (
        "local_operator/session/runtime/viewers.py::unpublish_viewer",
        "<path>.unlink",
        "own run/viewers/<pid>.json FILE",
    ),
    # -- transcript index cache (derived, regenerable; never a session entry) --
    # Both paths are built from `config_dir()/cache/transcript_index/<sid>.json`
    # — the CACHE root beside `sessions/`, never inside a session directory —
    # and `_sweep_missing` refuses anything but a `*.json` FILE whose session
    # directory is already gone: it unlinks the FILE, never a directory.
    (
        "local_operator/session/transcript_index.py::write_index",
        "<path>.replace",
        "temp FILE -> transcript index FILE under the cache root",
    ),
    (
        "local_operator/session/transcript_index.py::_sweep_missing",
        "<path>.unlink",
        "a *.json cache FILE whose session directory is gone; suffix-guarded",
    ),
    # The incremental store (snapshot + delta beside the head) lives in the same
    # cache directory. `_publish_store` renames its own staged snapshot temp onto
    # a `<sid>.snap.<32-hex>.snapshot` FILE and unlinks that temp on failure;
    # `_retire` unlinks only names matching `_STORE_FILE` (that exact snapshot or
    # delta FILE shape) for the head it just superseded. None is a directory, and
    # every path is the cache root + a fixed shape, never a `sessions/` path.
    (
        "local_operator/session/transcript_index.py::_publish_store",
        "<path>.replace",
        "staged temp FILE -> <sid>.snap.<hex>.snapshot store FILE under the cache root",
    ),
    (
        "local_operator/session/transcript_index.py::_publish_store",
        "<path>.unlink",
        "only its own staged snapshot temp FILE when the rename did not land",
    ),
    (
        "local_operator/session/transcript_index.py::_retire",
        "<path>.unlink",
        "superseded <sid>.snap/.delta store FILEs (_STORE_FILE) and this session's "
        "orphaned staged-snapshot temp FILEs (_STAGED_FILE, dead pid or past grace)",
        2,
    ),
    (
        "local_operator/session/transcript.py::Transcript._write_entries",
        "<path>.unlink",
        "rollback of a half-written rebuild of the transcript FILE it just opened",
    ),
    (
        "local_operator/session_lease.py::SessionLease.release",
        "<path>.unlink",
        "own lease + mirror FILEs",
        2,
    ),
    (
        "local_operator/session_lease.py::reap_proven_dead_session_claim",
        "<path>.unlink",
        "a dead owner's lease + mirror FILEs; the directory is kept (QA N1)",
        2,
    ),
    (
        "local_operator/tools/group_reaper.py::_rewrite_without_pgid_locked",
        "<path>.unlink",
        "pgid ledger FILE",
    ),
    ("local_operator/tools/group_reaper.py::_safe_unlink", "<path>.unlink", "pgid ledger FILE"),
    ("local_operator/tools/group_reaper.py::kill_own_groups", "<path>.unlink", "pgid ledger FILE"),
    ("local_operator/tools/spill.py::SpillStore._remove", "<path>.unlink", "spill FILE"),
    # The notifier's own files under <config_dir>/notifier/: a build lock, the
    # terminal memory and the --action probe cache, each built from
    # ``config_dir()`` plus a fixed basename — none can name a path under
    # sessions/. The ``_build_in_background`` rows that stood here moved when
    # the single-builder rework split the marker into claim/release.
    (
        "local_operator/tui/notifier_app/__init__.py::_claim_build_lock",
        "<path>.unlink",
        "stale build-marker FILE <config_dir>/notifier/.building; config-dir lock",
    ),
    (
        "local_operator/tui/notifier_app/__init__.py::_release_build_lock",
        "<path>.unlink",
        "build-marker FILE <config_dir>/notifier/.building; config-dir lock",
    ),
    (
        "local_operator/spawn/remembered.py::remember",
        "os.replace",
        "Atomic write of <config_dir>/notifier/last-terminal.json; config-dir FILE",
    ),
    (
        "local_operator/spawn/remembered.py::forget",
        "<path>.unlink",
        "Removes <config_dir>/notifier/last-terminal.json; config-dir FILE",
    ),
    (
        "local_operator/tui/notify.py::_write_persisted_action_support",
        "os.replace",
        "Atomic write of <config_dir>/notifier/notify-send-actions.json; config-dir FILE",
    ),
    ("local_operator/tunnels/cli.py::dispatch", "<path>.unlink", "tunnel pid/state FILEs", 2),
    ("local_operator/tunnels/install.py::uninstall", "<path>.unlink", "plist FILE"),
    ("local_operator/tunnels/service.py::run", "<path>.unlink", "tunnel pid/state FILEs", 2),
    (
        "local_operator/tunnels/service.py::run.start_cloudflared",
        "<path>.unlink",
        "tunnel cloudflared.pid FILE",
    ),
    (
        "local_operator/tunnels/service.py::run.reconcile_cloudflared",
        "<path>.unlink",
        "tunnel cloudflared.pid/.token FILEs",
        2,
    ),
    (
        "local_operator/tunnels/config.py::record_relay_offer",
        "<path>.unlink",
        "tunnel relay-offered marker FILE",
    ),
    # The generation layout's own trees and pointer. Every path in this block is
    # built from ``stable_root()`` (``~/.local/share/lop``, from ``Path.home()``)
    # plus a timestamped generation id this module chose, or from
    # ``~/.local/bin``: NONE of them is derived from a session id, a config dir,
    # or other caller input, so none can name a path under the session store.
    #
    # ``_remove_tree`` is the sharpest of them and is confined by construction:
    # its every caller passes either (a) a generation this module RESERVED with
    # ``os.mkdir`` earlier in the same call, or (b) an entry of
    # ``generations_dir().iterdir()`` after ``wanted`` has been subtracted —
    # i.e. a sibling of the reserved name. A record's ``install_root`` is only
    # ever read to ADD to ``wanted`` (protecting a generation), never to choose
    # a path to delete, which is why a hostile record cannot redirect it.
    # The BTM launcher plant: every path is ``launcher_bundle_path()`` (a fixed
    # name under ``<stable root>/bin``) or a ``mkdtemp`` staging dir this call
    # created beside it. No session id, config dir or caller input reaches them.
    (
        "local_operator/update.py::ensure_daemon_launcher",
        "os.rename",
        "Swaps <stable>/bin/Local Operator.lopruntime with this call's own staging "
        "copy (aside, publish, and restore on failure)",
        3,
    ),
    (
        "local_operator/update.py::ensure_daemon_launcher",
        "shutil.rmtree",
        "Removes this call's own mkdtemp staging dir under <stable>/bin",
        1,
    ),
    (
        "local_operator/update.py::_sweep_legacy_episode_plists",
        "<path>.unlink",
        "Deletes a ~/Library/LaunchAgents/com.damian.lop-episode.*.plist FILE "
        "(globbed by fixed prefix, never a directory, never under sessions/)",
        1,
    ),
    (
        "local_operator/procname.py::publish_team_runtime_result",
        "os.rename",
        "Moves an unmarked <runtime root>/<key>-team tree aside to <key>-team.dead.<pid>."
        "<thread>, the plant-scratch name _sweep_orphan_plants reclaims",
        1,
    ),
    (
        "local_operator/update.py::_remove_tree_unlocked",
        "shutil.rmtree",
        "<stable>/generations/<id> — reserved/listed generations only; the owned "
        "transaction wrapper retains current and live attempts before this same deletion",
        1,
    ),
    (
        "local_operator/update.py::check_latest",
        "<path>.unlink",
        "The PyPI version cache file (_cache_path: <cache>/pypi-local-operator.json), "
        "dropped when an answered read proves the cached release not downloadable; "
        "a fixed basename under the cache dir — never a session path",
    ),
    (
        "local_operator/update.py::_undo_migration",
        "<path>.unlink",
        "<stable>/current pointer and <stable>/bin/python3 shim, undone on a failed migration",
        2,
    ),
    (
        "local_operator/update.py::_sweep_staging_links",
        "<path>.unlink",
        "<stable>/current.tmp-<pid> SYMLINK left by an interrupted flip; the stable root, aged",
    ),
    (
        "local_operator/update.py::_write_executable",
        "os.rename",
        "temp FILE -> <stable>/bin/<name>; the shim is a FILE, the dir is never moved",
    ),
    (
        "local_operator/update.py::_write_executable",
        "<path>.unlink",
        "cleanup of this function's own mkstemp temp FILE beside the shim",
    ),
    (
        "local_operator/update.py::_download_candidate_artifact",
        "<path>.rename",
        "owned staged regular wheel FILE -> reserved generation/artifact FILE after SHA256; "
        "never a session directory",
        1,
    ),
    (
        "local_operator/update.py::_download_candidate_artifact",
        "<path>.unlink",
        "failed owned temporary artifact FILE only; unlink cannot remove a directory",
        1,
    ),
    # Node-local install attempt records, not session directories. Registration
    # replaces a staged regular JSON FILE; retirement unlinks only that FILE
    # after nonce/PID ownership checks. Exact operation counts stay enforced.
    (
        "local_operator/install_transaction.py::register_attempt",
        "<path>.replace",
        "owned staged JSON FILE -> INSTALLROOT/generation/.install-attempt.json FILE; "
        "not a sessions/ path, and file replacement cannot replace a directory",
        1,
    ),
    (
        "local_operator/install_transaction.py::finish_attempt",
        "<path>.unlink",
        "nonce/PID-validated INSTALLROOT/generation attempt FILE only; unlink refuses directories",
        1,
    ),
    # Windows' in-place update. Everything is under INSTALLROOT/swap/<attempt>, in
    # ``sys.prefix`` (uv's environment for lop), or a launcher FILE beside ``lop.exe``;
    # none of them holds a sessions/ directory.
    (
        "local_operator/windows_install.py::replace_running_install",
        "shutil.rmtree",
        "this attempt's own INSTALLROOT/swap/<attempt>, before anything of lop was moved there",
        1,
    ),
    (
        "local_operator/windows_install.py::_rehearse",
        "shutil.rmtree",
        "the trial install this call just made at INSTALLROOT/swap/<attempt>/new",
        1,
    ),
    (
        "local_operator/windows_install.py::_Swap.settle",
        "<path>.unlink",
        "FILES: the journal of a swap it just settled, under INSTALLROOT/swap/<attempt>",
        1,
    ),
    (
        "local_operator/windows_install.py::_Swap._remove_stubs",
        "<path>.unlink",
        "FILES: the lop.cmd stand-ins this swap wrote beside lop.exe",
        1,
    ),
    (
        "local_operator/windows_install.py::restore_previous",
        "<path>.unlink",
        "FILE: the accepted swap's journal under INSTALLROOT/swap/<attempt>, only after the "
        "restored tree passed its health check",
        1,
    ),
    (
        "local_operator/windows_install.py::_discard",
        "<path>.unlink",
        "a settled attempt's python.exe FILE under INSTALLROOT/swap; proves it is not running",
        1,
    ),
    (
        "local_operator/windows_install.py::_discard",
        "shutil.rmtree",
        "a settled attempt's INSTALLROOT/swap/<attempt>, once nothing runs from it",
        1,
    ),
    (
        "local_operator/windows_install.py::_move",
        "os.rename",
        "lop's own uv environment and launchers, between their place and INSTALLROOT/swap",
        1,
    ),
    (
        "local_operator/windows_install.py::_move",
        "os.rmdir",
        "a folder of that environment just emptied; rmdir refuses one with anything in it",
        1,
    ),
    # The durable update-operation RECORD: an atomic staged-FILE write under the
    # node-local INSTALLROOT/.update-operations directory, never a session store.
    # Both calls are dir_fd-relative to the O_NOFOLLOW/O_DIRECTORY handle this
    # function validates by (st_dev, st_ino, st_uid) before writing, and both
    # name a regular JSON FILE — the staged temp and the record — so neither can
    # remove a directory.
    (
        "local_operator/install_transaction.py::_persist_operation",
        "os.replace",
        "staged operation JSON FILE -> INSTALLROOT/.update-operations/<id>.json FILE; "
        "dir_fd-relative to a validated non-session directory, and replace cannot remove one",
    ),
    (
        "local_operator/install_transaction.py::_persist_operation",
        "os.unlink",
        "the staged operation temp FILE only (FileNotFoundError suppressed); unlink refuses "
        "directories",
    ),
    # Legacy recovery-manifest restore/capture: the same node-local INSTALLROOT
    # authority. ``_write_exclusive`` holds ONE ``O_DIRECTORY|O_NOFOLLOW`` fd on
    # INSTALLROOT/.update-operations (or the content store outside it) and unlinks,
    # through that fd, only the ``.<uuid>.restore.tmp`` name it created itself.
    (
        "local_operator/recovery_manifest.py::_write_exclusive",
        "os.unlink",
        "its own staged ``.<uuid>.restore.tmp`` FILE only, dir_fd-relative to a validated "
        "INSTALLROOT/.update-operations (or content-store) directory opened O_NOFOLLOW; "
        "never a sessions/ path, and unlink refuses directories",
    ),
    # Recovery-record rotation (operator request 2026-11-16: the store must rotate
    # so users never hit the 256-record cap). ``_move_entry`` is the ONE rename
    # for retirement and restore: a record FILE between INSTALLROOT/.update-
    # operations[-v2]/ and INSTALLROOT/.update-operations-archive/, both inside
    # the canonical install root, never replacing an existing name. ``_age_archive``
    # is the ONE deletion: archive entries past 30 days or beyond 512, matched by
    # the archive's own ``<ms>.<v1|v2>.<id>.json`` name, regular FILES only,
    # through one validated O_DIRECTORY|O_NOFOLLOW fd on that archive.
    (
        "local_operator/install_transaction.py::_move_entry",
        "os.rename",
        "one recovery-record FILE between an INSTALLROOT operation namespace and the "
        "in-root archive (both owned, non-symlink directories under the install root); "
        "refuses an existing target, never a sessions/ path",
    ),
    (
        "local_operator/install_transaction.py::_age_archive",
        "os.unlink",
        "archive-aging only: expired or over-count INSTALLROOT/.update-operations-archive "
        "record FILES matching the archive's own entry pattern, dir_fd-relative to the "
        "validated archive directory; S_ISREG-checked first, never a sessions/ path",
    ),
    # Candidate publication: the same node-local generation authority. The replace
    # swaps a staged regular FILE onto the attempt FILE, and the unlink removes
    # only that staged temp; ``generation`` is an INSTALLROOT/generations/<id> tree
    # and neither name is ever a session directory or derived from a session id.
    (
        "local_operator/install_transaction.py::preserve_publication",
        "<path>.replace",
        "owned staged attempt JSON FILE -> INSTALLROOT/generation attempt FILE; "
        "file replacement cannot replace a directory",
    ),
    (
        "local_operator/install_transaction.py::preserve_publication",
        "<path>.unlink",
        "the staged attempt temp FILE only (missing_ok); unlink refuses directories",
    ),
    # The bootstrap snapshot cleanup: ``snapshot.temporary`` is set ONLY by
    # ``resolve_snapshot``'s own ``tempfile.mkdtemp(prefix="lop-snapshot-")``
    # archive, so this rmtree removes a directory THIS module created under the
    # system temp root — never a session directory, a config root, or any
    # caller-supplied source tree (the ``temporary`` flag is the guard).
    (
        "local_operator/update_bootstrap.py::controller",
        "shutil.rmtree",
        "resolve_snapshot's own creator-owned temporary archive dir (temporary=True); "
        "never a user source/installed generation and never under sessions/",
    ),
    ("local_operator/update.py::_write_cache", "<path>.replace", "temp FILE -> update cache FILE"),
    ("local_operator/update.py::_write_cache", "<path>.unlink", "temp FILE -> update cache FILE"),
    # The background daemon-refresh hand-off (PR #4004). Its run directories live
    # under ``_refresh_runs_root()`` = ``<config>/update/refresh``, created by
    # ``tempfile.mkdtemp(dir=<that root>)``; no session id or caller-supplied path
    # names either target. The rmtree is confined IN the function, not by its
    # caller: it refuses a symlink, anything whose resolved parent is not the
    # resolved runs root, and any name that is not ``<unit>-<stamp>-<suffix>``
    # for the unit being pruned (``test_update_refresh_handoff.py`` pins each
    # refusal with a crafted path).
    (
        "local_operator/update.py::_remove_refresh_run",
        "shutil.rmtree",
        "<config>/update/refresh/<unit>-<stamp>-<suffix> ENDED run dir only; refuses symlinks, "
        "non-children of the resolved runs root and non-run names — never under sessions/",
        1,
    ),
    (
        "local_operator/update.py::_write_run_meta",
        "os.replace",
        "<run dir>/spec.json.tmp FILE -> <run dir>/spec.json FILE inside the refresh run dir "
        "this update just mkdtemp'd under <config>/update/refresh; replace cannot remove a dir",
        1,
    ),
    # The install-provenance marker, written atomically after an upgrade. Both
    # calls are confined to the temp file this function itself created with
    # ``mkstemp`` inside the INSTALL prefix (a uv tool root), and the rename
    # target is the single FILE ``<prefix>/.lop-source``. Neither name is ever
    # derived from a session path, and the install prefix is not under the
    # session store.
    (
        "local_operator/update.py::write_source_marker",
        "<path>.replace",
        "temp FILE -> .lop-source FILE in the install prefix",
    ),
    (
        "local_operator/update.py::write_source_marker",
        "<path>.unlink",
        "cleanup of this function's own mkstemp temp FILE",
    ),
    (
        "local_operator/wakes/install.py::ensure_supervisor_installed",
        "<path>.unlink",
        "the fixed .wake-supervisor-uninstalled FILE at the store root, cleared on rearm",
    ),
    (
        "local_operator/wakes/install.py::_uninstall_locked",
        "<path>.unlink",
        "the LaunchAgent plist, or the systemd SERVICE + TIMER units, or the "
        "recorded Windows task definition — one platform's set, never a directory",
        4,
    ),
    ("local_operator/wakes/store.py::remove_entry", "<path>.unlink", "wakes/<id>.json FILE"),
    # The spooled-turn store is the third of the supervisor's own state files
    # (`local_operator/wakes/spooled.py`), beside the index and the ledger and
    # with the same shape: every path is `<config>/wakes/spooled/<session-id>.json`
    # built from the config dir plus a FIXED suffix, and the id reaches it only as
    # a filename (from a session directory's own name, or from this directory's
    # listing), so it can carry no separator. Nothing in the module walks,
    # renames or removes a directory, under `sessions/` or anywhere else.
    (
        "local_operator/wakes/spooled.py::_write",
        "os.replace",
        "temp FILE -> wakes/spooled/<id>.json",
    ),
    # The generation-guarded clear's one unlink: the SAME `<id>.json` FILE the
    # row above writes, removed only after the caller's generation and authority
    # predicates pass under the same mutex. The path is built from the store
    # directory plus the validated id, so it cannot name a directory.
    (
        "local_operator/wakes/spooled.py::_clear_guarded",
        "<path>.unlink",
        "wakes/spooled/<id>.json FILE",
    ),
    # The inbox batch commit stages its rewrite as a temp FILE in the session
    # directory it was handed, then renames it over `inbox.jsonl`; the unlink
    # below removes that temp only on the failure path. Neither can reach a
    # session DIRECTORY: both paths are `session_dir / <fixed name>` where the
    # session dir identity was checked when the batch was claimed.
    (
        "local_operator/session/runtime/inbox.py::commit_inbox_batch",
        "os.replace",
        "temp FILE -> sessions/<id>/inbox.jsonl",
    ),
    (
        "local_operator/session/runtime/inbox.py::commit_inbox_batch",
        "os.unlink",
        "temp FILE -> sessions/<id>/.inbox-commit-<n>.tmp",
    ),
    # The wake-trigger layer is the supervisor's FOURTH state family
    # (`local_operator/wakes/triggers/`), beside the index, the ledger and the
    # spool, and with the same shape: every path is `<config>/wakes/triggers/`
    # plus a FIXED suffix (`state.json`, `settings.json`,
    # `pending/<target-id>.json`), built from the config dir the caller passes,
    # and a target id reaches it only as a filename, so it can carry no
    # separator. Nothing in the package walks, renames or removes a directory,
    # under `sessions/` or anywhere else; the two `unlink`s drop ONE record
    # FILE each (the consumed record, and the TTL-expired one).
    (
        "local_operator/wakes/triggers/__init__.py::_write_json",
        "os.replace",
        "temp FILE -> wakes/triggers/<name>.json",
    ),
    (
        "local_operator/wakes/triggers/__init__.py::settle",
        "<path>.unlink",
        "wakes/triggers/pending/<target-id>.json FILE",
    ),
    (
        "local_operator/wakes/triggers/__init__.py::reconcile",
        "<path>.unlink",
        "wakes/triggers/pending/<target-id>.json FILE (expired record)",
    ),
    ("local_operator/web_fetch/service.py::_prune_cache", "<path>.unlink", "fetch cache FILEs"),
    # -- container/in-memory .remove()/.replace(), not the filesystem --------
    (
        "local_operator/browser_bridge/daemon.py::BridgeService.shutdown",
        "<path>.remove",
        "state_store.remove() FILE",
    ),
    (
        "local_operator/config_watch.py::ConfigWatcher.subscribe.unsubscribe",
        "<path>.remove",
        "list.remove(listener)",
    ),
    (
        # The startup notice queue's display half (#2060):
        # ``clear_pending_seed_notices`` removes the lines it just DISPLAYED
        # from a ``list[str]`` of queued message strings — the receiver is a
        # container of notices, never a filesystem path. The file the queue
        # lives in (``<config_dir>/.seed-notices.json``) is written through
        # ordinary text I/O as a fixed basename beside ``sessions/``.
        "local_operator/agent_profiles.py::clear_pending_seed_notices",
        "<path>.remove",
        "list.remove(displayed notice line); the receiver is a list[str], never a filesystem path",
    ),
    (
        "local_operator/evaluation/adapters/discovery.py::_verified_imports",
        "<path>.remove",
        "sys.meta_path.remove",
    ),
    (
        "local_operator/session/frontend_state.py::FrontendStateStore.checkpoint",
        "<path>.replace",
        "in-memory .replace",
    ),
    (
        # ``_register`` rather than ``subscribe``: every entry point admits its
        # callback through this one private method (it takes the state reference
        # under the same lock as the append), so the closure that removes it is
        # qualified here. The receiver is ``self._subscribers``, a
        # ``list[Callable]``; ``.remove(callback)`` drops a listener, never a path.
        "local_operator/session/frontend_state.py::FrontendStateStore._register.unsubscribe",
        "<path>.remove",
        "list.remove(listener)",
    ),
    (
        "local_operator/session/runtime/launch.py::engage_runtime",
        "<path>.unlink",
        "the spawn CAPTURE FILE, built at "
        "Path(tempfile.gettempdir())/lop-runtime-<session>-<uuid8>.log and held in a "
        "local: never under the config dir, so it cannot name a session directory",
        # Four exits from the engage loop, each disposing of the same local: the
        # candidate became the owner, a spawn died and its reason was read, the
        # spawn cap was reached, and the deadline expired. All four unlink the
        # same tempdir path, so they share one argument rather than four.
        4,
    ),
    (
        "local_operator/session/runtime/serving.py::ServingSessionHandle._cancel_loop_turn",
        "<path>.remove",
        "self._prompt_queue.remove(command): deque[_PromptCommand].remove, dropping "
        "one queued in-memory prompt so a cancelled loop leaves no iteration behind",
    ),
    (
        "local_operator/session/frontend_state.py::SnapshotJobs.__init__",
        "<path>.replace",
        "in-memory .replace",
    ),
    (
        "local_operator/session/frontend_state.py::SnapshotMcpManager.__init__",
        "<path>.replace",
        "in-memory .replace",
    ),
    (
        # The monitor band's viewer twin of the row above: ``__init__`` delegates
        # to ``replace``, which rebuilds two in-memory collections from canonical
        # ``monitors`` rows and holds no path at all.
        "local_operator/session/frontend_state.py::SnapshotMonitorScheduler.__init__",
        "<path>.replace",
        "in-memory .replace",
    ),
    (
        "local_operator/session/frontend_state.py::SnapshotSubagentComms.__init__",
        "<path>.replace",
        "in-memory .replace",
    ),
    (
        "local_operator/session/frontend_state.py::SnapshotWakeScheduler.__init__",
        "<path>.replace",
        "in-memory .replace",
    ),
    (
        "local_operator/session/attached.py::AttachedSession.subscribe.unsubscribe",
        "<path>.remove",
        "list.remove",
    ),
    (
        "local_operator/session/session.py::Session.subscribe._unsubscribe",
        "<path>.remove",
        "list.remove",
    ),
    (
        "local_operator/session/session.py::Session.subscribe_presentation.unsubscribe",
        "<path>.remove",
        "list.remove",
    ),
    (
        "local_operator/session/session.py::Session.subscribe_rejected_steering.unsubscribe",
        "<path>.remove",
        "list.remove",
    ),
    (
        "local_operator/session/session.py::_paired_prefix",
        "<path>.remove",
        "set.remove(tool_call_id)",
    ),
    (
        # The durable-row observer stores callbacks in _commit_handlers, a
        # list[Callable]. Unsubscribing removes only that in-memory callback;
        # the receiver cannot name a path or remove a session directory.
        "local_operator/session/transcript.py::Transcript.subscribe_commits.unsubscribe",
        "<path>.remove",
        "self._commit_handlers: list[Callable].remove(handler), never a filesystem path",
    ),
    (
        "local_operator/session/transcript.py::Transcript.subscribe_admitted_commands.unsubscribe",
        "<path>.remove",
        "list.remove",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_import_view",
        "<path>.remove",
        "widget.remove()",
    ),
    (
        "local_operator/harness_import/service.py::HarnessImportService._create",
        "shutil.rmtree",
        "only a target this call created, with no transcript row committed",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_org_chart_view",
        "<path>.remove",
        "widget.remove()",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_projects_view",
        "<path>.remove",
        "widget.remove()",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_file_viewer",
        "<path>.remove",
        "Textual FileViewer.remove unmounts the page; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_agent_form",
        "<path>.remove",
        "Textual AgentFormPage.remove unmounts the page; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_team_form",
        "<path>.remove",
        "Textual TeamFormPage.remove unmounts the page; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_notifications_view",
        "<path>.remove",
        "Textual NotificationsView.remove unmounts the page; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_review_view",
        "<path>.remove",
        "Textual ReviewView.remove unmounts the page; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_schedule_view",
        "<path>.remove",
        "Textual ScheduleView.remove unmounts the page; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_settings_view",
        "<path>.remove",
        "widget.remove()",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_subagent_view",
        "<path>.remove",
        "widget.remove()",
    ),
    (
        # The /community page, one mode over from the settings page: `view` is
        # the mounted CommunityView widget held in `_community_view`.
        "local_operator/tui/app.py::OperatorApp._close_community_view",
        "<path>.remove",
        "Textual CommunityView.remove unmounts the page; no filesystem path",
    ),
    (
        # The /community page remembers the last-viewed org. Both paths are
        # built from the config dir plus fixed literals
        # (`<config>/community/org_selection.json` and its `.tmp` sibling); no
        # caller input reaches either, and `sessions/` is never named.
        "local_operator/tui/community_backend.py::LiveCommunityBackend.remember_selection",
        "os.replace",
        "atomic write of the FILE <config>/community/org_selection.json from its .tmp "
        "sibling; fixed literal path, never under sessions/",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._recall_queued_steers",
        "<path>.remove",
        "widget.remove() / list.remove",
        3,
    ),
    (
        # ``self._held_child_steers.remove(entry)``: a LIST of held composer
        # steers to a child (docs/SUBAGENT_COMPOSER.md §4); no path is involved.
        "local_operator/tui/app.py::OperatorApp._recall_child_steer",
        "<path>.remove",
        "list.remove on the held child-steer tuples",
    ),
    ("local_operator/tui/app.py::OperatorApp._unmount_prompt", "<path>.remove", "widget.remove()"),
    (
        "local_operator/tui/widgets/image_grid_block.py::ImageGridBlock.refit_width",
        "<path>.remove",
        "widget.remove() on old Textual child widgets during reflow, never filesystem",
    ),
    (
        "local_operator/tui/widgets/subagent_panel.py::SubagentPanel._sync_rows",
        "<path>.remove",
        "widget.remove()",
    ),
    (
        "local_operator/tui/widgets/transcript.py::TranscriptView.clear_blocks",
        "<path>.remove",
        "widget.remove()",
    ),
    (
        "local_operator/tui/widgets/transcript.py::TranscriptView.remove_block",
        "<path>.remove",
        "widget.remove()",
        2,
    ),
    (
        "local_operator/tui/tool_fold.py::ToolFoldLayer._remove_bar",
        "<path>.remove",
        "widget.remove() on a FoldBarBlock the layer mounted; no filesystem path",
    ),
    (
        "local_operator/tui/tool_fold.py::ToolFoldLayer._remove_foot",
        "<path>.remove",
        "widget.remove() on a TurnFootBlock the layer mounted; no filesystem path",
    ),
    (
        "local_operator/mcp/credentials.py::store_credentials.persist",
        "<path>.remove",
        "list.remove(key) — drops a written id from the failed-ids list",
    ),
    # The clipboard scratch probe (2026-09-17). `_probe_scratch_errno` creates
    # ONE file per candidate base with `mkstemp` and unlinks that same file
    # immediately, because `tempfile` throws away the errno of the refusal that
    # matters: on a full volume it collapses `Errno 28` into
    # `FileNotFoundError: No usable temporary directory found in [...]`, which
    # named directories that existed and cost the operator a TUI session (the
    # read runs on `ctrl+v` and must never raise). The name it unlinks is the
    # one `mkstemp` generated and returned inside `$TMPDIR` — or `/tmp`, or
    # Windows' `TEMP`/`TMP` — so it comes from the OS's scratch lookup and never
    # from a caller, a config dir or a session id; the call is `unlink`, which
    # takes files, and its argument is a scratch file, never a directory.
    (
        "local_operator/clipboard.py::_probe_scratch_errno",
        "os.unlink",
        "Removes only the probe FILE mkstemp just created in a scratch base "
        "($TMPDIR//tmp-class); never a directory, never under sessions/",
    ),
    # -- the supervisor layer's file removals (2026-09-18) --------------------
    # Making the four daemons work off macOS (a systemd user unit, a Task
    # Scheduler task) added file removals in the shared supervisor module and in
    # the password store. Every path in this block is one of:
    #
    #   * a supervisor REGISTRATION FILE the user asked to remove —
    #     `~/.config/systemd/user/<unit>`, `~/Library/LaunchAgents/<label>.plist`,
    #     or the task definition this installer wrote under the CONFIG ROOT;
    #   * a PASSWORD FILE in the config root's `mobile/` directory, removed by an
    #     explicit `uninstall --purge`;
    #   * the temp FILE `tempfile` just created and returned inside `create_task`.
    #
    # None of them is derived from a session id, a transcript path, or any
    # caller-supplied name, and none can name a DIRECTORY: the registration paths
    # are built from a fixed unit/label name plus the real home or the config
    # root, and the unlink calls are `missing_ok=True` no-ops on an absent file.
    (
        "local_operator/supervisors.py::create_task",
        "<path>.unlink",
        "the temp task-definition FILE mkstemp just created, removed in a finally",
    ),
    (
        "local_operator/mobile/auth.py::_store_secret_tool",
        "<path>.unlink",
        "the plaintext password FILE a keyring write just superseded",
    ),
    (
        "local_operator/mobile/auth.py::delete_password",
        "<path>.unlink",
        "the password FILEs (0600 fallback + DPAPI blob) that --purge removes",
    ),
    (
        "local_operator/tunnels/install.py::_uninstall_task",
        "<path>.unlink",
        "our recorded copy of the Windows task definition FILE",
    ),
    # Both rows below arrived independently and BOTH are kept: each side
    # appended its own entry to this tuple, so the union is the resolution —
    # neither row supersedes the other and dropping either would let a real
    # removal go unallow-listed (the guard would fail, not silently pass).
    # The phone web bundle's refused build (2026-09-19). The call removes
    # `<web>/dist` and nothing else: `web_dir` is `Path(__file__).parent /
    # "web"` for this install, or the snapshot tree the updater is about to
    # install, and the removed path is always that tree's `dist/` — a vite
    # artifact the build itself just wrote, dropped when the bundle guard
    # refuses it so a utility-less stylesheet cannot be served as "built".
    # Never derived from a session id, the config dir, or caller input, and the
    # argument always ends in "dist" (`_dist_dir`). One row because the removal
    # has one owner (`_discard_bundle`) rather than three call sites.
    (
        "local_operator/mobile/install.py::_discard_bundle",
        "shutil.rmtree",
        "Drops <web>/dist after the bundle guard refuses it; web_dir is package/snapshot-derived",
    ),
    # The tunnel connector's park record (2026-09-19). `state.clear()` unlinks
    # `tunnel/state.json` when the condition it describes is over — the connector
    # is serving again, or retrying, or the operator stopped the tunnel — because
    # every surface (the terminal's notice, `lop tunnel status`, the desktop
    # route) reads that file as the truth about a process none of them can see,
    # and a park that outlived its condition would have all of them describing a
    # connector that is not parked. The path is `config.directory()` + a fixed
    # basename: that is `$LOCAL_OPERATOR_CONFIG_DIR` (or `~/.local-operator`),
    # never a session id, never a caller, and never a directory under
    # `sessions/`; `unlink` takes the one FILE the connector itself wrote.
    (
        "local_operator/tunnels/state.py::clear",
        "<path>.unlink",
        "Removes only the park FILE tunnel/state.json under the config dir; "
        "never a directory, never under sessions/",
    ),
    # The tunnel remedies' own config-dir files (#3945, 2026-11-14). Both paths
    # are the tunnel `config.directory()` plus a FIXED basename, exactly like
    # `state.clear` above — never a session id, never caller input, never under
    # `sessions/`. `invalidate_refinement` drops the cached inactive-cause FILE
    # (`inactive-cause.json`) once a connect succeeds or setup runs, so a stale
    # "suspended"/"billing" cause cannot outlive the state it described.
    # `_bound_auto_setup_log` rotates `auto-setup.log` -> `.1` before each
    # post-sign-in spawn (the child writes the file directly, so no logging
    # handler can rotate it); source and target are both that fixed basename.
    (
        "local_operator/tunnels/service.py::invalidate_refinement",
        "<path>.unlink",
        "Removes only the inactive-cause.json cache FILE under the tunnel config dir; "
        "never a directory, never under sessions/",
    ),
    (
        "local_operator/tunnels/install.py::_bound_auto_setup_log",
        "os.replace",
        "Rotates the auto-setup.log FILE to auto-setup.log.N under the tunnel config dir; "
        "never a directory, never under sessions/",
    ),
    # The UI browser host's health-probe failure log (2026-11-15). Source and
    # target are `ensure_log_dir()` joined to the fixed basename
    # `HEALTH_FAILURE_LOG_NAME` and that name + ".1" — no session id, no caller
    # input — so the rotation can only displace that one log FILE.
    (
        "local_operator/ui_browser/backend.py::_open_health_log_for_append",
        "os.replace",
        "Rotates the browser-health.log FILE to browser-health.log.1 under log_dir(); "
        "both names are fixed constants, never a directory, never under sessions/",
    ),
    # The stall watchdog's own dump files (2026-09-20). `dump_path` composes
    # these from `paths.log_dir()` and an int pid ALONE — never a session id,
    # never a `sessions/` path, never caller input — so neither call can name a
    # session file. `arm` removes the header IT just wrote when the timer could
    # not be armed (a header left there reads as an armed runtime), and `disarm`
    # removes the file of a clean exit, which is what makes a surviving file mean
    # the process died without disarming. The module docstring argues both, and
    # the alternative — leave the file and carry the outcome in its content —
    # accumulates one file per runtime process with nothing to prune them.
    (
        "local_operator/session/runtime/stall_watchdog.py::arm",
        "<path>.unlink",
        "log_dir()+pid FILEs of THIS pid: the header this call just created (a header-only "
        "survivor reads as armed) and a deadline sibling an EARLIER holder of the pid left, "
        "which would otherwise read as a beat of the life being armed (QA round 1, Q1)",
        2,
    ),
    (
        "local_operator/session/runtime/stall_watchdog.py::disarm",
        "<path>.unlink",
        "log_dir()+pid FILE of a CLEAN exit; surviving means the process died disarmed",
        2,
    ),
    # The deadline sibling is written THROUGH a sidecar temp so a concurrent reader
    # never sees a truncated file (QA round 1, Q4). Both paths are the same
    # `log_dir()` + int-pid pair the rows above argue for, in the same directory, so
    # neither can name a session file; and the temp is this process's own pid-keyed
    # name, written and consumed under `_LOCK`.
    (
        "local_operator/session/runtime/stall_watchdog.py::_record_deadline",
        "os.replace",
        "Atomic replace of this pid's OWN runtime-stall-<pid>.deadline from its pid-keyed temp",
    ),
    (
        "local_operator/session/runtime/stall_watchdog.py::_record_deadline",
        "<path>.unlink",
        "Removes only its own pid-keyed temp file after a failed atomic replacement",
    ),
    # -- the mesh's move (``network/mobility.py``, ``network/sync.py``) ---------
    # THE ONE CALL IN THE TREE THAT RENAMES SOMETHING INTO ``sessions/``, and it is
    # the move protocol's whole design rather than a convenience. The destination
    # copies a session into ``<config>/network/staging/<id>/`` — deliberately
    # OUTSIDE the session store, so no picker, catalogue, retention pass or resume
    # can see a half-copied session — verifies every byte against the owner's
    # manifest, and then makes the session visible with ONE atomic rename. The
    # source is the STAGING path, never a session directory: nothing under
    # ``sessions/`` is renamed, moved or replaced by this, and the rename is what
    # removes the window in which a scanner could see half a session.
    (
        "local_operator/network/mobility.py::_promote",
        "os.replace",
        "Adopts a VERIFIED staging directory into sessions/ under a new id (never "
        "renames a session directory); the owner deleted the original through "
        "cleanup.remove_session_dir",
    ),
    (
        "local_operator/network/mobility.py::_stash_session_roles",
        "os.replace",
        "LOH-9 S2's drop path: renames the session's `roles/` SUBTREE out to "
        "<config>/dropped-session-roles/<id>, which is OUTSIDE sessions/; the "
        "session directory itself is never this call's source or target — its "
        "removal stays cleanup.remove_session_dir's",
    ),
    (
        "local_operator/network/mobility.py::_unstash_session_roles",
        "os.replace",
        "Restores the SAME `roles/` subtree into the session when a move is refused "
        "after stashing it: the reverse of the row above, same two paths, and it "
        "runs only when the session directory is still present (a refusal must "
        "change nothing)",
    ),
    (
        "local_operator/session/cleanup.py::hand_off_session_dir",
        "os.replace",
        "THE MESH COMMIT: renames sessions/<id> into <config>/network/handed-away/ "
        "once the destination holds a verified complete copy. The rename is what "
        "makes 'exactly one copy' atomic — after it no scanner, listing or resume "
        "can see the id here — and it happens before the tombstone tells the "
        "destination anything, so a refusal leaves the conversation where it was",
    ),
    (
        "local_operator/session/cleanup.py::_rename_noreplace",
        "os.rename",
        "The fallback half of the quarantine's no-replace rename (the kernel half, "
        "renameat2 RENAME_NOREPLACE / renamex_np RENAME_EXCL via ctypes, is in the "
        "same function and invisible to this scan, so it is named here). Reached only "
        "from quarantine_claimed_session_dir after it proved the source is this call's "
        "sessions/<new_id> (st_dev/st_ino recorded at creation, .session.pid naming "
        "os.getpid(), no lease) and the destination is a not-yet-existing name under "
        "the real <config>/network/quarantine/; refuses an existing destination; a "
        "rename, never a delete",
    ),
    (
        "local_operator/session/cleanup.py::quarantine_claimed_session_dir",
        "<path>.unlink",
        "Drops the .session.pid claim FILE that travelled with the tree, at its "
        "landing under network/quarantine/ (release_session only acts under "
        "sessions/); unlink rejects directories",
    ),
    (
        "local_operator/session/creation.py::write_session_cwd",
        "os.replace",
        "Atomic write of the session's own cwd.json record through a private, "
        "randomly named O_EXCL staging FILE under a verified directory handle; it "
        "never creates, moves or removes a directory",
    ),
    (
        "local_operator/session/creation.py::write_session_cwd",
        "os.unlink",
        "Drops only this call's own staging FILE name (after a link, a failure or a "
        "replace that already consumed it); never a journal or directory",
    ),
    (
        "local_operator/network/mobility.py::_verify_staging",
        "<path>.replace",
        "Before replacing, the containment helper checks every staging directory component "
        "below the config anchor and requires regular-file leaves (an absent target is "
        "allowed); the digest must match before any write. The swap cannot address a "
        "directory under sessions/",
    ),
    (
        "local_operator/network/mobility.py::_verify_staging",
        "<path>.unlink",
        "Removes only the checked, contained regular-file backup. Replacing two hard "
        "links to the same inode is a no-op, so this cleanup is not redundant",
    ),
    (
        "local_operator/network/mobility.py::_promote",
        "<path>.unlink",
        "After publication, removes two distinct fixed bookkeeping names: the existing "
        "ready.json boot marker and the separate .skill-pin-original backup. Unlink "
        "rejects real directories and does not follow the leaf",
        2,
    ),
    (
        "local_operator/network/mobility.py::_roll_back_destination",
        "shutil.rmtree",
        "Removes the move's own staging directory under network/staging/, after the "
        "owner refused the handoff; it is outside sessions/ by construction",
    ),
    (
        "local_operator/network/mobility.py::sweep_staging",
        "shutil.rmtree",
        "Age-capped sweep of abandoned network/staging/ directories (a `ready.json` "
        "marker exempts one, because those bytes may be the last copy alive); never "
        "a path under sessions/",
    ),
    (
        "local_operator/network/mobility.py::_reconcile_destination",
        "<path>.unlink",
        "When the staged ready.json marker is missing, clears two distinct fixed names: "
        "the destination's ready.json boot marker and .skill-pin-original backup. "
        "Unlink rejects real directories and does not follow the leaf",
        2,
    ),
    (
        "local_operator/network/mobility.py::settle_promoted_handoff",
        "<path>.unlink",
        "Once the session has arrived with a transcript, clears two distinct fixed "
        "names: the existing ready.json boot marker and the separate .skill-pin-original "
        "backup. Unlink rejects real directories and does not follow the leaf",
        2,
    ),
    # A replica lives at network/replicas/<id>/ — outside the session store, so it
    # can never be a second directory for an id the owner holds (INV-1). Its cursor
    # is written through a temp in that same directory.
    # THE FETCH THAT STAGES, THEN ADOPTS (review round 1, M-5) now goes through the
    # three shared helpers below, so the guard's call sites moved out of
    # ``_fetch_item`` / ``_write_link`` and into them. `_open_stage` opens the staged
    # file with O_NOFOLLOW; ``_replace_at`` renames that one staged child over its
    # target with a single dirfd ``os.replace`` (so a killed append cannot leave a
    # truncated conversation); ``_unlink_at`` clears staging garbage and a replaced
    # member. Each helper first walks the ancestor chain from the CONFIG ANCHOR with
    # O_NOFOLLOW on every component, refusing a symlinked component, and the path
    # spaces they can address are exactly: a pull destination
    # (``network/replicas/<id>/`` or ``network/staging/<id>/`` — both deliberately
    # outside ``sessions/``; the only route into the session store is
    # ``mobility._promote`` above, allow-listed by name), the shared attachment store
    # ``<config>/attachments/``, and — in ``promote_replica`` — its own off-store
    # ``<config>/network/staging/<new_id>/`` (since #4403 r2 S2; it reaches
    # ``sessions/`` only through ``cleanup.publish_staged_recovery``). In every case the
    # operation names ONE member component inside an already-open directory.
    (
        "local_operator/network/sync.py::_replace_at",
        "os.replace",
        "Publishes THIS attempt's own staged file/link onto one member name as a "
        "same-directory dirfd rename (replica or staging tree, attachment store, or "
        "recovery's own network/staging/<new_id>); both operands are direct "
        "children of that opened directory, so no directory is ever renamed",
    ),
    (
        "local_operator/network/sync.py::_unlink_at",
        "os.unlink",
        "Unlinks ONE member name, dirfd-relative, in the same scopes (an existing "
        "directory is refused rather than removed): staging garbage, a replaced "
        "file/link, or the member a verified complete plan pruned; never a session "
        "directory and never a path under sessions/ in pull",
    ),
    (
        "local_operator/network/sync.py::_restore_transcript_state",
        "<path>.unlink",
        "Deletes only regular, non-symlink files at the PULL DESTINATION root that "
        "this pull itself introduced, restoring the pre-pull state after a refused "
        "plan; iterdir is one level and dest_dir is a replica or staging directory, "
        "never a session directory",
    ),
    # The import door's stamp downgrade (``origin.downgrade_stamps``) rewrites FILES
    # only: it walks with ``followlinks=False``, skips symlinks and keeps only
    # ``path.is_file()`` ``*.jsonl`` entries, and ``_downgrade_file`` reads the whole
    # file (``read_bytes`` raises on a directory) before either call below runs.
    # The directory moves out of ``sessions/`` go through cleanup.py
    # (``quarantine_claimed_session_dir``), never through here.
    (
        "local_operator/network/origin.py::_downgrade_file",
        "os.replace",
        "Publishes this call's own mkstemp temp FILE, created in the same directory, "
        "over the file it read. It asserts in code that the target is that same "
        "regular file: lstat S_ISREG, O_NOFOLLOW open, fstat dev/ino, re-lstat dev/ino "
        "just before the replace. A symlink, directory or swapped target raises "
        "ImportStampsRefused (tests in test_mesh_origin.py), so no directory is ever "
        "replaced or renamed",
    ),
    (
        "local_operator/network/origin.py::_downgrade_file",
        "<path>.unlink",
        "Removes only this call's own mkstemp temp FILE after a failed write; unlink "
        "rejects directories",
    ),
    # The handoff journal's own atomic writer (see the module's fail-closed rule):
    # both the replacement and the temp cleanup are under <config>/network/.
    (
        "local_operator/session/placement.py::_write_journal",
        "os.replace",
        "Atomic tmp -> pending-move.json under <config>/network/, the file the launch "
        "guard reads; never a path under sessions/",
    ),
    (
        "local_operator/session/placement.py::_write_journal",
        "os.unlink",
        "Removes only its own pid+thread+token-keyed temp file after a failed atomic replacement",
    ),
    # -- the projects store (projects primitive, slice 1) --------------------
    # Every path here is `<config_dir>/projects/<uuid>.json` or this call's own
    # mkstemp temp in that SAME directory. The id is a uuid4 hex produced by the
    # store itself, never a caller-chosen component; `_atomic_write_text` has
    # exactly one caller (``_save_project_locked``, with a path it built from
    # ``projects_dir``), and none of these calls can name anything under
    # ``sessions/`` — deleting a project row never touches a session directory
    # by design.
    (
        "local_operator/projects.py::_atomic_write_text",
        "os.replace",
        "Atomic publish of <config_dir>/projects/<id>.json; both paths are the row's "
        "own name beside its mkstemp temp in projects/",
    ),
    (
        "local_operator/projects.py::_atomic_write_text",
        "<path>.unlink",
        "Clears this call's own mkstemp temp in <config_dir>/projects/ when the "
        "write or replace fails",
    ),
    (
        "local_operator/projects.py::ProjectRegistry._save_project_locked",
        "<path>.unlink",
        "Removes the row THIS call just created when the directory fsync fails — the "
        "unacknowledged-write path; an update keeps the replaced bytes",
    ),
    (
        "local_operator/projects.py::ProjectRegistry.delete_project",
        "<path>.unlink",
        "Removes ONE <config_dir>/projects/<id>.json row; session directories are " "never touched",
    ),
    (
        "local_operator/projects.py::ProjectRegistry.delete_project",
        "shutil.rmtree",
        "Reclaims <config_dir>/projects/attachments/<id>/ — a directory SIBLING of "
        "sessions/, never equal to or above one; <id> passed validate_project_id "
        "(one safe path segment) and must match a loaded row before this runs",
    ),
    (
        "local_operator/projects.py::ProjectRegistry._reclaim_attachment_files",
        "<path>.unlink",
        "Unlinks ONE stored attachment FILE per call, and only after the resolved "
        "path is proven under <config_dir>/projects/attachments/ — a row pointing "
        "anywhere else (including sessions/) is skipped, never removed",
    ),
    (
        "local_operator/projects.py::migrate_coordination_links",
        "shutil.rmtree",
        # Cleanup of a FAILED backup directory only (abort-if-no-backup): the
        # path is ``projects_dir / '.migrations-backup-<stamp>'`` — config-derived
        # plus a datetime stamp, never a session id, never under ``sessions/`` —
        # and the call is best-effort (ignore_errors) on the abort path where no
        # row was rewritten (the live rows are still the "before" copy).
        "Removes <config_dir>/projects/.migrations-backup-<stamp> after a failed "
        "backup; config-derived, never sessions/",
    ),
    # Aida's small stores: ``<config>/aida/state.json``, ``onboarding.json``,
    # ``escalate.json``. Every path in the package is built from
    # ``config_dir()/aida/`` plus a literal basename — no session id, no caller
    # input — so none of them can name a path under ``sessions/``. The
    # ``os.unlink`` is mkstemp's own temp on the failure path; the quiet unlink
    # is the escalation tray, removed only after it has been read.
    (
        "local_operator/aida/state.py::write_json",
        "os.replace",
        "tmp FILE -> <config_dir>/aida/*.json FILE; aida-derived, never sessions/",
    ),
    (
        "local_operator/aida/state.py::write_json",
        "os.unlink",
        "clears the mkstemp FILE this call just wrote, on the failure path",
    ),
    (
        "local_operator/aida/profile.py::_atomic_write",
        "os.replace",
        # The R23 profile writer: a staged mkstemp FILE beside
        # <config root>/system_prompt.md -> that FILE. The path is resolved by
        # this module alone (the API takes text, never a path) and asserted
        # to stay inside the config root, so it cannot name a session dir.
        "tmp FILE -> <config root>/system_prompt.md FILE; path-free, never sessions/",
    ),
    (
        "local_operator/aida/profile.py::_atomic_write",
        "os.unlink",
        "clears the mkstemp FILE this call just staged, on the failure path",
    ),
    # The voice slot (docs/design/qwen-voice.md, V3): every path is
    # ``<config_dir>/voice/active.json`` or its mkstemp sibling in that same
    # directory, built from the config root and fixed names alone, never from a
    # session id, so none can name a path under ``sessions/``.
    (
        "local_operator/voice/slot.py::_write",
        "os.replace",
        "tmp FILE -> <config_dir>/voice/active.json FILE; fixed name, never sessions/",
    ),
    (
        "local_operator/voice/slot.py::_write",
        "os.unlink",
        "clears the mkstemp FILE this call just wrote, on the failure path",
    ),
    (
        "local_operator/voice/slot.py::_clear",
        "<path>.unlink",
        "removes the <config_dir>/voice/active.json slot FILE on disable",
    ),
    # The desktop voice route (docs/design/qwen-voice.md): every path is a
    # ``tempfile.mkdtemp(prefix="lop-voice-")`` directory this request created,
    # or a file under ``<config_dir>/voice/phrase-cache/`` named from a rung, a
    # gender, a locale and a phrase hash. Nothing is built from a session id.
    (
        "local_operator/server/routes/desktop_voice.py::_save_upload",
        "shutil.rmtree",
        "removes the lop-voice-* mkdtemp dir this upload just made, on the failure path",
    ),
    (
        "local_operator/server/routes/desktop_voice.py::_transcribe",
        "shutil.rmtree",
        "removes the lop-voice-* mkdtemp dir holding this request's utterance, after STT",
    ),
    (
        "local_operator/server/routes/desktop_voice.py::_store_phrase",
        "os.replace",
        "tmp FILE -> <config_dir>/voice/phrase-cache/ FILE; hash-named, never sessions/",
    ),
    (
        "local_operator/server/routes/desktop_voice.py::voice_speech",
        "<path>.unlink",
        "drops one corrupt <config_dir>/voice/phrase-cache/ FILE so it is regenerated",
    ),
    (
        "local_operator/aida/state.py::_unlink_quietly",
        "<path>.unlink",
        "removes the <config_dir>/aida/escalate.json tray FILE after reading it",
    ),
    # The Librarian's small stores and her create-failure cleanup: the same
    # shapes, the same arguments as Aida's block above.
    (
        "local_operator/librarian/state.py::write_json",
        "os.replace",
        "tmp FILE -> <config_dir>/librarian/*.json FILE; librarian-derived, never sessions/",
    ),
    (
        "local_operator/librarian/state.py::write_json",
        "os.unlink",
        "clears the mkstemp FILE this call just wrote, on the failure path",
    ),
    (
        "local_operator/librarian/state.py::clear_extras",
        "<path>.unlink",
        "removes the <config_dir>/librarian/extras.json tray FILE after processing it",
    ),
    (
        "local_operator/librarian/proactive.py::reconcile",
        "<path>.remove",
        "list.remove on the IN-MEMORY schedule list when it exceeds the cap; no path",
    ),
    # Team follow (#5060): ``_durable_bytes`` writes one chain FILE under
    # ``<config>/team-follow/`` (never under sessions/) by tmp-file -> file
    # replace, and unlinks only its own failed temp FILE.
    (
        "local_operator/network/team_follow_adoption.py::_durable_bytes",
        "os.replace",
        "atomic tmp->file write of <config>/team-follow/<chain>.json; no session path",
    ),
    (
        "local_operator/network/team_follow_adoption.py::_durable_bytes",
        "<path>.unlink",
        "removes its own failed temp FILE beside <config>/team-follow/<chain>.json",
    ),
    # The sidebar's deliberate-unpin ledger: a FILE beside the pin index under
    # the config root. Emptying the set removes that file; the replace is the
    # same tmp-file->file atomic write its sibling ``_write_pins`` is allowed.
    (
        "local_operator/tui/sidebar_pins.py::_write_unpinned",
        "<path>.unlink",
        "removes <config>/sidebar-pins.unpinned.json when empty, and its failed mkstemp FILE",
        2,
    ),
    (
        "local_operator/tui/sidebar_pins.py::_write_unpinned",
        "os.replace",
        "tmp FILE -> <config>/sidebar-pins.unpinned.json FILE; config-root, never sessions/",
    ),
    # The Library packages (backend core) write only under <config>/cache/library:
    # the derived index's atomic replace and a thumbnail cache temp file. Neither
    # builds a path from a session id or a caller-supplied directory. Each
    # atomic writer (index, thumbnail, waveform) also unlinks its own
    # ``unique_temp`` on failure: that name is minted per write beside the
    # cache target, so the unlink can only ever reach that writer's temp.
    (
        "local_operator/library/index.py::_write",
        "os.replace",
        "tmp FILE -> <config>/cache/library/index.json FILE; cache-derived, never sessions/",
    ),
    (
        "local_operator/library/index.py::_write",
        "<path>.unlink",
        "removes only its OWN failed-write temp (atomic.unique_temp, beside "
        "<config>/cache/library/index.json); never sessions/",
    ),
    (
        "local_operator/library/indexer.py::LibraryIndexer._drop_legacy_index",
        "<path>.unlink",
        "removes <config>/cache/library/index.json and its .lock: the superseded "
        "derived catalog, never a session directory",
    ),
    (
        "local_operator/library/store.py::LibraryStore.ensure_thumbnail",
        "os.replace",
        "tmp FILE -> a thumbnail cache FILE under <config>/cache/library/thumbs; never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore.ensure_thumbnail",
        "<path>.unlink",
        "removes only its OWN failed-encode temp (atomic.unique_temp, beside the "
        "WebP under <config>/cache/library/thumbs); never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore.ensure_thumbnail",
        "<path>.rmdir",
        "non-recursive rmdir of the empty 2-char shard dir created under "
        "<config>/cache/library/thumbs/<shard>/ on a failed encode; never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore.save_ooxml_thumbnail",
        "os.replace",
        "publishes atomic.unique_temp OOXML thumbnail FILE under "
        "<config>/cache/library/thumbs/<shard>/; never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore.save_ooxml_thumbnail",
        "<path>.unlink",
        "removes only its OWN failed-encode temp (atomic.unique_temp) under "
        "<config>/cache/library/thumbs/<shard>/; never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore.prune_orphan_thumbnails",
        "<path>.unlink",
        "removes only non-symlink unreferenced thumbnail files whose resolved path "
        "stays strictly inside <config>/cache/library/thumbs and older than grace_s; "
        "never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore.prune_orphan_thumbnails",
        "<path>.rmdir",
        "non-recursive rmdir of empty non-symlink 2-char shard directories strictly "
        "inside <config>/cache/library/thumbs; never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore._swap_in_database",
        "os.replace",
        "a fresh copy of <config>/library/library.sqlite3 replaces the unreadable "
        "database in the same directory; never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore._swap_in_database",
        "<path>.unlink",
        "removes the old file's stale -wal/-shm siblings BEFORE the replace "
        "(after it they would attach to the new file); never sessions/",
    ),
    (
        "local_operator/library/metadata.py::drop_foreign_siblings",
        "<path>.unlink",
        "removes only the -wal/-shm siblings of <config>/library/library.sqlite3, and "
        "only when the opened file is not in WAL mode, asked under its exclusive lock "
        "(they then belong to a file that path used to name); never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore._clean_stale_rebuilds",
        "<path>.unlink",
        "removes another process's crashed database-rebuild temp file beside "
        "<config>/library/library.sqlite3; never sessions/",
    ),
    (
        "local_operator/library/store.py::LibraryStore._rebuild_database",
        "<path>.unlink",
        "removes the rebuild temp file before writing it and again on failure; " "never sessions/",
        2,
    ),
    (
        "local_operator/library/service.py::waveform",
        "os.replace",
        "tmp FILE -> a peaks cache FILE under <config>/cache/library/peaks/; never sessions/",
    ),
    (
        "local_operator/library/service.py::waveform",
        "<path>.unlink",
        "removes only its OWN failed-write temp (atomic.unique_temp, beside the "
        "peaks JSON under <config>/cache/library/peaks/); never sessions/",
    ),
    # -- the shared temp-then-replace writer (``local_operator/atomic_files.py``) --
    # Every whole-file publish that used a pid-only temp now goes through these
    # three calls, so they are argued ONCE here instead of per writer. None can
    # remove or displace a DIRECTORY: the replace SOURCE is always a name
    # ``unique_temp`` just minted beside the target (a regular file or symlink
    # this call created with O_EXCL / ``os.symlink``), and ``os.replace`` of a
    # file or symlink onto a directory fails (EISDIR/ENOTDIR) rather than removing
    # it -- so a caller that passed a session directory as ``target`` gets an
    # error, never a deletion. ``discard_temp``'s ``os.unlink`` is handed only that
    # minted temp, and ``unlink`` refuses directories. Callers that publish a file
    # INSIDE a session (title/goal/attachment sidecars, tail anchor, mesh stamp,
    # eval marker, scratchpad ``bin/lop`` shim) replace that FILE entry only.
    (
        "local_operator/atomic_files.py::replace_file",
        "os.replace",
        "the one rename of both writers: this call's own unique_temp FILE or SYMLINK -> "
        "the caller's target; a directory target fails (EISDIR) instead of being displaced",
    ),
    (
        "local_operator/atomic_files.py::discard_temp",
        "os.unlink",
        "removes only a unique_temp name the caller just minted (failed write or "
        "staging); unlink refuses directories",
    ),
    # The Library VIEW's flagged calls are heap/Textual operations, not
    # filesystem ones: the viewport cursor is an in-memory integer, the
    # metadata row's ``remove`` is a list.remove, and closing the view removes
    # a mounted Textual widget. None receives a Path or a config/session dir.
    (
        "local_operator/tui/widgets/library_view.py::LibraryView.action_page_down",
        "<path>.move",
        "In-memory viewport cursor (self.state.move); no filesystem path",
    ),
    (
        "local_operator/tui/widgets/library_view.py::LibraryView.action_page_up",
        "<path>.move",
        "In-memory viewport cursor (self.state.move); no filesystem path",
    ),
    (
        "local_operator/tui/widgets/library_view.py::LibraryView.action_cursor_down",
        "<path>.move",
        "In-memory viewport cursor (self.state.move); no filesystem path",
    ),
    (
        "local_operator/tui/widgets/library_view.py::LibraryView.action_cursor_up",
        "<path>.move",
        "In-memory viewport cursor (self.state.move); no filesystem path",
    ),
    (
        "local_operator/tui/widgets/library_view.py::LibraryView._row_meta",
        "<path>.remove",
        "list.remove of a metadata part; no filesystem path",
    ),
    (
        "local_operator/tui/app.py::OperatorApp._close_library_view",
        "<path>.remove",
        "Textual widget.remove() of the mounted library view; not a filesystem removal",
    ),
    (
        "local_operator/evaluation/session_arm.py::declare_action_server",
        "<path>.replace",
        # Atomic publish of the episode's OWN MCP declaration: the temporary is a
        # sibling of the declaration itself (``.<name>.<hex>.tmp``) under the
        # episode's scratch config dir. Both paths derive from that dir alone —
        # no session id, no caller input — so neither can name an entry under
        # ``sessions/``.
        "<episode>/.local-operator/mcp.json temp -> same file; both paths episode-scratch-derived",
    ),
    (
        "local_operator/evaluation/session_arm.py::ActionBridge.stop",
        "<path>.unlink",
        # Removes exactly the UNIX socket this bridge bound: a session-unique name
        # (``b-<hex>.sock``) inside the episode scratch, by the exact path it
        # bound — never a session-store entry.
        "removes the episode's own bridge socket, by the exact path it bound",
    ),
    # -- monitors: the derived index and the per-monitor state (the wakes twins) --
    # Every path in these two modules is the config dir plus FIXED literal
    # segments: ``monitors/<session_id>.json`` is the index beside ``sessions/``
    # (the ``wakes/store.py`` layout), and ``monitors/state/<session_id>/`` is
    # its per-session state directory under the CONFIG root — never a session
    # directory itself. The session id reaches either path only as a single
    # filename segment (a session's own id, or an id minted ``m<N>`` by this
    # session's scheduler), so no call here can name a directory under
    # ``sessions/``. The rmdir's receiver is that FIXED-suffix state directory
    # after its own files have been unlinked (the ``remove_entry`` twin).
    (
        "local_operator/monitors/store.py::write_entry",
        "os.replace",
        "temp FILE -> <config>/monitors/<session_id>.json",
    ),
    (
        "local_operator/monitors/store.py::write_entry",
        "os.unlink",
        "temp FILE -> <config>/monitors/<session_id>.json",
    ),
    (
        "local_operator/monitors/store.py::remove_entry",
        "<path>.unlink",
        "<config>/monitors/<session_id>.json FILE",
    ),
    (
        "local_operator/monitors/state.py::_atomic_write_json",
        "os.replace",
        "temp FILE -> <config>/monitors/state/<session_id>/<id>.json|.snap",
    ),
    (
        "local_operator/monitors/state.py::_atomic_write_json",
        "os.unlink",
        "temp FILE -> <config>/monitors/state/<session_id>/<id>.json|.snap",
    ),
    (
        "local_operator/monitors/state.py::remove_monitor_state",
        "<path>.unlink",
        "<config>/monitors/state/<session_id>/<id>.json|.snap FILEs",
    ),
    (
        "local_operator/monitors/state.py::remove_session_state",
        "<path>.unlink",
        "<config>/monitors/state/<session_id>/ FILEs",
    ),
    (
        "local_operator/monitors/state.py::remove_session_state",
        "<path>.rmdir",
        "the <config>/monitors/state/<session_id> dir AFTER its own files",
    ),
    (
        "local_operator/monitors/state.py::_rmdir_if_empty",
        "<path>.rmdir",
        # The ONE rmdir helper both callers share: ``remove_monitor_state``
        # (above) after a cancel, and ``prune_empty_state_dirs`` over the
        # children of ``<config>/monitors/state/``. Its receiver is always that
        # state directory or one of its per-session children — both under the
        # CONFIG root, never under ``sessions/`` — and ``rmdir`` itself refuses
        # any directory that still holds a file, so a sibling monitor's state
        # cannot be taken with it.
        "the <config>/monitors/state[/<session_id>] dir, only when EMPTY",
    ),
    # -- evaluation record sink (the session-arm record's durability layer) --
    # Every path in these FOUR is built from the record root the caller hands
    # ``RecordSink``: ``<record root>/events.jsonl``, ``<record root>/seal.reserve``
    # (the pre-allocated seal margin), and the same-directory ``.tmp`` of a seal
    # artifact under that root. No session id, no config dir, no enumeration:
    # none of them can name a path under ``sessions/``. The one ``os.unlink``
    # is the syscall SEAM itself, not a second removal site.
    (
        "local_operator/evaluation/record_sink.py::_SinkCalls.unlink",
        "os.unlink",
        "The syscall seam for the reserve unlink; path is <record root>/seal.reserve",
    ),
    (
        "local_operator/evaluation/record_sink.py::RecordSink._write_artifact",
        "<path>.replace",
        "Atomic replace of a seal artifact under the record root; both paths record-root-derived",
    ),
    (
        "local_operator/evaluation/record_sink.py::RecordSink._write_artifact",
        "<path>.unlink",
        "Clears this call's own same-directory .tmp, on the error path only",
    ),
    (
        "local_operator/evaluation/record_sink.py::RecordSink.__init__",
        "<path>.unlink",
        "Clears a half-written seal.reserve under the record root before refusing",
    ),
    # -- hub update state (hub_sync): <config_dir>/hub/, beside sessions/ --------
    # Baselines, backups, status.json and the runner lease live under the hub
    # root, which is a sibling of ``sessions/`` and is built from the config dir
    # plus fixed names and validated uuids/ids; no session id reaches any path.
    (
        "local_operator/hub_sync/provenance.py::_atomic_write",
        "os.replace",
        "Atomic write of a baseline/backup record; temp and target are <config_dir>/hub paths",
    ),
    (
        "local_operator/hub_sync/provenance.py::_atomic_write",
        "os.unlink",
        "Clears this call's own same-directory temp on the error path only",
    ),
    (
        "local_operator/hub_sync/provenance.py::delete_baseline",
        "<path>.unlink",
        "Removes one <config_dir>/hub/baselines/<kind>-<id>.json FILE; no session path",
    ),
    (
        "local_operator/hub_sync/provenance.py::write_backup",
        "<path>.unlink",
        "Trims the OLDEST files of this item's <config_dir>/hub/backups/<kind>-<id>/ history",
    ),
    (
        "local_operator/hub_sync/provenance.py::prune",
        "<path>.unlink",
        "Removes a baseline FILE under <config_dir>/hub/baselines/ whose item is confirmed gone",
    ),
    (
        "local_operator/hub_sync/store.py::StatusStore._quarantine",
        "os.replace",
        "Renames a corrupt <config_dir>/hub/status.json aside, in the same directory",
    ),
    (
        "local_operator/hub_sync/store.py::StatusStore._write",
        "os.replace",
        "Atomic replace of <config_dir>/hub/status.json from a same-directory temp",
    ),
    (
        "local_operator/hub_sync/store.py::StatusStore._write",
        "os.unlink",
        "Clears this call's own same-directory .status.*.tmp on the error path only",
    ),
    (
        "local_operator/hub_sync/store.py::RunnerLease.renew",
        "os.replace",
        "Atomic rewrite of the <config_dir>/hub/.runner.lease expiry from a same-directory temp",
    ),
    (
        "local_operator/hub_sync/store.py::RunnerLease.release",
        "<path>.unlink",
        "Removes the <config_dir>/hub/.runner.lease FILE this holder wrote",
    ),
    (
        "local_operator/hub_sync/store.py::RunnerLease._try_acquire",
        "<path>.unlink",
        "Clears an EXPIRED <config_dir>/hub/.runner.lease file before retaking it",
    ),
    # The push outbox: one JSON file per operation under
    # <config_dir>/hub/outbox/, beside sessions/ like the rest of the hub root.
    # Both paths are the config dir plus the validated opaque operation id and a
    # ``tempfile.mkstemp`` temp IN THE SAME DIRECTORY; no session id or caller
    # input reaches either.
    (
        "local_operator/hub_sync/outbox.py::Outbox._atomic_write",
        "os.replace",
        "Atomic replace of <config_dir>/hub/outbox/<op-id>.json from a same-directory temp",
    ),
    (
        "local_operator/hub_sync/outbox.py::Outbox._atomic_write",
        "os.unlink",
        "Clears this call's own same-directory .<op-id>.*.tmp on the error path only",
    ),
    # The managed-skill transaction (skill adapter): the destination is
    # <config_dir>/skills/<validated-alias> (a sibling of sessions/), and the
    # staged/backup trees live under <config_dir>/hub/{staging,backups} keyed by
    # the validated opaque operation id. ``validate_name`` authenticates the
    # alias and ``_locations`` builds every path from those pieces plus fixed
    # names, so no call here can name a path under sessions/. The three
    # ``apply`` replaces are the old-rename, the concurrent-edit RESTORE, and
    # the staged->destination swap; ``_recover_one``'s replace restores a
    # crash-gap backup and its rmtree removes ONLY the crashed transaction's own
    # prepared staging tree.
    # THE SHARED SWAP (``_swap``, called by ``apply`` and ``author``). It used
    # to live inline in ``apply``; the three replaces moved here unchanged: the
    # old-dir rename into the transaction backup, the concurrent-edit RESTORE of
    # that backup, and the staged->destination swap. ``destination`` comes only
    # from ``_locations``/``path``, i.e. ``<config_dir>/skills/<alias>`` with the
    # alias authenticated by ``validate_name`` (one kebab-case segment: no
    # ``/``, ``..``, dot-lead, backslash or colon) and the root and the alias
    # refused if either is a symlink; ``staged`` and ``backup`` are fixed
    # ``<config_dir>/hub/staging|backups/<operation>`` names with every
    # scaffold directory symlink-checked. A skill directory the user chose to
    # edit is therefore the only thing displaced, and always with its backup
    # made first. Evidence the ratchet leans on:
    # tests/unit/hub_sync/test_skill_storage_author.py::
    # test_a_crafted_alias_cannot_aim_author_or_remove_at_sessions,
    # test_a_symlink_into_sessions_is_refused_by_every_rename and
    # test_a_forged_journal_alias_cannot_aim_the_swap_at_sessions -- each aims
    # the call at a real <config_dir>/sessions/<id> and asserts a typed refusal
    # with sessions/ byte-identical.
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._close_busy",
        "shutil.rmtree",
        "Removes ONLY this operation's content dir and its own staging/<id> parent, after "
        "a rename was refused because another program holds the folder",
        1,
    ),
    (
        "local_operator/hub_sync/skill_bundle_storage.py::ManagedBundleStorage._close_busy",
        "shutil.rmtree",
        "Removes ONLY this operation's staged tree and its own .stage-<id> parent, after "
        "a rename was refused because another program holds the folder",
        1,
    ),
    # LOCAL REMOVE. Same path construction as above: the source is
    # ``path(alias)`` (validated alias under <config_dir>/skills, symlinks
    # refused) and the destination is <config_dir>/hub/backups/skill-local-
    # <alias>-<uuid4 hex> with ``hub`` and ``backups`` symlink-checked first. It
    # is a single same-filesystem rename that KEEPS the bytes -- never an rmtree
    # -- and a linked alias is refused before it is reached. The same three
    # tests above drive ``remove_local`` at sessions/ and show it refused.
    # Projection operations use a retained no-follow config/hub/projection
    # directory FD, never a path reopened through a mutable hub ancestor. The
    # adversarial projection tests replace each ancestor and leaf at check/use
    # boundaries and assert the sessions-like victim tree stays byte-identical.
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._write_projection",
        "os.replace",
        "Own .projection-<uuid>.tmp to validated alias JSON, both relative to one retained FD",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._write_projection",
        "os.unlink",
        "Removes only this operation's temporary entry relative to its retained projection FD",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._retire_projection",
        "os.unlink",
        "Validated alias JSON entry relative to retained projection FD; "
        "leaf symlinks never followed",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage.adopt",
        "os.replace",
        "Original backup, concurrent-edit restore and staged install "
        "through validated _locations()",
        3,
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._recover_adoption",
        "os.replace",
        "Restores raw-hash-matching backup to the validated alias destination "
        "supplied by _locations()",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage.remove_local",
        "os.replace",
        "Moves <config_dir>/skills/<validated alias> to its own hub/backups/skill-local-* copy",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._recover_one",
        "os.replace",
        "Crash-gap restore of the backup under <config_dir>/hub/backups/",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._recover_one",
        "shutil.rmtree",
        "Removes ONLY this operation's own staged tree under <config_dir>/hub/staging/",
    ),
    # UNPULL. Every path is built from validated pieces: the managed root
    # <config_dir>/skills/<alias> (``validate_name`` authenticates a single
    # kebab-case segment), the intent marker <config_dir>/hub/unpull/
    # skill-<local_id>.json (``baseline_path`` validates the opaque id) and the
    # tombstone <config_dir>/hub/backups/skill-<local_id>-unpull-<hex>. The
    # replace MOVES the managed copy into that tombstone, the unlink removes
    # this id's own marker, and the rmtree removes ONLY our tombstone -- no
    # call accepts a session id, a sessions/ path or a caller-named directory.
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage.unpull",
        "os.replace",
        "Moves <config_dir>/skills/<validated alias> to its own hub/backups tombstone",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage.unpull",
        "<path>.unlink",
        "Removes this skill id's own intent marker under <config_dir>/hub/unpull/",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage.unpull",
        "shutil.rmtree",
        "Removes ONLY the tombstone this unpull minted under <config_dir>/hub/backups/",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._recover_unpull_locked",
        "<path>.unlink",
        "Removes validated skill-unpull markers under <config_dir>/hub/unpull/ (six branches)",
        6,
    ),
    # -- the bundle carrier: <config_dir>/hub/downloads/<hex> and skills/.stage-* --
    # Every path the carrier removes or renames is built from the config dir plus
    # an OPAQUE operation id (``secrets.token_hex``/the storage's validated
    # operation id) or from ``validate_name``'d alias. The download root is
    # ``<config>/hub/downloads/`` (0700, sibling of sessions/); staging is
    # ``<config>/skills/.stage-<op>/`` inside the managed root, and aliases can
    # never collide with the dot-prefixed stage. No call accepts a session id, a
    # caller-named directory or any path under sessions/.
    (
        "local_operator/hub_sync/service.py::_download_bundle_archive",
        "shutil.rmtree",
        "Removes ONLY this operation's <config_dir>/hub/downloads/<token_hex> on the refusal paths",
        2,
    ),
    (
        "local_operator/hub_sync/service.py::_discard_bundle_download",
        "shutil.rmtree",
        "Removes the resolved <config_dir>/hub/downloads/<op> parent of its own archive file",
    ),
    (
        "local_operator/hub_sync/service.py::_materialize_published_skill",
        "shutil.rmtree",
        "Removes this publish's own <config_dir>/hub/downloads/<token_hex> archive directory",
    ),
    # -- bundle adoption aside (org hub auto-enrol / install over a local skill) --
    # ``install_skill`` moves the operator's occupying skill folder
    # ``<config>/skills/<alias>`` to the dot-prefixed sibling
    # ``<config>/skills/.adopt-<alias>-<hex12>`` (alias is ``validate_name``'d, so
    # it cannot carry a separator or ``..``), restores it on a refused install,
    # and drops it once the hub tree commits (the durable backup is in
    # ``hub/backups/``). ``recover_bundle_adoption_asides`` settles the same
    # asides after a crash, scanning ONLY direct children of ``<config>/skills``
    # that match the prefix and are real directories (symlinks skipped). Every
    # path is ``<config>/skills/...``, a sibling of sessions/; no session id or
    # caller-named path reaches any of these calls.
    (
        "local_operator/hub_sync/service.py::install_skill",
        "os.replace",
        "Moves <config>/skills/<alias> to/from its own .adopt-<alias>-<hex> sibling only",
        2,
    ),
    (
        "local_operator/hub_sync/service.py::install_skill",
        "shutil.rmtree",
        "Drops this adoption's own <config>/skills/.adopt-<alias>-<hex> aside after commit",
    ),
    (
        "local_operator/hub_sync/service.py::recover_bundle_adoption_asides",
        "os.replace",
        "Restores a crashed <config>/skills/.adopt-<alias>-<hex> aside to <config>/skills/<alias>",
    ),
    (
        "local_operator/hub_sync/service.py::recover_bundle_adoption_asides",
        "shutil.rmtree",
        "Drops a <config>/skills/.adopt-* aside whose alias a hub link already owns",
    ),
    # -- org hub eligibility record ------------------------------------------
    # ``hub_org/eligibility.py`` keeps ONE file, ``<config>/hub/org_catalogue.json``
    # (``record_path``: a fixed name under the fixed hub dir). ``_atomic_write``
    # replaces it from a mkstemp sibling temp and unlinks that temp on error;
    # ``clear`` (sign-out) unlinks the record. No session path reaches either.
    (
        "local_operator/hub_org/eligibility.py::_atomic_write",
        "os.replace",
        "Atomic replace of <config>/hub/org_catalogue.json from its own sibling temp",
    ),
    (
        "local_operator/hub_org/eligibility.py::_atomic_write",
        "os.unlink",
        "Clears this call's own same-directory temp on the error path only",
    ),
    (
        "local_operator/hub_org/eligibility.py::clear",
        "<path>.unlink",
        "Removes the fixed <config>/hub/org_catalogue.json record on sign-out",
    ),
    (
        "local_operator/hub_org/pull.py::_initial_link",
        "<path>.unlink",
        "After verifying the agent tag, removes only its own <config>/hub/pending-agent-stamps/"
        "<binding SHA256>-<link SHA256>.json proof. _refuse_links checks the file and parent.",
    ),
    (
        "local_operator/hub_org/pull.py::recover_agent_stamps",
        "<path>.unlink",
        "Both paths unlink the globbed <config>/hub/pending-agent-stamps/<binding SHA256>-*.json "
        "proof, never a path from its contents. _refuse_links checks file and parent before "
        "discarding an orphan with no baseline or retiring a link-ID-checked proof.",
        2,
    ),
    # -- Radient Vault agent grant cache --------------------------------------
    # ``vault_agent/eligibility.py`` writes through the hub record's writer above.
    # Every Vault unlink names a fixed file under ``<config>/vault/`` (``vault_dir``
    # + a module constant), never a session ID or transcript. Unlink refuses a
    # directory and does not follow a leaf symlink.
    (
        "local_operator/vault_agent/eligibility.py::clear_grant",
        "<path>.unlink",
        "Removes the fixed <config>/vault/agent_access.json grant cache (disconnect, revoke)",
    ),
    (
        "local_operator/vault_agent/eligibility.py::_clear_enrollment_unlocked",
        "<path>.unlink",
        "Removes the fixed <config>/vault/enrollment.json sidecar only in a known legacy layout",
    ),
    (
        "local_operator/vault_agent/eligibility.py::clear_device_access",
        "<path>.unlink",
        "Removes only the fixed <config>/vault/agent_access.json cache under its grant lock",
    ),
    (
        "local_operator/vault_agent/eligibility.py::clear_eligibility",
        "<path>.unlink",
        "Removes the fixed <config>/vault/eligibility.json cache after v2.1 enrolment",
    ),
    (
        "local_operator/vault_agent/eligibility.py::_set_local_stop_unlocked",
        "<path>.unlink",
        "Removes only <config>/vault/local_stop.json on local resume or disconnect",
    ),
    # -- Radient Vault Transfer Inbox device metadata -------------------------
    (
        "local_operator/vault_agent/auto.py::_sweep_torn_writes",
        "<path>.unlink",
        "Removes only <config>/vault/.auto_setup.json.*.tmp files a crash left half-written, "
        "under the lock every writer of that record holds",
    ),
    # ``vault_agent/transfer_runtime.py`` persists non-secret Transfer Inbox v1
    # device bindings solely at the fixed config path
    # ``<config>/vault/transfer_devices.json`` (never a session ID or transcript).
    # The listener callback cleanup removes only an in-memory function object
    # from ``_PUBLISH_LISTENERS``, never a filesystem entry.
    (
        "local_operator/vault_agent/transfer_runtime.py::"
        "register_transfer_device_listener.unsubscribe",
        "<path>.remove",
        "In-memory list.remove(listener) on _PUBLISH_LISTENERS; never touches the filesystem",
    ),
    (
        "local_operator/vault_agent/transfer_runtime.py::_write_transfer_devices_file",
        "os.replace",
        "Atomic swap of a per-writer O_EXCL .transfer_devices.json.<pid>.<hex>.tmp FILE "
        "onto the fixed <config>/vault/transfer_devices.json path; never a session path",
    ),
    (
        "local_operator/vault_agent/transfer_runtime.py::_write_transfer_devices_file",
        "<path>.unlink",
        "Clears only this call's own O_EXCL .transfer_devices.json.<pid>.<hex>.tmp FILE "
        "on write failure; never a session path or directory",
    ),
    (
        "local_operator/vault_agent/transfer_runtime.py::_wipe_transfer_devices_file_unlocked",
        "<path>.unlink",
        "Unlinks only the fixed <config>/vault/transfer_devices.json regular FILE under "
        "_STATE_FILE_LOCK (computed from transfer_devices_path(root)); never a session path",
    ),
    (
        "local_operator/hub_sync/skill_bundle.py::extract_archive",
        "shutil.rmtree",
        "Removes ONLY the caller's staging dir under <config_dir>/skills/.stage-<op> on failure",
    ),
    (
        "local_operator/hub_sync/skill_bundle_storage.py::ManagedBundleStorage._stage",
        "shutil.rmtree",
        "Removes ONLY its own just-made .stage-<op> under <config_dir>/skills/",
    ),
    (
        "local_operator/hub_sync/skill_bundle_storage.py::" "ManagedBundleStorage._cleanup_stages",
        "shutil.rmtree",
        "Removes this alias's own abandoned .stage-* siblings under <config_dir>/skills/",
    ),
    (
        "local_operator/hub_sync/skill_bundle_storage.py::"
        "ManagedBundleStorage._discard_settled_stage",
        "shutil.rmtree",
        "Removes the settled transaction's own .stage-<op> under <config_dir>/skills/",
    ),
    (
        ("local_operator/hub_sync/skill_bundle_storage.py::" "ManagedBundleStorage._recover_one"),
        "os.replace",
        "Crash-gap restore of this operation's own staged/backup tree under <config_dir>/skills/",
    ),
    (
        ("local_operator/hub_sync/skill_bundle_storage.py::" "ManagedBundleStorage._recover_one"),
        "shutil.rmtree",
        "Removes ONLY the crashed transaction's own .stage-<op> under <config_dir>/skills/",
    ),
    (
        "local_operator/hub_sync/skill_storage.py::ManagedSkillStorage._recover_unpull_locked",
        "shutil.rmtree",
        "After the state write, removes ONLY the marker's own hub/backups tombstone",
        2,
    ),
    # The local transaction journal's one JSON writer. Its ONLY caller passes
    # TransactionJournal._path(op-id): <config_dir>/hub/transactions/<validated id>.json
    # with a same-directory mkstemp temp -- never a session-derived path.
    (
        "local_operator/hub_sync/transactions.py::atomic_json",
        "os.replace",
        "Atomic replace of <config_dir>/hub/transactions/<op-id>.json from a same-directory temp",
    ),
    (
        "local_operator/hub_sync/transactions.py::atomic_json",
        "<path>.unlink",
        "Clears this call's own same-directory .transaction-*.tmp on the error path only",
    ),
    # The initial-publication preview receipts: one JSON file per opaque token
    # under <config_dir>/hub/publication-previews/ (a sibling of sessions/).
    # `_publication_preview_path` refuses any token that is not
    # [A-Za-z0-9_-]{16,128}, and both the target and the mkstemp temp are formed
    # from that fixed directory + token; no session id or caller path reaches
    # either. Pruning globs *.json in that same fixed directory only.
    (
        "local_operator/hub_sync/service.py::_write_publication_preview",
        "os.replace",
        "Atomic replace of a <config_dir>/hub/publication-previews receipt from a sibling temp",
    ),
    (
        "local_operator/hub_sync/service.py::_write_publication_preview",
        "os.unlink",
        "Clears this call's own same-directory preview temp on the error path only",
    ),
    (
        "local_operator/hub_sync/service.py::_prune_publication_previews",
        "<path>.unlink",
        "Removes EXPIRED *.json receipts in <config_dir>/hub/publication-previews/ only",
    ),
    (
        "local_operator/hub_sync/service.py::_delete_publication_preview",
        "<path>.unlink",
        "Removes ONE reconciled receipt in <config_dir>/hub/publication-previews/",
    ),
    # -- stt: the media-upload spool (cascade phase 0) -----------------------
    # Both calls remove the SAME ``tempfile.mkdtemp()`` spool this endpoint
    # created for one uploaded recording — the write-failure path and the
    # ``finally`` arm. The path is minted by ``tempfile`` under the OS temp
    # root and never derived from a session id, a config dir or any caller
    # input (the uploaded filename is reduced to ``os.path.basename`` before it
    # is joined to that path), so no call here can name a directory under
    # ``sessions/``.
    (
        "local_operator/server/routes/stt.py::create_stt_transcription_endpoint",
        "shutil.rmtree",
        "Removes this request's tempfile.mkdtemp() upload spool; never session-derived",
        2,
    ),
    # -- the turn-supplement sweep: the attachment STORE's own orphaned blobs --
    # Both calls unlink FILES inside the content-addressed attachment store at
    # ``<config>/attachments/`` -- ``session/attachments.py``'s directory, a
    # SIBLING of ``sessions/``, never under it. ``content`` is the store's own
    # direct child this pass listed, and ``meta`` is the store's sidecar for the
    # same digest; the digest is that child's name minus ``.bin``, required
    # non-empty and hex-only (``blob_candidates``), so neither path can leave
    # the store. ``unlink()`` removes a FILE entry -- a symlink entry is removed
    # as the link, never as its target -- so neither call can displace a
    # directory at all. Nothing here is derived from a session id; the module's
    # only touch of ``sessions/`` is the read-only reference scan.
    (
        "local_operator/supplements/sweep.py::store_sweep",
        "<path>.unlink",
        "Orphaned component blob FILES under <config>/attachments/; content is a store "
        "child, meta is its hex digest + '.json', neither session-derived",
        2,
    ),
    # -- mesh file pull (network/files.py; docs/design/mesh-file-transfer.md S1) --
    # ``AttachmentStore.adopt_file`` moves a VERIFIED staged file into the
    # content-addressed store. Destination: ``self._content_path(digest)``, i.e.
    # ``<config>/attachments/<hex digest>.bin``, a sibling of ``sessions/``, never under
    # it, named by the digest of the bytes it just hashed. Source: its one caller
    # (``files.pull_file``) passes the relay's own ``<root>/network/staging/files/
    # <sha256>.part``, outside ``sessions/`` by construction. Both calls run only
    # AFTER the source was streamed through ``open("rb")`` and hashed to the
    # announced sha256, so a directory never reaches them (it fails the open), and
    # ``unlink`` takes a file entry only.
    (
        "local_operator/session/attachments.py::AttachmentStore.adopt_file",
        "os.replace",
        "Renames the verified staging part (<root>/network/staging/files/) to "
        "<config>/attachments/<digest>.bin; never session-derived",
    ),
    (
        "local_operator/session/attachments.py::AttachmentStore.adopt_file",
        "<path>.unlink",
        "Drops the verified staging part when the store already holds that digest; a "
        "FILE under <root>/network/staging/files/, never session-derived",
    ),
    # ``lop network files pull --out``: ``_land_out``'s source is the
    # NamedTemporaryFile it just created beside ``out``; ``out`` is the target
    # ``_out_target`` returned, which REFUSES anything whose resolved path (realpath of
    # the parent plus the name, and the leaf's own resolution) is inside this device's
    # config dir -- so neither ``sessions/`` nor anything else of Local Operator's own
    # data is reachable (#3794 gate remediation; measured before it: ``--force`` over a
    # transcript replaced it). A directory target is refused too, and a rename of a
    # file onto a directory raises EISDIR.
    (
        "local_operator/network/cli.py::_land_out",
        "os.replace",
        "--force rename of our own sibling temp onto the user's --out FILE; _out_target "
        "refuses any resolved target inside the config dir, so sessions/ is unreachable",
    ),
    (
        "local_operator/network/cli.py::_land_out",
        "<path>.unlink",
        "Removes only the NamedTemporaryFile this function created beside --out, which "
        "_out_target keeps outside the config dir",
    ),
    # -- the delegated content layer's rescue-bundle housekeeping ------------
    # Both calls touch the SAME two artefacts, both spelled from the plan's
    # ``bundle_path`` (``<pad>/reap-rescue-<tree>.bundle``, strictly inside a
    # session's ``scratchpad/``): git's ``<bundle>.lock`` and the partial
    # bundle itself. They are the only files this pass ever writes into a pad.
    # The lock is cleared before ``git bundle create`` so a killed attempt
    # cannot block every later retry with "File exists" (measured on the
    # acceptance copy), and both are removed on failure so the next pass
    # retries from nothing. Neither call can name a session entry or a
    # directory — the lock is a sibling of a path the plan already vetted.
    (
        "local_operator/session/delegated_retention.py::_write_rescue_bundle",
        "<path>.unlink",
        "Clears <bundle>.lock before git bundle create; the bundle target is the "
        "plan's own path inside the pad, and clearing its stale lock is self-healing",
    ),
    (
        "local_operator/session/delegated_retention.py::_write_rescue_bundle._clean_up",
        "<path>.unlink",
        "Best-effort removal of those same two artefacts (partial bundle + lock) "
        "after a failed create or verify, so the next pass starts clean",
    ),  # -- owned_process: the managed owner's own files -----------------------
    # Every path here is built from the run root the CALLER passed (``--run-root``,
    # refused when volatile) or from the real passwd home's LaunchAgents plus this
    # attempt's unique owner label. More importantly, os.open(O_CREAT|O_EXCL)
    # produces a REGULAR temp file, and replacing a directory with that file
    # fails; Path.unlink also refuses directories. These exact call counts
    # therefore cannot remove a session directory, even under a surprising root.
    (
        "local_operator/owned_process.py::_atomic_write_bytes",
        "os.replace",
        "Atomic write of one owner-path file: <target> and its same-directory .tmp sibling",
    ),
    (
        "local_operator/owned_process.py::_atomic_write_bytes",
        "<path>.unlink",
        "Clears the same-directory .tmp sibling this call itself created",
    ),
    (
        "local_operator/owned_process.py::_retire_launchd_attempt",
        "<path>.unlink",
        "The plist THIS start attempt wrote, under the real <home>/Library/LaunchAgents",
    ),
    (
        "local_operator/owned_process.py::retire_owned_job",
        "<path>.unlink",
        "The owner's OWN plist (exact label), under the real <home>/Library/LaunchAgents",
    ),
    # -- notification authority: fixed sidecar, never the session directory ----
    (
        "local_operator/notifications/authority.py::set_grant",
        "os.replace",
        "Replaces only notification-authority.json with its sibling mkstemp file; "
        "file-to-directory replacement fails without removing the directory",
    ),
    (
        "local_operator/notifications/authority.py::set_grant",
        "os.unlink",
        "Cleans only its own mkstemp staging file; unlink cannot remove a directory",
    ),
    # -- harness_import: private import bookkeeping under <config>/imports ----
    # These writers are called only with `<config>/imports/{snapshots,...}`,
    # `<config>/imports/.lock`, and the target session's OWN sidecars
    # (`harness-import.json`, `title.json`, `created_at.json`). None accepts a
    # session ID or a caller-supplied path, so none can name a directory or
    # transcript under `sessions/`.
    (
        "local_operator/harness_import/store.py::atomic_write_text",
        "os.replace",
        "Atomic temp->target replace for import manifests/index/instruction review only",
    ),
    (
        "local_operator/harness_import/store.py::atomic_write_text",
        "os.unlink",
        "Cleans its own same-directory temp file after replace or on failure",
    ),
    (
        "local_operator/harness_import/store.py::sqlite_snapshot",
        "shutil.rmtree",
        "Deletes only the private <config>/imports/snapshots/<hash>/ copy it created",
    ),
    (
        "local_operator/harness_import/store.py::ImportLock.acquire",
        "<path>.unlink",
        "Removes the stale <config>/imports/.lock file before re-creating it",
    ),
    (
        "local_operator/harness_import/store.py::ImportLock.release",
        "<path>.unlink",
        "Removes the same <config>/imports/.lock file this process created",
    ),
    # -- memory move: a verb, not a filesystem call ---------------------------
    # `store.move(...)` relocates a FACT between memory scopes. The receiver is
    # a MemoryStore, not a Path, and the method takes `(targets, destination,
    # scope, expected_version)` — no path, no directory, and no session id that
    # could be mistaken for one. The AST guard matches the NAME on any receiver
    # by design (see the module docstring), so the shape lands here.
    (
        "local_operator/memory_cli.py::execute",
        "<path>.move",
        "MemoryStore.move relocates a fact between scopes; the receiver is a store, not a path",
    ),
    (
        "local_operator/tools/memory_tools.py::_run",
        "<path>.move",
        "MemoryStore.move relocates a fact between scopes; the receiver is a store, not a path",
    ),
    (
        "local_operator/memory_triage.py::apply",
        "<path>.move",
        "MemoryStore.move relocates global facts to their source session's bank; the "
        "receiver is a store, not a path. Its only filesystem effect is the existing "
        "atomic FILE rewrite of that session's memory-session.jsonl (MemoryStore._export); "
        "it never removes or renames a directory",
    ),
    # -- the TUI's sidebar grouping toggle: config-root view state ------------
    # `write_tag_groups` writes `<config>/sidebar-tags.json`, a FIXED path
    # built from the config root: `os.replace` moves only the sibling mkstemp
    # file onto it, and the `unlink` removes only that leftover temp sibling
    # when the replace failed. Neither argument is derived from a session id,
    # a session directory or caller input, so neither can reach `sessions/`.
    (
        "local_operator/tui/sidebar_tags.py::write_tag_groups",
        "os.replace",
        "Atomic config-root sidebar-tags.json only; fixed path, never a session entry",
    ),
    (
        "local_operator/tui/sidebar_tags.py::write_tag_groups",
        "<path>.unlink",
        "Only the sibling .sidebar-tags-*.tmp leftover; never a session path",
    ),
    (
        "local_operator/session/transcript_index.py::write_index",
        "<path>.unlink",
        "Removes only the index's own sibling .tmp leftover when the commit did not land",
    ),
    # -- the immutable read model: cache FILES beside the index --------------
    # `cache/transcript_index/read-models/<sid>/` holds SQLite companions and
    # their naming sidecars. Every path below is built by `_path()` from the
    # CONFIG ROOT plus a 32-hex token (`_token_for`), never from a caller string
    # and never below `sessions/`: publishing writes a sibling temp FILE and
    # renames it onto the companion, the sidecar does the same, the collector
    # unlinks unreferenced cache FILES, and the orphan sweep deletes FILES in a
    # directory whose own session has no index left. None of these can name a
    # session directory, a transcript, or an entry inside `sessions/`.
    (
        "local_operator/session/index_read_model.py::publish",
        "<path>.replace",
        "tmp FILE -> the companion's 32-hex cache path under cache/, never a session path",
    ),
    (
        "local_operator/session/index_read_model.py::publish",
        "<path>.unlink",
        "Removes only the build's own .tmp sibling when the publish did not commit, and "
        "SQLite's <temp>-journal beside it (a FILE named from that same temp path)",
        2,
    ),
    (
        "local_operator/session/index_read_model.py::collect",
        "<path>.unlink",
        "Unlinks an unreferenced companion/sidecar cache FILE by its 32-hex stem",
    ),
    (
        "local_operator/session/index_read_model.py::_sweep_orphans",
        "<path>.unlink",
        "Unlinks cache FILEs inside a read-models/<sid> directory whose session has no index; "
        "the directory itself is left in place",
    ),
    (
        "local_operator/session/index_read_model.py::_sweep_dead_writer_temps",
        "<path>.unlink",
        "Unlinks only FILEs under cache/.../read-models/<sid>/ whose NAME matches the "
        "writer-temp regex (<token>.<pid>.tmp[-journal]) and whose writer pid is dead or "
        "reused; never a directory, never a companion, never below sessions/",
    ),
    # -- team-bridge moderation evaluation: a tmp world the harness built ------
    # `teardown_fixture` deletes the fixture tree ONE eval case ran in, created by
    # `build_fixture` under a caller-supplied tmp root (`tmp_path / "world"` in the
    # tests). It requires the builder's provenance marker and both owned home/config
    # directories, and reapplies the builder's operator-root refusal. The path is
    # `world.root`, never a session id or directory, and evaluation reads no sessions/.
    (
        "local_operator/evaluation/team_bridge_moderation/fixture.py::teardown_fixture",
        "shutil.rmtree",
        "Deletes only a marked eval fixture with both owned directories; protected "
        "operator/session roots are refused before removal",
    ),
    # Heavy-job lease holder records. The only production directory is
    # `heavy_lease.lease_dir()` (`<config_dir>/run/heavy-jobs`, passed by
    # tools/builtin.py and services.py); try_acquire builds the record path as
    # `directory / f"slot-{slot}.json"` with an integer slot, and _write_record
    # publishes it through `atomic_files`. No session id enters the path.
    (
        "local_operator/heavy_lease.py::Lease.release",
        "<path>.unlink",
        "Removes only this lease's run/heavy-jobs/slot-<int>.json holder record FILE; "
        "the path never carries a session id, and unlink rejects directories.",
    ),
    (
        "local_operator/remote_compute/records.py::_compact_if_grown",
        "os.replace",
        "Publishes the run-record FILE over itself: config_dir/remote-compute/runs.jsonl, "
        "from a same-directory mkstemp temp. records_path() is the only path this module "
        "builds and it never leaves <config>/remote-compute/, so no session directory is "
        "reachable; os.replace refuses to put a file over a directory.",
    ),
    (
        "local_operator/remote_compute/records.py::_compact_if_grown",
        "os.unlink",
        "Removes only this call's own failed mkstemp temp FILE in that same "
        "<config>/remote-compute/ directory; unlink refuses directories, and the record "
        "rows are not session state.",
    ),
    (
        "local_operator/remote_compute/results.py::extract",
        "os.replace",
        "Renames this call's OWN mkdtemp staging directory onto the results destination. "
        "The source is a directory this call created (mkdtemp, 0700, this call's random "
        "suffix); the destination is refused unless it is ABSENT immediately before the "
        "rename, and a results destination is <config>/remote-compute/results/<run id> or "
        "an operator-supplied dest_dir — nothing here derives a path from a session id. "
        "The one thing os.replace could still overwrite is an EMPTY directory appearing in "
        "that check-then-rename window, and copying into sessions/ goes through "
        "restore_session, not this path.",
    ),
    (
        "local_operator/remote_compute/results.py::extract",
        "shutil.rmtree",
        "Removes ONLY the staging directory this call created, on the refusal path, by the "
        "exact path it captured from mkdtemp - a name that did not exist before this call "
        "and carries its random suffix. No session directory can carry that name, so this "
        "can never remove one.",
    ),
    # Heavy-lease audit trail rotation. Every caller of heavy_audit.record passes
    # the same `heavy_lease.lease_dir()`; `audit_path(directory)` is the fixed
    # `heavy-lease.jsonl` there, and rotation only shifts its fixed `.1`..`.3`
    # siblings. No session id or caller-supplied name enters any of the paths.
    (
        "local_operator/heavy_audit.py::_rotate_if_needed",
        "os.replace",
        "Renames only run/heavy-jobs/heavy-lease.jsonl and its fixed .1..3 generations "
        "within that directory (.3 overwritten: the count prune); the paths never carry a "
        "session id and never resolve under sessions/.",
    ),
    # Flat derived goal-presence index under <config_dir>/wakes/goals/ (a sibling
    # hierarchy outside sessions/). Every path is either a validated
    # <session_id>.json marker FILE, the fixed .indexed-v1 sentinel FILE, or a
    # sibling mkstemp .tmp FILE created by the same call — never a directory and
    # never under sessions/.
    (
        "local_operator/wakes/goals.py::sync_goal_index_entry",
        "os.replace",
        "Atomically publishes this call's sibling mkstemp .tmp FILE onto the derived "
        "<config_dir>/wakes/goals/<session_id>.json regular FILE; never under sessions/.",
    ),
    (
        "local_operator/wakes/goals.py::sync_goal_index_entry",
        "os.unlink",
        "Removes only this call's failed mkstemp .tmp FILE under <config_dir>/wakes/goals/; "
        "unlink refuses directories and never touches sessions/.",
    ),
    (
        "local_operator/wakes/goals.py::sync_goal_index_entry",
        "<path>.unlink",
        "Unlinks only the derived <config_dir>/wakes/goals/<session_id>.json marker FILE "
        "after _valid_goal_session_id(session_id); never under sessions/.",
    ),
    (
        "local_operator/wakes/goals.py::backfill_goal_index",
        "<path>.unlink",
        "Unlinks only stale derived <config_dir>/wakes/goals/<session_id>.json marker "
        "FILES during backfill; never under sessions/.",
    ),
    (
        "local_operator/wakes/goals.py::backfill_goal_index",
        "os.replace",
        "Atomically publishes this call's sibling mkstemp .indexed.*.tmp FILE onto "
        "<config_dir>/wakes/goals/.indexed-v1; never under sessions/.",
    ),
    (
        "local_operator/guard/session_scope.py::_atomic_write_binding",
        "os.replace",
        "Atomically publishes this call's sibling .guard-work-scope.*.tmp FILE onto "
        "sessions/<id>/.guard-work-scope.json inside a verified dir_fd; never removes a session.",
    ),
    (
        "local_operator/guard/session_scope.py::_atomic_write_binding",
        "os.unlink",
        "Removes only this call's own failed .guard-work-scope.*.tmp FILE after a failed "
        "atomic write; unlink refuses directories and never removes a session.",
    ),
    (
        "local_operator/wakes/goals.py::backfill_goal_index",
        "os.unlink",
        "Removes only this call's failed mkstemp .indexed.*.tmp FILE under "
        "<config_dir>/wakes/goals/; unlink refuses directories and never touches sessions/.",
    ),
    # -- Target-resident evaluation desktop MCP server & guest worker ---------
    (
        "local_operator/evaluation/desktop_mcp.py::capture_screen_local",
        "os.unlink",
        "Removes only this call's own tempfile.mkstemp(prefix='lop-screen-', suffix='.png') "
        "screenshot scratch FILE on scrot retry/finally; never touches sessions/.",
        2,
    ),
    (
        "local_operator/evaluation/desktop_mcp.py::DesktopMcpRuntime.ask_user",
        "os.replace",
        "Atomically publishes this call's sibling .<qid>.<rand>.tmp FILE onto "
        "<ask_dir>/questions/<qid>.json in the caller-supplied ask bridge; never sessions/.",
    ),
    (
        "local_operator/evaluation/guest_worker.py::declare_desktop_mcp_server",
        "os.replace",
        "Atomically publishes this call's sibling .mcp.json.<rand>.tmp FILE onto "
        "<config_dir>/mcp.json; never touches sessions/.",
    ),
    (
        "local_operator/evaluation/guest_worker.py::_cleanup_sensitive_files",
        "<path>.unlink",
        "Unlinks only fixed credential/auth filenames (_SENSITIVE_CONFIG_PATTERNS) directly "
        "under <config_dir> after checking is_file()/is_symlink(); never directories or sessions/.",
    ),
    (
        "local_operator/evaluation/guest_worker.py::_write_events_gzip",
        "os.replace",
        "Atomically publishes this call's sibling .events.jsonl.gz.<pid>.<tid>.<rand>.tmp FILE "
        "onto <output_dir>/events.jsonl.gz in the episode output root; never sessions/.",
    ),
    (
        "local_operator/evaluation/guest_worker.py::_write_outcome_json",
        "os.replace",
        "Atomically publishes this call's sibling .outcome.json.<pid>.<tid>.<rand>.tmp FILE onto "
        "<output_dir>/outcome.json in the episode output root; never sessions/.",
    ),
    (
        "local_operator/session/open_trace.py::_maybe_rotate_locked",
        "os.replace",
        "Rotates the operator-configured regular JSONL trace FILE (LOP_OPEN_TRACE) to <path>.1 "
        "once it exceeds 16 MiB, guarded by stat.S_ISREG(st.st_mode); never renames directories "
        "or touches sessions/.",
    ),
    (
        "local_operator/plugins/marketplaces.py::MarketplaceStore._remove_cloned_marketplace_dir",
        "shutil.rmtree",
        "Deletes only a cloned Git marketplace subdir directly under <config_root>/marketplaces/ "
        "after MARKETPLACE_ID_RE slug validation, parent == marketplaces_dir check, non-symlink "
        "check, and resolved containment inside marketplaces_dir; never touches sessions/.",
    ),
    (
        "local_operator/plugins/marketplaces.py::MarketplaceStore._remove_cached_marketplace_json",
        "<path>.unlink",
        "Unlinks only the cached manifest JSON <config_root>/marketplaces/<id>.json after "
        "MARKETPLACE_ID_RE validation, parent == marketplaces_dir, non-symlink, and is_file() "
        "checks; never deletes directories or touches sessions/.",
    ),
    # -- Local Operator Computer companion state, policy store, and trajectory artifacts --
    (
        "local_operator/computer_use/backend.py::ComputerHostClient.launch_verified_companion",
        "<path>.remove",
        "Calls state_store.remove(self._root) before relaunching a stale or "
        "version-drifted companion, unlinking only the machine-local "
        "<config_dir>/run/computer-use/host.json FILE; never touches sessions/.",
    ),
    (
        "local_operator/computer_use/cli.py::_cmd_stop",
        "<path>.remove",
        "Calls state_store.remove(), unlinking only the machine-local "
        "<config_dir>/run/computer-use/host.json FILE; never touches sessions/.",
        2,
    ),
    (
        "local_operator/computer_use/state.py::remove",
        "<path>.remove",
        "Delegates to browser_bridge.state.remove(..., dirname='run/computer-use', "
        "filename='host.json'), unlinking only that machine-local discovery FILE; "
        "never touches sessions/.",
    ),
    (
        "local_operator/computer_use/policy.py::_atomic_write_0600",
        "os.replace",
        "Atomically publishes this call's sibling mkstemp .*.tmp FILE onto "
        "<config_dir>/computer-use-policy.json; never touches sessions/.",
    ),
    (
        "local_operator/computer_use/policy.py::_atomic_write_0600",
        "<path>.unlink",
        "Removes only this call's own failed mkstemp .*.tmp FILE under <config_dir>; "
        "unlink refuses directories and never touches sessions/.",
    ),
    (
        "local_operator/computer_use/trajectory.py::TrajectoryStore.save_screenshot_artifact",
        "<path>.unlink",
        "Removes only this call's own failed screenshot FILE under "
        "<session_dir>/computer-use/artifacts/<worker_id>/; unlink refuses directories "
        "and never removes a session directory.",
    ),
    (
        "local_operator/harness/artifact_ledger.py::cleanup_pre_mutation_backups",
        "shutil.rmtree",
        "Removes only the dedicated non-symlink per-turn .pre_mutation_backups and "
        "sibling .pre_mutation_markup_backups subdirectories under scratchpad after "
        "asserting target.name in (PRE_MUTATION_BACKUP_DIRNAME, "
        "PRE_MUTATION_MARKUP_BACKUP_DIRNAME); never removes scratchpad itself or any "
        "session directory.",
    ),
    (
        "local_operator/harness/verifier_browser.py::_write_same_origin_spill",
        "os.replace",
        "Atomically publishes only this call's NamedTemporaryFile regular FILE onto "
        "a freshly minted same_origin_get_<hex>.{json,txt} inside the non-symlink "
        "verifier spill_dir; os.replace rejects directory targets and never touches "
        "sessions/.",
    ),
    (
        "local_operator/harness/verifier_browser.py::_write_same_origin_spill",
        "os.unlink",
        "Cleans up only this call's own .same_origin_get_*.tmp regular FILE on write "
        "or replace failure inside verifier spill_dir; unlink refuses directories "
        "and never touches sessions/.",
    ),
    (
        "local_operator/harness/contract_verifier.py::cleanup_contract_dir",
        "shutil.rmtree",
        "Removes only ephemeral lop-verify-* temp directories directly under "
        "tempfile.gettempdir() (rejects symlinks, non-prefix names, and any other parent); "
        "never touches session directories.",
    ),
    # -- Auxiliary storage bounds (PR 4): caches, browser artifacts, logs, backups, audit --
    (
        "local_operator/browser_files.py::sweep_browser_artifacts",
        "<path>.unlink",
        "Unlinks only S_ISREG-verified regular artifact files under browser/downloads/ "
        "or browser/recordings/ past TTL or byte cap; never touches sessions/ or dirs.",
    ),
    (
        "local_operator/code_requests/cache.py::_enforce_byte_cap",
        "<path>.unlink",
        "Unlinks only S_ISREG-verified regular cache files under cache/code_requests/<host>/ "
        "and top-level <sid>.json scan-cache files directly under cache/code_requests/ "
        "when over CACHE_MAX_BYTES; never touches sessions/ or directories.",
    ),
    (
        "local_operator/secrets/audit.py::_unlink_regular_file",
        "os.unlink",
        "Unlinks only S_ISREG-verified regular files under secrets/ (this call's O_EXCL "
        "audit-archive temp file or aged audit-archive-*.jsonl.{zst,gz}); never sessions/.",
    ),
    (
        "local_operator/secrets/audit.py::rotate_checkpoint",
        "os.replace",
        "Atomically publishes this call's O_EXCL 0600 audit-archive temp FILE onto "
        "<secrets_dir>/audit-archive-<YYYYMM>*.jsonl.{zst,gz}; never touches sessions/.",
    ),
    (
        "local_operator/session/cold_metadata.py::evict_cold_metadata_cache",
        "<path>.unlink",
        "Unlinks only S_ISREG-verified *.json files directly under cache/cold_replay/ "
        "when over COLD_REPLAY_MAX_BYTES; never follows symlinks or touches sessions/.",
    ),
    (
        "local_operator/session/open_trace.py::sweep_open_traces",
        "os.replace",
        "Rotates an S_ISREG-verified *.jsonl FILE directly under <config_dir>/open-trace/ "
        "onto <name>.1 once > 16 MiB; never renames directories or touches sessions/.",
    ),
    (
        "local_operator/session/open_trace.py::sweep_open_traces",
        "os.unlink",
        "Removes only S_ISREG-verified *.jsonl.1 backup FILEs older than 7 days or "
        "oversized (> 16 MiB) stale (> 7 days) *.jsonl FILEs directly under "
        "<config_dir>/open-trace/; never touches sessions/ or dirs.",
    ),
    (
        "local_operator/session/prefix_cache.py::evict_prefix_cache",
        "<path>.unlink",
        "Unlinks only S_ISREG-verified *.prefix.v1.bin files directly under "
        "cache/transcript_prefix/ when over PREFIX_CACHE_MAX_BYTES; never touches sessions/.",
    ),
    (
        "local_operator/session/transcript_index.py::evict_transcript_index_cache",
        "<path>.unlink",
        "Unlinks only S_ISREG-verified derived index/read-model files under "
        "cache/transcript_index/ when over TRANSCRIPT_INDEX_MAX_BYTES; never touches sessions/.",
    ),
    (
        "local_operator/storage_hygiene.py::_unlink_regular",
        "os.unlink",
        "Unlinks only S_ISREG-verified regular files (aged logs/exec-*.log, aged backups/*, "
        "or this call's failed O_EXCL temp files); never removes directories or session dirs.",
    ),
    (
        "local_operator/storage_hygiene.py::_atomic_write_compressed",
        "os.replace",
        "Atomically publishes an O_EXCL 0600 compressed archive temp FILE (.1.zst/.1.gz) "
        "beside rotated launchd/session maintenance logs; replace refuses directory targets.",
    ),
    (
        "local_operator/storage_hygiene.py::_atomic_write_bytes_durable",
        "os.replace",
        "Atomically publishes an O_EXCL 0600 temp FILE onto sessions/.cleanup-log.jsonl, "
        "sessions/.compression-log.jsonl, or run/storage-hygiene.json; never a session dir.",
    ),
    (
        "local_operator/providers/usage_cache.py::UsageCacheStore._quarantine_corrupt_db",
        "<path>.unlink",
        "Unlinks the regular FILE usage_cache.db (and its -wal/-shm sidecars) only AFTER "
        "copying all three to a sibling .corrupt-<ts> name and quick_check proved it damaged "
        "(the other call removes that tool's own just-made copies); refuses a non-file path, "
        "never touches sessions/ or any directory.",
        2,
    ),
    (
        "local_operator/computer_use/session_registry.py::clear_record",
        "<path>.unlink",
        "Unlinks only <config>/computer-use/session-registry/<validated-binding>.json, "
        "outside sessions/; read_record proves the expected empty record, _file rejects "
        "symlinks/non-regular files, and the post-unlink read proves removal.",
    ),
    (
        "local_operator/tools/eval.py::_close_kernel",
        "shutil.rmtree",
        "Removes only kernel.temp_runtime_dir minted by _spawn via "
        "tempfile.mkdtemp(prefix='lo-rt-') under /tmp (or tempdir) as a short "
        "XDG_RUNTIME_DIR for read-only eval kernels; never accepts a session path.",
    ),
    (
        "local_operator/tools/eval.py::_spawn",
        "shutil.rmtree",
        "Rollback cleanup on failed read-only eval spawn of temp_runtime_dir minted "
        "in this call via tempfile.mkdtemp(prefix='lo-rt-') under /tmp (or tempdir); "
        "never accepts a session path.",
    ),
    (
        "local_operator/session/runtime/courier_auth.py::bind_posix_bootstrap",
        "os.unlink",
        "Unlinks ONLY the hash-named /tmp/lop-lcc-<sha256-prefix>.sock Unix domain "
        "socket inode from posix_socket_path(config_dir) while holding the exclusive "
        "sibling flock; it is a socket inode under /tmp and can never reach a "
        "directory or any path under sessions/.",
    ),
    (
        "local_operator/session/runtime/courier_auth.py::cleanup_posix_bootstrap_files",
        "os.unlink",
        "Unlinks ONLY the inode-verified hash-named /tmp/lop-lcc-<sha256-prefix>.sock "
        "Unix domain socket inode from posix_socket_path(config_dir) (os.stat "
        "st_ino equality check while holding flock); can never reach a directory "
        "or any path under sessions/.",
    ),
)


_ALLOWED: dict[str, str] = {f"{row[0]}::{row[1]}": str(row[2]) for row in _ALLOWED_ROWS}
_ALLOWED_COUNTS: dict[str, int] = {
    f"{row[0]}::{row[1]}": int(row[3]) if len(row) > 3 else 1 for row in _ALLOWED_ROWS
}


def _qualname_index(tree: ast.Module) -> dict[int, str]:
    """Line → enclosing ``Class.method`` / ``function`` / ``<module>``."""
    owner: dict[int, str] = {}

    def visit(node: ast.AST, stack: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = [*stack, child.name]
                for line in range(child.lineno, (child.end_lineno or child.lineno) + 1):
                    owner[line] = ".".join(inner)
                visit(child, inner)
            else:
                visit(child, stack)

    visit(tree, [])
    return owner


def _import_aliases(tree: ast.Module) -> dict[str, tuple[str, str | None]]:
    """Local name → ``(module, attribute or None)`` for every import.

    ``import shutil as sh`` → ``sh: ("shutil", None)``;
    ``from shutil import rmtree as rm`` → ``rm: ("shutil", "rmtree")``;
    ``from os import path`` → ``path: ("os", "path")``. Resolving these is
    what makes the guard see ``rm(d)`` and ``sh.rmtree(d)`` as
    ``shutil.rmtree`` — round 1 of review mutation-tested the guard and both
    spellings walked straight through (R1-2, M2/M3).
    """
    aliases: dict[str, tuple[str, str | None]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                aliases[local] = (alias.name.split(".")[0], None)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            for alias in node.names:
                aliases[alias.asname or alias.name] = (top, alias.name)
    return aliases


def _classify(node: ast.Call, aliases: dict[str, tuple[str, str | None]]) -> str | None:
    """The label for a call that could remove or displace a filesystem entry,
    or ``None``.

    BIAS TOWARD FALSE POSITIVES. Any call whose name is in :data:`_NAMES`
    counts unless it is provably the string method: a ``.replace(a, b)`` with
    two positional arguments and no keywords is ``str.replace`` (``Path.replace``
    takes exactly one), and a ``.remove(x)`` on a receiver that is a literal
    list/set/dict is a container method. Everything else — a variable
    receiver (``target.rmdir()``), a call receiver (``Path(...).unlink()``),
    an attribute chain (``self.path.rename(x)``), a bare name resolved through
    an import alias — is reported and resolved through :data:`_ALLOWED` with
    a reason. A guard that skipped the commonest shape in this codebase
    (``session_dir = config_dir / "sessions" / id; session_dir.rmdir()``) was
    the round-1 finding (R1-2, M4/M5/M7).
    """
    func = node.func
    positional = len(node.args)
    keywords = {kw.arg for kw in node.keywords}
    if isinstance(func, ast.Name):
        # Bare name: only meaningful through an import alias.
        module, attr = aliases.get(func.id, (None, None))
        if module in _FS_MODULES and attr in _NAMES:
            return f"{module}.{attr}"
        return None
    if not isinstance(func, ast.Attribute) or func.attr not in _NAMES:
        return None
    name = func.attr
    receiver = func.value
    if isinstance(receiver, ast.Name):
        module, attr = aliases.get(receiver.id, (None, None))
        if module in _FS_MODULES and attr is None:
            return f"{module}.{name}"  # os.replace / shutil.rmtree / sh.rmtree
        if receiver.id in _FS_MODULES:
            return f"{receiver.id}.{name}"
    # str.replace / str.removeprefix shapes: two positionals, or the
    # ``count`` keyword, are never Path.replace(target).
    if name == "replace" and (positional != 1 or keywords - {"target"}):
        return None
    if name == "rename" and (positional != 1 or keywords - {"target"}):
        return None
    if name == "move" and positional != 2 and "dst" not in keywords:
        return None
    if name == "remove" and isinstance(receiver, (ast.List, ast.Set, ast.Dict, ast.ListComp)):
        return None
    if name in ("rmdir", "unlink") and positional > 0:
        return None  # Path.rmdir()/unlink() take no positional argument
    if name in ("removedirs", "renames") and not isinstance(receiver, ast.Name):
        return None  # os-only functions
    return f"<path>.{name}"


_SHELL_REMOVERS = ("rm ", "rm\t", "rmdir ", "rm -", "unlink ")


def _shell_remover(node: ast.Call) -> str | None:
    """A shell-out whose command text starts with ``rm``/``rmdir``: the M8
    shape (``os.system("rm -rf " + str(dir))``). Only the literal prefix of
    the command is inspected, so ``["git", "rm"]`` is not caught here — the
    point is naming the obvious spelling, not parsing shell."""
    func = node.func
    dotted = None
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        dotted = (func.value.id, func.attr)
    elif isinstance(func, ast.Name):
        dotted = (None, func.id)
    if dotted is None or dotted[1] not in ("system", "run", "call", "check_call", "Popen"):
        return None
    if not node.args:
        return None
    first = node.args[0]
    texts: list[str] = []
    for leaf in ast.walk(first):
        if isinstance(leaf, ast.Constant) and isinstance(leaf.value, str):
            texts.append(leaf.value)
        elif isinstance(leaf, ast.List) and leaf.elts:
            head = leaf.elts[0]
            if isinstance(head, ast.Constant) and isinstance(head.value, str):
                texts.append(head.value + " ")
    if any(t.lstrip().startswith(_SHELL_REMOVERS) or t.strip() in ("rm", "rmdir") for t in texts):
        return f"shell:{dotted[1]}(rm ...)"
    return None


@functools.lru_cache(maxsize=1)
def _call_sites() -> tuple[tuple[str, int, str, str], ...]:
    """``(relative path, line, call label, owner)`` for EVERY classified call.

    Cached once per module: four separate tests in this file query the same
    immutable package tree, so caching avoids parsing all ~1,683 ``.py`` files
    four times without dropping a single assertion.
    """
    prefilter_tokens = tuple(_NAMES | {"system", "run", "call", "check_call", "Popen"})
    found: list[tuple[str, int, str, str]] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        # Sound prefilter: every `_classify` and `_shell_remover` match requires
        # one of `_NAMES` or a shell-runner call name to appear in the source.
        if not any(tok in source for tok in prefilter_tokens):
            continue
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(source, filename=rel)
        aliases = _import_aliases(tree)
        matched: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            label = _classify(node, aliases) or _shell_remover(node)
            if label is None:
                continue
            matched.append((node.lineno, label))
        if not matched:
            continue
        owners = _qualname_index(tree)
        for lineno, label in matched:
            found.append((rel, lineno, label, owners.get(lineno, "<module>")))
    return tuple(found)


def _offenders() -> list[tuple[str, int, str, str]]:
    """Classified calls NOT allow-listed."""
    return [site for site in _call_sites() if f"{site[0]}::{site[3]}::{site[2]}" not in _ALLOWED]


def test_no_session_directory_removal_outside_cleanup() -> None:
    offenders = _offenders()
    assert not offenders, "\n".join(
        [
            "Calls that can remove/rename/replace a directory, not allow-listed in "
            "tests/unit/session/test_no_session_deletion.py. If the call provably "
            "cannot reach a directory under sessions/, add it to _ALLOWED with the "
            "reason; if it can, it belongs in session/cleanup.py behind the guards.",
            *(
                f"  {rel}:{line}: {call} in {owner}  (key: {rel}::{owner}::{call})"
                for rel, line, call, owner in offenders
            ),
        ]
    )


#: Functions near the session store that DISPLACE a path (``rename``/
#: ``replace``/``renames``/``move``), each with the receiver it displaces.
#: Every one is a tmp-file-to-file atomic write or an in-memory facade; a
#: session DIRECTORY rename is a deletion of the original by another name,
#: and none of these can reach one. A new displacer in the neighbourhood
#: fails here even if allow-listed above (R3-3, I5: a ``session_dir.replace``
#: in ``write_session_title`` rode on that function's existing row).
_NEAR_DISPLACERS: frozenset[str] = frozenset(
    {
        "local_operator/session/creation.py::write_session_cwd",  # tmp -> cwd.json
        # tmp -> the session's own transcript archive / a cache meta FILE /
        # sessions/last-compression.json; never a session directory (see the
        # allow-list rows above for the full argument).
        "local_operator/session/compression.py::_publish",
        "local_operator/session/cleanup.py::_write_record",  # tmp -> last-cleanup.json
        # tmp FILE -> read-models/<32-hex>.sqlite / .naming.json under cache/: the
        # receiver is a companion token path built from the config root, never a
        # session directory (see the allow-list rows below for the full argument).
        "local_operator/session/index_read_model.py::publish",
        # tmp FILE -> sessions/<id>/inbox.jsonl inside the session it was handed;
        # the commit swaps one spool file, never a directory.
        "local_operator/session/runtime/inbox.py::commit_inbox_batch",
        # tmp -> .session-holds.json (the holds map, beside the log)
        "local_operator/session/cleanup.py::_write_holds",
        # THE PATH DISPLACERS THAT MAY NAME A SESSION DIRECTORY are this module's
        # own two functions. The first: the mesh commit renames sessions/<id> out to
        # network/handed-away/ once the destination holds a verified copy. Every
        # other rename in this neighbourhood is a temp-file swap; the first is
        # argued for in the allow-list above ("the rename is what makes 'exactly
        # one copy' atomic").
        "local_operator/session/cleanup.py::hand_off_session_dir",
        # The second, and the only other: a refused mesh recovery's partial copy,
        # renamed out to network/quarantine/ (never deleted) once its claim proves
        # this call created it (inode) and still claims it (see its allow-list row).
        "local_operator/session/cleanup.py::_rename_noreplace",
        # tmp -> .session-census.json (the census baseline, beside the log)
        "local_operator/session/census.py::_write_census",
        # tmp -> <UTC>-<session>.json manifest FILE under sessions/.cleanup-manifests,
        # never a session directory (the target is a regular file).
        "local_operator/session/delegated_retention.py::_write_cleanup_manifest",
        # tmp -> tags/<type>/<id>.json under config_dir()/tags, never sessions/
        "local_operator/session/session_tags.py::_write",
        # tmp -> auto-tag.json, a FILE inside the child's own session directory
        "local_operator/session/auto_tag.py::record_fork",
        # tmp FILE -> <config>/cache/cold_replay/<id>.absence.json: the absence-proof
        # sidecar beside the cold-open metadata record -- a DERIVED cache FILE under
        # cache/, built from the config dir plus the session id, never a session
        # directory.
        "local_operator/session/replay_cache.py::_record_absence",
        # tmp -> update-window.json (the update window's handover marker)
        "local_operator/session/runtime/inbox.py::write_update_window",
        # stop-sweeps.jsonl -> stop-sweeps.jsonl.1 (a FILE under config_dir()/logs)
        "local_operator/session/runtime/stop_ledger.py::_append",
        "local_operator/session/frontend_state.py::SnapshotJobs.__init__",  # str.replace
        "local_operator/session/frontend_state.py::SnapshotWakeScheduler.__init__",
        "local_operator/session/frontend_state.py::SnapshotMonitorScheduler.__init__",
        "local_operator/session/frontend_state.py::SnapshotSubagentComms.__init__",
        "local_operator/session/frontend_state.py::SnapshotMcpManager.__init__",
        # Same receiver, same reason: the local publication installs an accepted
        # directory onto the in-memory FrontendStateStore before the desktop
        # bridge repaints from it. `store.replace(state)` is a state swap, never
        # a path operation, and this function holds no session-directory path at
        # all (it is handed a plain directory string).
        "local_operator/session/attached.py::AttachedSession._publish_working_directory",
        # Same receiver, same reason, one function over: the refresh-retire drop
        # swaps the in-memory frontend state (clearing the stale streaming bit)
        # and holds no session-directory path at all.
        "local_operator/session/attached.py::AttachedSession._drop_liveness_claim",
        "local_operator/session/frontend_state.py::FrontendStateStore.checkpoint",  # tmp -> FILE
        "local_operator/session/attached.py::AttachedSession._install_frontend",  # facade
        "local_operator/session/attached.py::AttachedSession._apply_frontend_facades",  # facade
        "local_operator/session/runtime/inbox.py::_replace_remainder",  # tmp -> inbox FILE
        "local_operator/session/runtime/registry.py::_staged_write",  # tmp -> record FILE
        # tmp -> lane/stop receipt FILE inside the child's own transcript dir;
        # same shape as the row above, one directory in (see the allow-list rows).
        "local_operator/session/subagent_ledger.py::_staged_write",
        "local_operator/session/runtime/rescue.py::write_ledger",  # tmp -> rescue/<id>.json
        "local_operator/session/runtime/registry.py::_reap_dead_record",  # -> reaped/ FILE
        "local_operator/session/runtime/viewers.py::publish_viewer",  # tmp -> viewer FILE
        "local_operator/session/transcript_index.py::write_index",  # tmp -> index FILE
        "local_operator/session/transcript_index.py::_publish_store",  # tmp -> snapshot FILE
        "local_operator/session/archived.py::_write_archived",  # tmp -> archive index FILE
        # side-conversation.json regular FILE -> promoted-side-conversation.json FILE
        "local_operator/session/side_conversations.py::promote",
        "local_operator/session/temporary.py::_write_mark_file",  # tmp -> temporary.json FILE
        "local_operator/session/session.py::_replace_roster_sidecar",  # tmp -> roster FILE
        # tmp -> runtime-stall-<pid>.deadline FILE. Both paths are log_dir() + an int
        # pid and nothing else (see the allow-list rows above): no session id, no
        # caller input, so neither can name a path under sessions/.
        "local_operator/session/runtime/stall_watchdog.py::_record_deadline",
        # The worker is called with AgentRegistry.config_dir (the config root),
        # while sessions live in its separate sessions/<id> child. Its destination
        # is config_dir / the fixed .store-maintenance.json basename and its temp
        # FILE is created with mkstemp(dir=config_dir), so these file replacements
        # cannot rename a session directory.
        "local_operator/session_factory.py::_write_store_maintenance_stamp",
        "local_operator/session/transcript.py::Transcript._replace_file",  # tmp -> transcript
        # fold-on-open tmp FILE -> transcript.jsonl in the same session directory
        "local_operator/session/transcript.py::Transcript._rewrite_without_lines",
        # Same-directory .execution-lease.<generation>.tmp FILE -> .execution-lease FILE;
        # destination must still contain the rechecked dead claim under the recovery lock.
        "local_operator/session_lease.py::_publish_claim",
        # The handoff journal: a tmp FILE -> ``<config>/network/pending-move.json``.
        # Its receiver is that file, and the move's own reader turns a missing one
        # into "no handoff in flight".
        "local_operator/session/placement.py::_write_journal",  # tmp -> journal FILE
        # tmp -> approvals.json, a FILE inside the conversation's own directory
        # (the atomic-write shape every other sidecar writer here uses).
        "local_operator/session/approval_policy.py::write_override",
        # verified staging part (<root>/network/staging/files/) -> attachments/<d>.bin
        "local_operator/session/attachments.py::AttachmentStore.adopt_file",
        # regular JSONL trace FILE (LOP_OPEN_TRACE) -> <path>.1 once > 16 MiB (S_ISREG-guarded)
        "local_operator/session/open_trace.py::_maybe_rotate_locked",
        # regular JSONL trace FILE under <config_dir>/open-trace/ -> <path>.1 once > 16 MiB
        "local_operator/session/open_trace.py::sweep_open_traces",
        # config-root .attachment-gc-state.json tmp FILE -> .attachment-gc-state.json FILE
        "local_operator/session/attachment_gc.py::_write_gc_state",
        # attachments/<digest>.{bin,json}.tmp FILE -> attachments/<digest>.{bin,json} FILE
        "local_operator/session/attachment_gc.py::_atomic_publish_blob",
        # attachments/<digest>.json.tmp FILE -> attachments/<digest>.json FILE (skip_tier1 stamp)
        "local_operator/session/attachment_gc.py::_atomic_stamp_skip_tier1",
        # attachments/<digest>.{bin,json}.tmp FILE -> attachments/<digest>.{bin,json} FILE
        "local_operator/session/attachments.py::_atomic_write_bytes",
    }
)


def _near_sessions() -> set[str]:
    return {
        *sorted(p.relative_to(ROOT).as_posix() for p in (PACKAGE / "session").rglob("*.py")),
        "local_operator/session_factory.py",
        "local_operator/resume.py",
        "local_operator/session_lease.py",
    }


def test_cleanup_module_is_the_only_directory_remover_near_sessions() -> None:
    """Belt for the allow-list itself: a DIRECTORY remover (``rmtree``/
    ``rmdir``/``removedirs``) under ``local_operator/session/``,
    ``session_factory.py``, ``resume.py`` and ``session_lease.py`` may appear
    in exactly ONE function — the cleanup remover — allow-listed or not."""
    near = _near_sessions()
    hits = sorted(
        f"{rel}::{owner}"
        for rel, _line, label, owner in _call_sites()
        if rel in near and label.rsplit(".", 1)[-1] in ("rmtree", "rmdir", "removedirs")
    )
    # The single remover MOVED when the scratchpad-content pass arrived
    # (delegated content reclaim): remove_session_dir now delegates its rmtree
    # to _bounded_rmtree so ONE call site — hook and pre-widen walk included —
    # serves both it and remove_scratchpad_entry (see the allow-list rows).
    # The belt's intent is unchanged: exactly ONE function, inside the cleanup
    # module, holds a directory remover anywhere near sessions.
    assert hits == [f"{CLEANUP_MODULE}::_bounded_rmtree"], hits


def test_displacers_near_sessions_are_the_named_set() -> None:
    """Second belt (R3-3): a ``rename``/``replace``/``renames``/``move`` in the
    same neighbourhood must be one of :data:`_NEAR_DISPLACERS` — by function,
    so the allow-list's shape key cannot excuse a session-directory rename
    added to a function that already replaces a sidecar file."""
    near = _near_sessions()
    hits = {
        f"{rel}::{owner}"
        for rel, _line, label, owner in _call_sites()
        if rel in near and label.rsplit(".", 1)[-1] in ("rename", "replace", "renames", "move")
    }
    unexpected = sorted(hits - _NEAR_DISPLACERS)
    assert not unexpected, (
        "a path displacer appeared near the session store; if it cannot reach a "
        f"session directory add it to _NEAR_DISPLACERS with its receiver: {unexpected}"
    )
    gone = sorted(_NEAR_DISPLACERS - hits)
    assert not gone, f"_NEAR_DISPLACERS entries with no call any more: {gone}"


def test_allow_list_is_not_stale() -> None:
    """Every allow-list entry must name EXACTLY as many live call sites as it
    declares: a removed call cannot leave a dangling permission behind for
    the next one, and a NEW same-shape call in an excused function cannot
    ride on the existing row (R3-3). The message names the key, the declared
    and the live count, and every line, so the fix is one edit."""
    live: dict[str, list[int]] = {}
    for rel, line, label, owner in _call_sites():
        live.setdefault(f"{rel}::{owner}::{label}", []).append(line)
    stale = sorted(set(_ALLOWED) - set(live))
    assert not stale, f"allow-list entries with no call site any more: {stale}"
    drift = [
        f"{key}: declared {_ALLOWED_COUNTS[key]}, live {len(live[key])} "
        f"at lines {sorted(live[key])}"
        for key in sorted(_ALLOWED)
        if len(live[key]) != _ALLOWED_COUNTS[key]
    ]
    assert not drift, (
        "allow-list rows whose call count changed; a NEW call needs its own review "
        "(bump the count with a reason) and a removed one needs the row trimmed:\n  "
        + "\n  ".join(drift)
    )


_MUTANTS = [
    # (source appended to a real module, label the guard must report)
    ("import shutil\n\ndef _m(d):\n    shutil.rmtree(d)\n", "shutil.rmtree"),
    ("from shutil import rmtree\n\ndef _m(d):\n    rmtree(d)\n", "shutil.rmtree"),
    ("import shutil as sh\n\ndef _m(d):\n    sh.rmtree(d)\n", "shutil.rmtree"),
    ("def _m(cfg):\n    target = cfg / 'sessions' / 'x'\n    target.rmdir()\n", "<path>.rmdir"),
    ("def _m(cfg, t):\n    t.rename(cfg / 'sessions' / 'y')\n", "<path>.rename"),
    (
        "from pathlib import Path\n\ndef _m(cfg):\n    Path(cfg, 'sessions', 'x').rmdir()\n",
        "<path>.rmdir",
    ),
    ("def _m(d):\n    (d / 'transcript.jsonl').unlink()\n", "<path>.unlink"),
    ("import os\n\ndef _m(d):\n    os.remove(d / 'transcript.jsonl')\n", "os.remove"),
    ("from os import replace as swap\n\ndef _m(a, b):\n    swap(a, b)\n", "os.replace"),
    ("import shutil\n\ndef _m(a, b):\n    shutil.move(a, b)\n", "shutil.move"),
    ("import os\n\ndef _m(d):\n    os.system('rm -rf ' + str(d))\n", "shell:system(rm ...)"),
    (
        "import subprocess\n\ndef _m(d):\n    subprocess.run(['rm', '-rf', str(d)])\n",
        "shell:run(rm ...)",
    ),
]


@pytest.mark.parametrize(
    "source,label", _MUTANTS, ids=[m[1] + str(i) for i, m in enumerate(_MUTANTS)]
)
def test_the_guard_names_every_remover_shape(
    source: str, label: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove the guard can fail, per shape — the review round-1 mutants
    (R1-2) plus ``unlink``/``os.remove``/aliased ``os.replace``/``shutil.move``.
    A copy of the package is NOT made; instead the classifier is run over a
    synthetic module the way ``_call_sites`` runs it over a real one."""
    tree = ast.parse(source, filename="mutant.py")
    aliases = _import_aliases(tree)
    labels = [
        _classify(node, aliases) or _shell_remover(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    ]
    assert label in labels, (source, labels)


@pytest.mark.parametrize(
    "source",
    [
        "x = 'a-b'.replace('-', '_')\n",
        "def f(s, a, b):\n    return s.replace(a, b)\n",
        "def f(s):\n    return s.replace('a', 'b', 1)\n",
        "[1, 2].remove(1)\n",
        "def f(lst, v):\n    {1, 2}.remove(v)\n",
    ],
)
def test_the_guard_ignores_string_and_container_methods(source: str) -> None:
    tree = ast.parse(source)
    aliases = _import_aliases(tree)
    labels = [_classify(n, aliases) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert all(label is None for label in labels), labels


def test_every_allowed_entry_has_a_reason() -> None:
    """Every ``_ALLOWED`` entry carries a non-empty review justification.

    Checked in one loop rather than ~680 parametrized items so pytest does not
    pay 680× function-scoped fixture setup/teardown for trivial string checks.
    """
    missing = [key for key in sorted(_ALLOWED) if not _ALLOWED[key].strip()]
    assert not missing, f"_ALLOWED entries missing a reason: {missing}"


# -- the temporary-chat pass: the two companion assertions --------------------
#
# The module docstring's promise ("removes nothing when disabled") holds for a
# store with no marks. The temporary pass is NOT gated by ``enabled`` (the mark
# is the opt-in), so these two cells pin exactly what it may remove: nothing on
# an unmarked store, and ONLY the expired, marked, unguarded ids on a store with
# cleanup disabled.


def _temporary_store(tmp_path: Path, count: int = 50) -> tuple[Path, float]:
    import json as _json
    import os as _os

    from local_operator.session.cleanup import mark_store

    sessions = tmp_path / "sessions"
    sessions.mkdir(parents=True)
    mark_store(sessions)
    now = 2_000_000_000.0
    for index in range(count):
        directory = sessions / f"{index:012x}"
        directory.mkdir()
        transcript = directory / "transcript.jsonl"
        transcript.write_text(_json.dumps({"type": "message"}) + "\n", encoding="utf-8")
        stamp = now - 400 * 86400
        _os.utime(transcript, (stamp, stamp))
    return tmp_path, now


def test_the_temporary_pass_removes_nothing_from_an_unmarked_store(tmp_path: Path) -> None:
    from local_operator.session.cleanup import CleanupPolicy, run_temporary_pass

    root, now = _temporary_store(tmp_path)
    before = sorted(p.name for p in (root / "sessions").iterdir())
    policy = CleanupPolicy(enabled=False, max_sessions=1, max_inactive_days=1, remove_empty=True)
    result = run_temporary_pass(root, policy, actor="test", now=now)
    assert result.expired == [] and result.children == []
    assert sorted(p.name for p in (root / "sessions").iterdir()) == before


def test_the_temporary_pass_removes_only_expired_marked_unguarded_ids(tmp_path: Path) -> None:
    from local_operator.session import temporary
    from local_operator.session.cleanup import (
        CleanupPolicy,
        run_temporary_pass,
        set_hold,
    )

    root, now = _temporary_store(tmp_path)
    marked = [f"{index:012x}" for index in (1, 2, 3)]
    for session_id in marked:
        assert temporary.write_mark(root, session_id, True, by="cli", now=now - 3600).ok
    fresh = f"{4:012x}"
    assert temporary.write_mark(root, fresh, True, by="cli", now=now - 60).ok
    assert set_hold(root / "sessions", marked[2], reason="keep it", by="test")
    policy = CleanupPolicy(enabled=False, delegated_enabled=False)
    result = run_temporary_pass(root, policy, actor="test", now=now)
    assert sorted(result.expired) == marked[:2], (result.held, result.errors)
    left = {p.name for p in (root / "sessions").iterdir() if p.is_dir()}
    assert left == {f"{index:012x}" for index in range(50)} - set(marked[:2])
