"""Recoverable, private Git snapshots for children that may die without settling.

A checkpoint is a commit under ``refs/lop/wip`` rather than a stash: stashing
rewrites the shared worktree and index, potentially destroying another lane's
work. This deliberately captures the whole repository, not just files attributed
to the child (Git cannot reliably attribute concurrent writes). Recovery is
explicit: inspect the checkpoint before applying ``restore_hint()``. No recovery
command is executed automatically. Only stdlib/subprocess imports belong here,
plus the stdlib-only ``session.coalescing_writer`` that keeps step receipts off
the parent's event loop.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from local_operator.session.coalescing_writer import EVIDENCE_WRITER

logger = logging.getLogger(__name__)


def _git_ancestor_sig(path: Path) -> tuple[str, int] | None:
    """Locate the nearest ancestor ``.git`` entry (dir or file) without spawning git.

    Returns ``(entry_path, mtime_ns)`` when found, or ``None`` when no ancestor
    contains a ``.git`` directory (ordinary repo) or ``.git`` file (linked
    worktree / submodule). Zero subprocesses.
    """
    try:
        current = path.resolve()
    except OSError:
        current = path
    for candidate in (current, *current.parents):
        git_entry = candidate / ".git"
        try:
            st = git_entry.stat()
            return (str(git_entry), st.st_mtime_ns)
        except OSError:
            continue
    return None


def _has_git_ancestor(path: Path) -> bool:
    """Return True if ``path`` or any ancestor has a ``.git`` directory or file."""
    return _git_ancestor_sig(path) is not None


def restore_hint(root: str | Path, commit: str) -> str:
    """An explicit overlay recovery command, including previously untracked files.

    Inspect deletions separately against the saved HEAD: an overlay never deletes
    somebody else's concurrent work. Callers must not execute this automatically.
    """
    quoted_root = shlex.quote(str(root))
    # archive is not a recovery primitive: export-ignore/export-subst may
    # omit or rewrite captured files. A private index reads the saved tree
    # directly, overlays its files, and leaves unrelated files/index untouched.
    return (
        '(tmp=$(mktemp) && trap \'rm -f "$tmp"\' EXIT && rm -f "$tmp" && '
        f'GIT_INDEX_FILE="$tmp" git -C {quoted_root} read-tree {shlex.quote(commit)} && '
        f'GIT_INDEX_FILE="$tmp" git -C {quoted_root} checkout-index -a -f)'
    )


class WipCheckpointer:
    """Keep committed worktree trees without moving HEAD or the real index.

    All Git writes use a temporary index and a dedicated identity. Errors are
    receipts, never child failures; a missing Git installation is ordinary on
    hosts that are not coding machines. The ref keeps otherwise unreachable
    objects alive across process death and garbage collection.
    """

    def __init__(
        self,
        cwd: str | Path,
        child_dir: str | Path,
        job_id: str,
        label: str,
        interval_s: float = 30.0,
    ) -> None:
        self.cwd = Path(cwd)
        self.child_dir = Path(child_dir)
        self.job_id = job_id
        self.label = label
        self.interval_s = interval_s
        self.child_session_id = self.child_dir.name
        self.ref = f"refs/lop/wip/{self.child_session_id}/{job_id}"
        self.path = self.child_dir / f"subagent-wip-{job_id}.v1.json"
        self.root: Path | None = None
        self.result: dict[str, Any] = {}
        self.step = ""
        self.step_at = 0.0
        self.last_snapshot = 0.0
        self.last_receipt = 0.0
        self.number = 0
        self._not_a_git_repo = False
        self._not_a_git_repo_logged = False
        self._not_a_git_repo_sig: tuple[str, int] | None = None
        self._git_root_verified = False
        try:
            saved = json.loads(self.path.read_text())
            if (
                isinstance(saved, dict)
                and saved.get("job_id") == job_id
                and saved.get("artifact") == "subagent-wip"
            ):
                self.result = saved
                self.step = str(saved.get("step") or "")
                self.step_at = float(saved.get("last_step_at") or 0)
                self.root = Path(saved["root"]) if saved.get("root") else None
                # Only trust a restored ``root`` as a verified git repo when a
                # real commit was recorded; a restored non-git skip receipt
                # populates ``root`` with ``cwd`` (retained for ``clear()``)
                # and must still take the zero-subprocess non-git fast path.
                self._git_root_verified = bool(self.result.get("commit"))
        except (OSError, ValueError, TypeError):
            pass

    @staticmethod
    def _environment() -> dict[str, str]:
        # Routing inherited from a launching Git process must not redirect the
        # snapshot to another repository or to somebody else's alternate index.
        return {
            key: value
            for key, value in os.environ.items()
            if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"}
        }

    def _git(self, *args: str, env: dict[str, str] | None = None) -> str:
        return subprocess.run(
            ["git", "-C", str(self.root or self.cwd), *args],
            env=env if env is not None else self._environment(),
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()

    def _payload(self) -> dict[str, Any]:
        return {
            "version": 1,
            "artifact": "subagent-wip",
            "job_id": self.job_id,
            "label": self.label,
            "ref": self.ref,
            "root": str(self.root or self.cwd),
            "child_session_id": self.child_session_id,
            "commit": "",
            "tree": "",
            "head": "",
            "files": [],
            "at": time.time(),
            **self.result,
            "step": self.step,
            "last_step_at": self.step_at,
        }

    def _write(self) -> None:
        """Write the receipt NOW, on the calling thread (the snapshot worker).

        Under the evidence writer's ``exclusive``: this payload is the freshest
        state, so a deferred step write still queued from ``note_step`` is
        dropped rather than allowed to land after it with an older ``result``.
        """
        with EVIDENCE_WRITER.exclusive(self.path):
            self._write_payload(self._payload())

    def _write_payload(self, payload: dict[str, Any]) -> None:
        fd, name = tempfile.mkstemp(dir=self.child_dir, prefix=f".{self.path.name}.")
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(payload, handle)
            os.chmod(name, 0o600)
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        self.last_receipt = time.monotonic()

    def _record_not_a_git_repo(self, reason: str, sig: tuple[str, int] | None) -> dict[str, Any]:
        """Latch non-git state, log once at DEBUG, and write skip receipt once."""
        self._not_a_git_repo = True
        self._not_a_git_repo_sig = sig
        if not self._not_a_git_repo_logged:
            logger.debug("WIP checkpoint skipped (%s): %s", self.cwd, reason)
            self._not_a_git_repo_logged = True
        same_receipt = (
            self.result.get("skipped") == reason
            and not self.result.get("commit")
            and self.path.exists()
        )
        if not same_receipt:
            self.result = {**self.result, "skipped": reason, "at": time.time()}
            try:
                self._write()
            except OSError:
                logger.warning("Could not write WIP skip receipt", exc_info=True)
        return self.result

    def snapshot(self, force: bool = False) -> dict[str, Any]:
        """Return checkpoint metadata or a diagnostic ``skipped`` receipt.

        Force bypasses only the time debounce. Comparing tree identities avoids
        empty commits even when the worktree remains dirty relative to HEAD.
        """
        now = time.monotonic()
        if not force and self.last_snapshot and now - self.last_snapshot < self.interval_s:
            return self.result
        self.last_snapshot = now
        # Pure-Python ancestor check avoids spawning ``git`` subprocesses on
        # non-git workspaces (e.g. ``~/``, scratch folders). When latched as
        # non-git, re-probe only if a ``.git`` ancestor appears or changes
        # (so ``git init`` mid-run recovers automatically with zero steady-state
        # subprocesses).
        ancestor_sig: tuple[str, int] | None = None
        if self._not_a_git_repo:
            ancestor_sig = _git_ancestor_sig(self.cwd)
            if ancestor_sig is None or ancestor_sig == self._not_a_git_repo_sig:
                return self.result
            self._not_a_git_repo = False
            self._not_a_git_repo_logged = False
            self._not_a_git_repo_sig = None
            self._git_root_verified = False
            self.root = None
        elif not self._git_root_verified:
            ancestor_sig = _git_ancestor_sig(self.root or self.cwd)
            if ancestor_sig is None:
                return self._record_not_a_git_repo("not a git repository", None)
        index = ""
        try:
            if self._git("rev-parse", "--is-bare-repository") == "true":
                raise ValueError("bare repository")
            self.root = Path(self._git("rev-parse", "--show-toplevel"))
            self._git_root_verified = True
            try:
                head = self._git("rev-parse", "--verify", "HEAD")
            except subprocess.CalledProcessError:
                head = ""
            fd, index = tempfile.mkstemp(prefix="lop-wip-index-", dir=self.child_dir)
            os.close(fd)
            os.unlink(index)  # read-tree requires an absent or valid index.
            env = self._environment()
            # An inherited index must never route writes into the caller's index.
            env["GIT_INDEX_FILE"] = index
            for role in ("AUTHOR", "COMMITTER"):
                env[f"GIT_{role}_NAME"] = "Local Operator WIP"
                env[f"GIT_{role}_EMAIL"] = "local-operator-wip@localhost"
            self._git("read-tree", head or "--empty", env=env)
            self._git("add", "-A", "--", ".", env=env)
            tree = self._git("write-tree", env=env)
            clean = bool(head) and tree == self._git("rev-parse", f"{head}^{{tree}}")
            if self.result.get("commit"):
                self.result["head_moved"] = head != self.result.get("head")
                self.result["worktree_clean"] = clean
            if clean and self.result.get("commit"):
                saved_commit = str(self.result["commit"])
                try:
                    self._git("merge-base", "--is-ancestor", saved_commit, head)
                except subprocess.CalledProcessError as exc:
                    if exc.returncode != 1:
                        raise
                    # A normal commit does not contain the synthetic WIP
                    # commit in its ancestry. Preserve that evidence, but never
                    # recommend blindly overlaying it onto newer clean HEAD.
                    pass
                else:
                    self.clear()
                    self.result = {"superseded": True, "head": head, "at": time.time()}
                    return self.result
            if tree == self.result.get("tree") or clean:
                if self.result.get("superseded"):
                    return self.result
                if not self.result.get("commit"):
                    self.result = {"skipped": "clean worktree", "at": time.time()}
                self._write()
                return self.result
            self.number += 1
            parents = ["-p", head] if head else []
            commit = self._git(
                "commit-tree",
                tree,
                *parents,
                "-m",
                f"wip(subagent): {self.label} {self.job_id} checkpoint {self.number}",
                env=env,
            )
            self._git("update-ref", self.ref, commit)
            files = self._git(
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                *([head, commit] if head else ["--root", commit]),
            )
            self.result = {
                "commit": commit,
                "tree": tree,
                "head": head,
                "files": files.splitlines(),
                "at": time.time(),
            }
            self._write()
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 128 and not self._git_root_verified:
                return self._record_not_a_git_repo(str(exc), ancestor_sig)
            logger.warning("WIP checkpoint skipped: %s", exc)
            self.result = {**self.result, "skipped": str(exc), "at": time.time()}
            try:
                self._write()
            except OSError:
                logger.warning("Could not write WIP skip receipt", exc_info=True)
        except Exception as exc:  # Checkpointing must never end a child run.
            logger.warning("WIP checkpoint skipped: %s", exc)
            self.result = {**self.result, "skipped": str(exc), "at": time.time()}
            try:
                self._write()
            except OSError:
                logger.warning("Could not write WIP skip receipt", exc_info=True)
        finally:
            if index and os.path.exists(index):
                try:
                    os.unlink(index)
                except OSError:
                    logger.warning("Could not remove temporary WIP index", exc_info=True)
        return self.result

    def note_step(self, tool_name: str, intent: str, at: float) -> None:
        """Remember a completed tool, throttling durable receipt churn to 5s.

        Called from the child's ``on_tool_end`` relay, i.e. ON THE PARENT
        SESSION'S LOOP, so the write is deferred to the process evidence writer
        (``session.coalescing_writer``): the payload is snapshotted here (a dict
        copy) and the ``mkstemp``/``json.dump``/``os.replace`` run off-loop,
        latest-wins per receipt. Measured before: up to 206 ms per call and
        ~1 s of loop wall per 40 s on a 12-lane manager.
        """
        self.step = f"{tool_name}: {intent}" if intent else tool_name
        self.step_at = at
        if not self.result.get("superseded") and time.monotonic() - self.last_receipt >= 5:
            payload = self._payload()
            self.last_receipt = time.monotonic()

            def write() -> None:
                try:
                    self._write_payload(payload)
                except OSError:
                    logger.warning("Could not write WIP step", exc_info=True)

            EVIDENCE_WRITER.submit(self.path, write)

    def restore_hint(self) -> str:
        """Restore tracked AND untracked captured files, never auto-apply them.

        Checkout-index overlays files; inspect deletions separately against the saved
        HEAD before recovery. This avoids deleting concurrent work on recovery.
        """
        return restore_hint(self.root or self.cwd, str(self.result.get("commit") or self.ref))

    def clear(self) -> None:
        """Release successful work's recovery ref/receipt, best-effort."""
        if self.root is not None:
            try:
                self._git("update-ref", "-d", self.ref)
            except subprocess.CalledProcessError as exc:
                if exc.returncode == 128:
                    # Exit 128 is git's standard "not a git repository" / missing
                    # repo-metadata status (e.g. a restored skipped receipt in a
                    # non-git workspace or a worktree removed before cleanup).
                    logger.debug("Skipping WIP ref clear outside git repository (rc=128): %s", exc)
                else:
                    logger.warning("Could not clear WIP ref", exc_info=True)
            except (OSError, subprocess.SubprocessError):
                logger.warning("Could not clear WIP ref", exc_info=True)
        # Under the writer's ``exclusive``: a step write still queued from
        # ``note_step`` is dropped and one mid-write finishes first, so no
        # deferred receipt can land AFTER the unlink and resurrect it.
        with EVIDENCE_WRITER.exclusive(self.path):
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not clear WIP receipt", exc_info=True)
