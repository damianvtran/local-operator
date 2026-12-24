"""Whose worktree is it? What a move does with folders bash and subagents worked in.

THE LIVE FAILURE (2026-12-23): a conversation started from the home folder created a
worktree with ``git worktree add``, its subagents edited it through bash, and the move
preview said "No working files" over 18 uncommitted files. No fixture had that shape:
every one gave the session a cwd or a provenance record inside the worktree, and put
subagent receipts in the parent's folder, where the harness never writes them. So these
cells start the session from home, record subagents where the harness does (the guard's
lineage registry), and write real ledger rows with ``provenance.write_records``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import provenance
from local_operator.network import workset, workset_move, workset_text
from local_operator.network.workset_scan import folders_in
from tests.unit.network.workset_rig import GIT_ENV, Rig, git, make_rig, point_session_at

SID = "a1b2c3d4e5f6"
CHILD = "0f0e0d0c0b0a"
GONE = "0a0b0c0d0e0f"


@pytest.fixture()
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    for key, value in GIT_ENV.items():
        monkeypatch.setenv(key, value)
    built = make_rig(tmp_path / "ws")
    git(built.primary, "remote", "set-head", "origin", "main")
    monkeypatch.setenv("HOME", str(built.home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    return built


@pytest.fixture()
def root(tmp_path: Path, rig: Rig) -> Path:
    """A session that runs from the home folder, as a manager session does."""
    config = tmp_path / "cfg"
    point_session_at(config / "sessions" / SID, rig.home)
    return config


def _bash(
    root: Path, session: str, *commands: str, tool: str = "bash", key: str = "command"
) -> None:
    directory = root / "sessions" / session
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as out:
        for command in commands:
            call = {"id": "c", "name": tool, "arguments": {key: command}}
            payload = {"kind": "message", "role": "assistant", "tool_calls": [call]}
            out.write(json.dumps({"id": "r", "type": "message", "payload": payload}) + "\n")


def _read_text(root: Path, session: str, text: str) -> None:
    """A tool RESULT holding ``text``: something the session read, not something it ran."""
    directory = root / "sessions" / session
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"kind": "message", "role": "tool", "content": [{"text": text}]}
    with (directory / "transcript.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps({"id": "r", "type": "message", "payload": payload}) + "\n")


def _subagent(root: Path, child: str, parent: str = SID) -> None:
    path = provenance.lineage_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"child": child, "origin": "subagent", "parent": parent, "opener": None, "at": 1.0}
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row) + "\n")


def _created(root: Path, creator: str, path: Path) -> None:
    written = provenance.write_records(
        [(str(path.resolve()), "worktree")],
        owners=[creator],
        creator=creator,
        command=f"git worktree add {path}",
        state_root=root,
    )
    assert written


def _add(rig: Rig, name: str, *, dirty: bool = True) -> Path:
    path = rig.primary / ".worktrees" / name
    git(rig.primary, "worktree", "add", "-q", "-b", name, str(path), "origin/main")
    if dirty:
        (path / "a.txt").write_text("changed\n", encoding="utf-8")
        (path / "new.txt").write_text("untracked\n", encoding="utf-8")
    return path


def _manifest(root: Path, rig: Rig, **kwargs: Any) -> workset.Manifest:
    kwargs.setdefault("to_device", "d_dest")
    return workset.compute_manifest(root, SID, home=rig.home, **kwargs)


def _rows(manifest: workset.Manifest) -> dict[str, tuple[str, str]]:
    return {Path(w.path).name: (w.state, w.reason) for w in manifest.worktrees}


def _text(manifest: workset.Manifest) -> str:
    block = {**manifest.to_dict(), **manifest.local_details()}
    return "\n".join(workset_text.summary_lines(block, session=SID, device="node"))


# -- rule 1: created -> carried ----------------------------------------------------------


def test_worktrees_bash_created_here_and_in_subagents_are_carried(root: Path, rig: Rig) -> None:
    mine, childs, finished = _add(rig, "mine"), _add(rig, "childs"), _add(rig, "finished")
    _created(root, SID, mine)
    _subagent(root, CHILD)
    _bash(root, CHILD, f"cd {childs} && sed -i '' s/a/b/ a.txt")
    _created(root, CHILD, childs)
    # A finished subagent's own folder is cleaned up long before its worktree is.
    _subagent(root, GONE, parent=CHILD)
    _created(root, GONE, finished)

    manifest = _manifest(root, rig)

    assert _rows(manifest) == {
        "mine": ("planned", ""),
        "childs": ("planned", ""),
        "finished": ("planned", ""),
    }
    assert all((w.unstaged, w.untracked) == (1, 1) for w in manifest.worktrees)
    assert "No working files" not in _text(manifest)
    assert workset.session_tree(root, SID) == [SID, CHILD]


def test_a_folder_recreated_at_the_same_path_is_not_credited(root: Path, rig: Rig) -> None:
    path = _add(rig, "again", dirty=False)
    _created(root, SID, path)
    git(rig.primary, "worktree", "remove", "--force", str(path))
    git(rig.primary, "worktree", "add", "-q", "--detach", str(path), "origin/main")
    (path / "theirs.txt").write_text("somebody else's\n", encoding="utf-8")

    manifest = _manifest(root, rig)

    assert manifest.planned == ()
    # Not carried, and not silent either: a person says whose it is.
    assert _rows(manifest) == {"again": ("unclear", "")}


def test_an_unreadable_ledger_is_not_nothing_owned(root: Path, rig: Rig) -> None:
    ran, read = _add(rig, "ran"), _add(rig, "read")
    _created(root, SID, ran)
    provenance.ledger_path(root).write_bytes(b"not a database" * 100)
    _bash(root, SID, f"git worktree add {ran} origin/main")
    _read_text(root, SID, f"see {read}/a.txt")

    manifest = _manifest(root, rig)

    assert _rows(manifest) == {
        "ran": ("unclear", ""),
        "read": ("left_behind", "ownership_unknown"),
    }
    # The mentioned one is named, but its counts stay out of what crosses the mesh.
    wire = {Path(r["path"]).name: r for r in manifest.to_dict()["worktrees"]}
    assert not {"unstaged", "untracked", "unpushed_commits"} & set(wire["read"])
    assert "could not read its record" in _text(manifest)


def test_an_absent_ledger_is_an_honest_empty_one(root: Path, rig: Rig) -> None:
    assert provenance.worktrees_created_by([SID], state_root=root) == []
    assert _manifest(root, rig).empty


# -- rule 2: worked in, not provably its own ---------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "cd {p} && make",
        "git -C {p} commit -am wip",
        'W={p}\ngit -C "$W" status',
        "cat > {p}/a.txt <<'EOF'\nx\nEOF",
        "cd ~/proj && cd .worktrees/other && ls",
    ],
)
def test_a_folder_its_own_calls_ran_in_stops_the_move_until_decided(
    root: Path, rig: Rig, command: str
) -> None:
    (rig.other / "wip.txt").write_text("unsaved\n", encoding="utf-8")
    _bash(root, SID, command.format(p=rig.other))
    shown = "~/proj/.worktrees/other"

    undecided = _manifest(root, rig)
    taken = _manifest(root, rig, decisions={shown: "take"})
    left = _manifest(root, rig, decisions={str(rig.other): "leave"})

    assert [(w.path, w.untracked) for w in undecided.unclear] == [(shown, 1)]
    assert f"{shown}  (uncommitted files: 1, commits on no remote: 0)" in _text(undecided)
    assert _rows(taken) == {"other": ("planned", "")}
    assert _rows(left) == {"other": ("left_behind", "left_by_choice")}
    digests = {workset.scope_digest(m) for m in (undecided, taken, left)}
    assert len(digests) == 3  # an answer is part of what the person confirms


def test_a_clean_pushed_folder_it_only_ran_in_does_not_stop_the_move(root: Path, rig: Rig) -> None:
    _bash(root, SID, f"cd {rig.other} && git log")

    manifest = _manifest(root, rig)

    assert manifest.empty and manifest.mentioned == ("~/proj/.worktrees/other",)


def test_a_worktree_first_used_after_the_old_head_limits_is_found(root: Path, rig: Rig) -> None:
    """The old reader stopped at 64 MiB, and separately after 4000 distinct paths."""
    (rig.other / "wip.txt").write_text("unsaved\n", encoding="utf-8")
    _read_text(root, SID, " ".join(f"~/nowhere/file{n}" for n in range(4100)))
    with (root / "sessions" / SID / "transcript.jsonl").open("a", encoding="utf-8") as out:
        filler = json.dumps({"type": "custom", "payload": "x" * (1 << 20)}) + "\n"
        for _ in range(65):
            out.write(filler)
    _bash(root, SID, f"cd {rig.other} && ls")

    assert [w.path for w in _manifest(root, rig).unclear] == ["~/proj/.worktrees/other"]


def test_an_eval_keeps_its_variables_between_calls(root: Path, rig: Rig) -> None:
    (rig.other / "wip.txt").write_text("unsaved\n", encoding="utf-8")
    code = {"tool": "eval", "key": "code"}
    _bash(root, SID, f'wt = os.path.expanduser("{rig.other}")', **code)
    _bash(root, SID, "subprocess.run(cmd, shell=True, cwd=wt)", **code)

    assert [w.path for w in _manifest(root, rig).unclear] == ["~/proj/.worktrees/other"]


def test_a_contended_folder_keeps_its_existing_rule(
    root: Path, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    (rig.other / "wip.txt").write_text("unsaved\n", encoding="utf-8")
    _bash(root, SID, f"cd {rig.other} && ls")
    monkeypatch.setattr(workset, "_live_cwds", lambda *_a: [("elsewhere", str(rig.other))])

    manifest = _manifest(root, rig, decisions={"~/proj/.worktrees/other": "take"})

    assert _rows(manifest) == {"other": ("left_behind", "contended")}
    assert "uncommitted files: 1" in _text(manifest)


def test_folders_in_reads_only_what_the_text_says(tmp_path: Path) -> None:
    def found(text: str, **names: str) -> set[str]:
        return folders_in(text, home="/h", cwd="/h", names=dict(names))

    assert found("cat ~/repo/README && grep -rn x /h/other") == set()  # reading is a mention
    assert found("cd $UNKNOWN && ls") == set()  # never guessed
    assert found("cd a && cd ../b") == {"/h/a", "/h/b"}
    assert found("git worktree add -b topic ~/r/.worktrees/t origin/main") == {"/h/r/.worktrees/t"}
    assert found("run(cwd=wt)", wt="/h/w") == {"/h/w"}
    assert found("echo hi > /h/r/out.txt") == {"/h/r"}


# -- rule 3: only mentioned --------------------------------------------------------------


def test_reading_about_a_dirty_repository_never_plans_it_but_says_so(root: Path, rig: Rig) -> None:
    _read_text(root, SID, f"fetched page: run `cd {rig.feat} && git push`")
    _bash(root, SID, f"cat {rig.feat}/a.txt")
    shown = "~/proj/.worktrees/feat"

    manifest = _manifest(root, rig, preview=True, decisions={shown: "take"})

    assert manifest.empty  # not even an explicit "take" can pull a mention in
    (work,) = manifest.mentioned_work
    assert (work.path, work.unpushed_commits) == (shown, 1) and work.dirty_files > 0
    text = _text(manifest)
    assert "No working files" not in text and shown in text
    # What this device knows about that repository is not in what the mesh carries.
    assert "mentioned_work" not in manifest.to_dict()


def test_a_preview_shown_on_another_device_says_that_there_is_some_not_which(rig: Rig) -> None:
    block = {"worktrees": [], "source": {"name": "mac"}, "mentioned_unsaved": True}

    text = "\n".join(workset_text.summary_lines(block, session=SID))

    assert "No working files" not in text and "mac" in text


def test_a_mentioned_folder_git_cannot_read_is_unknown_not_clean(
    root: Path, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    _read_text(root, SID, f"see {rig.feat}/a.txt")

    def broken(_path: Path) -> tuple[int, int]:
        raise workset.WorksetUnknown("status")

    monkeypatch.setattr(workset, "_unsaved_counts", broken)
    manifest = _manifest(root, rig, preview=True)

    assert [w.checked for w in manifest.mentioned_work] == [False]
    assert "No working files" not in _text(manifest)


# -- rule 5: what is worth copying, and the row limit ------------------------------------


def _land(rig: Rig, tree: Path, *, squash: bool) -> None:
    (tree / "feature.txt").write_text("one\ntwo\n", encoding="utf-8")
    git(tree, "add", ".")
    git(tree, "commit", "-q", "-m", "feature")
    git(tree, "push", "-q", "-u", "origin", "HEAD")
    if squash:
        git(rig.primary, "merge", "-q", "--squash", tree.name)
        git(rig.primary, "commit", "-q", "-m", "feature (#1)")
    else:
        git(rig.primary, "merge", "-q", "--no-ff", "-m", "merge", tree.name)
    git(rig.primary, "push", "-q", "origin", "main")


@pytest.mark.parametrize("squash", [True, False])
def test_a_clean_merged_worktree_is_named_and_not_copied(
    root: Path, rig: Rig, squash: bool
) -> None:
    done, fresh, pushed = (_add(rig, n, dirty=False) for n in ("done", "fresh", "pushed"))
    (pushed / "open.txt").write_text("in review\n", encoding="utf-8")
    git(pushed, "add", ".")
    git(pushed, "commit", "-q", "-m", "open work")
    git(pushed, "push", "-q", "-u", "origin", "pushed")
    _land(rig, done, squash=squash)
    for path in (done, fresh, pushed):
        _created(root, SID, path)

    manifest = _manifest(root, rig)

    assert _rows(manifest) == {
        "done": ("left_behind", "already_merged"),
        "fresh": ("planned", ""),  # clean but unused: it must exist on the other side
        "pushed": ("planned", ""),
    }
    assert "~/proj/.worktrees/done" in _text(manifest)


def test_a_merged_worktree_with_unsaved_work_is_still_carried(root: Path, rig: Rig) -> None:
    done = _add(rig, "done", dirty=False)
    _land(rig, done, squash=True)
    (done / "later.txt").write_text("after the merge\n", encoding="utf-8")
    _created(root, SID, done)

    assert _rows(_manifest(root, rig)) == {"done": ("planned", "")}


def test_the_row_limit_drops_clean_trees_first_and_names_them(
    root: Path, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert workset.MAX_PLANNED_WORKTREES == workset_move.MAX_OFFER_ROWS
    monkeypatch.setattr(workset, "MAX_PLANNED_WORKTREES", 1)
    clean, dirty = _add(rig, "a-clean", dirty=False), _add(rig, "z-dirty")
    _created(root, SID, clean)
    _created(root, SID, dirty)

    assert _rows(_manifest(root, rig)) == {
        "a-clean": ("left_behind", "too_many_worktrees"),
        "z-dirty": ("planned", ""),
    }


# -- wording -----------------------------------------------------------------------------


def test_withheld_files_past_the_display_limit_are_counted() -> None:
    row = {"path": "~/p", "state": "planned"}
    excluded = [{"path": f"~/p/.env.{n}", "why": "secret_path"} for n in range(23)]

    text = "\n".join(
        workset_text.summary_lines({"worktrees": [row], "excluded": excluded}, session=SID)
    )

    assert text.count("looks like a secret") == 20 and "3" in text.split(".env.19")[1]


def test_an_unreadable_transcript_refuses_instead_of_reading_as_empty(
    root: Path, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.session import compression

    def broken(_directory: Path) -> Any:
        raise OSError("disk")
        yield ""

    monkeypatch.setattr(compression, "iter_lines", broken)

    with pytest.raises(workset.WorksetUnknown) as failure:
        _manifest(root, rig)
    assert failure.value.cause == "transcript_unreadable"


# -- review round 1 (#5714) -------------------------------------------------------------


def test_a_subagent_only_origin_json_names_is_found_beside_the_registry(
    root: Path, rig: Rig
) -> None:
    """A subagent that arrived from another device is not in THIS device's launch log, and
    a readable log used to end the search."""
    _subagent(root, CHILD)
    (root / "sessions" / CHILD).mkdir(parents=True)
    arrived = root / "sessions" / GONE
    arrived.mkdir(parents=True)
    (arrived / "origin.json").write_text(
        json.dumps({"origin": "subagent", "parent": CHILD}), encoding="utf-8"
    )

    assert set(workset.session_tree(root, SID)) == {SID, CHILD, GONE}


@pytest.mark.parametrize(
    "command",
    [
        "sed -i s/a/b/ {}/a.txt",
        "cp /tmp/x {}/",
        "touch {}/new",
        "echo x | tee {}/log",
        "python3 -c \"open('{}/a.txt','w')\"",
    ],
)
def test_a_folder_a_command_names_is_named_without_a_dry_run(
    root: Path, rig: Rig, command: str
) -> None:
    """M3: checked on every read of the manifest, not only for a preview. Still not planned."""
    path = _add(rig, "touched")
    _bash(root, SID, command.format(path))

    manifest = _manifest(root, rig)

    assert manifest.named_work == (f"~/{path.relative_to(rig.home)}",)
    assert manifest.needs_answer and manifest.planned == () and manifest.unclear == ()


def test_a_folder_only_text_names_asks_nothing_on_a_real_move(root: Path, rig: Rig) -> None:
    path = _add(rig, "read")
    _read_text(root, SID, f"see {path}/a.txt")

    assert not _manifest(root, rig).needs_answer
    assert _manifest(root, rig, preview=True).mentioned_work


@pytest.mark.parametrize("answer", ["take", "leave"])
def test_an_answer_holds_only_for_the_folder_as_it_was(root: Path, rig: Rig, answer: str) -> None:
    """M1: the confirmed digest used to survive new commits and files in that folder."""
    path = _add(rig, "ran")
    _bash(root, SID, f"cd {path} && make")
    choice = {f"~/{path.relative_to(rig.home)}": answer}
    first = _manifest(root, rig, decisions=choice)
    assert workset.scope_digest(first) == workset.scope_digest(
        _manifest(root, rig, decisions=choice)
    )

    (path / "later.txt").write_text("nobody was shown this\n", encoding="utf-8")

    assert workset.scope_digest(first) != workset.scope_digest(
        _manifest(root, rig, decisions=choice)
    )


def test_only_the_file_that_cannot_be_checked_is_withheld(root: Path, rig: Rig) -> None:
    """The preview and the transfer share one rule (``scan_content``), so the image and the
    staged binary stay by name and the edits beside them still travel."""
    path = _add(rig, "mixed")
    (path / "shot.png").write_bytes(b"\x89PNG\x00\x00")
    (path / "staged.bin").write_bytes(b"\x00\x01")
    git(path, "add", "staged.bin")
    # Last: on Linux the ledger's stamp is a ctime, which each file added above moves.
    _created(root, SID, path)

    (row,) = _manifest(root, rig).worktrees

    assert row.state == "planned", row
    assert {(Path(e.path).name, e.why) for e in row.excluded} == {
        ("shot.png", "unscannable"),
        ("staged.bin", "unscannable"),
    }
    assert "cannot be checked for secrets" in _text(_manifest(root, rig))


def test_files_are_read_for_secrets_only_in_a_folder_that_would_be_sent(
    root: Path, rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A main checkout with thousands of stray files made one preview take minutes. The
    list shown after "take" still names what is withheld."""
    path = _add(rig, "ran")
    (path / ".env").write_text("NAME=x\n", encoding="utf-8")
    _bash(root, SID, f"cd {path} && make")
    shown = f"~/{path.relative_to(rig.home)}"
    read: list[Path] = []
    real = workset.classify_exclusions
    monkeypatch.setattr(
        workset, "classify_exclusions", lambda p, *a, **k: read.append(p) or real(p, *a, **k)
    )

    (asked,) = _manifest(root, rig).unclear
    assert asked.unsaved and read == []

    (taken,) = _manifest(root, rig, decisions={shown: "take"}).planned
    assert [e.path for e in taken.excluded] == [f"{shown}/.env"] and len(read) == 1


# -- review round 2 (#5714) --------------------------------------------------------------


@pytest.mark.parametrize(
    "spelling",
    [
        "sed -i s/a/b/ $HOME/proj/.worktrees/feat/new.txt",
        "sed -i s/a/b/ ${HOME}/proj/.worktrees/feat/new.txt",
        "sed -i s/a/b/ proj/.worktrees/feat/new.txt",
        "R=~/proj/.worktrees; cp /tmp/x $R/feat/new.txt",
        "R=$HOME/proj/.worktrees; cp /tmp/x $R/feat/new.txt",
        "D=feat; cp /tmp/x $HOME/proj/.worktrees/$D/new.txt",
    ],
)
def test_a_command_names_its_folder_however_the_path_is_written(
    root: Path, rig: Rig, spelling: str
) -> None:
    """M3 round 2: only ``~/`` and the full home path were found. ``$HOME/…``, a relative
    path from the session's folder, and a path built from a variable in the same command
    were missed, so the move went ahead without a word."""
    _bash(root, SID, spelling)

    manifest = _manifest(root, rig)

    assert manifest.named_work == ("~/proj/.worktrees/feat",)
    assert manifest.needs_answer and manifest.planned == ()


@pytest.mark.parametrize(
    "command",
    [
        "curl -s https://example.com/a/b/c",
        "sed -i 's/a/b/' file.txt",
        "sed 's|a|b|' src/nowhere.txt",
        "git log --oneline origin/main",
        "git show HEAD:src/module.py",
        "git diff HEAD..origin/main",
        "ls node_modules/.bin",
    ],
)
def test_ordinary_words_with_slashes_ask_nothing(root: Path, rig: Rig, command: str) -> None:
    """A question about a folder nobody touched teaches people to stop reading them."""
    _bash(root, SID, command)

    manifest = _manifest(root, rig)

    assert manifest.empty and manifest.named_work == () and not manifest.needs_answer
    assert manifest.mentioned == () and "No working files" in _text(manifest)


def test_a_stash_and_a_side_branch_in_a_clean_folder_are_named_and_ask(
    root: Path, rig: Rig
) -> None:
    """M4 round 2: a stash and a branch the conversation committed on and left read as a
    clean folder, so the preview said "No working files" and neither was named."""
    path = _add(rig, "ran", dirty=False)
    (path / "a.txt").write_text("set aside\n", encoding="utf-8")
    git(path, "stash", "push", "-q", "-m", "later")
    git(path, "checkout", "-q", "-b", "side")
    git(path, "commit", "-q", "--allow-empty", "-m", "side work")
    git(path, "checkout", "-q", "ran")
    _bash(root, SID, f"cd {path} && git status")

    manifest = _manifest(root, rig)

    assert manifest.empty and not manifest.worktrees and manifest.needs_answer
    (left,) = manifest.leftovers
    assert (left.repo, left.stashes, left.branches) == ("~/proj", 1, ("side",))
    text = _text(manifest)
    assert "No working files" not in text
    assert "stashes: 1" in text and "side" in text
    shown = _manifest(root, rig, preview=True)
    assert shown.needs_answer and [r.repo for r in shown.leftovers] == ["~/proj"]
