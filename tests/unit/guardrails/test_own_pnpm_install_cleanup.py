"""Large own pnpm worktrees keep their ownership; unowned trees keep local secrets.

Field case 1 (guard 0.126.5, 2026-12-16, session 034140b0800c): the session's
own clean, merged ``local-operator-ui`` worktree (PR #2517, no holders) still
reached the judge on a plain ``git worktree remove <exact path>``:

- F1: ``owned_record``'s content walk ran past 20,000 entries (13,571 tracked
  files plus a pnpm ``node_modules``) and an exhausted walk voided the
  session's exact ledger row;
- F2: ``pnpm patch``-ed store slots (``name@1.2.3_patch_hash=<64 hex>``) did
  not parse as slots;
- F3: ``npm:`` alias links (``strip-ansi-cjs`` -> ``strip-ansi``) were refused;
- F4: published package files (``dotenv-cli/.env``) read as local secrets;
- F5: the judge was told "no row for this session" about the voided row.

Field case 2 (0e565f3fa834, a Terraform worktree): plain removal of an UNOWNED
detached tree at origin/main went LOW while it held ignored local Terraform
state (F6); a ``.terraform/`` data dir must still shed. F7: a dirty ``--force``
hold on a tree no ledger row records (an add inside a script) says so.

Synthetic repositories and session ids only, in the shared tmp-HOME fixture.
Walk bounds are monkeypatched instead of building 20,000 files.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import CallContext, GuardSettings
from local_operator.guardrails.classify import UNRECORDED_ADD_HINT, Risk
from local_operator.guardrails.preview import BUILTIN_PASS, preview_tool_call
from tests.unit.guardrails import test_finished_work_cleanup as _base
from tests.unit.guardrails.test_finished_work_cleanup import (
    DONE,
    ME,
    _branch_tree,
    _check,
    _env,
    _git,
    _Judge,
    _rank,
    _record,
)
from tests.unit.guardrails.test_own_cleanup_no_ask import _exclude

# The synthetic tmp-HOME and origin-backed repository, shared rather than copied.
home = _base.home
repo = _base.repo

HEX = bytes(range(32)).hex()  # 64 lowercase hex: a pnpm patch hash
PATCHED_8 = f"electron-chrome-extensions@4.10.0_patch_hash={HEX}"
PATCHED_9 = f"left-pad@1.3.0(patch_hash={HEX})"


def _package(modules: Path, slot: str, name: str) -> Path:
    """One physical store package with its manifest (the walk's witness)."""
    package = modules / ".pnpm" / slot / "node_modules" / name
    package.mkdir(parents=True)
    (package / "package.json").write_text(json.dumps({"name": name}))
    return package


def _install(root: Path) -> Path:
    """A minimal pnpm layout: ``.modules.yaml``, one package and its top-level link."""
    modules = root / "node_modules"
    modules.mkdir()
    (modules / ".modules.yaml").write_text("layoutVersion: 5\n")
    _package(modules, "demo@1.0.0", "demo")
    (modules / "demo").symlink_to(".pnpm/demo@1.0.0/node_modules/demo")
    return modules


def _field_install(modules: Path) -> None:
    """The field tree's shapes F2-F4: patched slots, aliases, package secrets."""
    for slot, name in ((PATCHED_8, "electron-chrome-extensions"), (PATCHED_9, "left-pad")):
        _package(modules, slot, name)
        (modules / name).symlink_to(f".pnpm/{slot}/node_modules/{name}")
    _package(modules, "strip-ansi@6.0.1", "strip-ansi")
    host = _package(modules, "@isaacs+cliui@8.0.2", "@isaacs/cliui").parents[1]
    (modules / "strip-ansi-cjs").symlink_to(".pnpm/strip-ansi@6.0.1/node_modules/strip-ansi")
    hoisted = modules / ".pnpm/node_modules"
    hoisted.mkdir()
    (hoisted / "strip-ansi-cjs").symlink_to("../strip-ansi@6.0.1/node_modules/strip-ansi")
    (host / "strip-ansi-cjs").symlink_to("../../strip-ansi@6.0.1/node_modules/strip-ansi")
    (_package(modules, "dotenv-cli@8.0.0", "dotenv-cli") / ".env").write_text("X=1\n")
    lib = _package(modules, "prop-types@15.8.1", "prop-types") / "lib"
    lib.mkdir()
    (lib / "ReactPropTypesSecret.js").write_text("module.exports = 'x';\n")


def _own_tree(home: Path, repo: Path, name: str = "ui-install") -> Path:
    wt = _branch_tree(home, repo, name, creator=ME)
    _exclude(wt, "node_modules/")
    return wt


def _command(repo: Path, wt: Path) -> str:
    return f"git -C {repo} worktree remove {wt}"


async def _passes_without_judge(home: Path, repo: Path, wt: Path) -> None:
    """LOW in classify, a PASS in preview (byte-stable), and no judge call."""
    command = _command(repo, wt)
    ranked = _rank(home, command)
    assert ranked.risk is Risk.LOW, [t.reason for t in ranked.targets]
    ctx = CallContext(cwd=str(home), env=_env(home), scratchpad=None, session_id=ME)
    report = preview_tool_call("bash", {"command": command}, ctx, settings=GuardSettings())
    again = preview_tool_call("bash", {"command": command}, ctx, settings=GuardSettings())
    assert report.builtin_effect == BUILTIN_PASS and report.builtin_risk == "LOW", report.render()
    assert report.render() == again.render()
    judge = _Judge("BLOCK: an own clean tree must not reach the judge")
    result = await _check(home, command, judge)
    assert result is None or not result.blocked, result and result.text
    assert judge.prompts == []


# -- F1: an exhausted fast walk no longer voids an exact own row ---------------


@pytest.mark.asyncio
async def test_own_field_tree_past_the_fast_walk_bound_goes_without_the_judge(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _own_tree(home, repo)
    _field_install(_install(wt))
    _record(home, wt, creator=ME)
    # The root alone (.git, 3 files, node_modules) overflows a bound of 5.
    monkeypatch.setattr(prov, "_WALK_ENTRIES", 5)
    record = prov.owned_record(str(wt), ME)
    assert record is not None and record.path == os.path.realpath(wt)
    assert prov.registered_plain_payload(str(wt), own=lambda: True) == "clean"
    await _passes_without_judge(home, repo, wt)
    # Git agrees: the removal goes through and takes the install with it.
    _git("worktree", "remove", str(wt), cwd=repo)
    assert not wt.exists()


@pytest.mark.parametrize("case", ["deep-git", "bare", "unreadable", "full-overflow", "foreign-row"])
def test_strict_walk_keeps_foreign_content_foreign(
    home: Path,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    case: str,
) -> None:
    wt = _own_tree(home, repo)
    modules = _install(wt)
    # Depth 8 below the root: past the fast walk's depth cap of 4.
    deep = modules / ".pnpm/demo@1.0.0/node_modules/demo/a/b/c"
    deep.mkdir(parents=True)
    if case == "deep-git":
        (deep / ".git").mkdir()
    elif case == "bare":
        _git("init", "--bare", "-q", str(deep / "archive"), cwd=home)
    elif case == "foreign-row":
        prov.write_records(
            [(os.path.realpath(deep), "dir")],
            owners=[DONE],
            creator=DONE,
            command=f"mkdir {deep}",
            state_root=home / ".local-operator",
        )
    _record(home, wt, creator=ME)
    if case == "unreadable":
        request.addfinalizer(lambda: deep.chmod(0o755))
        deep.chmod(0)
    monkeypatch.setattr(prov, "_WALK_ENTRIES", 5)
    if case == "full-overflow":
        monkeypatch.setattr(prov, "_MERGED_WALK_ENTRIES", 5)
    # The row itself matched; only the content check voids it.
    assert prov.owned_record(str(wt), ME, contents=False) is not None
    assert prov.owned_record(str(wt), ME) is None
    ranked = _rank(home, _command(repo, wt))
    assert ranked.risk is not Risk.LOW, [t.reason for t in ranked.targets]


def test_strict_walk_exempts_only_recorded_repositories(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    (root / "pkg").mkdir(parents=True)
    (root / ".git").write_text("gitdir: elsewhere\n")  # a worktree's own pointer
    real = os.path.realpath(root)
    assert prov._foreign_repository_below(real, {real}) is False
    assert prov._foreign_repository_below(real, set()) is True
    # A recorded clone: its own .git directory is not entered (not a bare layout).
    (root / ".git").unlink()
    _git("init", "-q", str(root), cwd=tmp_path)
    assert prov._foreign_repository_below(real, {real}) is False
    (root / "pkg" / ".GIT").mkdir()  # case-insensitive volumes resolve it
    assert prov._foreign_repository_below(real, {real}) is True


# -- F2-F4: the payload walk accepts exactly the field's pnpm shapes -----------


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["patched", "alias", "store-env"])
async def test_own_tree_with_each_pnpm_shape_goes_without_the_judge(
    home: Path, repo: Path, shape: str
) -> None:
    wt = _own_tree(home, repo, f"ui-{shape}")
    modules = _install(wt)
    if shape == "patched":
        for slot, name in ((PATCHED_8, "electron-chrome-extensions"), (PATCHED_9, "left-pad")):
            _package(modules, slot, name)
            (modules / name).symlink_to(f".pnpm/{slot}/node_modules/{name}")
    elif shape == "alias":
        _package(modules, "strip-ansi@6.0.1", "strip-ansi")
        (modules / "strip-ansi-cjs").symlink_to(".pnpm/strip-ansi@6.0.1/node_modules/strip-ansi")
        (modules / ".pnpm/node_modules").mkdir()
        (modules / ".pnpm/node_modules/strip-ansi-cjs").symlink_to(
            "../strip-ansi@6.0.1/node_modules/strip-ansi"
        )
    else:
        (_package(modules, "dotenv-cli@8.0.0", "dotenv-cli") / ".env").write_text("X=1\n")
    _record(home, wt, creator=ME)
    assert prov.registered_plain_payload(str(wt), own=lambda: True) == "clean"
    await _passes_without_judge(home, repo, wt)


CLEAN = "clean"
UNVERIFIED = "unverified local payload"
SENSITIVE = "sensitive ignored payload"


def _link(modules: Path, link: str, raw: str) -> None:
    path = modules / link
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(raw)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("baseline", CLEAN),
        ("patched-8", CLEAN),
        ("patched-9", CLEAN),
        ("patched-scoped", CLEAN),
        ("patch-non-hex", UNVERIFIED),
        ("patch-short", UNVERIFIED),
        ("patch-long", UNVERIFIED),
        ("patch-upper", UNVERIFIED),
        ("patch-bare-equals", UNVERIFIED),
        ("alias-top", CLEAN),
        ("alias-hoisted", CLEAN),
        ("alias-host", CLEAN),
        ("alias-scoped-target", CLEAN),
        ("alias-escapes-store", UNVERIFIED),
        ("alias-escapes-tree", UNVERIFIED),
        ("alias-extra-hop", UNVERIFIED),
        ("alias-trailing-hop", UNVERIFIED),
        ("alias-wrong-slot", UNVERIFIED),
        ("alias-no-witness", UNVERIFIED),
        ("env-store", CLEAN),
        ("secret-store", CLEAN),
        ("key-store-scoped", CLEAN),
        ("env-root", SENSITIVE),
        ("env-modules", SENSITIVE),
        ("env-non-store", SENSITIVE),
        ("env-slot", SENSITIVE),
        ("env-store-other-package", SENSITIVE),
        ("env-nested-store", SENSITIVE),
        ("tfstate-root", SENSITIVE),
    ],
)
def test_pnpm_payload_accepts_only_field_shapes(tmp_path: Path, case: str, expected: str) -> None:
    modules = _install(tmp_path)  # one valid link: the #5370 witness rule is in force
    store = ".pnpm/strip-ansi@6.0.1/node_modules/strip-ansi"
    if case.startswith(("patched", "patch-")):
        slot = {
            "patched-8": PATCHED_8,
            "patched-9": PATCHED_9,
            "patched-scoped": f"@org+pkg@1.0.0_patch_hash={HEX}",
            "patch-non-hex": f"pkg@1.0.0_patch_hash={'g' * 64}",
            "patch-short": f"pkg@1.0.0_patch_hash={HEX[:-1]}",
            "patch-long": f"pkg@1.0.0_patch_hash={HEX}0",
            "patch-upper": f"pkg@1.0.0_patch_hash={HEX.upper()}",
            "patch-bare-equals": "pkg@1.0.0_build=1",
        }[case]
        name = {
            "patched-8": "electron-chrome-extensions",
            "patched-9": "left-pad",
            "patched-scoped": "@org/pkg",
        }.get(case, "pkg")
        _package(modules, slot, name)
        _link(modules, name, ("../" if "/" in name else "") + f".pnpm/{slot}/node_modules/{name}")
    elif case.startswith("alias"):
        _package(modules, "strip-ansi@6.0.1", "strip-ansi")
        link, raw = {
            "alias-top": ("strip-ansi-cjs", store),
            "alias-hoisted": (".pnpm/node_modules/strip-ansi-cjs", "../" + store[6:]),
            "alias-host": (
                ".pnpm/@isaacs+cliui@8.0.2/node_modules/strip-ansi-cjs",
                "../../" + store[6:],
            ),
            "alias-scoped-target": ("plain-alias", ".pnpm/@org+kit@2.0.0/node_modules/@org/kit"),
            "alias-escapes-store": (".pnpm/node_modules/strip-ansi-cjs", "../../" + store[6:]),
            "alias-escapes-tree": (
                ".pnpm/node_modules/strip-ansi-cjs",
                "../../../outside@1.0.0/node_modules/outside",
            ),
            "alias-extra-hop": (
                ".pnpm/node_modules/strip-ansi-cjs",
                "../demo@1.0.0/../" + store[6:],
            ),
            "alias-trailing-hop": ("strip-ansi-cjs", store + "/../strip-ansi"),
            "alias-wrong-slot": ("strip-ansi-cjs", ".pnpm/demo@1.0.0/node_modules/strip-ansi"),
            "alias-no-witness": ("strip-ansi-cjs", ".pnpm/chalk@5.0.0/node_modules/chalk"),
        }[case]
        if case == "alias-scoped-target":
            _package(modules, "@org+kit@2.0.0", "@org/kit")
        if case == "alias-wrong-slot":
            _package(modules, "demo@1.0.0", "strip-ansi")  # a physical witness exists
        _link(modules, link, raw)
    elif case != "baseline":
        target = {
            "env-store": modules / ".pnpm/dotenv-cli@8.0.0/node_modules/dotenv-cli/.env",
            "secret-store": modules
            / ".pnpm/prop-types@15.8.1/node_modules/prop-types/lib/ReactPropTypesSecret.js",
            "key-store-scoped": modules / ".pnpm/@org+ssh@1.0.0/node_modules/@org/ssh/t/id_rsa",
            "env-root": tmp_path / ".env",
            "env-modules": modules / ".env",
            "env-non-store": modules / "plain/.env",
            "env-slot": modules / ".pnpm/demo@1.0.0/.env",
            "env-store-other-package": modules / ".pnpm/demo@1.0.0/node_modules/other/.env",
            "env-nested-store": modules / "plain/node_modules/.pnpm/x@1.0.0/node_modules/x/.env",
            "tfstate-root": tmp_path / "terraform.tfstate",
        }[case]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("SYNTHETIC=1\n")
        if case == "env-non-store":
            (target.parent / "package.json").write_text("{}")
    state = prov._registered_plain_disk_payload(str(tmp_path), set(), own=lambda: True)
    assert state == expected


def test_store_exemption_is_scoped_to_the_link_witness_rule(tmp_path: Path) -> None:
    """A foreign tree's store-package ``.env`` is still a sensitive hold (F4 scope)."""
    package = tmp_path / "node_modules/.pnpm/dotenv-cli@8.0.0/node_modules/dotenv-cli"
    package.mkdir(parents=True)
    (package / ".env").write_text("X=1\n")
    assert prov._registered_plain_disk_payload(str(tmp_path), set(), own=lambda: False) == (
        SENSITIVE
    )


@pytest.mark.asyncio
async def test_dirty_or_foreign_installed_tree_keeps_its_ranking(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _own_tree(home, repo)
    _field_install(_install(wt))
    _record(home, wt, creator=ME)
    monkeypatch.setattr(prov, "_WALK_ENTRIES", 5)
    command = _command(repo, wt)
    # Another session (no row of its own) keeps the judge.
    assert prov.owned_record(str(wt), DONE) is None
    assert _rank(home, command, sid=DONE).risk is Risk.HIGH
    # A dirty own tree is still refused by plain Git and ranked not-LOW.
    (wt / "a.txt").write_text("unfinished\n")
    assert prov.registered_plain_payload(str(wt), own=lambda: True) == "dirty"
    assert _rank(home, command).risk is not Risk.LOW
    judge = _Judge("BLOCK: dirty")
    result = await _check(home, command, judge)
    assert result is not None and result.blocked
    assert wt.is_dir()


# -- F5: the judge's ledger fact tells a voided row from no row -----------------


@pytest.mark.asyncio
async def test_ledger_fact_names_a_voided_own_row(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _own_tree(home, repo)
    deep = _install(wt) / ".pnpm/demo@1.0.0/node_modules/demo/a/b/c"
    deep.mkdir(parents=True)
    (deep / ".git").mkdir()  # content the ledger cannot vouch for
    _record(home, wt, creator=ME)
    theirs = repo.parent / "theirs"
    theirs.mkdir()
    monkeypatch.setattr(prov, "_WALK_ENTRIES", 5)
    judge = _Judge("BLOCK: test")
    result = await _check(home, f"rm -rf {wt} {theirs}", judge)
    assert result is not None and result.blocked and len(judge.prompts) == 1
    prompt = judge.prompts[0]
    facts = {line.split(":", 1)[0]: line for line in prompt.splitlines() if ": created by" in line}
    voided = next(line for path, line in facts.items() if path.endswith(str(wt)))
    unrecorded = next(line for path, line in facts.items() if path.endswith(str(theirs)))
    assert (
        "ledger: a row by this session or its subagent records this path but is not "
        "counted (the tree holds content the ledger cannot vouch for, "
        "or that check could not finish)"
    ) in voided
    assert "ledger: no row for this session" not in voided
    assert "ledger: no row for this session" in unrecorded


def _run(home: Path, command: str, sid: str, cwd: Path) -> list[str]:
    """``command`` for real between the harness's plan/commit creation hooks."""
    pending = prov.plan_creations(command, cwd=str(cwd), env=_env(home))
    subprocess.run(["bash", "-c", command], cwd=cwd, check=True, capture_output=True)
    if pending is None:
        return []
    return prov.commit_creations(pending, session_id=sid, env=_env(home), scratchpad=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("made_by", ["peer", "script"])
async def test_ledger_fact_never_names_a_container_row(
    home: Path, repo: Path, made_by: str
) -> None:
    """Review MAJOR-1 (PR #5396): this session's ``.worktrees`` container row
    covers a peer's or a script-made checkout but does not vouch for it (QA Q7)."""
    written = _run(home, "git worktree add -q -b fix/mine .worktrees/mine origin/main", ME, repo)
    assert os.path.realpath(repo / ".worktrees") in written  # the container: topmost new dir
    theirs = repo / ".worktrees" / "theirs"
    add = "git worktree add -q -b fix/theirs .worktrees/theirs origin/main"
    if made_by == "peer":
        assert os.path.realpath(theirs) in _run(home, add, DONE, repo)
    else:  # a child process of some script: no row at all
        _git(*add.split()[1:], cwd=repo)
        assert prov.recorded_creators(str(theirs)) == []
    (theirs / "a.txt").write_text("their unfinished edit\n")
    if getattr(os.stat(repo / ".worktrees"), "st_birthtime", 0):
        # The row the old fact named: this session's container, voided only by
        # what sits inside it. (Linux stamps a directory by ctime, so there the
        # container row already stopped matching when ``theirs`` was added.)
        assert prov.owned_record(str(theirs), ME, contents=False) is not None
    assert prov.exact_record(str(theirs), ME) is None
    ctx = CallContext(cwd=str(home), env=_env(home), scratchpad=None, session_id=ME)
    judged = 0
    for command in (f"rm -rf {theirs}", f"git -C {repo} worktree remove --force {theirs}"):
        report = preview_tool_call("bash", {"command": command}, ctx, settings=GuardSettings())
        judge = _Judge("BLOCK: test")
        result = await _check(home, command, judge)
        assert result is not None and result.blocked, command
        for text in (report.render(), result.text, *judge.prompts):
            assert "a row by this session" not in text, (command, text)
        for prompt in judge.prompts:
            judged += 1
            fact = next(line for line in prompt.splitlines() if f"{theirs}: created by" in line)
            assert "ledger: no row for this session" in fact, fact
    assert judged, "the rm -rf brief must reach the judge with the ledger fact"
    assert theirs.is_dir()


# -- F6: unowned trees keep Terraform state and private keys --------------------


def _detached(home: Path, repo: Path, name: str) -> Path:
    """The field shape: a detached tree at origin/main this session did NOT create."""
    wt = repo / ".worktrees" / name
    _git("worktree", "add", "-q", "--detach", str(wt), "origin/main", cwd=repo)
    assert prov.recorded_creators(str(wt)) == []
    _exclude(wt, ".terraform/", "*.tfstate", "*.tfstate.*", "id_ed25519", ".npmrc")
    return wt


def _terraform_data_dir(wt: Path) -> None:
    data = wt / "env/qa/.terraform"
    provider = data / "providers/registry.terraform.io/hashicorp/aws/5.0.0/darwin_arm64"
    provider.mkdir(parents=True)
    (provider / "terraform-provider-aws_v5.0.0_x5").write_text("binary\n")
    (data / "terraform.tfstate").write_text('{"backend": {"type": "s3"}}\n')


@pytest.mark.asyncio
async def test_unowned_tree_with_only_a_terraform_data_dir_still_sheds(
    home: Path, repo: Path
) -> None:
    wt = _detached(home, repo, "tf-qa")
    _terraform_data_dir(wt)
    command = _command(repo, wt)
    assert _rank(home, command).risk is Risk.LOW
    judge = _Judge("BLOCK: must not be asked")
    result = await _check(home, command, judge)
    assert (result is None or not result.blocked) and judge.prompts == []


@pytest.mark.parametrize(
    "secret",
    [
        "env/qa/terraform.tfstate",
        "env/qa/terraform.tfstate.backup",
        "keys/id_ed25519",
        ".npmrc",
        # Review MINOR-1: inside .terraform/ the base patterns still hold.
        "env/qa/.terraform/modules/vault/cert.pem",
    ],
)
def test_unowned_tree_with_local_state_or_keys_is_not_low(
    home: Path, repo: Path, secret: str
) -> None:
    wt = _detached(home, repo, "tf-qa")
    _terraform_data_dir(wt)
    (wt / secret).parent.mkdir(parents=True, exist_ok=True)
    (wt / secret).write_text("SYNTHETIC\n")
    assert _git("status", "--porcelain", cwd=wt) == ""  # ignored, not untracked
    ranked = _rank(home, _command(repo, wt))
    assert ranked.risk is not Risk.LOW, [t.reason for t in ranked.targets]


@pytest.mark.asyncio
async def test_own_tree_still_sheds_its_terraform_state(home: Path, repo: Path) -> None:
    wt = _branch_tree(home, repo, "tf-own", creator=ME)
    _exclude(wt, "*.tfstate", ".terraform/")
    _terraform_data_dir(wt)
    (wt / "env/qa/terraform.tfstate").write_text("{}\n")
    _record(home, wt, creator=ME)
    await _passes_without_judge(home, repo, wt)


def test_terraform_data_dir_is_exempt_wherever_paths_are_checked(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    _terraform_data_dir(root)
    real = str(root)
    assert prov._no_sensitive_below(str(root / "env"))
    assert prov._plain_non_sensitive_sheds(real, "env/qa/.terraform/")
    assert prov._plain_non_sensitive_sheds(real, "env/qa/.terraform/terraform.tfstate")
    assert prov._plain_non_sensitive_sheds(real, "env/")
    assert prov._merged_tree_sheds(real, "env/qa/.terraform/")
    assert prov._merged_tree_sheds(real, "env/")
    assert prov._registered_plain_disk_payload(real, set(), own=lambda: False) == CLEAN
    # Outside .terraform/ the same names hold, and a sensitive parent still counts.
    (root / "env/qa/terraform.tfstate").write_text("{}\n")
    secrets = root / "secrets/.terraform"
    secrets.mkdir(parents=True)
    assert not prov._no_sensitive_below(str(root / "env"))
    assert not prov._plain_non_sensitive_sheds(real, "env/")
    assert not prov._plain_non_sensitive_sheds(real, "env/qa/terraform.tfstate")
    assert not prov._merged_tree_sheds(real, "env/")
    assert not prov._merged_tree_sheds(real, "secrets/.terraform/")
    assert prov._registered_plain_disk_payload(real, set(), own=lambda: False) == SENSITIVE


def test_terraform_data_dir_keeps_base_patterns_sensitive(tmp_path: Path) -> None:
    """Review MINOR-1 (PR #5396): only the 2026-12-16 names are exempt in .terraform/."""
    root = tmp_path / "tree"
    _terraform_data_dir(root)
    vault = root / "env/qa/.terraform/modules/vault"
    vault.mkdir(parents=True)
    (vault / "terraform.tfvars").write_text("region = 1\n")  # module example: new name
    real = str(root)
    assert prov._registered_plain_disk_payload(real, set(), own=lambda: False) == CLEAN
    (vault / "cert.pem").write_text("SYNTHETIC\n")
    assert not prov._sensitive_ignored_parts(["env", "qa", ".terraform", "terraform.tfstate"])
    assert prov._sensitive_ignored_parts(["env", ".terraform", "modules", "vault", "cert.pem"])
    assert not prov._no_sensitive_below(str(root / "env"))
    assert not prov._plain_non_sensitive_sheds(real, "env/qa/.terraform/")
    assert not prov._merged_tree_sheds(real, "env/qa/.terraform/")
    assert not prov._merged_tree_sheds(real, "env/")
    assert prov._registered_plain_disk_payload(real, set(), own=lambda: False) == SENSITIVE


@pytest.mark.parametrize(
    "name",
    [
        "terraform.tfstate",
        "prod.tfstate.backup",
        "terraform.tfstate.d",
        "secret.tfvars",
        "prod.auto.tfvars.json",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_ecdsa_sk",
        "id_ed25519_sk",
        "putty.ppk",
        "cert.p12",
        "cert.PFX",
        "store.jks",
        "release.keystore",
        "vault.kdbx",
        ".netrc",
        ".npmrc",
        ".pypirc",
    ],
)
def test_new_sensitive_names(name: str) -> None:
    assert prov._is_sensitive_ignored_name(name)


@pytest.mark.parametrize("name", ["id_rsa.pub", "main.tf", ".terraform", ".terraform.lock.hcl"])
def test_neighbouring_names_stay_ordinary(name: str) -> None:
    assert not prov._is_sensitive_ignored_name(name)


# -- F7: a dirty --force hold on an unrecorded tree says why it is not "own" ---


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded", [False, True], ids=["script-made", "recorded"])
async def test_force_hold_hints_at_an_unrecorded_add(
    home: Path, repo: Path, recorded: bool
) -> None:
    wt = repo / ".worktrees" / "scripted"
    # As a script's child process would: a real add the ledger never saw.
    _git("worktree", "add", "-q", "-b", "fix/scripted", str(wt), "origin/main", cwd=repo)
    _exclude(wt, "out/")
    (wt / "out").mkdir()
    (wt / "out/build.log").write_text("log\n")
    (wt / "a.txt").unlink()  # real work --force would discard
    if recorded:
        _record(home, wt, creator=DONE)
    command = f"git -C {repo} worktree remove --force -- {wt}"
    ranked = _rank(home, command)
    held = ranked.targets[0]
    assert ranked.risk is Risk.HIGH and held.cleanup_hold, held.reason
    assert "preservation check failed" in held.reason
    assert (UNRECORDED_ADD_HINT in held.reason) is not recorded, held.reason
    ctx = CallContext(cwd=str(home), env=_env(home), scratchpad=None, session_id=ME)
    report = preview_tool_call("bash", {"command": command}, ctx, settings=GuardSettings())
    assert report.builtin_effect != BUILTIN_PASS, report.render()
    no_judge = await _check(home, command, None)
    assert no_judge is not None and no_judge.blocked
    judge = _Judge("BLOCK: preservation check failed")
    outcome = await _check(home, command, judge)
    assert outcome is not None and outcome.blocked and len(judge.prompts) == 1
    assert ("is on record for this tree" in outcome.text) is not recorded
    assert ("is on record for this tree" in judge.prompts[0]) is not recorded
    assert wt.is_dir()


# -- F8: framework links inside a store package are package content ------------

ELECTRON = ".pnpm/electron@45.1.0/node_modules/electron"
FRAMEWORK = f"{ELECTRON}/dist/Electron.app/Contents/Frameworks/Mantle.framework"


def _framework(modules: Path, at: str = FRAMEWORK) -> Path:
    """Field shape (session d1a73f9c6ba2): ``Mantle -> Versions/Current/Mantle``."""
    if not (modules / ELECTRON / "package.json").exists():
        _package(modules, "electron@45.1.0", "electron")
    framework = modules / at
    (framework / "Versions/A").mkdir(parents=True)
    (framework / "Versions/A/Mantle").write_text("binary\n")
    (framework / "Versions/Current").symlink_to("A")
    (framework / "Mantle").symlink_to("Versions/Current/Mantle")
    return framework


#: Bad package-content links, each placed at the electron package root.
BAD_FRAMEWORK_LINKS = {
    "absolute": "/abs/target",
    "other-package": "../../other@1.0.0/node_modules/other/x",
    "escape-reenter": "../electron/dist/x",
    "inner-hop": "dist/Electron.app/../Electron.app/x",
}


@pytest.mark.parametrize("case", ["framework", *BAD_FRAMEWORK_LINKS, "outside-store"])
def test_store_package_links_must_stay_in_their_package(tmp_path: Path, case: str) -> None:
    modules = _install(tmp_path)
    _framework(modules)
    if case in BAD_FRAMEWORK_LINKS:
        (modules / ELECTRON / "Bad").symlink_to(BAD_FRAMEWORK_LINKS[case])
    elif case == "outside-store":
        _framework(modules, "plain/dist/Mantle.framework")  # node_modules/plain: not .pnpm
    state = prov._registered_plain_disk_payload(str(tmp_path), set(), own=lambda: True)
    assert state == (CLEAN if case == "framework" else UNVERIFIED)


@pytest.mark.asyncio
async def test_own_tree_with_framework_links_goes_without_the_judge(home: Path, repo: Path) -> None:
    wt = _own_tree(home, repo, "ui-electron")
    modules = _install(wt)
    _framework(modules)
    _record(home, wt, creator=ME)
    await _passes_without_judge(home, repo, wt)
    # Each bad shape keeps the tree from LOW; never followed, never a witness.
    for raw in BAD_FRAMEWORK_LINKS.values():
        bad = modules / ELECTRON / "Bad"
        bad.symlink_to(raw)
        ranked = _rank(home, _command(repo, wt))
        assert ranked.risk is not Risk.LOW, (raw, [t.reason for t in ranked.targets])
        bad.unlink()


@pytest.mark.asyncio
async def test_own_detached_tree_needs_no_pr_evidence(home: Path, repo: Path) -> None:
    """The reporter's worry: detaching loses merged-PR evidence. The own route needs none."""
    wt = repo / ".worktrees" / "ui-detached"
    _git("worktree", "add", "-q", "--detach", str(wt), "origin/main", cwd=repo)
    _exclude(wt, "node_modules/")
    _field_install(_install(wt))
    _framework(wt / "node_modules")
    _record(home, wt, creator=ME)
    await _passes_without_judge(home, repo, wt)
