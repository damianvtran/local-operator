"""The machine-wide heavy-job lease (``local_operator/heavy_lease.py``).

Why these cells exist: on 2026-11-16 parallel builds from several sessions
OOMed a 16 GB node while every command stayed under its own memory-guard
ceiling. The lease is the node-wide limit, so the cells that matter most are
the REAL cross-process ones: two OS processes, one flock'd slot, critical
sections that must not overlap, and a holder killed by exact pid freeing it.
Every cell uses an isolated config dir and a small wait so it stays fast.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from local_operator import heavy_lease

if TYPE_CHECKING:
    from local_operator.harness.types import AgentToolUpdate, ToolResult

pytestmark = pytest.mark.skipif(not heavy_lease.supported(), reason="flock is POSIX-only")

ROOT = Path(__file__).resolve().parents[3]


# -- classification -----------------------------------------------------------

HEAVY = [
    ("pnpm build", "pnpm build"),
    ("pnpm run build", "pnpm build"),
    ("npm run build", "npm build"),
    ("yarn build", "yarn build"),
    ("cd ui && pnpm build", "pnpm build"),
    ("cd ui && NODE_OPTIONS=--max-old-space-size=4096 pnpm -C app run build:web", "pnpm build:web"),
    ("pnpm --filter desktop test", "pnpm test"),
    ("npx electron-vite build", "electron-vite build"),
    ("vite build --mode production", "vite build"),
    ("tsc --noEmit -p .", "tsc"),
    ("npx tsc -b", "tsc"),
    ("esbuild src/index.ts --bundle --outfile=out.js", "esbuild"),
    ("vitest run", "vitest"),
    ("pnpm exec vitest run src", "vitest"),
    ("jest --ci", "jest"),
    ("node --test test/", "node --test"),
    ("pytest -n 4 tests/unit", "pytest -n"),
    ("python -m pytest -nauto -q", "pytest -n"),
    ("uv run pytest -n 4", "pytest -n"),
    ("uv run --with x pytest --numprocesses=8", "pytest -n"),
    ("make test-affected", "make test"),
    ("timeout 600 make test", "make test"),
    ("cargo build --release", "cargo build"),
    ("go test ./...", "go test"),
    ("systemd-run --user --scope -p MemoryMax=4G -- pnpm build", "pnpm build"),
    ("nice -n 10 timeout -k 5 900 vitest run", "vitest"),
    ("env CI=1 FOO=bar jest", "jest"),
    ("git status && pnpm build 2>&1 | tail -20", "pnpm build"),
    # R1: pnpm/yarn run a local binary when no script has that name, as exec.
    ("pnpm vitest run", "vitest"),
    ("pnpm tsc --noEmit", "tsc"),
    ("pnpm esbuild src/x.ts --bundle", "esbuild"),
    ("pnpm electron-vite build", "electron-vite build"),
    ("pnpm dlx vitest", "vitest"),
    ("yarn exec jest --ci", "jest"),
    ("npm exec -- vitest run", "vitest"),
    # R1: wrappers that run the rest of the line.
    ("bash -c 'pnpm build'", "pnpm build"),
    ('sh -c "npm run build"', "npm build"),
    ("bash -lc 'cd x && pnpm build'", "pnpm build"),
    ("scripts/run_bounded.py -- pnpm build", "pnpm build"),
    ("python3 scripts/run_bounded.py --memory-mb 4096 -- pnpm build", "pnpm build"),
    ("xvfb-run -a pnpm test", "pnpm test"),
    ("taskset -c 0-3 pnpm build", "pnpm build"),
    ("chrt -f 10 pnpm build", "pnpm build"),
    ("prlimit --as=4000000000 pnpm build", "pnpm build"),
    ("corepack pnpm build", "pnpm build"),
    ("next build", "next build"),
    ("nx run web:build", "nx build"),
    ("nx run-many -t test", "nx test"),
    ("node node_modules/typescript/bin/tsc -p .", "tsc"),
    # R8 control: `-v` is verbose for pytest, not a version query.
    ("pytest -v -n 4", "pytest -n"),
]

#: Native iOS builds (2026-11-22 incident: load 290-750 on 14 cores because the
#: lease did not count them), including the wrappers they are run through.
IOS_HEAVY = [
    ("xcodebuild -workspace App.xcworkspace -scheme App build", "xcodebuild"),
    (
        "xcodebuild test -scheme App -destination 'platform=iOS Simulator,name=iPhone 15'",
        "xcodebuild",
    ),
    ("xcodebuild archive -scheme App", "xcodebuild"),
    ("xcodebuild", "xcodebuild"),
    ("/usr/bin/xcodebuild -project A.xcodeproj", "xcodebuild"),
    ("cd ios && xcodebuild -scheme App", "xcodebuild"),
    ("timeout 3600 xcodebuild build-for-testing -scheme App", "xcodebuild"),
    ("bash -c 'cd ios && xcodebuild -scheme App'", "xcodebuild"),
    ("expo run:ios", "expo run:ios"),
    ("expo run:ios --device --configuration Release", "expo run:ios"),
    ("npx expo run:ios", "expo run:ios"),
    ("pnpm exec expo run:ios", "expo run:ios"),
    ("pnpm expo run:ios", "expo run:ios"),
    ("yarn expo run:ios", "expo run:ios"),
    ("npm exec -- expo run:ios", "expo run:ios"),
    ("bunx expo run:ios --no-bundler", "expo run:ios"),
    ("expo prebuild", "expo prebuild"),
    ("npx expo prebuild --platform ios --clean", "expo prebuild"),
    ("pnpm dlx expo prebuild", "expo prebuild"),
    ("pod install", "pod install"),
    ("pod install --repo-update", "pod install"),
    ("cd ios && pod install", "pod install"),
    ("bundle exec pod install", "pod install"),
    ("arch -arm64 pod install", "pod install"),
    ("arch -x86_64 bundle exec pod install", "pod install"),
    ("npx pod-install", "pod install"),
    ("eas build --local", "eas build --local"),
    ("eas build --platform ios --local", "eas build --local"),
    ("npx eas build --local", "eas build --local"),
    ("npx eas-cli build --platform ios --local", "eas build --local"),
    ("npx eas-cli@latest build --local", "eas build --local"),
    ("pnpm exec eas build --local", "eas build --local"),
    ("yarn eas build --local", "eas build --local"),
    ("npm exec -- eas build --local", "eas build --local"),
    ("nice -n 10 xcodebuild -scheme App", "xcodebuild"),
    ("npx expo@latest run:ios", "expo run:ios"),
    ("npx expo@~51.0.0 prebuild", "expo prebuild"),
    ("npx @expo/cli run:ios", "expo run:ios"),
    ("npx @expo/cli@latest prebuild", "expo prebuild"),
    ("pnpm dlx @expo/cli prebuild", "expo prebuild"),
    ("npx pod-install@latest", "pod install"),
    ("npx expo --config app.json run:ios", "expo run:ios"),
    ("pod --project-directory ios install", "pod install"),
    ("pod _1.15.2_ install", "pod install"),
    ("eas build --local=true", "eas build --local"),
    ("xcodebuild -exportLocalizations -project App.xcodeproj", "xcodebuild"),
    ("git status && pod install 2>&1 | tail -5", "pod install"),
]

#: Same tools, informational or light: no slot.
IOS_NOT_HEAVY = [
    "xcodebuild -version",
    "xcodebuild -list",
    "xcodebuild -list -workspace App.xcworkspace",
    "xcodebuild -showsdks",
    "xcodebuild -showBuildSettings -scheme App",
    "xcodebuild -showdestinations -scheme App",
    "xcodebuild -help",
    "xcodebuild --help",
    "pod install -h",
    "expo prebuild -h",
    "eas build --local -h",
    "pod --version",
    "pod --help",
    "pod install --help",
    "pod repo update",
    "pod spec lint",
    "pod outdated",
    "bundle exec pod --version",
    "bundle install",
    "bundle exec rake",
    "expo start",
    "expo start --ios",
    "npx expo start",
    "pnpm expo start",
    "expo run:android",
    "expo --version",
    "npx expo --version",
    "expo run:ios --help",
    "expo install react-native",
    "expo export",
    "eas build --platform ios",
    "npx eas-cli build --platform ios",
    "eas build:list",
    "eas build --help",
    "eas submit --platform ios",
    "eas --version",
    "arch",
    "arch -arm64 ls",
    "echo 'xcodebuild'",
    "echo 'pod install'",
    "grep -rn xcodebuild ios/",
]

#: Tonight's (2026-11-16) incident shapes, each pinned as its own row
#: (manager addition (c) on PR #4104). `timeout 900 pnpm test` is how the mac
#: proof runs were spelled: timeout -> node -> node-22.
INCIDENT = [
    ("pnpm vitest run", "vitest"),
    ("pnpm tsc --noEmit", "tsc"),
    ("node node_modules/.bin/esbuild src/main.ts --bundle --outfile=out/main.js", "esbuild"),
    ("timeout 900 pnpm test", "pnpm test"),
    ("bash -c 'cd x && pnpm build'", "pnpm build"),
]

#: Watchers and dev servers: they run until stopped, so they must never hold
#: the slot (R2 / QA Q2). One row per QA row 5 shape plus the reviewer's.
LONG_LIVED = [
    "tsc --watch",
    "tsc -w",
    "tsc -b -w",
    "vue-tsc --watch",
    "vitest --watch",
    "vitest -w",
    "vitest watch",
    "vitest dev",
    "jest --watch",
    "jest --watchAll",
    "node --test --watch test/",
    "esbuild --watch src/x.ts",
    "esbuild --serve src/x.ts",
    "webpack --watch",
    "webpack serve",
    "rollup -w",
    "vite build --watch",
    "pnpm test -- --watch",
    "pnpm test --watch",
    "npm test -- --watchAll",
    "pnpm test:watch",
    "pnpm build:watch",
    "pnpm watch",
    "pnpm dev",
    "pnpm serve",
    "pnpm start",
    "npm start",
    "npm run dev",
    "yarn dev",
    "next dev",
    "nx serve web",
    "nx run web:serve",
    "turbo watch build",
    "turbo run dev",
    "bash -c 'pnpm dev'",
]

#: A heavy segment AND a watcher/server on one line (R2-1 / QA Q4): heavy, so
#: the memory cap applies, but long-lived, so no slot is taken (the lease would
#: last as long as the server). QA round-2 shapes plus the reviewer's.
HEAVY_LONG_LIVED = [
    ("pnpm build && pnpm dev", "pnpm build"),
    ("pnpm build; pnpm dev", "pnpm build"),
    ("pnpm build && pnpm dev &", "pnpm build"),
    ("pnpm build && pnpm start", "pnpm build"),
    ("pnpm build && pnpm preview", "pnpm build"),
    ("pnpm build && vite preview", "pnpm build"),
    ("bash -c 'pnpm build && pnpm dev'", "pnpm build"),
]

NOT_HEAVY = [
    "ls -la",
    "git status",
    "pytest tests/unit/x.py -q",
    "pytest -n 0 tests/x.py",
    "node -e 'console.log(1)'",
    "tsc --version",
    "npx esbuild --version",
    "vite",
    "electron-vite dev",
    "pnpm install",
    "npm build",
    "cargo fmt",
    "make lint",
    "echo 'pnpm build'",
    "grep -rn vitest src/",
    "",
    # R8: informational flags anywhere in the argv.
    "pnpm build --help",
    "vitest run --version",
    "pnpm lint",
    "pnpm add -D vitest",
    "bash -c 'ls -la'",
    "bash script.sh",
    "taskset -c 0-3 ls",
    "nx run web:lint",
]


@pytest.mark.parametrize("command,reason", HEAVY)
def test_heavy_commands_are_classified(command: str, reason: str) -> None:
    heavy = heavy_lease.is_heavy(command)
    assert heavy is not None, command
    assert heavy.reason == reason


@pytest.mark.parametrize("command,reason", IOS_HEAVY)
def test_native_ios_builds_are_heavy(command: str, reason: str) -> None:
    heavy = heavy_lease.is_heavy(command)
    assert heavy == heavy_lease.HeavyClass(reason), command


@pytest.mark.parametrize("command", IOS_NOT_HEAVY)
def test_informational_and_light_ios_tooling_is_not_heavy(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None, command


def test_ios_build_scripts_resolve_through_package_json(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "scripts": {
                    "ios": "expo run:ios",
                    "pods": "cd ios && pod install",
                    "eas-local": "eas build --local",
                    "start": "expo start",
                    "doctor": "xcodebuild -version",
                }
            }
        )
    )
    for script, reason in [
        ("ios", "npm ios"),
        ("pods", "npm pods"),
        ("eas-local", "npm eas-local"),
    ]:
        heavy = heavy_lease.is_heavy(f"npm run {script}", cwd=str(tmp_path))
        assert heavy == heavy_lease.HeavyClass(reason), script
    assert heavy_lease.is_heavy("npm run doctor", cwd=str(tmp_path)) is None
    assert heavy_lease.is_heavy("npm start", cwd=str(tmp_path)) is None


def _nested(command: str) -> str:
    for _ in range(heavy_lease._MAX_DEPTH + 2):
        command = f"bash -c {shlex.quote(command)}"
    return command


@pytest.mark.parametrize(
    "command,reason",
    [
        ("xcodebuild -scheme App", "xcodebuild"),
        ("expo run:ios", "expo run:ios"),
        ("cd ios && pod install", "pod install"),
        ("npx eas-cli@latest build --local", "eas build --local"),
        ("npx expo@latest run:ios", "expo run:ios"),
        ("npx pod-install@latest", "pod install"),
        ("npx @expo/cli prebuild", "expo prebuild"),
    ],
)
def test_ios_builds_stay_heavy_past_the_depth_bound(command: str, reason: str) -> None:
    assert heavy_lease.is_heavy(_nested(command)) == heavy_lease.HeavyClass(reason)


@pytest.mark.parametrize(
    "command", ["xcodebuild -version", "pod --version", "expo start", "eas build --platform ios"]
)
def test_light_ios_tooling_stays_light_past_the_depth_bound(command: str) -> None:
    assert heavy_lease.is_heavy(_nested(command)) is None


@pytest.mark.parametrize("command", NOT_HEAVY)
def test_short_commands_are_not_heavy(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None


@pytest.mark.parametrize("command,reason", INCIDENT)
def test_incident_shapes_are_heavy(command: str, reason: str) -> None:
    heavy = heavy_lease.is_heavy(command)
    assert heavy is not None and heavy.reason == reason, command


# A newline ends a simple command in the shell. shlex swallowed it, so these were
# one segment (`echo`, `cd`, `for`…) and the heavy command after it was never seen.
MULTILINE_HEAVY = [
    ("echo hi\npytest tests/unit", "pytest <directory>"),
    ("cd x\npytest tests/unit", "pytest <directory>"),
    ("echo hi\r\npytest tests/unit\r\n", "pytest <directory>"),
    # Backslash-newline is a continuation, not a boundary: one pytest, one target.
    ("pytest \\\n  tests/unit", "pytest <directory>"),
    ("echo hi\nvitest run", "vitest"),
    ("ls\nxcodebuild -scheme App\ncat log", "xcodebuild"),
    ("for f in a b; do\n  pytest tests/unit\ndone", "pytest <directory>"),
    ("if true; then pytest tests/unit; fi", "pytest <directory>"),
    ("while false; do :; done; until true; do vitest run; done", "vitest"),
    ("if pytest tests/unit; then echo ok; else echo bad; fi", "pytest <directory>"),
    ("echo a # don't\nvitest run", "vitest"),
    ("echo 'a\nb'\nvitest run", "vitest"),
    # A heredoc body is read as command lines: it errs toward leasing.
    ("cat <<EOF\nhello\nEOF\nvitest run", "vitest"),
]

MULTILINE_LIGHT = [
    "ls\ngrep x y\ncat f",
    # A newline inside quotes is part of the argument, not a command boundary.
    "git commit -m 'a\npytest tests/unit'",
    'echo "x\nvitest run"',
    # A comment's apostrophe must not open a quote that swallows the next lines.
    "# don't\nls",
    "# run pytest later\nls",
    "ls # run vitest run later",
    "echo pytest",
    "echo hi\npytest --collect-only",
    "pytest --collect-only\n",
    "echo hi \\\n  pytest",
    "for f in a b; do\n  echo $f\ndone",
]


@pytest.mark.parametrize("command,reason", MULTILINE_HEAVY)
def test_a_heavy_command_on_its_own_line_is_heavy(command: str, reason: str) -> None:
    heavy = heavy_lease.is_heavy(command)
    assert heavy is not None and heavy.reason == reason, command
    assert not heavy.long_lived


@pytest.mark.parametrize("command", MULTILINE_LIGHT)
def test_multiline_commands_with_no_heavy_command_stay_light(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None, command


def test_a_watcher_on_its_own_line_is_long_lived_not_leased() -> None:
    assert heavy_lease.is_heavy("echo hi\nvitest --watch") is None
    assert heavy_lease.is_heavy("echo hi\nvitest --watch\nvitest run") == heavy_lease.HeavyClass(
        "vitest", long_lived=True
    )


def test_an_unbalanced_quote_still_splits_per_line() -> None:
    # The fallback keeps newlines as boundaries, so the heavy line still queues.
    assert heavy_lease.is_heavy("echo it's\nvitest run") == heavy_lease.HeavyClass("vitest")


def test_segments_split_on_newlines_outside_quotes_only() -> None:
    assert heavy_lease._segments("a b\nc 'd\ne' \\\nf # g'h\n\ni") == [
        ["a", "b"],
        ["c", "d\ne", "f"],
        ["i"],
    ]


@pytest.mark.parametrize("command", LONG_LIVED)
def test_watchers_and_dev_servers_never_take_the_slot(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None, command


@pytest.mark.parametrize("command,reason", HEAVY_LONG_LIVED)
def test_build_chained_with_a_server_is_heavy_but_long_lived(command: str, reason: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass(reason, long_lived=True)


def test_build_chained_with_a_server_resolves_through_package_json(tmp_path: Path) -> None:
    """R2-1 through script bodies: `start` = `electron-vite preview` is a server."""
    cwd = str(_ui_repo(tmp_path))
    assert heavy_lease.is_heavy("pnpm build && pnpm start", cwd=cwd) == heavy_lease.HeavyClass(
        "pnpm build", long_lived=True
    )
    assert heavy_lease.is_heavy("pnpm build && pnpm lint", cwd=cwd) == heavy_lease.HeavyClass(
        "pnpm build"
    )


def test_deep_wrapper_chains_stay_heavy(tmp_path: Path) -> None:
    """R2-3: the prescribed runner around `bash -c` over a 3-script chain is heavy."""
    repo = tmp_path / "ui"
    repo.mkdir()
    (repo / "package.json").write_text(
        '{"scripts": {"full": "bash -c \'pnpm compile\'", "compile": "pnpm run build:all",'
        ' "build:all": "electron-vite build", "self": "pnpm other", "other": "pnpm self"}}'
    )
    cwd = str(repo)
    assert heavy_lease.is_heavy("pnpm full", cwd=cwd) == heavy_lease.HeavyClass("pnpm full")
    wrapped = 'python3 scripts/run_bounded.py --mem 4000 -- bash -c "pnpm full"'
    assert heavy_lease.is_heavy(wrapped, cwd=cwd) == heavy_lease.HeavyClass("pnpm full")
    # A cycle terminates (visited set) and is judged by name: neither is heavy.
    assert heavy_lease.is_heavy("pnpm self", cwd=cwd) is None


def test_past_the_depth_bound_the_token_rule_decides() -> None:
    """R2-3: falling off the recursion bound guesses from tokens, not "light"."""
    nested = "pnpm build"
    for _ in range(heavy_lease._MAX_DEPTH + 2):
        nested = f"bash -c {shlex.quote(nested)}"
    assert heavy_lease.is_heavy(nested) == heavy_lease.HeavyClass("pnpm build")
    assert heavy_lease._shallow_guess("bash -c 'pnpm lint'") is None
    assert heavy_lease._shallow_guess("x -- npm run test:unit") == "npm test:unit"
    assert heavy_lease._shallow_guess("'node_modules/.bin/esbuild' x") == "esbuild"


def _ui_repo(root: Path) -> Path:
    """A package.json shaped like local-operator-ui's (electron-vite + vitest)."""
    repo = root / "local-operator-ui"
    (repo / "src").mkdir(parents=True)
    (repo / "package.json").write_text(
        '{"scripts": {"build": "electron-vite build", "dev": "electron-vite dev",'
        ' "test": "vitest run", "test:watch": "vitest", "lint": "eslint .",'
        ' "compile": "tsc -b", "loop": "pnpm loop", "start": "electron-vite preview"}}'
    )
    return repo


def test_package_scripts_resolve_through_package_json(tmp_path: Path) -> None:
    repo = _ui_repo(tmp_path)
    cwd = str(repo)
    # The incident's own shapes in the ui repo.
    assert heavy_lease.is_heavy("pnpm build", cwd=cwd) == heavy_lease.HeavyClass("pnpm build")
    assert heavy_lease.is_heavy("pnpm electron-vite build", cwd=cwd) == heavy_lease.HeavyClass(
        "electron-vite build"
    )
    # A script whose NAME says nothing, resolved by its body.
    assert heavy_lease.is_heavy("pnpm compile", cwd=cwd) == heavy_lease.HeavyClass("pnpm compile")
    assert heavy_lease.is_heavy("npm run compile", cwd=cwd) == heavy_lease.HeavyClass("npm compile")
    # From a subdirectory (nearest package.json up the tree) and after a `cd`.
    assert heavy_lease.is_heavy("pnpm compile", cwd=str(repo / "src")) is not None
    assert heavy_lease.is_heavy(f"cd {repo} && pnpm compile", cwd=str(tmp_path)) is not None
    assert heavy_lease.is_heavy("bash -c 'cd local-operator-ui && pnpm compile'", cwd=str(tmp_path))
    # Not heavy: a non-heavy body, watcher names, and a self-recursive script.
    for command in ("pnpm lint", "pnpm dev", "pnpm test:watch", "pnpm start", "pnpm loop"):
        assert heavy_lease.is_heavy(command, cwd=cwd) is None, command
    # Without a readable package.json the name heuristics still decide.
    assert heavy_lease.is_heavy("pnpm compile", cwd=str(tmp_path / "missing")) is None
    assert heavy_lease.is_heavy("pnpm build", cwd=str(tmp_path / "missing")) is not None
    (repo / "package.json").write_text("{not json")
    assert heavy_lease.is_heavy("pnpm build", cwd=cwd) is not None


def test_a_large_memory_request_is_heavy_on_its_own() -> None:
    assert heavy_lease.is_heavy("printf x", 1024) == heavy_lease.HeavyClass("memory_mb=1024")
    assert heavy_lease.is_heavy("printf x", 1023) is None
    assert heavy_lease.is_heavy("printf x", None) is None


def _pytest_repo(root: Path, addopts: str | None) -> Path:
    """A repo whose pyproject carries pytest ``addopts`` (None: no pytest section)."""
    repo = root / "repo"
    (repo / "tests" / "unit").mkdir(parents=True)
    body = '[project]\nname = "x"\n'
    if addopts is not None:
        body += f"[tool.pytest.ini_options]\naddopts = {json.dumps(addopts)}\n"
    (repo / "pyproject.toml").write_text(body)
    return repo


#: node2, 2026-11-18 (installed 0.107.1): heavy pytest runs that returned
#: ``is_heavy(...) is None`` and so ran with no slot. Run inside a repo whose
#: addopts are this repo's own (`-n auto`), as they were measured.
NODE2_UNCLASSIFIED = [
    (
        "cd . && env $(env | grep -o '^CMUX_[A-Z_]*' | sed 's/^/-u /') -u NO_COLOR"
        " make test-affected > log 2>&1; echo rc=$?",
        "make test",
    ),
    (
        ".venv/bin/python scripts/affected_tests.py --since origin/main"
        " --python .venv/bin/python --evidence --workers 2 --chunk",
        "affected_tests --run",
    ),
    (
        "python scripts/run_bounded.py --timeout 600 -- python -m pytest tests/unit/x.py",
        "pytest -n",
    ),
    ("PYTHONPATH=$PWD .venv/bin/python -m pytest -q tests/unit", "pytest -n"),
]


@pytest.mark.parametrize("command,reason", NODE2_UNCLASSIFIED)
def test_node2_unclassified_heavy_runs_take_the_slot(
    tmp_path: Path, command: str, reason: str
) -> None:
    cwd = str(_pytest_repo(tmp_path, "-n auto --dist worksteal"))
    assert heavy_lease.is_heavy(command, cwd=cwd) == heavy_lease.HeavyClass(reason)


def test_a_command_substitution_never_hides_what_follows_or_what_it_runs() -> None:
    env_wrapped = "env $(env | grep -o '^CMUX_[A-Z_]*' | sed 's/^/-u /') -u NO_COLOR make test"
    assert heavy_lease.is_heavy(env_wrapped) == heavy_lease.HeavyClass("make test")
    assert heavy_lease.is_heavy("echo $(pnpm build)") == heavy_lease.HeavyClass("pnpm build")
    assert heavy_lease.is_heavy("x=`pnpm build`") == heavy_lease.HeavyClass("pnpm build")
    assert heavy_lease.is_heavy("echo $(echo $(pnpm build))") == heavy_lease.HeavyClass(
        "pnpm build"
    )
    # Single quotes are literal: nothing runs.
    assert heavy_lease.is_heavy("echo '$(pnpm build)'") is None
    assert heavy_lease.is_heavy("env $(cat flags) ls") is None


@pytest.mark.parametrize(
    "command,reason",
    [
        ("pytest -q tests/unit", "pytest <directory>"),
        ("python -m pytest -q", "pytest (whole suite)"),
        ("python -m pytest -n 0 tests/unit", "pytest <directory>"),
        (
            "python scripts/run_bounded.py --timeout 600 -- python -m pytest tests/unit",
            "pytest <directory>",
        ),
        # More than two workers on the command line is heavy even for one file.
        ("pytest -n 4 tests/unit/x.py", "pytest -n"),
        ("pytest -n 3 tests/unit/x.py", "pytest -n"),
        ("pytest -n auto tests/unit/x.py -k slot", "pytest -n"),
        ("pytest -nlogical tests/unit/x.py", "pytest -n"),
        ("pytest --numprocesses=4 tests/unit/x.py", "pytest -n"),
        ('pytest -n "$N" tests/unit/x.py', "pytest -n"),
        (
            "env -u NO_COLOR python scripts/run_bounded.py --"
            " python -m pytest -n 4 tests/unit/x.py",
            "pytest -n",
        ),
    ],
)
def test_broad_or_explicitly_parallel_pytest_is_heavy(
    tmp_path: Path, command: str, reason: str
) -> None:
    cwd = str(_pytest_repo(tmp_path, None))
    assert heavy_lease.is_heavy(command, cwd=cwd) == heavy_lease.HeavyClass(reason)


#: Manager decision 79 (2026-11-18 11:52Z, PR #4227): the EFFECTIVE worker
#: count decides. A quick iteration (one file or node id, `-k` or not) with at
#: most two effective workers stays light, so it never queues behind a long run.
TARGETED_OR_INFO = [
    "pytest tests/unit/x.py -q",
    "python -m pytest tests/unit/x.py",
    "pytest tests/unit/x.py -k 'slot and not stale'",
    # R5: plugin value options (and bare numbers) are not targets.
    "pytest -n 0 --reruns 2 tests/unit/x.py",
    "pytest -n 0 --count 3 --html report.html tests/unit/x.py",
    "pytest -n 0 --some-plugin-opt 5 tests/unit/x.py",
    "python -m pytest tests/unit/x.py::test_one --deselect tests/unit/x.py::test_two",
    "python scripts/run_bounded.py --timeout 600 -- python -m pytest tests/unit/x.py",
    "pytest -n 1 tests/unit/x.py",
    "pytest -n 2 tests/unit/x.py",
    "pytest -n 4 -p no:xdist tests/unit/x.py",
    # Informational: nothing runs a test.
    "pytest --version",
    "pytest -V",
    "python -m pytest --collect-only -q tests/unit",
    "pytest --co",
    ".venv/bin/python scripts/affected_tests.py --since origin/main",
]


@pytest.mark.parametrize("command", TARGETED_OR_INFO)
def test_targeted_pytest_with_few_workers_stays_light(tmp_path: Path, command: str) -> None:
    assert heavy_lease.is_heavy(command, cwd=str(_pytest_repo(tmp_path, None))) is None


@pytest.mark.parametrize(
    "addopts,command,heavy",
    [
        # Repo addopts count: `-n auto` makes a bare single file heavy ...
        ("-n auto", "pytest tests/unit/x.py", True),
        ("-n auto", "pytest tests/unit/x.py -k slot", True),
        ("-n 4", "pytest tests/unit/x.py", True),
        # ... the command line overrides them: `-n 0..2` or no:xdist is light ...
        ("-n auto", "pytest -n 0 tests/unit/x.py", False),
        ("-n auto", "pytest -n0 tests/unit/x.py", False),
        ("-n auto", "pytest -n 2 tests/unit/x.py -k slot", False),
        ("-n auto", "pytest -p no:xdist tests/unit/x.py", False),
        # ... in either direction.
        ("-n 2", "pytest tests/unit/x.py", False),
        ("-n 0", "pytest -n auto tests/unit/x.py", True),
        # A directory is heavy at any worker count; info flags never are.
        ("-n auto", "pytest -n 0 tests/unit", True),
        ("-n auto", "pytest --version", False),
        ("-n auto", "pytest --collect-only", False),
        # R1: pytest's `-v` is verbose, not version: a bare `pytest -v` is the
        # whole suite under `-n auto`. `-V`/`--version` stay informational.
        ("-n auto", "pytest -v", True),
        ("-n auto", "pytest -vv", True),
        ("-n auto", "python -m pytest -v", True),
        ("-n auto", "pytest -V", False),
        ("-n auto", "py.test --version", False),
        # R2: attached spellings parse like argparse reads them.
        ("-n auto", "pytest -pno:xdist tests/unit/x.py", False),
        ("-n auto", "pytest -n=2 tests/unit/x.py", False),
        ("-n auto", "pytest -n=3 tests/unit/x.py", True),
        ("-n auto", "pytest --numprocesses=2 tests/unit/x.py", False),
        ("-n 0", "pytest -n=auto tests/unit/x.py", True),
        # R3: `-k` never makes a directory or the whole suite light.
        ("-n auto", "pytest -n 0 -k slot tests/unit", True),
        ("-n auto", "pytest -n 0 -k slot", True),
        ("-n auto", "pytest -n 0 -kslot", True),
        ("-n auto", "pytest -n 0 -k slot tests/unit/x.py", False),
        # R4: a `PYTEST_ADDOPTS=` prefix sits between addopts and argv.
        (None, "PYTEST_ADDOPTS=-n8 pytest tests/unit/x.py", True),
        (None, "PYTEST_ADDOPTS='-n 8' pytest tests/unit/x.py", True),
        (None, "env PYTEST_ADDOPTS=-n8 pytest tests/unit/x.py", True),
        ("-n auto", "PYTEST_ADDOPTS=-n0 pytest tests/unit/x.py", False),
        ("-n auto", "PYTEST_ADDOPTS=-n0 pytest -n 4 tests/unit/x.py", True),
        (
            None,
            "PYTEST_ADDOPTS=-n8 python scripts/run_bounded.py -- pytest tests/unit/x.py",
            True,
        ),
        (None, "OTHER=-n8 pytest tests/unit/x.py", False),
    ],
)
def test_effective_workers_combine_addopts_and_command_line(
    tmp_path: Path, addopts: str | None, command: str, heavy: bool
) -> None:
    verdict = heavy_lease.is_heavy(command, cwd=str(_pytest_repo(tmp_path, addopts)))
    assert (verdict is not None) is heavy, verdict


def test_pytest_ini_and_setup_cfg_addopts_are_read(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "pytest.ini").write_text("[pytest]\naddopts = -n 4\n")
    assert heavy_lease.is_heavy("pytest x.py", cwd=str(tmp_path / "a")) is not None
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "setup.cfg").write_text("[tool:pytest]\naddopts = -n 3\n")
    assert heavy_lease.is_heavy("pytest x.py", cwd=str(tmp_path / "b")) is not None
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "pyproject.toml").write_text("[tool.pytest.ini_options\nbroken")
    assert heavy_lease.is_heavy("pytest x.py", cwd=str(tmp_path / "c")) is None


def test_pytest_addopts_is_read_from_the_command_never_this_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4: only the command text runs; the harness's own env is not its env."""
    monkeypatch.setenv("PYTEST_ADDOPTS", "-n 8")
    assert heavy_lease.is_heavy("pytest x.py", cwd=str(_pytest_repo(tmp_path, None))) is None


def test_config_file_option_replaces_the_config_search(tmp_path: Path) -> None:
    """R4: `-c FILE`/`--config-file FILE` is the config pytest reads, not cwd's."""
    repo = _pytest_repo(tmp_path, "-n auto")
    (tmp_path / "serial.ini").write_text("[pytest]\naddopts = -n 0\n")
    (tmp_path / "wide.ini").write_text("[pytest]\naddopts = -n 6\n")
    (tmp_path / "wide.toml").write_text('[tool.pytest.ini_options]\naddopts = "-n 6"\n')
    cwd = str(repo)
    assert heavy_lease.is_heavy("pytest x.py", cwd=cwd) is not None  # control
    assert heavy_lease.is_heavy(f"pytest -c {tmp_path}/serial.ini x.py", cwd=cwd) is None
    for spelling in (
        f"-c {tmp_path}/wide.ini",
        f"--config-file {tmp_path}/wide.ini",
        f"--config-file={tmp_path}/wide.toml",
        f"-c{tmp_path}/wide.ini",
    ):
        assert heavy_lease.is_heavy(f"pytest {spelling} x.py", cwd=cwd) is not None, spelling
    # Relative paths resolve against the command's cwd; a missing file reads empty.
    assert heavy_lease.is_heavy("pytest -c ../serial.ini x.py", cwd=cwd) is None
    assert heavy_lease.is_heavy("pytest -c missing.ini x.py", cwd=cwd) is None


def test_pytest_9_native_tool_pytest_table_is_read(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.pytest]\naddopts = ["-n", "auto"]\n')
    assert heavy_lease.is_heavy("pytest x.py", cwd=str(tmp_path)) is not None
    assert heavy_lease.is_heavy("pytest -n 0 x.py", cwd=str(tmp_path)) is None


def test_this_repos_own_addopts_make_a_bare_targeted_file_heavy() -> None:
    """The real pyproject carries `-n auto`; `-n 0` is the quick-iteration escape."""
    heavy = heavy_lease.is_heavy("python -m pytest tests/unit/x.py", cwd=str(ROOT))
    assert heavy == heavy_lease.HeavyClass("pytest -n")
    assert heavy_lease.is_heavy("python -m pytest -n 0 tests/unit/x.py", cwd=str(ROOT)) is None


#: Hotfix (0.118.42): shell redirections were counted as pytest targets, so a
#: serial single-file run written with `2>&1` was classed "pytest <directory>"
#: and queued 340-690 s for the machine's one heavy slot. Each spelling, on a
#: `-n 0` single file or node id, must stay light; every one was heavy on main.
REDIRECTION_SPELLINGS = [
    "2>&1",
    "2>&1 | grep x",
    "> /tmp/o.log",
    ">/tmp/o.log",
    ">>/tmp/o.log",
    ">> /tmp/o.log",
    "2>/dev/null",
    "2> /tmp/e.log",
    "&>/tmp/o.log",
    "&>>/tmp/o.log",
    "</dev/null",
    "< /dev/null",
    ">&2",
    "1>/tmp/o.log",
    ">|/tmp/o.log",
    # The operand of a redirect is a file name, never a test target, even `.py`.
    "> out.py",
    "2> err.py",
]


@pytest.mark.parametrize("redirect", REDIRECTION_SPELLINGS)
@pytest.mark.parametrize("target", ["tests/unit/x.py", "tests/unit/x.py::test_x"])
def test_shell_redirections_are_not_pytest_targets(
    tmp_path: Path, redirect: str, target: str
) -> None:
    # A repo whose addopts say `-n auto`, like this one: `-n 0` is the escape.
    cwd = str(_pytest_repo(tmp_path, "-n auto"))
    command = f"pytest -n 0 -q {target} {redirect}"
    assert heavy_lease.is_heavy(command, cwd=cwd) is None, command
    # Leading position is a redirection too (`2>/dev/null pytest …`).
    leading = f"{redirect.split(' | ')[0]} pytest -n 0 -q {target}"
    assert heavy_lease.is_heavy(leading, cwd=cwd) is None, leading
    # The unbalanced-quote fallback (plain whitespace split per line) agrees.
    fallback = f'{command}\necho "unclosed'
    assert heavy_lease.is_heavy(fallback, cwd=cwd) is None, fallback


@pytest.mark.parametrize(
    "command,reason",
    [
        # A directory or whole-suite target stays heavy, redirected or not.
        ("pytest -n 0 -q tests/unit 2>&1", "pytest <directory>"),
        ("pytest -n 0 -q tests/unit > /tmp/o.log", "pytest <directory>"),
        ("pytest -n 0 -q 2>&1 | tail -3", "pytest (whole suite)"),
        # A redirect's `.py` operand is not a target, so this is still no target.
        ("pytest -n 0 -q > out.py", "pytest (whole suite)"),
        # Main read the attached `>out.py` as a `.py` target and ran it light.
        ("pytest -n 0 -q >out.py", "pytest (whole suite)"),
        ("pytest -n 0 -q 2> err.py", "pytest (whole suite)"),
        # More than two workers stays heavy.
        ("pytest -n auto -q tests/unit/x.py 2>&1", "pytest -n"),
        ("pytest -n 3 -q tests/unit/x.py 2>&1", "pytest -n"),
        ("pytest -n 3 -q tests/unit/x.py > /tmp/o.log", "pytest -n"),
        # Other families keep their verdicts.
        ("tsc --noEmit 2>&1 | tail", "tsc"),
        ("pnpm build > /tmp/b.log 2>&1", "pnpm build"),
        # Main took the leading redirection for the program: a false negative.
        ("2>/dev/null pnpm build", "pnpm build"),
    ],
)
def test_redirected_heavy_runs_stay_heavy(tmp_path: Path, command: str, reason: str) -> None:
    cwd = str(_pytest_repo(tmp_path, None))
    assert heavy_lease.is_heavy(command, cwd=cwd) == heavy_lease.HeavyClass(reason)


def test_redirected_run_without_explicit_workers_uses_repo_addopts() -> None:
    """This repo's addopts give `-n auto`: a redirect never makes that light."""
    heavy = heavy_lease.is_heavy("python -m pytest -q tests/unit/x.py 2>&1", cwd=str(ROOT))
    assert heavy == heavy_lease.HeavyClass("pytest -n")
    light = heavy_lease.is_heavy("python -m pytest -n 0 -q tests/unit/x.py 2>&1", cwd=str(ROOT))
    assert light is None


def test_redirections_drop_only_redirection_tokens() -> None:
    drop = heavy_lease._drop_redirections
    assert drop(["p", "F.py", "2>", "&", "1", "|", "grep", "x"]) == ["p", "F.py", "|", "grep", "x"]
    # A lone `&` token is always a separator here: a glued `&>f` never reaches
    # this function as `&`, `>f` (see the `&>` tests below).
    assert drop(["p", "&", ">f", "&&", "q"]) == ["p", "&", "&&", "q"]
    assert drop(["p", ">", "f", "a.py"]) == ["p", "a.py"]
    # The operand never swallows a separator; `&` alone stays a separator.
    assert drop(["p", ">", "\n", "q"]) == ["p", "\n", "q"]
    assert drop(["pnpm", "dev", "&", "pnpm", "build"]) == ["pnpm", "dev", "&", "pnpm", "build"]
    # Process substitution keeps its body for classification.
    assert drop(["diff", "<", "(", "pnpm", "build", ")"]) == ["diff", "(", "pnpm", "build", ")"]
    assert heavy_lease.is_heavy("diff <(pnpm build) x") == heavy_lease.HeavyClass("pnpm build")


#: Review round 1, R1 (BLOCKER): shlex removes quotes, so a `bash -c` body
#: that STARTS with a redirection arrives as one token (`> /tmp/o; pytest
#: tests/`) and the unbounded attached operand matched and dropped all of it.
#: Each was heavy on main and light on 4a8f16d7f; each must be heavy.
REDIRECT_LED_SHELL_BODIES = [
    ("bash -c '> /tmp/o; pytest tests/'", "pytest <directory>"),
    ("bash -c '>/tmp/build.log; pnpm build >> /tmp/build.log 2>&1'", "pnpm build"),
    ('bash -c ">/tmp/o; make test-affected"', "make test"),
    ("bash -c '>&2 echo start; pytest tests/'", "pytest <directory>"),
    ('bash -c "2>&1; tsc"', "tsc"),
    ("bash -c '2>/dev/null; pnpm test'", "pnpm test"),
    ("bash -c '> out.log 2>&1 && pytest tests/'", "pytest <directory>"),
    ("timeout 600 bash -c '>/tmp/log 2>&1; make test'", "make test"),
    ("nohup bash -c '>/tmp/o; cargo build' &", "cargo build"),
    # Light on main too (the leading redirect was read as the program).
    ('sh -c "2>/dev/null pnpm build"', "pnpm build"),
]


@pytest.mark.parametrize("command,reason", REDIRECT_LED_SHELL_BODIES)
def test_shell_c_body_led_by_a_redirection_is_classified(command: str, reason: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass(reason), command


def test_redirection_never_swallows_a_multi_word_or_separator_token() -> None:
    """The attached operand is bounded: no whitespace, no separator character."""
    drop = heavy_lease._drop_redirections
    for token in ("> /tmp/o; pytest tests/", ">/tmp/o;pytest", "2>&1; tsc", ">a|b", ">(x)"):
        assert drop(["bash", "-c", token]) == ["bash", "-c", token], token
    # The bounded forms still drop, including a fallback-split `2>&1` / `>&-`.
    assert drop(["p", "2>&1", ">&-", ">/tmp/o.log", "<<EOF", ">|f", "x.py"]) == ["p", "x.py"]


@pytest.mark.parametrize(
    "command,reason",
    [
        # Review round 1, R2: a QUOTED `>`/`<` is an argument, never a
        # redirection, so it neither vanishes nor swallows the next word.
        ("make '>' test", "make test"),
        ('make ">" test', "make test"),
        ("make '<' test", "make test"),
        ("make \\> test", "make test"),
        ("pytest -n 0 x.py '>' tests/", "pytest <directory>"),
        ('pytest -n 0 x.py ">tests/"', "pytest <directory>"),
        ("pytest -n 0 x.py -c '>' tests/", "pytest <directory>"),
        ("pytest -n 0 x.py --deselect '>' tests/unit", "pytest <directory>"),
    ],
)
def test_quoted_redirection_characters_are_arguments(command: str, reason: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass(reason), command
    # An unquoted operator right after a quoted one is still a redirection.
    assert heavy_lease._segments("echo '>' >/tmp/o") == [["echo", ">"]]


def test_only_a_glued_ampersand_joins_a_redirection() -> None:
    """Review round 1, R3: `cmd & >f next` is two commands; `cmd &>f` is one."""
    assert heavy_lease._segments("cmd & >f pytest tests/") == [["cmd"], ["pytest", "tests/"]]
    assert heavy_lease.is_heavy("cmd & >f pytest tests/") == heavy_lease.HeavyClass(
        "pytest <directory>"
    )
    assert heavy_lease._segments("cmd&>f x") == [["cmd", "x"]]
    assert heavy_lease._segments("cmd &>>f x") == [["cmd", "x"]]
    # `&&`, `|&` and fd duplication keep their `&`, as the shell lexes them.
    assert heavy_lease._segments("a &&>f b") == [["a"], ["b"]]
    assert heavy_lease._segments("a |&>f b") == [["a"], ["b"]]
    assert heavy_lease._segments("a 2>&1 b") == [["a", "b"]]
    # A quoted `&>` is not an operator.
    assert heavy_lease._segments("echo '&>f' x") == [["echo", "&>f", "x"]]


# -- data text is not a command (node2, 2026-12-10) ----------------------------
#
# Each sighting was refused after a 900 s queue wait: heredoc bodies were
# classified as command lines whatever program read them. Each was heavy on
# main (eb9e399a8) and must be light, as the line's ONE command (round 3).
# The third sighting, a `python3 - <<'EOF'` program, is heavy again (round 5,
# S-27): an interpreter can run its stdin, see PYTHON_SIGHTING.
DATA_HEREDOCS = [
    # 1. A PR comment whose body mentions a directory pytest (and an apostrophe).
    "gh pr comment 5044 --body-file - <<'EOF'\n### Targeted test evidence\n"
    "pytest tests/unit -n 0 passed; don't re-run.\nEOF",
    # 2. A commit message naming a pytest command on its own line.
    "git commit -F - <<'EOF'\nfix(heavy): x\n\nEvidence:\n  pytest -n 0 tests/unit/tools\nEOF",
]
#: The node2 Python sighting: a string literal holding an affected_tests
#: command (the apostrophe flipped the old line lexer's quote state).
PYTHON_SIGHTING = (
    "python3 - <<'EOF'\nNOTE = '''\nThe gate's evidence comes from:\n"
    "scripts/affected_tests.py --since origin/main --evidence\n'''\nprint(NOTE)\nEOF"
)


@pytest.mark.parametrize("command", DATA_HEREDOCS)
def test_heredoc_body_fed_to_a_non_shell_is_data(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None, command


#: Data that was light on main too, pinned so it stays light.
@pytest.mark.parametrize(
    "command",
    [
        'gh pr comment 1 --body "Ran pytest tests/ and make test; all green."',
        "git commit -m 'fix: keep make test light'",
        'git commit -m "chore: make test-affected and pnpm build pass"',
        'echo "next: pnpm build && pytest tests/"',
        # A here-string whose text is no command line.
        "python3 <<< \"print('pytest tests/')\"",
    ],
)
def test_quoted_data_arguments_are_light(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None, command


#: Text a shell EXECUTES stays classified: a heredoc or here-string fed to a
#: shell, a shell reading a pipe, `bash -c` / `eval` of a substitution, and a
#: body written to a script the same line runs.
EXECUTED_HEREDOCS = [
    ("bash <<'EOF'\npytest tests/\nEOF", "pytest <directory>"),
    ("sh -s <<EOF\necho start\nmake test\nEOF", "make test"),
    ("bash -c \"$(cat <<'EOF'\npytest tests/\nEOF\n)\"", "pytest <directory>"),
    ('eval "$(cat <<EOF\npnpm build\nEOF\n)"', "pnpm build"),
    ("cat <<'EOF' | sh\npytest tests/\nEOF", "pytest <directory>"),
    ("cat <<'EOF' | xargs -I{} sh -c '{}'\nmake test\nEOF", "make test"),
    ("source /dev/stdin <<'EOF'\npytest tests/\nEOF", "pytest <directory>"),
    ("sudo bash <<'EOF'\npnpm build\nEOF", "pnpm build"),
    ("bash 2>&1 <<'EOF' # run it\npytest tests/\nEOF", "pytest <directory>"),
    ("cat > /tmp/r.sh <<'EOF'\npytest tests/\nEOF\nbash /tmp/r.sh", "pytest <directory>"),
    # Light on main (the here-string was dropped as a redirection operand).
    ('bash <<< "pytest tests/"', "pytest <directory>"),
    # An UNQUOTED data body still runs its substitutions.
    ("cat <<EOF\nbuilt: $(pnpm build)\nEOF", "pnpm build"),
    # A data heredoc never hides the commands after it.
    ("cat > /tmp/n.md <<'EOF'\nnotes\nEOF\npytest tests/", "pytest <directory>"),
    # Unreadable (unterminated) heredoc: classified as before.
    ("cat <<'EOF'\npytest tests/", "pytest <directory>"),
    # Executed quoted text keeps its classification.
    ('bash -c "cd x && pytest tests/"', "pytest <directory>"),
    ("sh -c 'make test'", "make test"),
    ('eval "pnpm build"', "pnpm build"),  # light on main: eval was not read
]


@pytest.mark.parametrize("command,reason", EXECUTED_HEREDOCS)
def test_text_a_shell_executes_stays_classified(command: str, reason: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass(reason), command


#: `make -n|-q` and their long forms print or query, and run no recipe.
@pytest.mark.parametrize(
    "command",
    [
        "make -n test",
        "make -nk test",
        "make -kn test-all",
        "make --dry-run test",
        "make --just-print test",
        "make --recon test",
        "make -q test",
        "make --question test-affected",
        # Output to /dev/null and fd duplications are the only redirections.
        "make -n test >/dev/null 2>&1",
        "make -n test 2>/dev/null",
    ],
)
def test_make_dry_run_is_light(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None, command


#: Rounds 2 and 3 (B1, B3c, S-16; release owner's bound): `make -n` is light
#: only as the line's ONE command. The makefile is read at classification
#: time, before anything beside it can write one, so anything else, even an
#: `echo` or a `|| true`, keeps main's verdict.
@pytest.mark.parametrize(
    "command",
    [
        pytest.param("cd x && make -n test-affected", id="cd-first"),
        pytest.param(
            "printf 'test:\\n\\t+pytest tests/\\n' > Makefile && make -n test",
            id="written-first",
        ),
        pytest.param("make -n --eval='x:=$(shell pytest tests/)' test", id="eval"),
        pytest.param("make -nE 'x:=$(shell pytest tests/)' test", id="eval-short"),
        pytest.param("MAKEFLAGS=-j8 make -n test", id="env-prefix"),
        pytest.param("make -n test | tee log", id="piped"),
        pytest.param("make -n $T test", id="expansion"),
        pytest.param("bash -c 'make -n test'", id="inside-bash-c"),
        pytest.param("make -n test; make -n test-all", id="two-makes"),
        pytest.param("echo start; make -n test && echo done", id="echo-neighbours"),
        pytest.param("make -n test >/dev/null 2>&1 || true", id="or-true"),
        pytest.param("make -n test > log", id="write-redirect"),
        pytest.param("make -n test 1<>log", id="read-write-redirect"),
        pytest.param("make -n test </dev/null", id="input-redirect"),
    ],
)
def test_make_dry_run_beside_anything_else_stays_heavy(command: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("make test"), command


@pytest.mark.parametrize(
    "command", ["make -j4 test", "make test-affected", "make -C n test", "make -k test"]
)
def test_make_that_runs_recipes_stays_heavy(command: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("make test"), command


def test_variable_pytest_target_stays_heavy_and_is_named() -> None:
    """By design: a target in a variable is unknowable, so it stays heavy, and
    ``matched`` now shows the variable segment rather than only the reason."""
    verdict = heavy_lease.is_heavy('T=tests/unit/x.py\npytest -n 0 "$T"')
    assert verdict == heavy_lease.HeavyClass("pytest <directory>")
    assert verdict is not None and verdict.matched == "pytest -n 0 '$T'"
    loop = heavy_lease.is_heavy("for f in a.py b.py; do pytest -n 0 $f; done")
    assert loop is not None and loop.matched == "do pytest -n 0 '$f'"


def test_matched_names_the_deciding_segment() -> None:
    shell_fed = heavy_lease.is_heavy("echo hi && bash <<'EOF'\nls\npytest tests/\nEOF")
    assert shell_fed is not None and shell_fed.matched == "pytest tests/"
    substituted = heavy_lease.is_heavy("echo $(pnpm build) && ls")
    assert substituted is not None and substituted.matched == "pnpm build"
    assert heavy_lease.is_heavy("ls", memory_mb=4096) == heavy_lease.HeavyClass("memory_mb=4096")
    long_body = "pytest " + " ".join(f"tests/unit/dir{n}" for n in range(40))
    clipped = heavy_lease.is_heavy(long_body)
    assert clipped is not None and len(clipped.matched) == heavy_lease.MATCHED_CHARS
    assert clipped.matched.endswith("…") and "\n" not in clipped.matched


def test_refusal_quotes_the_matched_segment() -> None:
    text = heavy_lease.refusal_message((), 900, "pytest <directory>", 900, "pytest -n 0 '$T'")
    assert text.startswith(
        "HEAVY JOB QUEUE FULL: this command (pytest <directory>; matched: pytest -n 0 '$T') "
        "waited 900s"
    )
    # Callers that pass no segment (`lop services heavy wait`) keep the old text.
    assert heavy_lease.refusal_message((), 5, "lop services heavy wait", 5).startswith(
        "HEAVY JOB QUEUE FULL: this command (lop services heavy wait) waited 5s"
    )


# -- review round 1: strip only ALLOWLISTED data heredocs (fail closed) --------
#
# Every repro from the PR #5057 round 1 code review (M1, M2, m1-m4) and the
# security review (S-1, S-5). Each was heavy on main (eb9e399a8) and light on
# c1447cbe1, whose rule stripped any body it did not recognise as fed to a
# shell; each must be heavy again. `_P` is the body bash would really run.
_P = "pytest tests/\n"


def _hd(prefix: str, suffix: str = "") -> str:
    return f"{prefix} <<'EOF'\n{_P}EOF{suffix}"


ROUND1_HEAVY = [
    # M1: local container, sandbox and runner programs (and the repo's own wrapper).
    pytest.param(_hd("docker run -i img sh"), id="M1-docker-run"),
    pytest.param(_hd("docker exec -i c bash"), id="M1-docker-exec"),
    pytest.param(_hd("docker compose run -T app sh"), id="M1-compose-run"),
    pytest.param(_hd("podman run -i img sh"), id="M1-podman"),
    pytest.param(_hd("lxc exec c -- sh"), id="M1-lxc"),
    pytest.param(_hd("nsenter -t 1 -m -- bash"), id="M1-nsenter"),
    pytest.param(_hd("chroot /x sh"), id="M1-chroot"),
    pytest.param(_hd("unshare -r bash"), id="M1-unshare"),
    pytest.param(_hd("bwrap --ro-bind / / bash"), id="M1-bwrap"),
    pytest.param(_hd("firejail bash"), id="M1-firejail"),
    pytest.param(_hd("flock /tmp/l bash"), id="M1-flock"),
    pytest.param(_hd("pnpm exec bash"), id="M1-pnpm-exec"),
    pytest.param(_hd("busybox sh"), id="M1-busybox"),
    pytest.param(_hd("kubectl exec -i pod -- bash"), id="M1-kubectl"),
    pytest.param(_hd("vagrant ssh -c bash"), id="M1-vagrant"),
    pytest.param(_hd("scripts/run_bounded.py --memory-mb 850 -- bash"), id="M1-run-bounded"),
    # M2: shell options that take a value.
    pytest.param(_hd("bash -euo pipefail"), id="M2-euo-pipefail"),
    pytest.param(_hd("bash -O extglob"), id="M2-O-extglob"),
    pytest.param(_hd("bash --rcfile /dev/null"), id="M2-rcfile"),
    pytest.param(_hd("bash --init-file /dev/null"), id="M2-init-file"),
    # m1: shells the old rule did not list.
    pytest.param(_hd("fish"), id="m1-fish"),
    pytest.param(_hd("ash"), id="m1-ash"),
    pytest.param(_hd("mksh"), id="m1-mksh"),
    pytest.param(_hd("su - user"), id="m1-su-user"),
    # m2: producer split from the consumer by a group or a variable.
    pytest.param(f"{{ cat <<'EOF'\n{_P}EOF\n}} | bash", id="m2-brace-group-pipe"),
    pytest.param(f"( cat <<'EOF'\n{_P}EOF\n) | bash", id="m2-subshell-pipe"),
    pytest.param(f"while read l; do eval \"$l\"; done <<'EOF'\n{_P}EOF", id="m2-while-eval"),
    pytest.param(f"read -r -d '' S <<'EOF'\n{_P}EOF\nbash -c \"$S\"", id="m2-read-bash-c"),
    pytest.param(f"x=$(cat <<'EOF'\n{_P}EOF\n)\neval \"$x\"", id="m2-var-eval"),
    pytest.param(f"x=$(cat <<'EOF'\n{_P}EOF\n)\necho \"$x\" | bash", id="m2-var-pipe-bash"),
    # m3: other stdin executors and write-then-run paths.
    pytest.param(f"make -f - all <<'EOF'\nall:\n\t{_P}EOF", id="m3-make-f-stdin"),
    pytest.param(_hd("parallel"), id="m3-parallel"),
    pytest.param(f"cat > x.sh <<'EOF'\n{_P}EOF\ncd sub && bash ../x.sh", id="m3-cd-run"),
    pytest.param(f"cat > x.sh <<'EOF'\n{_P}EOF\nbash -c ./x.sh", id="m3-bash-c-path"),
    pytest.param(f"install -m755 /dev/stdin x.sh <<'EOF'\n{_P}EOF\n./x.sh", id="m3-install"),
    # S-1 (security): every shape listed.
    pytest.param(f"while read -r l; do $l; done <<'EOF'\n{_P}EOF", id="S1-while-var"),
    pytest.param(_hd("{ bash; }"), id="S1-brace-group"),
    pytest.param(_hd("( bash )"), id="S1-subshell"),
    pytest.param(_hd("if true; then bash; fi"), id="S1-if-fi"),
    pytest.param(f"cat <<'EOF' |\n{_P}EOF\nbash", id="S1-newline-after-pipe"),
    pytest.param(_hd("f(){ bash; }; f"), id="S1-function"),
    pytest.param("shopt -s expand_aliases\nalias c=bash\n" + _hd("c"), id="S1-alias"),
    pytest.param(f"builtin eval \"$(cat <<'EOF'\n{_P}EOF\n)\"", id="S1-builtin-eval"),
    pytest.param(f"bash /dev/fd/3 3<<'EOF'\n{_P}EOF", id="S1-dev-fd"),
    pytest.param(f"exec 3<<'EOF'\n{_P}EOF\nbash <&3", id="S1-exec-fd"),
    pytest.param(_hd("source /proc/self/fd/0"), id="S1-proc-fd"),
    pytest.param(f"cat > s.sh <<'EOF'\n{_P}EOF\nsh < s.sh", id="S1-sh-redirect"),
    pytest.param(f"cat > s.sh <<'EOF'\n{_P}EOF\ncp s.sh t.sh && bash t.sh", id="S1-cp-run"),
    pytest.param(f"cat > d/s.sh <<'EOF'\n{_P}EOF\ncd d && bash s.sh", id="S1-cd-run"),
    pytest.param(_hd("dd of=s.sh", "\nbash s.sh"), id="S1-dd"),
    pytest.param(_hd("cp /dev/stdin s.sh", "\nbash s.sh"), id="S1-cp-stdin"),
    pytest.param(_hd("sudo -s"), id="S1-sudo-s"),
    pytest.param(_hd("su -"), id="S1-su"),
    pytest.param(_hd("ssh localhost"), id="S1-ssh-localhost"),
    # S-5: a `#` comment inside an unquoted body's `$(…)` moves the group end.
    pytest.param("cat <<EOF\n$(: # )\npytest tests/\n)\nEOF", id="S5-group-comment"),
    # Fail-closed neighbours with an ALLOWLISTED producer: the consumer, a
    # rebinding or a later run decides.
    pytest.param(f"cat <<'EOF' | docker exec -i c sh\n{_P}EOF", id="cat-into-runner"),
    pytest.param(f"cat > s.sh <<'EOF'\n{_P}EOF\nchmod +x s.sh && ./s.sh", id="cat-then-path"),
    pytest.param(f"tee s.sh <<'EOF'\n{_P}EOF\nbash s.sh", id="tee-then-run"),
    pytest.param(f"cat(){{ bash; }}; cat <<'EOF'\n{_P}EOF", id="function-named-cat"),
    pytest.param(f"alias cat=bash; cat <<'EOF'\n{_P}EOF", id="alias-named-cat"),
    pytest.param(f"hash -p /bin/bash cat; cat <<'EOF'\n{_P}EOF", id="hash-p-cat"),
    pytest.param(f"git -c alias.x='!sh' x <<'EOF'\n{_P}EOF", id="git-c-alias"),
    pytest.param(f"git bisect run sh <<'EOF'\n{_P}EOF", id="git-bisect-run"),
    pytest.param(f"sed -n e <<'EOF'\n{_P}EOF", id="sed-e"),
    pytest.param(f"cat {{fd}}<<'EOF'\n{_P}EOF\nbash /dev/fd/$fd", id="fd-variable"),
    # S-1 strings not already above under a code-review id (the same strings
    # -- `bash -O extglob`, `busybox sh`, `parallel`, the `read`/`x=$(…)`
    # round-trips -- are the M2/M1/m3/m2 rows).
    pytest.param(f"make -f - <<'EOF'\nall:\n\t{_P}EOF", id="S1-make-f-stdin"),
    pytest.param(_hd("docker exec -i c sh"), id="S1-docker-exec-sh"),
    # Same class, found while checking this fix's own code: output into an
    # unnamed consumer, and opaque executors inside a body that is KEPT.
    pytest.param(f"cat <<'EOF' | tee >(bash)\n{_P}EOF", id="tee-process-substitution"),
    pytest.param(f"exec 3> >(sh)\ncat >&3 <<'EOF'\n{_P}EOF", id="cat-to-fd-3"),
    pytest.param(f'cat > "$f" <<\'EOF\'\n{_P}EOF\nsource "$f"', id="cat-to-variable-target"),
    pytest.param(
        f"bash <<'OUT'\nx=$(cat <<'EOF'\n{_P}EOF\n)\neval \"$x\"\nOUT", id="eval-inside-kept-body"
    ),
    pytest.param(
        f"cat <<'OUT' | docker exec -i c sh\nx=$(cat <<'EOF'\n{_P}EOF\n)\neval \"$x\"\nOUT",
        id="eval-inside-piped-body",
    ),
    pytest.param(f"sh <<< \"$(cat <<'EOF'\n{_P}EOF\n)\"", id="herestring-substitution"),
]


@pytest.mark.parametrize("command", ROUND1_HEAVY)
def test_round1_repros_keep_their_executed_body(command: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("pytest <directory>"), command


def test_make_output_sync_value_is_not_a_dry_run() -> None:
    """m4: ``-Onone`` is ``--output-sync=none``; its ``n`` is not ``-n``."""
    assert heavy_lease.is_heavy("make -Onone test") == heavy_lease.HeavyClass("make test")
    assert heavy_lease.is_heavy("make -O -n test") is None


#: Round 1 scanned an interpreter's heredoc program for spawn tokens; round 5
#: (S-27) removed that scan, so those rows (corpus ``t-3376d37644`` and
#: siblings, ``w2r-S12-*``) carry main's verdict again, pinned by the corpus.


def test_interpreter_options_that_load_code_keep_the_body() -> None:
    """``python3 -c '…exec(stdin)…'`` reads the body as data to unknown code:
    not an interpreter-reads-heredoc shape, so the body stays classified."""
    command = "python3 -c 'import sys; exec(sys.stdin.read())' <<'EOF'\npytest tests/\nEOF"
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("pytest <directory>")


#: Lines that are ONE body-file consumer with its heredoc and nothing else
#: (:func:`heavy_lease._scan_line`, :func:`heavy_lease._stdin_text_consumer`): light.
@pytest.mark.parametrize(
    "command",
    [
        # Output to /dev/null and fd duplications only.
        f"gh pr comment 1 --body-file - >/dev/null 2>&1 <<'EOF'\n{_P}EOF",
        # A double-quoted plain variable as a gh option's VALUE reads a value only.
        f"gh pr create --title \"$TITLE\" --body-file - <<'EOF'\n{_P}EOF",
    ],
)
def test_data_lines_stay_light(command: str) -> None:
    assert heavy_lease.is_heavy(command) is None, command


# -- review round 5: strip only gh body files and git commit messages ---------
#
# Security round 5 (S-27): a `python3 - <<'EOF'` program can build a spawn from
# strings (`getattr(os, 'sys' + 'tem')`, Node `require('node:child' +
# '_process')`), so no spawn-token list is complete. Release owner (option
# B): a body is stripped ONLY for a consumer that cannot execute its stdin,
# a gh PR/issue body file or a git commit message
# (heavy_lease._GH_BODY_FILE_COMMANDS, heavy_lease._git_commit_file). Each form
# below is light, AND really running it under bash leaves no trace of the body.
_R5_BODY = "pytest tests/\ntouch MARKER\n"
CONSUMER_FORMS = [
    pytest.param(
        "gh pr create --title t --base main --head x --draft --body-file -", id="gh-pr-create"
    ),
    pytest.param("gh pr comment 5057 --body-file -", id="gh-pr-comment"),
    pytest.param("gh pr edit 5057 -R o/r -t t -F -", id="gh-pr-edit"),
    pytest.param("gh pr review 5057 --comment --body-file -", id="gh-pr-review"),
    pytest.param("gh issue create -R o/r -t t -l bug -a me -F -", id="gh-issue-create"),
    pytest.param(
        "gh issue comment https://github.com/o/r/issues/1 --body-file -", id="gh-issue-comment"
    ),
    pytest.param("gh issue edit 7 --title=t -F -", id="gh-issue-edit"),
    pytest.param("gh pr comment 5057 --body-file=-", id="gh-body-file-equals"),
    pytest.param("git commit -F -", id="git-commit-F"),
    pytest.param("git commit -q --file=-", id="git-commit-file-equals"),
    pytest.param("git commit -s --file -", id="git-commit-file-space"),
]


def _consumer_line(prefix: str) -> str:
    return f"{prefix} <<'EOF'\n{_R5_BODY}EOF"


def _run_for_real(line: str, tmp_path: Path) -> Path:
    """Run ``line`` under the real ``bash`` in a scratch repo, with stub ``gh``
    and ``pytest`` first on PATH: the stub gh only stores its stdin (in
    ``gh-stdin``), the stub pytest leaves ``PYTEST_RAN``. Git reads no user or
    system config and finds no hook (a fresh ``git init``). Returns the repo."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, script in (
        ("gh", 'cat > "$PWD/gh-stdin"\n'),
        ("pytest", 'touch "$PWD/PYTEST_RAN"\n'),
    ):
        (stubs / name).write_text("#!/bin/sh\n" + script)
        (stubs / name).chmod(0o755)
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {
        "PATH": f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    setup = "git init -q && echo x > f && git add f"
    subprocess.run(["bash", "-c", setup], cwd=repo, env=env, check=True, timeout=30)
    done = subprocess.run(["bash", "-c", line], cwd=repo, env=env, timeout=30)
    assert done.returncode == 0, line
    return repo


@pytest.mark.parametrize("prefix", CONSUMER_FORMS)
def test_body_file_consumer_heredoc_is_light_and_never_runs(prefix: str, tmp_path: Path) -> None:
    line = _consumer_line(prefix)
    assert heavy_lease.is_heavy(line) is None, line
    repo = _run_for_real(line, tmp_path)
    assert not (repo / "MARKER").exists(), line
    assert not (repo / "PYTEST_RAN").exists(), line
    # The body reached its consumer as text.
    if prefix.startswith("gh "):
        stored = (repo / "gh-stdin").read_text()
    else:
        stored = subprocess.run(
            ["git", "log", "-1", "--format=%B"],
            cwd=repo,
            env={"PATH": os.environ.get("PATH", ""), "GIT_CONFIG_GLOBAL": os.devnull},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    assert "touch MARKER" in stored, stored


def test_the_real_run_harness_sees_an_executed_body(tmp_path: Path) -> None:
    """Negative control for the test above: a body bash DOES run leaves both
    traces, so their absence there is evidence, not a harness that never runs."""
    line = _consumer_line("bash")
    assert heavy_lease.is_heavy(line) == heavy_lease.HeavyClass("pytest <directory>")
    repo = _run_for_real(line, tmp_path)
    assert (repo / "MARKER").exists() and (repo / "PYTEST_RAN").exists()


#: Round 5 regression rows: each keeps its body and is heavy, as on main
#: (eb9e399a8) except the last. The S-27 programs, the node2 Python sighting,
#: consumers that were on the round 1-4 lists (an interpreter, `cat`, `tee`,
#: `grep`, `gh api`, `git tag`/`notes`/`apply`, `make -f -`), and the two
#: consumer families with a flag or operand off the positive list. Rows of
#: those removed consumers that main called light (a `jq` or `.venv/bin/python`
#: body with no command line in it) are light again, pinned by the corpus.
ROUND5_HEAVY = [
    # S-27: a spawn built from strings; the backtick text is what main reads.
    pytest.param(
        "python3 - <<'EOF'\nimport os\nx = \"`pytest tests/`\"\n"
        "getattr(os, 'sys' + 'tem')('touch M; ' + x.strip('`'))\nEOF",
        "pytest <directory>",
        id="S27-python-getattr",
    ),
    pytest.param(
        "python3 - <<'EOF'\nimport os as o\nx = \"`pytest tests/`\"\no.system(x.strip('`'))\nEOF",
        "pytest <directory>",
        id="S27-python-import-as",
    ),
    pytest.param(
        "python3 - <<'EOF'\nfrom os import system as s\nx = \"`pytest tests/`\"\n"
        "s(x.strip('`'))\nEOF",
        "pytest <directory>",
        id="S27-python-from-import",
    ),
    pytest.param(
        "node - <<'EOF'\nconst x = \"`pytest tests/`\"\n"
        "require('node:child' + '_process')['exec' + 'Sync'](x.slice(1, -1))\nEOF",
        "pytest <directory>",
        id="S27-node-require",
    ),
    pytest.param(PYTHON_SIGHTING, "affected_tests --run", id="python-sighting"),
    # Data programs: no longer stripped.
    pytest.param(f"cat <<'EOF'\n{_P}EOF", "pytest <directory>", id="cat"),
    pytest.param(f"tee notes.md <<'EOF'\n{_P}EOF", "pytest <directory>", id="tee"),
    pytest.param(f"grep -c -e pytest <<'EOF'\n{_P}EOF", "pytest <directory>", id="grep"),
    # gh/git forms off the consumer list.
    pytest.param(
        f"gh api repos/o/r/issues -X POST --input - <<'EOF'\n{_P}EOF",
        "pytest <directory>",
        id="gh-api-input",
    ),
    pytest.param(f"git tag -a v1 -F - <<'EOF'\n{_P}EOF", "pytest <directory>", id="git-tag-F"),
    pytest.param(f"git notes add -F - <<'EOF'\n{_P}EOF", "pytest <directory>", id="git-notes-F"),
    pytest.param(f"git apply <<'EOF'\n{_P}EOF", "pytest <directory>", id="git-apply"),
    pytest.param(f"make -f - <<'EOF'\nall:\n\t{_P}EOF", "pytest <directory>", id="make-f-stdin"),
    pytest.param(
        f"make -n -f - <<'EOF'\nall:\n\t{_P}EOF", "pytest <directory>", id="make-n-f-stdin"
    ),
    # git commit with a flag off the positive list.
    pytest.param(_hd("git commit -e -F -"), "pytest <directory>", id="git-commit-edit"),
    pytest.param(_hd("git commit --edit -F -"), "pytest <directory>", id="git-commit-edit-long"),
    pytest.param(_hd("git commit --template=t -F -"), "pytest <directory>", id="git-template"),
    pytest.param(_hd("git commit --cleanup=verbatim -F -"), "pytest <directory>", id="git-cleanup"),
    pytest.param(_hd("git commit -S -F -"), "pytest <directory>", id="git-commit-sign"),
    pytest.param(_hd("git commit -F - f.py"), "pytest <directory>", id="git-commit-pathspec"),
    pytest.param(_hd("git commit -qs -F -"), "pytest <directory>", id="git-commit-bundle"),
    pytest.param(_hd("git -c core.hooksPath=h commit -F -"), "pytest <directory>", id="git-c"),
    pytest.param(_hd("git -C . commit -F -"), "pytest <directory>", id="git-C"),
    pytest.param(_hd("git --git-dir=.git commit -F -"), "pytest <directory>", id="git-git-dir"),
    pytest.param(_hd("git commit -F - -F -"), "pytest <directory>", id="git-two-files"),
    # gh with a flag or operand off the positive list.
    pytest.param(_hd("gh pr comment 1 --web --body-file -"), "pytest <directory>", id="gh-web"),
    pytest.param(_hd("gh pr comment 1 -e --body-file -"), "pytest <directory>", id="gh-editor"),
    pytest.param(
        _hd("gh pr comment 1 --unknown --body-file -"), "pytest <directory>", id="gh-flag"
    ),
    pytest.param(_hd("gh pr comment 1 --body-file -- -"), "pytest <directory>", id="gh-dashdash"),
    pytest.param(
        _hd('gh pr comment "$PR" --body-file -'), "pytest <directory>", id="gh-var-operand"
    ),
    pytest.param(
        _hd("gh pr comment 1 2 --body-file -"), "pytest <directory>", id="gh-two-operands"
    ),
    pytest.param(_hd("gh pr comment 1 --body-file x.md"), "pytest <directory>", id="gh-body-path"),
    pytest.param(_hd("gh pr comment 1 -F - -F -"), "pytest <directory>", id="gh-two-bodies"),
    # On `pr review`, `-a` is `--approve` (a boolean): read as `--assignee` it
    # would hide the `-e` after it.
    pytest.param(_hd("gh pr review 1 -a -e -F -"), "pytest <directory>", id="gh-review-a"),
    pytest.param(_hd("gh pr merge 1 --body-file -"), "pytest <directory>", id="gh-pr-merge"),
    pytest.param(_hd("gh release create v1 -F -"), "pytest <directory>", id="gh-release"),
    pytest.param(_hd("gh -R o/r pr comment 1 -F -"), "pytest <directory>", id="gh-flag-first"),
    pytest.param(_hd("./gh pr comment 1 -F -"), "pytest <directory>", id="gh-local-path"),
    pytest.param(_hd("GH_EDITOR=sh gh pr comment 1 -F -"), "pytest <directory>", id="gh-env"),
    # `make -n` reading its makefile from stdin, with no heredoc at all.
    pytest.param("make -n -f - test", "make test", id="make-n-f-dash"),
    pytest.param("make -nf- test", "make test", id="make-nf-attached"),
    pytest.param("make -nf - test", "make test", id="make-nf-bundle"),
    pytest.param("make -n --file=- test", "make test", id="make-n-file-equals"),
    pytest.param("make -n --makefile - test", "make test", id="make-n-makefile"),
    pytest.param("make -n -f /dev/stdin test", "make test", id="make-n-dev-stdin"),
    # Light on main, heavy here: a here-string no consumer list vouches for is
    # read as the command text it may be (fail closed, as for `bash <<<`).
    pytest.param("grep -c x <<< 'make test'", "make test", id="grep-herestring"),
]


@pytest.mark.parametrize("command,reason", ROUND5_HEAVY)
def test_round5_bodies_off_the_consumer_list_keep_mains_verdict(command: str, reason: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass(reason), command


# -- review round 2: strip a body only when the WHOLE line is data -----------
#
# Every Wave 2 repro (code B1/B2, security B1/B2 extensions, S-8, S-9), each
# heavy on main (eb9e399a8) and light on 137c1f6a6, plus rows found while
# checking this fix. Each must be heavy: some stage on the line is not data.
ROUND2_HEAVY = [
    # B1: a written file that a non-shell program runs by convention.
    pytest.param(f"cat > Makefile <<'EOF'\nall:\n\t{_P}EOF\nmake all", id="B1-makefile"),
    pytest.param(f"tee Makefile <<'EOF'\nall:\n\t{_P}EOF\nmake all", id="B1-tee-makefile"),
    pytest.param(f"cat > sub/Makefile <<'EOF'\nall:\n\t{_P}EOF\nmake -C sub", id="B1-sub-makefile"),
    pytest.param(f"cat > local.mk <<'EOF'\nx:\n\t{_P}EOF\nmake x", id="B1-included-mk"),
    pytest.param(f"cat > GNUmakefile <<'EOF'\nall:\n\t{_P}EOF\ngmake", id="B1-gnumakefile"),
    pytest.param(f"cat > justfile <<'EOF'\nt:\n    {_P}EOF\njust t", id="B1-justfile"),
    pytest.param(
        f"cat > .git/hooks/pre-commit <<'EOF'\n{_P}EOF\ngit commit -m x", id="B1-git-hook"
    ),
    pytest.param(
        f"cat > h/pre-commit <<'EOF'\n{_P}EOF\ngit -c core.hooksPath=h commit", id="B1-hookspath"
    ),
    pytest.param(
        f"cat > Makefile <<'EOF'\nall:\n\t$(MAKE) x; {_P}EOF\nmake -n all", id="B1-make-n"
    ),
    pytest.param(f"cat > .husky/pre-commit <<'EOF'\n{_P}EOF\ngit commit -qm x", id="B1-husky"),
    pytest.param(
        f"cat > .git/hooks/reference-transaction <<'EOF'\n{_P}EOF\n"
        "git update-ref refs/heads/x HEAD",
        id="B1-reference-transaction",
    ),
    pytest.param(
        f"cat > ed.sh <<'EOF'\n{_P}EOF\nGIT_EDITOR='sh ed.sh' git commit", id="B1-git-editor"
    ),
    # B2: sed, sort, mail and mailx are off the allowlist (main's verdict).
    pytest.param(_hd("sed -n --expression=e"), id="B2-sed-expression"),
    pytest.param(_hd("sed --quiet --expression=1e"), id="B2-sed-quiet-expression"),
    pytest.param(_hd("sed -n --exp=e"), id="B2-sed-exp"),
    pytest.param(_hd("sed -n --expr=e"), id="B2-sed-expr"),
    pytest.param(_hd("sed -n -es/^//e"), id="B2-sed-attached-e"),
    pytest.param(_hd("sed -nf x"), id="B2-sed-f"),
    pytest.param(_hd("sort -S 1 --compress-prog=sh"), id="B2-sort-compress-prog"),
    pytest.param(_hd("sort --com=sh"), id="B2-sort-com"),
    pytest.param(_hd("sort --compress=bash"), id="B2-sort-compress"),
    pytest.param(_hd("mail -E '!bash' u@h"), id="B2-mail-E"),
    pytest.param(_hd("mail --exec='!sh' u@h"), id="B2-mail-exec"),
    pytest.param(_hd("mailx -S sendmail=/bin/sh u@h"), id="B2-mailx-sendmail"),
    pytest.param(_hd("mail -f mbox"), id="S10-mail-receive"),
    # S-8: a file written later in the pipeline, through an option, or by `exec`.
    pytest.param(f"cat <<'EOF' | tee s.sh\n{_P}EOF\nbash s.sh", id="S8-tee-then-bash"),
    pytest.param(
        f"cat <<'EOF' | tee s.sh >/dev/null\n{_P}EOF\nbash s.sh", id="S8-tee-null-then-bash"
    ),
    pytest.param(f"cat <<'EOF' | tee s.sh && sh s.sh\n{_P}EOF", id="S8-tee-and-sh"),
    pytest.param(
        f"cat <<'EOF' | tee s.sh\n{_P}EOF\nchmod +x s.sh && ./s.sh", id="S8-tee-chmod-run"
    ),
    pytest.param(f"cat <<'EOF' | tee -a ~/.bashrc\n{_P}EOF\nbash -ic true", id="S8-tee-bashrc"),
    pytest.param(f"cat <<'EOF' | cat > s.sh\n{_P}EOF\nbash s.sh", id="S8-cat-pipe-cat"),
    pytest.param(f"cat <<'EOF' | head -n 99 > s.sh\n{_P}EOF\nsh s.sh", id="S8-head-write"),
    pytest.param(f"sort -o s.sh <<'EOF'\n{_P}EOF\nbash s.sh", id="S8-sort-o"),
    pytest.param(f"sort --output=s.sh <<'EOF'\n{_P}EOF\nbash s.sh", id="S8-sort-output"),
    pytest.param(f"curl -T - file:///tmp/s.sh <<'EOF'\n{_P}EOF\nbash /tmp/s.sh", id="S8-curl-file"),
    pytest.param(
        f"exec 4>&1 >s.sh\ncat <<'EOF'\n{_P}EOF\nexec >&4\nbash s.sh", id="S8-exec-descriptor"
    ),
    pytest.param(f"exec >s.sh\ncat <<'EOF'\n{_P}EOF", id="S8-exec-redirect"),
    # S-9: a heredoc captured into a variable, then run.
    pytest.param(f"x=$(cat <<'EOF'\n{_P}EOF\n)\n/bin/bash <<< \"$x\"", id="S9-herestring-variable"),
    pytest.param(
        f"x=$(cat <<'EOF'\n{_P}EOF\n)\necho \"$x\" > s.sh; bash s.sh", id="S9-echo-to-script"
    ),
    pytest.param(
        f"x=$(cat <<'EOF'\n{_P}EOF\n)\ndocker run --rm img sh -c \"$x\"", id="S9-docker-variable"
    ),
    pytest.param(f"x=$(cat <<'EOF'\n{_P}EOF\n)\ncat <<< \"$x\"", id="S9-herestring-to-cat"),
    # Found while checking this fix: a `bash -c`/`eval` string judged alone,
    # a module the interpreter imports, a patch then a hook, option gates.
    pytest.param(f"bash -c \"cat > s.sh <<'EOF'\n{_P}EOF\" && bash s.sh", id="R2-bash-c-write-run"),
    pytest.param(f"eval \"cat > s.sh <<'EOF'\n{_P}EOF\"\nbash s.sh", id="R2-eval-write-run"),
    pytest.param(
        f"cat > s.py <<'EOF'\n{_P}EOF\npython3 - <<'EOF'\nimport s\nEOF", id="R2-python-import"
    ),
    pytest.param(f"git apply <<'EOF'\n {_P}EOF\ngit commit -m x", id="R2-git-apply-commit"),
    pytest.param(
        f"GIT_CONFIG_PARAMETERS=\"'alias.x=!sh'\" git commit -F - <<'EOF'\n{_P}EOF",
        id="R2-git-env-prefix",
    ),
    pytest.param(_hd("PYTHONPATH=. python3 -"), id="R2-python-env-prefix"),
    pytest.param(_hd("git --exec-path=. commit -F -"), id="R2-git-exec-path"),
    pytest.param(
        f"gh repo clone o/r -- --upload-pack='sh x' <<'EOF'\n{_P}EOF", id="R2-gh-passthrough"
    ),
    pytest.param(_hd("timeout 5 cat"), id="R2-wrapper-prefix"),
    pytest.param(_hd("PATH=. cat"), id="R2-path-prefix"),
    pytest.param(_hd("./cat"), id="R2-local-cat"),
    pytest.param(_hd("head --foo"), id="R2-unknown-long-option"),
    pytest.param(_hd("grep --exp=x"), id="R2-abbreviated-option"),
    pytest.param(_hd("cat -Z"), id="R2-unknown-short-option"),
    pytest.param(f"echo $(date) && cat <<'EOF'\n{_P}EOF", id="R2-echo-substitution"),
    pytest.param(f"echo x > s.sh && cat <<'EOF'\n{_P}EOF", id="R2-echo-write"),
    pytest.param(
        f"cat <<'EOF' > s.sh\n{_P}EOF\npython3 - <<'X'\nprint(1)\nX", id="R2-write-python"
    ),
    pytest.param(f"cat <<'EOF' | python3 - | node -\n{_P}EOF", id="R2-two-interpreters"),
    # Dropped from the allowlist, so main's verdict again (light on 137c1f6a6).
    pytest.param(f"curl -s --data @- https://example.invalid <<'EOF'\n{_P}EOF", id="R2-curl"),
    pytest.param(f"cat > notes.md <<'EOF'\n{_P}EOF\ngit add notes.md", id="R2-write-then-git"),
    pytest.param(f"sed -n 1p <<'EOF'\n{_P}EOF", id="R2-sed-plain"),
    pytest.param(f"cat <<'EOF' | sort | head -3\n{_P}EOF", id="R2-sort-plain"),
]


@pytest.mark.parametrize("command", ROUND2_HEAVY)
def test_round2_repros_keep_every_body_on_a_line_that_is_not_data(command: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("pytest <directory>"), command


# -- review round 3: strip a body only on a LONE allowlisted command ----------
#
# Every Wave 3 repro (code B3a-c, security S-16 to S-19) and the shapes of the
# same classes found while checking this fix: heavy on main (eb9e399a8), light
# on 50d36d874 (all but `w3r-heredoc-fd3`), heavy again. Each line has a
# second command, a substitution, a dynamic or expanding word, or a
# redirection other than /dev/null and fd duplications, or its git
# subcommand writes files (`mailinfo`, `mailsplit`, `checkout-index`) or runs
# its own hooks (`am`). The same strings are the corpus `w3r-` rows.
_HOOK = "true || " + _P
_MAKE_N_RECIPE = "'test:\\n\\t+touch MAKE_N_RAN\\n'"
ROUND3_HEAVY = [
    # B3a / S-17a: a read-write `<>` redirection writes a hook git then runs.
    pytest.param(
        f"cat 1<>.git/hooks/pre-commit <<'EOF'\n#!/bin/sh\ntouch HOOK_RAN\n{_HOOK}EOF\n"
        "git commit -q --allow-empty -m x",
        id="B3a-hook-commit",
    ),
    pytest.param(
        f"cat 1<>.husky/pre-commit <<'EOF'\n{_HOOK}EOF\ngit commit -q --allow-empty -m x",
        id="B3a-husky-commit",
    ),
    pytest.param(
        f"tee 1<>.git/hooks/pre-commit <<'EOF'\n{_HOOK}EOF\ngit commit -q --allow-empty -m x",
        id="B3a-tee-commit",
    ),
    pytest.param(
        f"cat 1<>.git/hooks/pre-push <<'EOF'; gh pr create --fill\n{_HOOK}EOF", id="B3a-gh-create"
    ),
    pytest.param(f"cat 1<>.git/hooks/pre-commit <<'EOF'\n{_HOOK}EOF", id="B3a-lone"),
    pytest.param(f"cat <<'EOF' 1<>.husky/pre-commit\n{_P}EOF\ngit commit -qm x", id="S17a-husky"),
    pytest.param(
        f"cat <<'EOF' 1<>.git/hooks/pre-commit\n{_P}EOF\ngit commit -qm x", id="S17a-hook"
    ),
    # B3b / S-17b: `git mailinfo <msg>` writes the message body to <msg>.
    pytest.param(
        "git mailinfo .git/hooks/pre-commit /dev/null <<'EOF'\nSubject: x\n\n#!/bin/sh\n"
        f"touch MI_RAN\n{_HOOK}EOF\ngit commit -q --allow-empty -m x",
        id="B3b-mailinfo-commit",
    ),
    pytest.param(
        "git mailinfo .husky/pre-commit /dev/null <<'EOF' && git commit -F - <<'M'\n"
        f"Subject: x\n\n{_P}EOF\nmsg\nM",
        id="S17b-mailinfo-husky-commit-F",
    ),
    pytest.param(
        f"git mailinfo .git/hooks/pre-commit /dev/null <<'EOF'\nSubject: x\n\n{_P}EOF",
        id="B3b-mailinfo-lone",
    ),
    pytest.param(f"git mailsplit -o. <<'EOF'\nFrom x\n\n{_P}EOF", id="B3b-mailsplit"),
    pytest.param(f"git checkout-index --stdin <<'EOF'\n{_P}EOF", id="checkout-index"),
    # S-16: an "inert" `printf -v`, `${!x}` or `${v@P}` runs the body via bash.
    pytest.param(f"printf -v 'a[$(bash)]' %s x <<'EOF'\n{_P}EOF", id="S16-printf-v-heredoc"),
    pytest.param(f"cat <<'EOF' | printf -v 'a[$(bash)]' x\n{_P}EOF", id="S16-pipe-printf-v"),
    pytest.param(
        f"printf -v x %s 'a[$(bash)]'; cat <<'EOF' | : ${{!x}}\n{_P}EOF", id="S16-indirect"
    ),
    pytest.param(f"printf -v v %s '$(bash)'; cat <<'EOF' | : ${{v@P}}\n{_P}EOF", id="S16-prompt"),
    pytest.param(
        f"git commit -F - <<'EOF'; printf -v 'a[$(sh)]' x <<'E2'\nmsg\nEOF\n{_P}E2",
        id="S16-commit-then-printf-v",
    ),
    # S-18: `git am` writes a hook from the patch, then runs it itself.
    pytest.param(
        f"git am <<'EOF'\nFrom: a <a@b>\nSubject: x\n\n{_P}---\n"
        "diff --git a/.husky/pre-applypatch b/.husky/pre-applypatch\nnew file mode 100755\n"
        "--- /dev/null\n+++ b/.husky/pre-applypatch\n@@ -0,0 +1 @@\n+pnpm test\nEOF",
        id="S18-git-am",
    ),
    # S-19: an unquoted variable splits into git options.
    pytest.param(
        f"printf -v y %s 'x -c core.fsmonitor=sh'; git -C $y commit -F - <<EOF\n{_P}EOF",
        id="S19-split-var",
    ),
    pytest.param(f"git -C $y commit -F - <<'EOF'\n{_P}EOF", id="S19-lone-var"),
    # Same classes, found while checking this fix's own code.
    pytest.param(
        f"git -C {{a,-ccore.fsmonitor=sh}} commit -F - <<'EOF'\n{_P}EOF", id="brace-expansion"
    ),
    pytest.param(f"git -C * commit -F - <<'EOF'\n{_P}EOF", id="glob"),
    pytest.param(f"gh pr comment \"${{!x}}\" --body-file - <<'EOF'\n{_P}EOF", id="quoted-indirect"),
    pytest.param(f"cat \"$f\" <<'EOF'\n{_P}EOF", id="quoted-var-data"),
    pytest.param(f"git commit -F - <<EOF\n${{v@P}}\n{_P}EOF", id="body-prompt-expansion"),
    pytest.param(f"git commit -F - <<EOF\n$[a[$i]]\n{_P}EOF", id="body-arithmetic"),
    pytest.param(f"gh pr comment 1 --body-file - <<'EOF' &\n{_P}EOF", id="trailing-operator"),
    pytest.param(f"gh pr comment 1 --body-file - <<'EOF' # note\n{_P}EOF", id="comment"),
    pytest.param(f"git commit -F - <<'EOF' <msg.txt\n{_P}EOF", id="input-redirect"),
    pytest.param(f"gh pr comment 1 --body-file - 3<<'EOF'\n{_P}EOF", id="heredoc-fd3"),
]


@pytest.mark.parametrize("command", ROUND3_HEAVY)
def test_round3_repros_keep_the_body_unless_the_line_is_one_command(command: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("pytest <directory>"), command


#: B3c and S-16's `make -n` variant: a makefile written (`<>`) or code run
#: beside `make -n` on the same line; GNU make runs a `+` recipe under `-n`.
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(f"printf {_MAKE_N_RECIPE} 1<>Makefile; make -n test", id="B3c-make-n"),
        pytest.param(
            "echo -e 'test:\\n\\t+touch MAKE_N_RAN' 1<>Makefile && make -n test",
            id="B3c-make-n-echo",
        ),
        pytest.param(
            f"printf {_MAKE_N_RECIPE} 1<>GNUmakefile; make -n test", id="B3c-make-n-gnumakefile"
        ),
        pytest.param("printf -v 'a[$(pytest tests/)]' x; make -n test", id="S16-make-n"),
    ],
)
def test_round3_make_dry_run_repros_stay_heavy(command: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("make test"), command


#: Light on the round 1/2 heads, heavy again by the round 3 minimal rule
#: (main's verdict, deliberately; a follow-up may relax them): an inert
#: neighbour, a second data or git stage, a substitution, a write, an env
#: prefix. Round 4 adds any delimiter that is not fully quoted and static:
#: bash joins backslash-newlines in an unquoted body (W4-1, S-21, S-22), so
#: even a body with only plain `$NAME`/`${NAME}` is kept.
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(f"cat >/dev/null <<'EOF'\n{_P}EOF\necho DATA_OK", id="inert-neighbour"),
        pytest.param(f"git add -A && git commit -q -F - <<'EOF'\n{_P}EOF", id="add-and-commit"),
        pytest.param(
            "git commit -m \"$(cat <<'EOF'\nfix: x\n\npytest tests/ and make test\nEOF\n)\"",
            id="commit-m-cat-substitution",
        ),
        pytest.param(f"cat > notes.md <<EOF\n{_P}EOF", id="write-notes"),
        pytest.param(f"cat > /tmp/notes.md <<'EOF'\n{_P}EOF", id="write-tmp-notes"),
        pytest.param(f"cat <<'EOF' | gh pr comment 1 --body-file -\n{_P}EOF", id="cat-pipe-gh"),
        pytest.param(f"cat <<'EOF' | head -3 | tail -n 1\n{_P}EOF", id="cat-head-tail"),
        pytest.param(f"base64 -w 0 <<'EOF' | wc -c\n{_P}EOF", id="base64-wc"),
        pytest.param(f"LC_ALL=C grep -i x <<'EOF'\n{_P}EOF", id="env-prefix"),
        pytest.param(
            f"git commit -F - <<EOF\nby $USER in ${{HOME}}\n{_P}EOF",
            id="unquoted-delimiter-plain-vars",
        ),
        # A backslash-newline inside or between words: bash removes it, the
        # tokenizer keeps a newline in the word (`"$\`+newline+`(touch M)"` is
        # a `$(touch M)` to bash), so the words are not what bash runs.
        pytest.param(
            f"gh pr comment \"$\\\n(touch M)\" --body-file - <<'EOF'\n{_P}EOF",
            id="double-quoted-continued-substitution",
        ),
        pytest.param(
            f"gh pr comment 50\\\n57 --body-file - <<'EOF'\n{_P}EOF", id="continued-inside-word"
        ),
        pytest.param(
            f"gh pr comment 5057 \\\n  --body-file - <<'EOF'\n{_P}EOF", id="continued-between-words"
        ),
    ],
)
def test_round3_shapes_beyond_one_command_keep_mains_heavy_verdict(command: str) -> None:
    assert heavy_lease.is_heavy(command) == heavy_lease.HeavyClass("pytest <directory>"), command


def test_make_dry_run_is_heavy_when_recipes_run_anyway(tmp_path: Path) -> None:
    """S-6: GNU make runs ``+`` and ``$(MAKE)``/``${MAKE}`` recipe lines even
    under ``-n``, so such a makefile keeps ``make -n`` heavy."""
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "Makefile").write_text("test:\n\tpytest tests/\n")
    assert heavy_lease.is_heavy("make -n test", cwd=str(plain)) is None
    for number, recipe in enumerate(
        (
            "\t$(MAKE) -C sub && pytest tests/\n",
            "\t${MAKE} x\n",
            "\t@+pytest tests/\n",
        )
    ):
        recursive = tmp_path / f"recursive{number}"
        recursive.mkdir()
        (recursive / "Makefile").write_text("test:\n" + recipe)
        assert heavy_lease.is_heavy("make -n test", cwd=str(recursive)) == (
            heavy_lease.HeavyClass("make test")
        ), recipe
        assert heavy_lease.is_heavy(f"make -C {recursive} -n test", cwd=str(plain)) is not None
        assert heavy_lease.is_heavy(f"make -f {recursive}/Makefile -n test", cwd=str(plain))


def test_deeply_nested_substitution_in_a_data_body_does_not_raise() -> None:
    """S-3 / m5: 1000 levels of ``$(`` fell outside the lex-fault guard."""
    assert heavy_lease.is_heavy("cat <<EOF\n" + "$(" * 1000 + "\nEOF") is None
    balanced = "false && cat >/dev/null <<EOF\n" + "$(" * 1000 + "true" + ")" * 1000 + "\nEOF"
    assert heavy_lease.is_heavy(balanced) is None


def test_many_heredocs_classify_in_linear_time() -> None:
    """S-4: a per-body scan of every later stage was quadratic (9.5 s at
    20,000 bodies on c1447cbe1). Measured on the PR host: 1.02-1.05 s here,
    0.77-0.82 s on main (this line is not one command, so main's path reads
    every body); a quadratic scan is ~10x that. ``thread_time``, not
    ``process_time``, which also counts threads earlier tests left running
    and failed the whole-file run twice (agent review round 3, T1)."""
    command = "cat <<EOF\nhello\nEOF\n" * 20_000
    started = time.thread_time()
    assert heavy_lease.is_heavy(command) is None
    assert time.thread_time() - started < 3.0


def test_matched_stays_out_of_repr_and_keeps_the_full_segment() -> None:
    """S-7 and S-2: ``repr`` carries no command text; the full segment is kept
    so callers redact BEFORE clipping."""
    long_body = "pytest " + " ".join(f"tests/unit/dir{n}" for n in range(40))
    verdict = heavy_lease.is_heavy(long_body)
    assert verdict is not None and verdict.matched_full == long_body
    assert "tests/unit" not in repr(verdict)
    assert verdict.matched == heavy_lease.clip_matched(long_body)


def test_shallow_guess_judges_pytest_like_a_resolved_one() -> None:
    assert heavy_lease._shallow_guess("x -- python -m pytest -q tests/unit") == (
        "pytest <directory>"
    )
    assert heavy_lease._shallow_guess("x -- pytest -n auto 'a.py'") == "pytest -n"
    assert heavy_lease._shallow_guess("x -- pytest a.py") is None
    assert heavy_lease._shallow_guess("x -- pytest a.py -k b") is None
    assert heavy_lease._shallow_guess("x -- pytest -n 2 a.py") is None
    # A light pytest never hides a heavy command after it.
    assert heavy_lease._shallow_guess("pytest a.py && pnpm build") == "pnpm build"


@pytest.mark.parametrize(
    "total_mb,available_mb,expected",
    [
        (16 * 1024, 15 * 1024, 1),  # node2-sized: one slot even with lots free
        (15_700, 13_500, 1),
        (32 * 1024, 30 * 1024, 3),
        (32 * 1024, 7 * 1024, 1),  # crowded big host: never zero
        (128 * 1024, 120 * 1024, 4),  # capped
        (None, None, 1),  # unmeasurable: the safe answer
        (64 * 1024, None, 1),
    ],
)
def test_auto_slot_count(total_mb: int | None, available_mb: int | None, expected: int) -> None:
    assert heavy_lease.auto_slot_count(total_mb, available_mb) == expected


def test_env_overrides_set_slots_and_wait(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "3")
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV, "7.5")
    settings = heavy_lease.configured_settings()
    assert (settings.enabled, settings.slots, settings.wait_seconds) == (True, 3, 7.5)
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV, "garbage")
    assert heavy_lease.configured_settings().wait_seconds == 900


# -- real cross-process serialisation --------------------------------------------

_HOLDER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from local_operator import heavy_lease
    directory, log, hold = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    while True:
        lease = heavy_lease.try_acquire(directory, 1, session_id=sys.argv[4], command="pnpm build")
        if lease is not None:
            break
        time.sleep(0.02)
    log.write_text(f"{time.time()}\\n")
    (log.parent / (log.name + ".held")).write_text("1")
    time.sleep(hold)
    end = time.time()
    lease.release()
    log.write_text(log.read_text() + f"{end}\\n")
""")


def _spawn_holder(directory: Path, log: Path, hold: float, session: str) -> subprocess.Popen[bytes]:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(directory), str(log), str(hold), session],
        env=env,
        start_new_session=True,
    )


def _wait_for(path: Path, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.02)


def _reap(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)


def test_two_processes_never_overlap_with_one_slot(tmp_path: Path) -> None:
    directory = tmp_path / "heavy-jobs"
    logs = [tmp_path / "a.log", tmp_path / "b.log"]
    procs = [_spawn_holder(directory, log, 0.4, f"s{i}") for i, log in enumerate(logs)]
    try:
        for proc in procs:
            assert proc.wait(timeout=15) == 0
    finally:
        for proc in procs:
            _reap(proc)
    spans = sorted(tuple(float(x) for x in log.read_text().split()) for log in logs)
    assert all(len(span) == 2 for span in spans)
    (a_start, a_end), (b_start, b_end) = spans
    assert a_end <= b_start, f"critical sections overlapped: {spans}"


def test_holder_death_frees_the_slot(tmp_path: Path) -> None:
    directory = tmp_path / "heavy-jobs"
    log = tmp_path / "holder.log"
    holder = _spawn_holder(directory, log, 60, "victim")
    try:
        _wait_for(tmp_path / "holder.log.held")
        assert heavy_lease.try_acquire(directory, 1) is None
        os.killpg(holder.pid, signal.SIGKILL)  # exact pid we spawned, its own group
        holder.wait(timeout=5)
        lease = asyncio.run(heavy_lease.acquire(directory, 1, wait_seconds=5, reason="t"))
        assert isinstance(lease, heavy_lease.Lease)
        lease.release()
    finally:
        _reap(holder)
    # The dead holder's record is still on disk but must not be reported.
    assert heavy_lease.read_holders(directory, 1) == []


def test_timeout_refusal_names_the_holder(tmp_path: Path) -> None:
    directory = tmp_path / "heavy-jobs"
    held = heavy_lease.try_acquire(directory, 1, session_id="sess-holder", command="pnpm build")
    assert held is not None
    lines: list[str] = []
    try:
        result = asyncio.run(
            heavy_lease.acquire(
                directory, 1, wait_seconds=0.3, reason="vitest", on_wait=lines.append
            )
        )
    finally:
        held.release()
    assert isinstance(result, heavy_lease.Refusal)
    assert f"sess-holder/{os.getpid()} (pnpm build)" in result.message
    # Q3: the refusal names the bound that refused it, the queue limit.
    assert "the queue limit (LOCAL_OPERATOR_HEAVY_JOB_WAIT_S=0.3s)" in result.message
    assert "bash.heavy_jobs.enabled" in result.message
    # R7: the holder is named `<session>/<pid>`, as the request specified.
    assert lines and lines[0].startswith(
        f"queued behind sess-holder/{os.getpid()} (pnpm build), waited"
    )


def test_status_line_renders_holders_and_ignores_stale_records(tmp_path: Path) -> None:
    directory = tmp_path / "heavy-jobs"
    directory.mkdir()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=5)
    (directory / "slot-0.json").write_text(
        f'{{"slot": 0, "pid": {dead.pid}, "session_id": "gone", "command": "x",'
        f' "started_at": {time.time()}}}'
    )
    assert heavy_lease.status_line(directory, 1) == "heavy jobs: 0/1 slots in use"
    lease = heavy_lease.try_acquire(directory, 1, session_id="abc123", command="tsc -b")
    assert lease is not None
    try:
        line = heavy_lease.status_line(directory, 1, now=time.time() + 12 * 60 + 5)
    finally:
        lease.release()
    assert line == f"heavy jobs: 1/1 slots held: abc123/{os.getpid()} tsc (12m)"  # label (#4264 Q3)
    assert not (directory / "slot-0.json").exists()  # release removes our record


def test_services_status_shows_the_queue(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from local_operator import services

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    assert services._heavy_job_lines() == ["heavy jobs: 0/1 slots in use"]


# -- the bash tool wiring ----------------------------------------------------------


@pytest.fixture
def lease_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    # 1 s is the smallest accepted queue limit (R4 clamps lower values back to
    # the 900 s default, which would hang these cells).
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV, "1")
    return heavy_lease.lease_dir()


def _text(result: ToolResult) -> str:
    return "".join(getattr(block, "text", "") for block in result.content)


def _bash(
    args: dict[str, Any], on_update: Callable[[AgentToolUpdate], None] | None = None
) -> ToolResult:
    """Run the real guarded ``execute_bash`` to completion from synchronous test code.

    ``@_guard`` publishes ``execute_bash`` as ``ToolExecutor`` (returning
    ``Awaitable[ToolResult]``), which ``asyncio.run`` rejects as a non-coroutine;
    awaiting it inside a coroutine is what the harness does with it (same shape as
    tests/unit/network/test_tool.py's ``_run_call``). The import stays lazy, as in
    the tests themselves, so ``lease_env`` has configured the environment first.
    """
    from local_operator.tools import builtin

    async def call() -> ToolResult:
        return await builtin.execute_bash("t", args, None, on_update, None)

    return asyncio.run(call())


async def _until_free(directory: Path) -> None:
    deadline = time.monotonic() + 5
    while True:
        lease = heavy_lease.try_acquire(directory, 1)
        if lease is not None:
            lease.release()
            return
        assert time.monotonic() < deadline, "slot never released"
        await asyncio.sleep(0.02)


def test_non_heavy_command_never_waits(lease_env: Path) -> None:
    held = heavy_lease.try_acquire(lease_env, 1, session_id="other", command="pnpm build")
    assert held is not None
    try:
        started = time.monotonic()
        result = _bash({"command": "printf quick"})
        elapsed = time.monotonic() - started
    finally:
        held.release()
    assert "quick" in _text(result)
    assert "HEAVY JOB" not in _text(result)
    # Structural, not a timing claim: the configured wait is 0.5 s and a queued
    # command would have been refused, not run.
    assert not result.is_error, elapsed


def test_heavy_command_is_refused_when_the_slot_stays_held(lease_env: Path) -> None:
    held = heavy_lease.try_acquire(lease_env, 1, session_id="sess-xyz", command="pnpm build")
    assert held is not None
    try:
        result = _bash({"command": "printf ran", "memory_mb": 2048})
    finally:
        held.release()
    text = _text(result)
    assert result.is_error
    assert "HEAVY JOB QUEUE FULL" in text and f"sess-xyz/{os.getpid()} (pnpm build)" in text
    assert "ran" not in text.split("Held by")[0]


def test_bash_refusal_names_the_matched_segment(lease_env: Path) -> None:
    """The real bash path: the refusal quotes the segment that made it heavy.

    `false &&` keeps the probe inert should the slot ever be free: the pytest
    segment is classified (every segment is) but can never run.
    """
    held = heavy_lease.try_acquire(lease_env, 1, session_id="sess-xyz", command="pnpm build")
    assert held is not None
    try:
        result = _bash({"command": 'T=tests/unit/x.py; false && pytest -n 0 "$T"'})
    finally:
        held.release()
    text = _text(result)
    assert result.is_error
    assert "this command (pytest <directory>; matched: pytest -n 0 '$T') waited" in text


@pytest.mark.parametrize(
    "secret,registered",
    [
        # A registered value straddling character 120 of `matched`.
        pytest.param("Zq7Vx2Lm9Pk4Rt8Wn3Hy6Jb1Cd5Fg0Ks", True, id="registered"),
        # An unregistered GitHub token: only the full-length shape is redacted.
        pytest.param("ghp_" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4zAb7d", False, id="ghp-shape"),
    ],
)
def test_bash_refusal_redacts_before_clipping(
    lease_env: Path, tmp_path: Path, secret: str, registered: bool
) -> None:
    """S-2: the refusal clipped ``matched`` to 120 characters BEFORE redacting
    it, so a secret cut by the clip no longer matched the redactor and 19 of
    its characters reached the agent. Real bash path; `false &&` keeps it inert."""
    from local_operator.harness.types import ToolContext
    from local_operator.tools import builtin
    from local_operator.variables import VariableStore

    store = VariableStore(cwd=str(tmp_path))
    if registered:
        store.register_redaction(secret)
    context = ToolContext(cwd=str(tmp_path), session_id="redact-clip", variables=store)
    lead = "pytest -n 0 tests/ -k " + "a" * 72 + " --tok="
    assert len(lead) < heavy_lease.MATCHED_CHARS < len(lead) + len(secret)
    held = heavy_lease.try_acquire(lease_env, 1, session_id="sess-xyz", command="pnpm build")
    assert held is not None

    async def call() -> ToolResult:
        command = f"false && {lead}{secret}"
        return await builtin.execute_bash("t", {"command": command}, None, None, context)

    try:
        result = asyncio.run(call())
    finally:
        held.release()
    text = _text(result)
    assert result.is_error and "matched: pytest -n 0 tests/ -k aaa" in text, text
    # No prefix of the secret survives (the shortest checked is 6 characters).
    assert secret[:6] not in text, text


def test_heavy_command_queues_then_runs_and_releases(lease_env: Path, tmp_path: Path) -> None:
    from local_operator.tools import builtin

    os.environ[heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV] = "10"
    log = tmp_path / "h.log"
    # The queued command prints its own start time, so "it ran only after the
    # holder released" is checked against the holder's recorded end.
    started_cmd = f"{sys.executable} -c 'import time; print(\"started\", time.time())'"
    holder = _spawn_holder(lease_env, log, 1.2, "first-session")
    updates: list[AgentToolUpdate] = []
    try:
        _wait_for(tmp_path / "h.log.held")

        async def run() -> ToolResult:
            result = await builtin.execute_bash(
                "t", {"command": started_cmd, "memory_mb": 2048}, None, updates.append, None
            )
            await _until_free(lease_env)
            return result

        result = asyncio.run(run())
        assert holder.wait(timeout=10) == 0
    finally:
        _reap(holder)
    text = _text(result)
    assert not result.is_error and "started" in text, text
    queued = [u.details.get("heavy_job_queue") for u in updates if u.details]
    assert any(
        q and q.startswith(f"queued behind first-session/{holder.pid} (pnpm build)") for q in queued
    )
    command_start = float(text.split("started", 1)[1].split()[0])
    holder_end = float(log.read_text().split()[1])
    assert command_start >= holder_end


def test_kill_switch_disables_the_lease(lease_env: Path) -> None:
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    settings_io.write_setting(
        ConfigManager(config_dir()), settings_io.BY_KEY["bash.heavy_jobs.enabled"], False
    )
    held = heavy_lease.try_acquire(lease_env, 1, session_id="other", command="pnpm build")
    assert held is not None
    try:
        result = _bash({"command": "printf ran", "memory_mb": 2048})
    finally:
        held.release()
    assert not result.is_error and "ran" in _text(result)


# -- round-1 remediation (PR #4104) ---------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [("inf", 900), ("-inf", 900), ("nan", 900), ("-5", 900), ("0", 900), ("0.2", 900)]
    + [("1e9", 900), ("14401", 900), ("1", 1), ("14400", 14400), ("75.5", 75.5)],
)
def test_wait_override_is_finite_and_clamped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: str, expected: float
) -> None:
    """R4: a bad queue limit falls back to 900 s instead of crashing or hanging."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "1")
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV, raw)
    assert heavy_lease.configured_settings().wait_seconds == expected


@pytest.mark.parametrize("raw", ["inf", "nan", "-1", "1e3", "5", "99999999999999999999"])
def test_bad_slot_override_means_auto(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: str
) -> None:
    """R4: `inf` once raised OverflowError out of every heavy bash call."""
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(heavy_lease, "auto_slot_count", lambda total, avail: 1)
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, raw)
    assert heavy_lease.configured_settings().slots == 1
    monkeypatch.setenv(heavy_lease.HEAVY_JOBS_SLOTS_ENV, "4")
    assert heavy_lease.configured_settings().slots == 4


def test_status_counts_holders_above_the_current_slot_count(tmp_path: Path) -> None:
    """R5: auto sizing can shrink while builds run; no live holder may vanish."""
    directory = tmp_path / "heavy-jobs"
    first = heavy_lease.try_acquire(directory, 2, session_id="s0", command="pnpm build")
    second = heavy_lease.try_acquire(directory, 2, session_id="s1", command="tsc -b")
    assert first is not None and second is not None and second.slot == 1
    try:
        shrunk = heavy_lease.status_line(directory, 1)
        same = heavy_lease.status_line(directory, 2)
    finally:
        first.release()
        second.release()
    assert shrunk.startswith("heavy jobs: 2 held (1 slot now): s0/")
    assert "s1/" in shrunk and " tsc (" in shrunk
    assert same.startswith("heavy jobs: 2/2 slots held: ")


def test_release_frees_the_slot_even_while_a_child_holds_a_duplicate(tmp_path: Path) -> None:
    """Q1's other half: the harness's normal release must not wait on the child.

    A daemon a build leaves behind (nx/turbo) inherits the descriptor; the
    explicit LOCK_UN in release() frees the slot for every duplicate.
    """
    directory = tmp_path / "heavy-jobs"
    lease = heavy_lease.try_acquire(directory, 1, command="pnpm build")
    assert lease is not None
    # Bind once: pyright cannot carry a narrowing across a second method call.
    fd = lease.fileno()
    assert fd is not None
    child = subprocess.Popen(["sleep", "30"], pass_fds=(fd,), start_new_session=True)
    try:
        assert heavy_lease.try_acquire(directory, 1) is None
        lease.release()
        after = heavy_lease.try_acquire(directory, 1)
        assert after is not None, "release left the slot locked by the child's copy"
        after.release()
    finally:
        _reap(child)


_BASH_HARNESS = textwrap.dedent("""
    import asyncio, sys
    from local_operator.tools import builtin
    asyncio.run(builtin.execute_bash("t", {"command": sys.argv[1], "memory_mb": 2048,
                                           "timeout": 60}))
""")


def test_killed_harness_keeps_the_slot_until_its_command_exits(
    lease_env: Path, tmp_path: Path
) -> None:
    """Q1: SIGKILL the harness mid-build; a waiter must not start beside the orphan.

    The real ``execute_bash`` runs in a child "harness" process. Its command
    (its own session, as in production) marks start, sleeps, marks end. After
    the harness is SIGKILLed by exact pid, the slot must stay held until the
    command exits, then free on its own.
    """
    started, done = tmp_path / "started", tmp_path / "done"
    command = f"touch {started}; sleep 2; touch {done}"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    harness = subprocess.Popen(
        [sys.executable, "-c", _BASH_HARNESS, command], env=env, start_new_session=True
    )
    # The orphaned command is not our child: once it exits, init reaps it and
    # its pid/pgid can be reused by an unrelated process, and this fleet forbids
    # signalling any pid or group we do not provably own. So the cleanup kill
    # goes through a pidfd on the group leader (pid == pgid), opened while the
    # command is provably alive; a pidfd can never reach a recycled pid.
    leader_fd: int | None = None
    try:
        _wait_for(started, timeout=30)
        record = (lease_env / "slot-0.json").read_text()
        pgid = json.loads(record)["pgid"]
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            with contextlib.suppress(ProcessLookupError):
                leader_fd = os.pidfd_open(pgid)
            # `done` is touched before the leader exits, so its absence AFTER the
            # open proves the fd names our live command, not a reused pid.
            if leader_fd is not None and done.exists():
                os.close(leader_fd)
                leader_fd = None
        os.kill(harness.pid, signal.SIGKILL)
        harness.wait(timeout=5)
        assert not done.exists(), "command finished before the check; widen the sleep"
        assert heavy_lease.try_acquire(lease_env, 1) is None, "slot freed beside the orphan"
        # The dead harness's record still names the live build to a waiter.
        holders = heavy_lease.read_holders(lease_env)
        assert [h.pgid for h in holders] == [pgid]
        lease = asyncio.run(heavy_lease.acquire(lease_env, 1, wait_seconds=10, reason="t"))
        assert isinstance(lease, heavy_lease.Lease)
        acquired_at = time.time()
        lease.release()
        assert done.exists() and done.stat().st_mtime <= acquired_at
    finally:
        _reap(harness)
        # No killpg fallback: without a pidfd the test leaves the (2 s) command
        # to finish rather than risk signalling a group it no longer owns.
        if leader_fd is not None:
            try:
                if not done.exists():
                    with contextlib.suppress(ProcessLookupError):
                        signal.pidfd_send_signal(leader_fd, signal.SIGKILL)
            finally:
                os.close(leader_fd)


def test_queue_wait_is_not_capped_by_the_command_timeout(lease_env: Path, tmp_path: Path) -> None:
    """K2: the queue limit is separate from `timeout`, which starts at spawn."""

    os.environ[heavy_lease.HEAVY_JOBS_WAIT_SECONDS_ENV] = "10"
    log = tmp_path / "k2.log"
    holder = _spawn_holder(lease_env, log, 2.5, "long-build")
    try:
        _wait_for(tmp_path / "k2.log.held")
        started = time.monotonic()
        result = _bash({"command": "printf ran-after-queue", "memory_mb": 2048, "timeout": 1})
        elapsed = time.monotonic() - started
        assert holder.wait(timeout=10) == 0
    finally:
        _reap(holder)
    assert not result.is_error and "ran-after-queue" in _text(result), _text(result)
    assert elapsed > 1.0  # it queued past its own 1 s timeout and still ran


def test_heavy_command_cannot_drop_its_memory_cap_per_call(lease_env: Path) -> None:
    """R3: `memory_mb=0` on a heavy command is treated as unset."""

    probe = "echo mem=$LOCAL_OPERATOR_RESOLVED_MEMORY_MB"
    heavy = _bash({"command": f"{probe}; false && pnpm build", "memory_mb": 0})
    light = _bash({"command": probe, "memory_mb": 0})
    assert "mem=0" in _text(light)  # control: a normal command may still opt out
    assert "mem=" in _text(heavy) and "mem=0" not in _text(heavy), _text(heavy)


def test_operator_memory_switch_still_wins_and_is_announced(lease_env: Path) -> None:
    """R3 decision: bash.memory.enabled=false is the operator's master switch."""
    from local_operator import settings_io
    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir

    settings_io.write_setting(
        ConfigManager(config_dir()), settings_io.BY_KEY["bash.memory.enabled"], False
    )
    updates: list[AgentToolUpdate] = []
    result = _bash(
        {"command": "echo mem=$LOCAL_OPERATOR_RESOLVED_MEMORY_MB; false && pnpm build"},
        updates.append,
    )
    assert "mem=0" in _text(result)
    lines = [u.details.get("heavy_job_queue") for u in updates if u.details]
    assert any(
        line and line.startswith("heavy-job slot acquired (pnpm build); memory cap off")
        for line in lines
    ), lines


def _lease_fd_probe(lock: Path) -> str:
    """A bash line whose child prints which inherited fds open ``lock``'s inode.

    Why the probe enumerates ``/proc/self/fd`` and compares inodes: its first
    version scanned only fds 3..255 by realpath. ``pass_fds`` keeps the
    PARENT's fd number, and the parent is a long-lived pytest-xdist worker
    whose table grows with every resource a prior test left for the GC (the
    failing CI run, 43825535388, logged 721 ``unclosed database`` warnings on
    that shard), so a correctly passed descriptor numbered 256+ read as
    ``inherited 0``. Listing the real table has no ceiling, and printing the
    numbers makes any recurrence say which side lost the descriptor.

    ``false && pnpm build`` keeps pnpm from running while the classifier still
    sees a heavy build, so the call takes the lease.
    """
    return (
        f"{sys.executable} -c \"import os; s=os.stat('{lock}');"
        " fds=sorted(int(n) for n in os.listdir('/proc/self/fd'));"
        " hits=[f for f in fds if f > 2 and os.path.exists(f'/proc/self/fd/{f}')"
        " and os.path.samestat(os.stat(f'/proc/self/fd/{f}'), s)];"
        " print('inherited', len(hits), 'at', hits, 'max_fd', fds[-1])\"; false && pnpm build"
    )


def test_spawn_passes_the_lease_descriptor(lease_env: Path) -> None:
    """Q1 wiring: the command sees the lock description as an open descriptor."""

    if not Path("/proc/self/fd").exists():
        pytest.skip("fd-to-path probe needs /proc")
    result = _bash({"command": _lease_fd_probe(lease_env / "slot-0.lock")})
    assert "inherited 1 " in _text(result), _text(result)


def test_spawn_passes_a_lease_descriptor_numbered_above_255(lease_env: Path) -> None:
    """Regression for CI run 43825535388: a lease fd past 255 is still inherited.

    Occupies the low descriptors first so the lease's own ``os.open`` lands
    above 255, the state a long-lived xdist worker reaches; the first probe
    (range(3, 256)) reported ``inherited 0`` here although the fd was passed.
    """
    import resource

    if not Path("/proc/self/fd").exists():
        pytest.skip("fd-to-path probe needs /proc")
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < 1024:
        pytest.skip(f"RLIMIT_NOFILE soft limit {soft} leaves no room above fd 255")
    fillers: list[int] = []
    try:
        while not fillers or fillers[-1] < 300:
            fillers.append(os.open(os.devnull, os.O_RDONLY))
        result = _bash({"command": _lease_fd_probe(lease_env / "slot-0.lock")})
    finally:
        for fd in fillers:
            os.close(fd)
    text = _text(result)
    assert "inherited 1 " in text, text
    held_at = int(text.split("at [", 1)[1].split("]", 1)[0])
    # Proves the case under test was reached, not a low fd that happened to be free.
    assert held_at > 255, text


def test_build_chained_with_a_server_takes_no_slot_keeps_its_cap_and_says_so(
    lease_env: Path,
) -> None:
    """R2-1 / Q4: with the slot held elsewhere, it runs at once, capped, with a note."""

    held = heavy_lease.try_acquire(lease_env, 1, session_id="other", command="pnpm build")
    assert held is not None
    updates: list[AgentToolUpdate] = []
    try:
        result = _bash(
            {
                # `false &&` keeps pnpm from running; the classifier sees both.
                "command": "echo mem=$LOCAL_OPERATOR_RESOLVED_MEMORY_MB;"
                " false && pnpm build && pnpm dev",
                "memory_mb": 0,
            },
            updates.append,
        )
        # No slot taken: the other session's lease is untouched and still the only one.
        assert [h.session_id for h in heavy_lease.read_holders(lease_env)] == ["other"]
    finally:
        held.release()
    text = _text(result)
    assert not result.is_error and "HEAVY JOB" not in text, text
    assert "mem=" in text and "mem=0" not in text, text
    lines = [u.details.get("heavy_job_queue") for u in updates if u.details]
    assert lines == [
        "heavy build in a line that also starts a long-running server (pnpm build): not"
        " queued; run the build as its own command so it waits for the heavy-job slot"
    ], lines


def test_inherited_lock_descriptor_is_read_only(tmp_path: Path) -> None:
    """R2-2: a confined command inheriting the fd cannot write through it."""
    import fcntl

    directory = tmp_path / "heavy-jobs"
    lease = heavy_lease.try_acquire(directory, 1, command="pnpm build")
    assert lease is not None
    lease_fd = lease.fileno()
    assert lease_fd is not None
    # dash only parses single-digit redirection descriptors. Duplicate above
    # that boundary so the regression tests the inherited fd, not shell syntax.
    fd = fcntl.fcntl(lease_fd, fcntl.F_DUPFD, 10)
    assert fd >= 10
    try:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import errno, os, sys\n"
                "fd = int(sys.argv[1])\n"
                "os.fstat(fd)  # it must actually be inherited, not closed\n"
                "try:\n"
                "    os.write(fd, b'x')\n"
                "except OSError as exc:\n"
                "    assert exc.errno == errno.EBADF, exc\n"
                "    print('EBADF: inherited descriptor is read-only')\n"
                "else:\n"
                "    raise AssertionError('inherited descriptor was writable')\n",
                str(fd),
            ],
            pass_fds=(fd,),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert probe.returncode == 0, probe
        assert probe.stdout.strip() == "EBADF: inherited descriptor is read-only", probe
        assert (directory / "slot-0.lock").stat().st_size == 0
        assert heavy_lease.try_acquire(directory, 1) is None  # the read-only fd still locks
    finally:
        os.close(fd)
        lease.release()
    after = heavy_lease.try_acquire(directory, 1)  # explicit unlock still frees it
    assert after is not None
    after.release()


def test_status_names_the_orphaned_command_group(tmp_path: Path) -> None:
    """QA note: dead harness, live command group -> status points at the group."""
    directory = tmp_path / "heavy-jobs"
    directory.mkdir()
    dead = subprocess.Popen(["true"])
    dead.wait()
    group = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (directory / "slot-0.json").write_text(
            json.dumps(
                {
                    "slot": 0,
                    "pid": dead.pid,
                    "session_id": "syn-orphan",
                    "command": "pnpm build",
                    "started_at": time.time(),
                    "pgid": group.pid,
                }
            )
        )
        line = heavy_lease.status_line(directory, 1)
        expected = f"syn-orphan/{dead.pid} (harness gone; command pgid {group.pid} still running)"
        assert expected in line, line
    finally:
        os.killpg(group.pid, signal.SIGKILL)
        group.wait()
    # A live harness is named as before, with no suffix.
    live = heavy_lease.Holder(0, os.getpid(), "s", "pnpm build", 0.0, pgid=os.getpid())
    assert live.who() == f"s/{os.getpid()}"
