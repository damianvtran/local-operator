"""Portable regression controls for Windows path and casing walks."""

from __future__ import annotations

import ntpath
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_operator.guardrails import classify, hostpath, resolve


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    classify._case_insensitive.cache_clear()
    yield
    classify._case_insensitive.cache_clear()


def _windows_paths(monkeypatch: pytest.MonkeyPatch, *, existing: set[str] | None = None):
    """An ntpath surface whose probes are bounded and recorded, never touching SMB."""
    seen: list[tuple[str, str]] = []
    existing = existing or set()

    def lexists(path: str) -> bool:
        assert ("lexists", path) not in seen, "repeated a filesystem probe"
        seen.append(("lexists", path))
        return path in existing

    def dirname(path: str) -> str:
        assert ("dirname", path) not in seen, "ancestor walk did not narrow"
        seen.append(("dirname", path))
        return ntpath.dirname(path)

    def isdir(path: str) -> bool:
        seen.append(("isdir", path))
        return path in existing

    def exists(path: str) -> bool:
        seen.append(("exists", path))
        return path in existing

    fake_path = SimpleNamespace(
        **{**vars(ntpath), "lexists": lexists, "isdir": isdir, "exists": exists, "dirname": dirname}
    )
    fake_os = SimpleNamespace(path=fake_path, sep="\\", altsep="/", name="nt")
    monkeypatch.setattr(classify, "os", fake_os)
    monkeypatch.setattr(classify, "_fcntl", None)
    monkeypatch.setattr(classify, "sys", SimpleNamespace(platform="win32"))
    return seen


@pytest.mark.parametrize(
    ("spelling", "expected_probes"),
    [
        (r"\\server\share\x", [r"\\server\share\x"]),
        (r"\\server\share", []),
        ("//", []),
        ("\\\\", []),
        ("//server/share/x", ["//server/share/x"]),
        (r"X:\dir", ["X:\\dir"]),
        ("X:\\", []),
    ],
)
def test_missing_windows_roots_and_unc_paths_end_without_repeating(
    monkeypatch: pytest.MonkeyPatch, spelling: str, expected_probes: list[str]
) -> None:
    seen = _windows_paths(monkeypatch)
    assert classify._on_disk_case(spelling) is None
    assert [path for kind, path in seen if kind == "lexists"] == expected_probes
    assert len(seen) == len(set(seen)), "an ancestor was probed twice"


def test_windows_case_detection_stops_at_a_missing_root(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _windows_paths(monkeypatch)
    # What this protects is the end of the walk, checked below. The answer for a
    # root nobody could look at is the platform's default, and on a real Windows
    # host that is "ignores case": ``False`` would leave a protected path spelled
    # in another case unrecognised. Elsewhere only the path rules are simulated.
    assert classify._case_insensitive(r"\\server\share\x") is hostpath.active()
    lexists = [path for kind, path in seen if kind == "lexists"]
    assert lexists == [r"\\server\share\x", "\\\\server\\share\\"]
    assert len(lexists) == len(set(lexists))


def test_windows_credential_masking_stops_and_hides_descendants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows_paths(monkeypatch)
    monkeypatch.setattr(resolve, "_credential_spellings", lambda value: {value})
    home = r"C:\Users\test"
    cases = [
        (r"\\server\share\secrets\key.json", (home,)),
        (r"C:\Users\test\keys\key.json", (home,)),
    ]
    for spelling, homes in cases:
        parent = ntpath.dirname(spelling)
        ranked = classify.RankedTarget(
            target=resolve.Target(
                path=spelling,
                op="delete",
                program="rm",
                credential_name="TOKEN",
                credential_value=spelling,
            ),
            risk=classify.Risk.HIGH,
            reason=(
                f"blocked {spelling}\\backup\\copy.txt and {parent}\\sibling\\file, "
                f"inside {home}"
            ),
            shown=f"blocked {spelling}\\backup\\copy.txt",
        )
        prot = classify._Protected(set(), set(), set(), set(), set(homes), set(), set())
        classify._hide_credential_path(ranked, prot)
        assert "$TOKEN <credential path>" in ranked.reason
        assert "$TOKEN <credential path>" in ranked.shown
        for secret in ("backup", "copy.txt", "sibling", "key.json", "secrets"):
            assert secret not in ranked.reason, ranked.reason
        assert "backup" not in ranked.shown
        assert home in ranked.reason
        assert "a directory holding $TOKEN <credential path>" in ranked.reason


@pytest.mark.parametrize("spelling", ["", "/", "missing-relative"])
def test_relative_and_root_paths_keep_the_no_case_fast_exit(
    monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    _windows_paths(monkeypatch)
    assert classify._on_disk_case(spelling) is None
    monkeypatch.undo()
    assert classify._on_disk_case(spelling) is None


def test_existing_and_missing_child_positive_controls(tmp_path: Path) -> None:
    existing = str(tmp_path)
    assert classify._on_disk_case(existing) is None
    assert classify._on_disk_case(os.path.join(existing, "missing-child")) is None


def test_canonical_windows_directory_uses_realpath_without_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def listdir(path: str):
        calls.append(path)
        raise AssertionError("reachable UNC must not be listed component by component")

    def realpath(path: str) -> str:
        calls.append(path)
        return r"\\server\share\Users\Alice"

    fake_path = SimpleNamespace(**{**vars(ntpath), "listdir": listdir, "realpath": realpath})
    fake_os = SimpleNamespace(path=fake_path, sep="\\", altsep="/", name="nt")
    monkeypatch.setattr(classify, "os", fake_os)
    monkeypatch.setattr(classify, "_fcntl", None)
    monkeypatch.setattr(classify, "sys", SimpleNamespace(platform="win32"))

    source = r"\\server\share\users\alice"
    assert classify._canonical_dir(source) == r"\\server\share\Users\Alice"
    assert calls == [source]


def test_resolution_and_git_positive_controls_remain_unchanged(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    leaf = repo / "new" / "nested" / "file.txt"
    assert classify._resolved_new_path(str(leaf)) == os.path.normpath(str(leaf))
    assert classify._enclosing_git_root(str(leaf)) == str(repo)
