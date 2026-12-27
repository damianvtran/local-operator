"""The mobile web tree must ship every file the installed tree builds from.

``dist/`` is gitignored, so a source-snapshot install — what ``lop-update``
puts in a generation tree — has the web sources and no bundle, which leaves
``lop mobile install`` rebuilding them in place as the ONE documented repair
for the 503 the daemon then serves. That rebuild runs ``pnpm build``, whose
first step is ``tsc -b`` over ``tsconfig.app.json`` with ``include: ["src"]``:
the installed tree compiles EVERY file under ``src`` that it holds, so anything
those files read is a build input. The ``*.test.ts(x)`` unit tests are the one
deliberate exception: ``[tool.setuptools.exclude-package-data]`` keeps them out
of the wheel (PyPI size budget; nothing installed runs them), and the checks
below model that exclusion rather than treating a test as a missing file.

``mobile/web/src/fixtures/*.json`` was left out of
``[tool.setuptools.package-data]``, and the shipped tree therefore could not
build at all: ``src/model-sheet.order.test.tsx`` imports
``./fixtures/models.ranked.json``, so ``tsc`` failed with TS2307 before vite
ran, on every ``lop-update`` install — and the documented repair failed the
same way, so the phone stayed on 503 "bundle not built" with no way back.
The same audit found ``src/lib/format.parity.json``, which
``src/lib/format.test.ts`` reads with ``readFileSync``: no import for a scanner
to follow, so only the whole-tree check below can see it.

The checks below are DERIVED from the ``src/`` tree and the pyproject globs
rather than naming a file, because the defect is an omission and a hand-written
list is exactly what an omission slips past. A new source directory, a new
fixture type, a new asset import, or a glob that mistypes a directory fails
here — in the unit gate — instead of on someone's phone.

``setuptools`` is not a test dependency, so the glob→path matching is modelled:
``package-data`` globs are matched against the path relative to the package
directory, and ``*`` does not cross a ``/``, which is the per-directory shape
the globs in ``pyproject.toml`` are written to (see the note beside them).
"""

from __future__ import annotations

import fnmatch
import json
import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACKAGE_DIR = REPO / "local_operator"
PYPROJECT = REPO / "pyproject.toml"
WEB = PACKAGE_DIR / "mobile" / "web"
WEB_SRC = WEB / "src"

#: The streaming benchmark harness (`src/bench/`, its Vite config). It is a
#: developer tool tracked in git through a `!src/bench/` negation in
#: `mobile/web/.gitignore`, and it does NOT ship: an installed tree has no use
#: for it, and it would only add weight to a wheel held under a size budget.
#: Kept out by adding NO package-data glob for it (not by an exclude pattern),
#: which `test_the_streaming_bench_is_not_shipped` pins; the installed tree's
#: `tsc -b` does not need it (`tsconfig.node.json` lists the config by name and
#: an absent file in `include` is not an error).
BENCH_ONLY = ("src/bench/", "vite.bench.config.ts")

#: What the web tree holds but the wheel does not carry, mirroring the ignore
#: rules in ``mobile/web/.gitignore`` (plus pnpm's in-tree store): build output,
#: installed dependencies and tsc's cache. The rule this test enforces is "git
#: would track it, so an installed tree needs it"; anything else reaching this
#: list means the exclusions here and that file have drifted apart.
NOT_SHIPPED = (
    "dist/",
    "node_modules/",
    ".pnpm-store/",
    "*.tsbuildinfo",
    ".DS_Store",  # Finder metadata, ignored by mobile/web/.gitignore
    *BENCH_ONLY,
)

#: The extensions a bundler consumes as source rather than as data. Everything
#: else a source names is an asset, and an asset has to ship as package data.
SOURCE_SUFFIXES = {".ts", ".tsx", ".css"}

#: `import x from "./y"`, `import "./y.css"`, `import type … from "./y"`,
#: `export … from "./y"` and `import("./y")` — the shapes a relative import of a
#: sibling takes here. The spec must start with a dot, which is what keeps
#: package imports (`from "react"`) out of the scan.
IMPORT_RE = re.compile(r"""(?:from|import)\s*\(?\s*['"](?P<spec>\.[^'"]*)['"]""")

#: `@import "./themes.generated.css"` — a stylesheet's own relative import. The
#: phone's `src/styles/index.css` reaches the generated theme sheet that way,
#: and Tailwind's bare `@import "tailwindcss"` is not a path, so the dot is
#: required here too.
CSS_IMPORT_RE = re.compile(r"""@import\s+(?:url\(\s*)?['"](?P<spec>\.[^'"]*)['"]""")


def _package_data_globs() -> list[str]:
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    globs = config["tool"]["setuptools"]["package-data"]["local_operator"]
    assert isinstance(globs, list), "package-data is not a list of globs"
    return [glob for glob in globs if isinstance(glob, str)]


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """One package-data glob as a regex anchored at the package directory.

    ``*`` stops at a separator, which is how setuptools' data-file globs
    behave and why the source tree is enumerated one directory at a time
    instead of with ``**``.
    """
    out: list[str] = []
    for char in pattern:
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(char))
    return re.compile("".join(out) + r"\Z")


def _excluded_patterns() -> list[str]:
    """The ``exclude-package-data`` patterns that apply to EVERY package (``"*"``).

    Only the ``"*"`` key is read on purpose: ``packages.find`` discovers each
    ``src`` subdirectory as its own namespace package, so a pattern under the
    ``local_operator`` key never reaches those files (measured: the wheel kept
    all of them). Modelling only ``"*"`` makes a pattern moved to that key stop
    counting here, which the shipping tests below then report."""
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    table = config["tool"]["setuptools"].get("exclude-package-data", {})
    patterns = table.get("*", [])
    assert isinstance(patterns, list), "exclude-package-data['*'] is not a list"
    return [pattern for pattern in patterns if isinstance(pattern, str)]


def _excluded(relative: str) -> bool:
    """Whether setuptools drops ``relative`` (package-relative) from the wheel.

    setuptools joins each pattern onto the owning package's directory and
    filters with ``fnmatch``, whose ``*`` DOES cross ``/``. Every pattern
    here starts with ``*``, so matching the basename is the same answer for
    whichever package directory owns the file."""
    name = relative.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _excluded_patterns())


def _shipped(relative: str, globs: list[str]) -> bool:
    if _excluded(relative):
        return False
    return any(_glob_regex(glob).fullmatch(relative) for glob in globs)


def test_i18n_types_have_explicit_nonrecursive_source_glob() -> None:
    # The installed source tree runs tsc over tests too, so both the generated
    # type map AND its compile-only importer must ship. Parent-directory `*`
    # cannot cover this directory; future deeper directories still need review.
    globs = _package_data_globs()
    assert "mobile/web/src/i18n/*.ts" in globs
    for name in ["keys.gen.ts", "keys.type-test.ts"]:
        path = f"mobile/web/src/i18n/{name}"
        assert (PACKAGE_DIR / path).is_file()
        assert _shipped(path, globs)
    assert not _shipped("mobile/web/src/i18n/deeper/keys.gen.ts", ["mobile/web/src/i18n/*.ts"])


def _tree_files() -> list[str]:
    """Every file the wheel must carry from the web tree, package-relative."""
    ignored = tuple(_glob_regex(pattern) for pattern in NOT_SHIPPED)
    files: list[str] = []
    for path in WEB.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(WEB).as_posix()
        ancestors = [relative, *_directories(relative)]
        if any(pattern.fullmatch(name) for pattern in ignored for name in ancestors):
            continue
        files.append(path.relative_to(PACKAGE_DIR).as_posix())
    return sorted(files)


def _directories(relative: str) -> list[str]:
    """``a/b/c.txt`` -> ``a/b/``, ``a/`` — the prefixes an ignore rule matches."""
    parts = relative.split("/")[:-1]
    return ["/".join(parts[: index + 1]) + "/" for index in range(len(parts))]


#: The Vite import suffixes a source may append to a relative spec. They select
#: HOW the bundler consumes the file (`?inline` as a data URI, `?raw` as text,
#: `?url` as a URL) and never name a different file — so the shipping check must
#: probe the path itself. An UNKNOWN query is not in this set: it stays
#: unresolved and fails loudly, because a new suffix is a change to review, not
#: something a permissive strip should wave through.
VITE_QUERY_SUFFIXES = ("?inline", "?raw", "?url", "?no-inline")


def _without_vite_query(spec: str) -> str:
    """The file a Vite-loaded spec names, with its import-mode suffix removed.

    ``import icon from "../../assets/brand-icon.png?inline"`` names ONE file; the
    suffix only tells Vite to inline it. Probing the raw spec made a shipped
    asset look absent from the tree (review finding R1 on the chrome PR), which
    is a false positive in the only check that would catch a real absence.
    Anything not ending in a known suffix is returned unchanged, so it resolves
    to nothing and reports honestly.
    """
    for suffix in VITE_QUERY_SUFFIXES:
        if spec.endswith(suffix):
            return spec[: -len(suffix)]
    return spec


def _resolve(importer: Path, spec: str) -> Path | None:
    """The file a relative import names, or None when nothing resolves.

    Probing is decided by whether the spec AS WRITTEN is a file, never by
    ``Path(spec).suffix``: this tree ships ``src/projects-status.generated.ts``,
    whose import spec is ``./projects-status.generated``, and ``suffix`` reads
    that last dot as ``.generated`` — so a suffix-gated probe reported a file
    that IS in the tree as missing (review round 7, Q2). The relaxation still
    resolves nothing that is not there: every probed candidate is checked with
    ``is_file()``, and a spec with no file at all — with or without a dot in
    its name — comes back None, which is what the asset check turns into a
    failure."""
    base = importer.parent / _without_vite_query(spec)
    if base.is_file():
        return base.resolve()
    candidates = [
        *(base.with_name(base.name + suffix) for suffix in (".ts", ".tsx", ".css")),
        base / "index.ts",
        base / "index.tsx",
    ]
    # `resolve()` collapses the `../` a sibling import carries, so the path that
    # comes back is the one package-data globs are matched against.
    return next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)


def _imported_specs() -> list[tuple[str, str]]:
    """``(importer, spec)`` for every relative import in the shipped sources."""
    found: list[tuple[str, str]] = []
    for path in sorted(WEB_SRC.rglob("*")):
        if not path.is_file():
            continue
        # The benchmark is not in the installed tree, so nothing there resolves
        # its imports (see BENCH_ONLY).
        if path.relative_to(WEB).as_posix().startswith("src/bench/"):
            continue
        if path.suffix not in SOURCE_SUFFIXES:
            continue
        pattern = CSS_IMPORT_RE if path.suffix == ".css" else IMPORT_RE
        text = path.read_text(encoding="utf-8")
        found += [
            (path.relative_to(WEB_SRC).as_posix(), match.group("spec"))
            for match in pattern.finditer(text)
        ]
    return found


def test_the_streaming_bench_is_not_shipped() -> None:
    """The bench stays out of the wheel: tracked in git, matched by no
    package-data glob. A glob added to "fix" the shipping test would put it in."""
    globs = _package_data_globs()
    bench = [
        path.relative_to(PACKAGE_DIR).as_posix()
        for path in [*(WEB / "src" / "bench").rglob("*"), WEB / "vite.bench.config.ts"]
        if path.is_file()
    ]
    assert bench, "the bench harness is gone; drop BENCH_ONLY and this test"
    assert not [relative for relative in bench if _shipped(relative, globs)]
    tracked = _tree_files()
    assert not [path for path in tracked if "/bench/" in path or "vite.bench" in path]


def test_every_file_in_the_web_tree_ships() -> None:
    globs = _package_data_globs()
    unshipped = [
        relative
        for relative in _tree_files()
        if not _excluded(relative) and not _shipped(relative, globs)
    ]
    assert not unshipped, (
        "the installed tree builds from its own copy of the web tree, so a file left out of "
        "[tool.setuptools.package-data] is a file that tree does not have — which is how a "
        "missing JSON fixture made `tsc -b` fail, and how a missing .gitignore made Tailwind "
        "emit a utility-less stylesheet at exit 0. Add a glob for: " + ", ".join(unshipped)
    )


def test_relay_web_unit_tests_are_kept_out_of_the_wheel() -> None:
    """The exclusion that keeps the wheel under its PyPI size budget, pinned in
    both directions: every relay-web unit test is excluded, the compile-only
    ``keys.type-test.ts`` the build runs still ships, and the exclusion cannot
    silently reach a ``.test.ts(x)`` anywhere else in the package."""
    assert sorted(_excluded_patterns()) == [
        "*.context.json",
        "*.node-check.mjs",
        "*.parity.json",
        "*.test.ts",
        "*.test.tsx",
        "*check-condense-parity-*.mjs",
        "*contrast-contract.mjs",
        # Uncompiled macOS location-helper .app build bundles stay out of wheels
        # (make_macos_wheel.py injects the prebuilt binary into macOS wheels);
        # Swift/plist sources still ship below for source wheels and local builds.
        "places/LOPLocation.app/**",
        "places/macos/LOPLocation.app/**",
    ]
    globs = _package_data_globs()
    assert "places/macos/*.swift" in globs
    assert "places/macos/*.plist" in globs
    tests = [relative for relative in _tree_files() if relative.endswith((".test.ts", ".test.tsx"))]
    assert tests, "no relay web unit tests found; this check would be vacuous"
    assert not [relative for relative in tests if _shipped(relative, globs)]
    # Nested directories too: the exclusion is not per-directory like the globs.
    assert any("/src/lib/" in relative for relative in tests)
    assert _shipped("mobile/web/src/i18n/keys.type-test.ts", globs)
    assert _shipped("mobile/web/src/lib/temporary.ts", globs)

    # The `"*"` key applies to every package, so a test file outside the relay
    # web would be dropped too; make that a decision, not a side effect.
    elsewhere = [
        path.relative_to(PACKAGE_DIR).as_posix()
        for pattern in ("*.test.ts", "*.test.tsx")
        for path in PACKAGE_DIR.rglob(pattern)
        if WEB_SRC not in path.parents and "node_modules" not in path.parts
    ]
    assert not elsewhere, f"test files outside mobile/web/src would be excluded too: {elsewhere}"


def test_parity_fixtures_follow_their_tests_out_of_the_wheel() -> None:
    """The ``*.parity.json`` cross-client fixtures are test data (2026-11-15:
    dropping them took main's slimmed wheel back under the 17.5 MiB budget).
    Pinned both ways: every fixture is excluded, no shipped source reads one
    (only the excluded tests and CI's condense-parity scripts do), the pin table
    beside them still ships, and the ``"*"`` reach cannot silently drop a
    ``*.parity.json`` outside the relay web's ``src/lib``."""
    globs = _package_data_globs()
    fixtures = [relative for relative in _tree_files() if relative.endswith(".parity.json")]
    assert fixtures, "no parity fixtures found; this check would be vacuous"
    assert not [relative for relative in fixtures if _shipped(relative, globs)]
    assert _shipped("mobile/web/src/lib/parity-sources.json", globs)

    readers = [
        path.relative_to(WEB_SRC).as_posix()
        for path in WEB_SRC.rglob("*")
        if path.is_file()
        and path.suffix in SOURCE_SUFFIXES
        and not _excluded(path.name)
        and re.search(r"""['"][^'"]*\.parity\.json['"]""", path.read_text(encoding="utf-8"))
    ]
    assert not readers, f"shipped sources name a parity fixture the wheel drops: {readers}"

    elsewhere = [
        path.relative_to(PACKAGE_DIR).as_posix()
        for path in PACKAGE_DIR.rglob("*.parity.json")
        if path.parent != WEB_SRC / "lib" and "node_modules" not in path.parts
    ]
    assert not elsewhere, f"parity fixtures outside mobile/web/src/lib dropped: {elsewhere}"


#: The ONE runtime-side definition allowed to read a translator sidecar: the
#: accessor `scripts/i18n/check.py` calls from a git checkout.
CONTEXT_ACCESSOR = PACKAGE_DIR / "i18n" / "catalogues.py"


def test_translator_context_sidecars_stay_out_of_the_wheel() -> None:
    """The ``*.context.json`` sidecars are authoring metadata (2026-11-15:
    ~184 KB compressed, the headroom merge trains needed under the 17.5 MiB
    budget). Pinned both ways: every sidecar is excluded while the message
    catalogues beside it still ship; no runtime module calls
    ``catalogues.context()`` (only ``scripts/i18n/check.py`` does, from git);
    namespace listing never surfaces a sidecar, so nothing served changes; and
    no shipped relay-web source imports one."""
    from local_operator.i18n import catalogues

    globs = _package_data_globs()
    sidecars = sorted(
        path.relative_to(PACKAGE_DIR).as_posix()
        for path in PACKAGE_DIR.rglob("*.context.json")
        if "node_modules" not in path.parts
    )
    assert any(s.startswith("i18n/catalogues/en/") for s in sidecars), "vacuous: no sidecars"
    assert not [s for s in sidecars if _shipped(s, globs)]
    assert _shipped("i18n/catalogues/en/tui.welcome.json", globs)
    # The `"*"` reach: only the catalogue tree and the relay web's lib hold one.
    assert all(
        s.startswith("i18n/catalogues/") or s.startswith("mobile/web/src/lib/") for s in sidecars
    ), sidecars

    callers = [
        path.relative_to(PACKAGE_DIR).as_posix()
        for path in PACKAGE_DIR.rglob("*.py")
        if path != CONTEXT_ACCESSOR
        and re.search(
            r"catalogues\.context\(|from [\w.]*catalogues import[^\n]*\bcontext\b",
            path.read_text("utf-8"),
        )
    ]
    assert not callers, f"runtime code reads a sidecar the wheel drops: {callers}"
    assert not [ns for ns in catalogues.namespaces("en") if ns.endswith(".context")]

    readers = [
        path.relative_to(WEB_SRC).as_posix()
        for path in WEB_SRC.rglob("*")
        if path.is_file()
        and path.suffix in SOURCE_SUFFIXES
        and not _excluded(path.name)
        and re.search(r"""['"][^'"]*\.context\.json['"]""", path.read_text(encoding="utf-8"))
    ]
    assert not readers, f"shipped sources name a context sidecar the wheel drops: {readers}"


def test_no_shipped_source_imports_an_unshipped_test_file() -> None:
    """The installed tree's `tsc -b` compiles whatever `src` holds; with the
    tests excluded, a non-test source importing one would fail that repair
    build with TS2307. Nothing does today; keep it that way."""
    problems = []
    for importer, spec in _imported_specs():
        if importer.endswith((".test.ts", ".test.tsx")):
            continue
        resolved = _resolve(WEB_SRC / importer, spec)
        if resolved is not None and _excluded(resolved.name):
            problems.append(f"{importer} imports {spec!r}")
    assert not problems, "shipped sources import excluded test files: " + ", ".join(problems)


def test_every_asset_the_sources_import_is_shipped() -> None:
    globs = _package_data_globs()
    problems: list[str] = []
    for importer, spec in _imported_specs():
        # An excluded importer (a `*.test.ts(x)`) is not in the installed tree,
        # so nothing there resolves its imports: `peer-cycles.test.ts` imports
        # `peer-cycles.context.json`, and both stay in git together.
        if _excluded(importer):
            continue
        resolved = _resolve(WEB_SRC / importer, spec)
        if resolved is None:
            problems.append(f"{importer} imports {spec!r}, which is not in the tree")
            continue
        try:
            relative = resolved.relative_to(PACKAGE_DIR).as_posix()
        except ValueError:
            problems.append(f"{importer} imports {spec!r}, which is outside the package")
            continue
        if not _shipped(relative, globs):
            problems.append(f"{importer} imports {spec!r}: {relative} matches no package-data glob")
    assert (
        not problems
    ), "an import the installed tree resolves has to resolve there too. Uncovered: " + "; ".join(
        problems
    )


def test_the_relaxed_resolver_still_reports_a_missing_asset(tmp_path: Path) -> None:
    """`_resolve` is SHARED by both asset checks, so the relaxation for a
    dotted basename is proven in BOTH directions: the shape it exists for
    resolves, and everything genuinely absent still comes back None. A resolver
    that answered for files that are not there would make the asset check a
    formality — which is the failure mode a relaxed helper invites."""
    (tmp_path / "present.ts").write_text("", encoding="utf-8")
    (tmp_path / "present.generated.ts").write_text("", encoding="utf-8")
    importer = tmp_path / "importer.tsx"

    assert _resolve(importer, "./present") is not None
    assert _resolve(importer, "./present.generated") is not None
    assert _resolve(importer, "./absent") is None
    assert _resolve(importer, "./absent.generated") is None
    assert _resolve(importer, "./absent.json") is None
    assert _resolve(importer, "../outside/either") is None

    # A Vite import-mode suffix names the SAME file: the known suffixes must
    # resolve, and the identical spec must still fail when the file is gone.
    # Without this pair, stripping a suffix would be untested in BOTH directions.
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert _resolve(importer, "./logo.png?inline") is not None
    assert _resolve(importer, "./absent.png?inline") is None
    assert _resolve(importer, "./logo.png?unknown-mode") is None
    assert _without_vite_query("./logo.png?inline") == "./logo.png"
    assert _without_vite_query("./logo.png?unknown-mode") == "./logo.png?unknown-mode"

    # The real tree, in the shape the relaxation was added for, and the same
    # shape when it names nothing.
    status = WEB_SRC / "projects-status.test.tsx"
    assert _resolve(status, "./projects-status.generated") is not None
    assert _resolve(status, "./projects-status.absent") is None


def test_the_shipping_checks_are_sensitive_to_the_files_they_watch() -> None:
    """A check is only as good as its ability to fail. Pin that the glob match
    rejects a name no glob covers, and that the `.d.mts` this round added is
    the glob — not the assertion — doing the work."""
    globs = _package_data_globs()
    # Package-relative: the globs are matched against the path BELOW
    # `local_operator/`, which is the shape `_tree_files()` and the asset check
    # both feed `_shipped`.
    declaration = "mobile/web/scripts/generate-projects-status.d.mts"
    assert _shipped("mobile/web/scripts/generate-projects-status.mjs", globs)
    assert _shipped(declaration, globs)
    assert not _shipped("mobile/web/scripts/build.log", globs)
    assert not _shipped("local_operator/mobile/web/scripts/generate-projects-status.mjs", globs)
    # Remove the glob this round added and the check must catch the file again.
    assert not _shipped(declaration, [glob for glob in globs if not glob.endswith(".d.mts")])


def test_the_checks_still_see_the_shape_that_broke() -> None:
    """Both checks derive from the tree, so a moved tree would make them pass
    by finding nothing. Pin that a source still imports a data asset."""
    assets = [
        (importer, spec)
        for importer, spec in _imported_specs()
        if Path(spec).suffix not in SOURCE_SUFFIXES
    ]
    assert assets, (
        "no shipped source imports a non-source asset any more; if the fixtures moved, "
        "these checks are now vacuous and need to follow them"
    )


def _gitignore_patterns(path: Path) -> list[str]:
    """The active patterns in a .gitignore, in file order."""
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return lines


def test_the_web_tree_mirrors_every_root_ignore_rule_it_can_defeat() -> None:
    """`!src/**/` un-ignores src's DIRECTORIES — the scanner needs the walk —
    and a directory rule is exactly what that defeats: without the mirror at the
    bottom of `mobile/web/.gitignore`, `mobile/web/src/build/` becomes visible
    again. The mirror is defined mechanically (every unanchored, non-negated
    root pattern), so this test is a comparison rather than a maintained list:
    add a rule to the root and this fails until the mirror matches."""
    root = _gitignore_patterns(REPO / ".gitignore")
    mirrored = set(_gitignore_patterns(WEB / ".gitignore"))
    # An unanchored pattern matches at any depth; a leading `/` or `!` changes
    # the meaning, and both are excluded here (the mirror is of the plain ones).
    unanchored = [p for p in root if not p.startswith(("/", "!"))]
    missing = [p for p in unanchored if p not in mirrored]

    assert not missing, (
        "mobile/web/.gitignore re-includes directories under src/ for Tailwind's scanner, so "
        "every unanchored rule from the repository root has to be restated after that (last "
        "match wins), or a path the root ignores becomes visible here. Missing: "
        + ", ".join(missing)
    )


#: The package.json scripts the installed `lop mobile install` repair runs:
#: `pnpm build` and its npm lifecycle hooks. Everything else in `scripts` is a
#: developer/CI check run from a git checkout.
BUILD_LIFECYCLE = ("prebuild", "build", "postbuild")

#: A static relative import between the `.mjs` scripts (`from "./x.mjs"`).
SCRIPT_IMPORT_RE = re.compile(r"""from\s+['"]\./(?P<name>[^'"]+\.mjs)['"]""")


def _build_chain_scripts() -> set[str]:
    """Every `scripts/*.mjs` the installed rebuild executes, derived from
    package.json (`node scripts/<x>.mjs` in a build-lifecycle command) plus the
    transitive closure of their static `./` imports."""
    commands = json.loads((WEB / "package.json").read_text(encoding="utf-8"))["scripts"]
    pending = [
        name
        for hook in BUILD_LIFECYCLE
        for name in re.findall(r"node\s+scripts/([\w.-]+\.mjs)", commands.get(hook, ""))
    ]
    reached: set[str] = set()
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        reached.add(name)
        source = (WEB / "scripts" / name).read_text(encoding="utf-8")
        pending.extend(match["name"] for match in SCRIPT_IMPORT_RE.finditer(source))
    return reached


def test_check_only_relay_scripts_stay_out_and_the_build_chain_ships() -> None:
    """The check-only `.mjs` scripts were dropped to keep the wheel under the
    17.5 MiB PR budget (pyproject's exclude-package-data note). Pin both
    directions: every script `pnpm build` reaches still ships (a missing one
    breaks the installed repair that clears the phone's 503), the five
    check-only scripts do not, and no shipped source imports one of them."""
    globs = _package_data_globs()
    chain = _build_chain_scripts()
    # Sensitivity: the derivation must find the known chain, or this is vacuous.
    assert {
        "check-i18n.mjs",
        "generate-theme-css.mjs",
        "palette-source.mjs",
        "inline-mark.mjs",
        "check-bundle.mjs",
    } <= chain
    for name in chain:
        assert _shipped(f"mobile/web/scripts/{name}", globs), name
    dropped = {
        "check-condense-parity-latest.mjs",
        "check-condense-parity-pinned.mjs",
        "check-condense-parity-pinned.node-check.mjs",
        "check-i18n.node-check.mjs",
        "contrast-contract.mjs",
    }
    assert not dropped & chain
    for name in dropped:
        assert (WEB / "scripts" / name).is_file(), name
        assert not _shipped(f"mobile/web/scripts/{name}", globs), name
    # The patterns match by basename across the whole package: pin that the
    # dropped names exist nowhere else under local_operator/.
    for pattern in ("*check-condense-parity-*.mjs", "*.node-check.mjs", "*contrast-contract.mjs"):
        hits = [
            path.relative_to(PACKAGE_DIR).as_posix()
            for path in PACKAGE_DIR.rglob("*.mjs")
            if fnmatch.fnmatchcase(path.name, pattern) and "node_modules" not in path.parts
        ]
        assert hits and all(hit.startswith("mobile/web/scripts/") for hit in hits), hits
    importers = [spec for _importer, spec in _imported_specs() if Path(spec).name in dropped]
    assert not importers, importers
