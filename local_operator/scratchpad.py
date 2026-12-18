"""``scratchpad://`` — this session's own scratch area, addressed as a URL.

Why this module exists
----------------------
An agent needs somewhere to put its OWN intermediate work: a benchmark's raw
numbers, a scratch list, a throwaway script, a long tool result it wants to keep
across turns. Without a designated place it litters the user's working
directory, and the litter is indistinguishable from an output the user asked
for. ``scratchpad://`` names that place: one scheme served by the EXISTING
``read``/``write``/``edit`` tools (footprint rung 1 — no new tool, no new
schema), rooted in the session directory every host already creates.

The name is the AREA, not an artefact type. ``notes`` could not cover a ``.csv``
or a one-off ``.py``, and it reads as the deliverable the user asked for;
``scratch`` alone is already this codebase's word for the OS temp directory.
``scratchpad`` is the ecosystem's word for a session-scoped, user-browsable
folder the agent works in and keeps off the user's disk.

Scratch belongs to the SESSION, not the user and not the process: it lives at
``<session dir>/scratchpad`` so the existing session cleanup and retention
passes reclaim it with zero new deletion code. This module therefore contains
no removal of any kind; see ``tests/unit/session/test_no_session_deletion.py``.

Grammar and its two layers of safety
------------------------------------
The URL is validated twice, and the second layer is the authority:

1. Segment validation — absolute paths, ``..`` segments and dotfiles are
   refused by name, so the common mistake gets a sentence that says what is
   wrong. The shape mirrors ``local_operator/skills/protocol.py`` so the
   harness keeps ONE grammar for URL-addressed trees.
2. ``resolve()`` + containment — the joined path is fully resolved and must
   stay under the resolved scratchpad root. This is what actually stops a
   SYMLINK inside the folder pointing at ``~/.ssh``, and what keeps the Windows
   backslash case safe. It deliberately does NOT go through
   ``_resolve_workspace_path``, which is where the ``[outside workspace]``
   approval escalation lives: a scratch file is outside the working directory
   by construction and must never raise that escalation.

The name lives in ONE place
---------------------------
:data:`SCRATCHPAD_NAMESPACE` is the only occurrence of the name in this module's
logic: the URL prefix and the on-disk directory name are both derived from it,
and the parser compares the URL's scheme against it rather than against a
hardcoded literal. Renaming the protocol is that token plus the prose in the
guide and the system prompt.
"""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

from local_operator.session.retention import SESSIONS_DIRNAME

#: The name of the scheme, and the ONLY place it appears in code. Everything
#: else — the URL prefix, the directory name, the messages below — is derived
#: from it, so a rename cannot leave the tools reading one address while
#: writing another.
SCRATCHPAD_NAMESPACE = "scratchpad"

#: The URL prefix ``read``/``write``/``edit`` recognise. Compared with
#: ``str.startswith`` on the raw argument, which is what keeps the branch cheap
#: enough to sit above the generic internal-URL catch-all.
SCRATCHPAD_SCHEME = f"{SCRATCHPAD_NAMESPACE}://"

#: Directory name under a session directory. Derived from the same token.
SCRATCHPAD_DIRNAME = SCRATCHPAD_NAMESPACE

#: The environment variable that carries this session's scratchpad ROOT into a
#: child process — the ``bash`` tool's shell and the ``eval`` worker — as an
#: absolute path.
#:
#: WHY A PATH AND NOT JUST THE SCHEME. An agent needs an absolute path BEFORE it
#: can create anything: ``mktemp -d``, ``nohup … > log``, ``sys.path.insert(0,
#: dir)``. With ``scratchpad://`` alone the only way to learn that path is to
#: write a file first and read the receipt — one extra round trip that ``/tmp``
#: does not cost, and the reason the scheme lost the shell channel by ~9:1
#: (measured 2026-09-21 over 400 transcripts: 8,766 shell calls created scratch
#: under a temp root, against 44 that reached the scratchpad).
#:
#: THREE ARMS, the same rule ``agent_shell.MAY_DELEGATE_ENV`` is signed with,
#: and signed from the same spawn sites. Set to this session's root when it has
#: one; CLEARED (the empty string) when the name is inherited from the launcher
#: and this session has none; NOT WRITTEN AT ALL otherwise. The clear is what
#: keeps a nested session from writing into its PARENT's scratchpad: a child's
#: environment starts as a copy of the harness's own in ``shell_env``'s default
#: ``inherit`` mode, so an inherited path would survive a child that has no
#: scratchpad of its own and hand it somewhere it must not write. Unlike the
#: delegation allowance the NAME is not a mechanism — knowing it grants nothing —
#: so the omit arm exists only so a session without a scratchpad is not handed a
#: variable it would then read as empty and have to interpret.
SCRATCHPAD_PATH_ENV = "LOCAL_OPERATOR_SCRATCHPAD"

#: The one message every scratchpad operation returns on a host that has no
#: session directory. The fallback it names is the guide's: a real temporary
#: directory, NEVER the working directory — "just put it in the workspace" is
#: the littering this whole scheme exists to prevent, so the refusal must not
#: recommend it.
SCRATCHPAD_UNAVAILABLE = (
    f"{SCRATCHPAD_SCHEME} is unavailable here: this session has no scratchpad "
    "directory (a host with no session, or an --train agent directory). Keep scratch "
    "out of the user's working directory: use a temporary directory instead "
    "(`bash mktemp -d`), or ask where the user wants the file."
)


class ScratchpadPathError(ValueError):
    """A ``scratchpad://`` URL that is malformed or escapes the scratchpad root.

    A ``ValueError`` so callers that only guard broad shapes still catch it,
    and a named class so the tools can turn it into an ``invalid arguments``
    result (the model's fault) instead of a failure (the machine's).
    """


class ScratchpadContentError(ValueError):
    """A well-formed URL pointed at material the pad does not keep.

    A DIFFERENT fault from :class:`ScratchpadPathError`, and the distinction is
    the reason for a second class. That one is about the ADDRESS: a URL that is
    malformed or escapes the root, refused whatever happens to be at the end of
    it. This one is about the CONTENT: the address is valid and resolves inside
    the root, and what the caller wants to put there is build output, a
    dependency tree or an archive rather than scratch. There is always an
    alternative to name here — the material has a home, it simply is not this
    one — so every message raised with this class must say WHERE the material
    belongs. A path error has no such alternative to offer, which is why the
    two must not be merged into one refusal.

    A ``ValueError``, like the path error and for the same two reasons: a
    caller that only guards broad shapes still catches it, and it is the
    model's fault, so the tools turn it into an ``invalid arguments`` result
    rather than a failure.
    """


class ScratchpadTarget(NamedTuple):
    """One parsed scratchpad URL. ``path`` is absolute and inside the root."""

    path: Path
    #: The URL named a directory: the bare root, ``scratchpad://.``, or a
    #: trailing ``/``. ``read`` turns this into a listing; the mutating tools
    #: refuse it, because a file needs a name.
    directory: bool


def scratchpad_root(session_dir: Path | str | None) -> Path | None:
    """``<session dir>/scratchpad`` for a session-store directory, else ``None``.

    ``None`` for a directory that is not directly under ``sessions/``. An
    ``--train`` run keeps its transcript in ``<config_dir>/agents/<id>/``, and
    ``AgentRegistry.export_agent`` zips an agent directory whole and publishes
    it to the Agent Hub — a scratch folder there would ship to strangers. The
    predicate is the one retention already uses (``session/retention.py``), so
    "is this a session store directory" has a single answer on this machine.
    """
    if session_dir is None:
        return None
    try:
        directory = Path(session_dir)
    except TypeError:
        # A host that passed something path-like-but-not: treat it as absent
        # rather than failing the turn, matching how the session's id
        # derivation tolerates a transcript with no directory.
        return None
    if directory.parent.name != SESSIONS_DIRNAME:
        return None
    return directory / SCRATCHPAD_DIRNAME


def scratchpad_dir_of(context: object | None) -> str | None:
    """The scratchpad root a live tool context carries, or ``None``.

    ``""`` is treated as absent rather than as a path: ``Path("")`` is the cwd,
    which would silently make the whole working directory the session's scratch
    area. Duck-typed rather than annotated as ``ToolContext`` because the
    ``tests/e2e`` doubles are not one, and a bare attribute access would make
    them raise.
    """
    raw = getattr(context, "scratchpad_dir", None)
    if not isinstance(raw, str) or not raw:
        return None
    return raw


def scratchpad_env_injection(scratchpad_dir: str | None) -> dict[str, str]:
    """The three-arm :data:`SCRATCHPAD_PATH_ENV` write for a child environment.

    See :data:`SCRATCHPAD_PATH_ENV` for why the arms are what they are. The root
    is a PARAMETER rather than a read of this process's environment because the
    caller is the code that knows which session it is spawning for — one process
    holds several child sessions, and the ``eval`` worker in particular is spawned
    per ``session_key``. The only environment read here is the presence test that
    chooses between the clear and the omit, and that test is exactly the right
    one: it asks whether THIS process inherited the name from whatever launched
    it, which is the fact that decides whether a child would carry a stale path
    with nothing to clear it. An injection survives ``shell_env``'s strict mode
    by construction, so the arm that is written is the arm the child sees.
    """
    if scratchpad_dir:
        return {SCRATCHPAD_PATH_ENV: str(scratchpad_dir)}
    if SCRATCHPAD_PATH_ENV in os.environ:
        return {SCRATCHPAD_PATH_ENV: ""}
    return {}


def ensure_scratchpad_dir(scratchpad_dir: str | None) -> str | None:
    """``scratchpad_dir`` with its directory created, or ``None`` when there is none.

    Called by the two places that HAND A PAD TO A CHILD — the ``bash`` tool and the
    ``eval`` worker — so the path those processes are told is one they can write to
    on the first try. It has to be created somewhere, and this is the only moment
    that both needs it and can be sure the session directory exists: the tools that
    take the scheme (``write``/``edit``) make their own parents, while a SHELL
    cannot, so before this a fresh session's first ``> "$LOCAL_OPERATOR_SCRATCHPAD/
    x.log"`` was ``No such file or directory`` and ``mktemp -d
    "$LOCAL_OPERATOR_SCRATCHPAD/rig.XXXXXX"`` was ``mkdtemp failed`` — at exactly
    the moment the export exists to keep the work out of ``/tmp``, so the recovery a
    model reaches for under that error was the behaviour the export prevents.
    Measured when this was found: 420 of this machine's 8,109 session directories
    had no ``scratchpad/`` at all, and ``read scratchpad://`` answers ``(0 entries)``
    for a missing root rather than an error, so nothing surfaced it.

    Deliberately NOT done where the session derives the path
    (``Session._scratchpad_dir``): that runs during construction, and
    ``Transcript(defer_materialise=True)`` exists so a speculative runtime leaves
    nothing on disk — a mkdir there breaks a pinned invariant
    (``test_birth_selection_is_durable_only_when_work_is_admitted``).

    Idempotent (``exist_ok=True`` is one ``mkdir`` syscall beside a spawn that is
    orders of magnitude dearer), and a failure is SWALLOWED: a session whose
    directory cannot be written to must still get its command run — the tool that
    uses the path reports its own error — and a mkdir is not a reason to refuse.
    """
    if not scratchpad_dir:
        return None
    with contextlib.suppress(OSError):
        Path(scratchpad_dir).mkdir(parents=True, exist_ok=True)
    return scratchpad_dir


def parse_scratchpad_url(url: str, root: Path) -> ScratchpadTarget:
    """Resolve one ``scratchpad://`` URL; raise :class:`ScratchpadPathError`.

    ``root`` is the scratchpad root itself (what :func:`scratchpad_root`
    returns), not the session directory.
    """
    parts = urlsplit(url)
    # Compared against the CONSTANT, never a literal: a hardcoded spelling here
    # is what makes a rename half-apply, leaving every URL rejected with an
    # error that reads as nonsense.
    if parts.scheme != SCRATCHPAD_NAMESPACE:
        raise ScratchpadPathError(f"Invalid scratchpad URL '{url}': not a {SCRATCHPAD_SCHEME} URL")
    if not url.startswith(SCRATCHPAD_SCHEME):
        # ONE case rule, and it is the caller's: this harness dispatches on the
        # typed prefix (`str.startswith` in the tools), so a URL that only
        # *parses* as the right scheme — ``SCRATCHPAD://x``, which urlsplit
        # lower-cases — is refused HERE naming the spelling it should have used,
        # rather than being accepted here and then rejected elsewhere as a
        # stranger scheme, which read as a contradiction (review round 1, R7).
        raise ScratchpadPathError(
            f"Invalid scratchpad URL '{url}': the scheme must be written exactly "
            f"'{SCRATCHPAD_SCHEME}' — lower-case, with the '//'"
        )
    if parts.query or parts.fragment:
        # A '?' or '#' would silently truncate the name, so the file the agent
        # asked for and the file it got would differ with no signal.
        raise ScratchpadPathError(
            f"Invalid scratchpad URL '{url}': '?' and '#' open a query or fragment; "
            "percent-encode them ('%3F', '%23') to name a file that contains one"
        )
    # Unquote BEFORE splitting, so an encoded separator ('%2F') becomes a real
    # segment boundary and is validated as one rather than riding through as
    # part of a file name.
    raw = unquote(parts.netloc + parts.path)
    if raw.startswith(("/", "\\")):
        raise ScratchpadPathError(f"Invalid scratchpad URL '{url}': absolute paths are not allowed")
    if "://" in raw:
        # A scheme in the REMAINDER is a URL inside a URL: ``scratchpad://notes://x``
        # would otherwise be accepted and materialise ``<root>/notes:/x`` — a
        # directory named after a URL that means something other than it spells,
        # inside the one folder this module promises holds the agent's own files
        # (round 2, Q6). The unquote above already treats ``%2F`` as a real
        # segment boundary; this is that rule for the scheme separator, and it is
        # why the test is on ``://`` and not on ``:`` — a single colon is a legal
        # POSIX filename character (``a:b.txt`` writes, and a test pins that).
        nested = raw.split("://", 1)[0].lstrip("/") or raw
        raise ScratchpadPathError(
            f"Invalid scratchpad URL '{url}': '{nested}://' is a URL, not a file name; "
            f"a {SCRATCHPAD_SCHEME} URL takes a plain name or path after the scheme"
        )
    segments = [segment for segment in raw.split("/") if segment not in ("", ".")]
    if any(segment == ".." for segment in segments):
        raise ScratchpadPathError(f"Invalid scratchpad URL '{url}': '..' segments are not allowed")
    if any(segment.startswith(".") for segment in segments):
        # Dotfiles are neither listed nor read: the listing skips them, so
        # accepting one here would let the agent read a name it can never see.
        raise ScratchpadPathError(
            f"Invalid scratchpad URL '{url}': dotfiles are not listed and cannot be read"
        )

    base = _resolve_scratchpad(root, url)
    target = _resolve_scratchpad(base.joinpath(*segments), url) if segments else base
    if not target.is_relative_to(base):
        # The authority for traversal: reached when a component of the path (a
        # symlink, on POSIX) resolves outside the root even though every
        # segment was legal.
        raise ScratchpadPathError(
            f"Invalid scratchpad URL '{url}': escapes the scratchpad directory"
        )
    # The directory marker is read off the UNQUOTED string, not off
    # ``parts.path``: ``scratchpad://logs%2F`` is a directory URL whose last
    # character is not a slash until it is unquoted, so testing the quoted form
    # silently answered "that file does not exist" for a folder (R6).
    return ScratchpadTarget(target, directory=not segments or raw.endswith("/"))


def _resolve_scratchpad(path: Path, url: str) -> Path:
    """``Path.resolve()`` with every failure mode folded into the parse error.

    A symlink loop raises ``RuntimeError`` on 3.12/3.13 and returns an
    unresolved path on 3.14, a missing parent raises nothing at all, and a NUL
    byte in a segment raises ``ValueError`` — so the failure the containment
    check must not miss is normalised HERE rather than allowed to escape as a
    bare ``OSError`` (or, for the NUL, a traceback and an execution fault) from
    inside ``read``. ``_resolve_workspace_path`` catches the same triple for the
    same reason (review round 1, R2/Q2).
    """
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ScratchpadPathError(
            f"Invalid scratchpad URL '{url}': cannot be resolved ({exc})"
        ) from exc


# ---------------------------------------------------------------------------
# Content policy: the pad keeps scratch, not build output
# ---------------------------------------------------------------------------
# Why a policy is here at all, measured on this machine 2026-09-22: the session
# store's scratchpads held 34.8 GB, and 34.6 GB of that belonged to sessions
# which had already ENDED. The bytes were not the notes, scripts and rendered
# frames the scheme exists for. They were 7.6 GB of compiled output
# (.o/.map/.a), 6.5 GB of node_modules, 5.7 GB of extensionless binaries and
# 2.6 GB of git packs, against 3.4 GB of intended material. Nothing refused any
# of it, so a build tree written through the pad cost exactly what a note cost —
# and because a pad is reclaimed only when its session goes away, that cost was
# paid in full and then thrown away: the material was unreachable the moment the
# session ended. Hence a REFUSAL at the write, naming where the material belongs
# instead. Not a size report afterwards, and never a deletion — this module
# removes nothing (see its docstring), and a policy that deleted would be free to
# reap a pad whose owner is still working in it.
#
# The test is a SHAPE, in the name and in the size, and deliberately nothing
# else, because that is all a refusal can rest on without reading the payload: a
# segment shaped like a build or dependency tree, a basename shaped like a
# compiled artefact, an archive, a model or a versioned library, a payload too
# large for one write, or a pad already holding too much for any. The shapes are
# MATCHED rather than listed because a list is a guess about shape, and the 34.8
# GB was made of the guesses nobody made (``cmake-build-debug/``, ``bazel-out/``,
# ``_build/``, ``*-cache/``, a versioned ``libfoo.so.1.2``); the pad-total ceiling
# below is the backstop for the shapes no name rule can reach at all, the 4.94 GB
# ``node_modules`` included. Everything the pad is FOR survives — a 20 MB shaped
# CSV, a rendered frame, notes, a one-off script, a benchmark table.

#: Path SEGMENTS refused wherever they appear BELOW the pad root: the build
#: trees, dependency stores and caches of the toolchains this fleet runs. These
#: are the COMMON CASES of the shape rule below rather than the rule itself —
#: kept as names because they are what a caller actually types, so the refusal
#: can name the directory it found.
#:
#: Ambiguous names are left OUT on purpose (``objects``, ``bin``, ``lib``): a
#: refusal that fires on a name an agent legitimately meant as scratch teaches
#: it to route around the pad, which is how the user's own working tree ends up
#: holding the litter instead.
#:
#: The dot-prefixed entries are already unreachable through a URL — the parser
#: refuses every dotfile segment — and are listed anyway so the policy is stated
#: in one place for a path that arrives from anywhere else.
#:
#: Membership is CASE-INSENSITIVE, because the volume it runs on is not: APFS is
#: case-insensitive, so ``NODE_MODULES`` IS ``node_modules`` on disk, the same
#: directory one keystroke away, and a spelling-exact rule would refuse only the
#: spelling the author happened to type. No legitimate scratch name differs from
#: a refused one by case alone, so the fold costs no false refusal — and both
#: arms of the policy fold, so neither can drift from the other.
SCRATCHPAD_REFUSED_SEGMENTS: frozenset[str] = frozenset(
    {
        "node_modules",
        "bower_components",
        "vendor",
        "target",
        "build",
        "dist",
        "out",
        "obj",
        ".next",
        ".nuxt",
        ".svelte-kit",
        ".turbo",
        ".parcel-cache",
        ".pnpm-store",
        ".venv",
        "venv",
        "site-packages",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".gradle",
        ".m2",
        "Pods",
        "DerivedData",
        ".terraform",
        ".lake",
        # Go's build cache has no hyphen-qualified spelling when a task points
        # GOCACHE at a pad-local directory (`GOCACHE=$PAD/.gocache`); the
        # `go-build`/`go-cache` spellings are already caught by the suffix rule.
        ".gocache",
        "gocache",
        ".git",
    }
)

#: :data:`SCRATCHPAD_REFUSED_SEGMENTS` folded, which is what membership is
#: actually tested against. The set above keeps each toolchain's own spelling
#: because that is how it is read; folding here rather than spelling the names
#: twice in lower case is what keeps the two from drifting apart.
_REFUSED_SEGMENTS_FOLDED: frozenset[str] = frozenset(
    name.lower() for name in SCRATCHPAD_REFUSED_SEGMENTS
)

#: The same tokens as BOUNDARY prefixes: a segment that IS a token, or that
#: BEGINS with one up to a ``.`` (``build.old``, ``node_modules.bak``).
#:
#: WHY A BOUNDARY, AND WHY NOT THE HYPHEN. The shapes a name-exact list misses
#: are the QUALIFIED trees, and a dot is the one separator a hyphenated word does
#: not continue through. A hyphen does, in both directions: ``build-report.csv``
#: and ``node_modules-notes.md`` are a report and a note that merely begin with a
#: token and must stay scratch, while the hyphenated BUILD trees are caught as the
#: qualifiers they end in (below) or as one of the two lead-ins (below that).
#: ``build-debug`` therefore stays allowed, and that is the known cost of the
#: boundary rather than an oversight.
_REFUSED_SEGMENT_BOUNDARIES: tuple[str, ...] = tuple(
    f"{name}." for name in sorted(_REFUSED_SEGMENTS_FOLDED)
)

#: A segment that ENDS WITH one of these: a build tree or a cache QUALIFIED by
#: what it is (``cmake-build-debug``'s siblings — ``foo-build``, ``_build``,
#: ``repo-cache``), the two packaging metadata directories, and a dSYM.
#:
#: ``.dsym`` belongs here rather than among the file suffixes below because a dSYM
#: is a DIRECTORY: the suffix arm judges the basename alone, so ``Foo.app.dSYM/…``
#: would be allowed by its leaf, while the segment rule sees the bundle itself at
#: whatever depth it appears.
SCRATCHPAD_REFUSED_SEGMENT_SUFFIXES: tuple[str, ...] = (
    "-build",
    "_build",
    "-cache",
    "-out",
    "-dist",
    ".egg-info",
    ".dist-info",
    ".dsym",
)

#: A segment that STARTS WITH one of these, exactly: the two build systems whose
#: trees are qualified with a HYPHEN — ``cmake-build-debug``, ``bazel-out``,
#: ``bazel-bin`` — which is the one continuation the boundary rule above allows
#: on purpose for an ordinary name.
SCRATCHPAD_REFUSED_SEGMENT_LEADINS: tuple[str, ...] = ("cmake-build-", "bazel-")


def _is_refused_segment(segment: str) -> bool:
    """Whether one path segment is shaped like a build tree or a dependency store."""
    folded = segment.lower()
    return (
        folded in _REFUSED_SEGMENTS_FOLDED
        or folded.startswith(SCRATCHPAD_REFUSED_SEGMENT_LEADINS)
        or folded.endswith(SCRATCHPAD_REFUSED_SEGMENT_SUFFIXES)
        or folded.startswith(_REFUSED_SEGMENT_BOUNDARIES)
    )


#: File-suffix TOKENS refused below the pad root: compiled artefacts, build
#: intermediates, archives, disk images, executables and model weights. None of
#: these has a reading as scratch, and the non-image ones have no text to return
#: through the scheme either (``read`` refuses their bytes as text), so a pad
#: copy is unreadable as well as heavy.
#:
#: Compared case-insensitively, like the segments above: an extension is a
#: well-known token whose canonical spelling is lower case, and the same archive
#: arrives spelled ``ZIP`` from whatever tool upper-cased it.
SCRATCHPAD_REFUSED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".o",
        ".obj",
        ".a",
        ".lib",
        ".so",
        ".dylib",
        ".dll",
        ".rlib",
        ".rmeta",
        ".class",
        ".jar",
        ".pyc",
        ".pyo",
        ".whl",
        ".egg",
        ".zip",
        ".tar",
        ".tgz",
        ".gz",
        ".bz2",
        ".xz",
        ".zst",
        ".7z",
        ".rar",
        ".dmg",
        ".iso",
        ".img",
        ".bin",
        ".exe",
        ".wasm",
        ".onnx",
        ".pt",
        ".pth",
        ".safetensors",
        ".gguf",
        ".model",
        ".ckpt",
    }
)

#: The COMPOUND suffixes a single token cannot express, kept apart so the refusal
#: can name the archive the caller actually typed — ``foo.tar.gz``, not ``foo.gz``,
#: which the plain ``.gz`` would refuse too while naming the wrong half of it.
SCRATCHPAD_REFUSED_MULTIPART_SUFFIXES: tuple[str, ...] = (
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tar.zst",
)

#: :data:`SCRATCHPAD_REFUSED_SUFFIXES` in a FIXED order and after the compound
#: ones, because the arm returns the first token that matches and the message
#: names that token — and a ``frozenset`` has no order to depend on.
_REFUSED_SUFFIXES_ORDERED: tuple[str, ...] = SCRATCHPAD_REFUSED_MULTIPART_SUFFIXES + tuple(
    sorted(SCRATCHPAD_REFUSED_SUFFIXES)
)


def _refused_suffix(basename: str) -> str | None:
    """The refused suffix token ``basename`` ends with, or ``None``.

    Judged on the case-folded BASENAME rather than on ``Path.suffix``, which two
    of the shapes this policy exists for both defeat: ``Path('foo.tar.gz').suffix``
    is ``.gz`` alone, and ``Path('libfoo.so.1.2').suffix`` is ``.2``, so a
    suffix-exact rule never sees the ``.tar`` or the ``.so`` at all. The versioned
    spelling is reached by stripping trailing dot-separated digit groups first
    (``libfoo.so.1.2`` -> ``libfoo.so``), and the strip is also why ``notes.2`` and
    ``rows.csv.1`` stay scratch: what is left after it is what gets judged, and it
    is not refused. A versioned DYLD needs no help from the strip —
    ``libbar.1.dylib`` still ends in the token.
    """
    folded = basename.lower()
    for name in (folded, _without_version_groups(folded)):
        for token in _REFUSED_SUFFIXES_ORDERED:
            if name.endswith(token):
                return token
    return None


def _without_version_groups(name: str) -> str:
    """``name`` without trailing ``.digits`` groups: ``libfoo.so.1.2`` -> ``libfoo.so``."""
    while (dot := name.rfind(".")) > 0 and name[dot + 1 :].isdigit():
        name = name[:dot]
    return name


#: The most a single ``write`` may put in a pad, in bytes. Set far above real
#: scratch on purpose — the largest artefact the audit found that the scheme
#: exists FOR was a shaped CSV orders of magnitude below it, and a rendered frame
#: is smaller still — so this catches a dump rather than shaping legitimate work.
#: A per-write ceiling; the pad's own total (below) is the other half of the size
#: policy.
SCRATCHPAD_MAX_WRITE_BYTES = 32 * 1024 * 1024

#: The most a pad may HOLD, in bytes, before every further write is refused.
#:
#: This is the BACKSTOP, and it is the arm that does not guess: every name rule
#: above is an inference from a shape, and the 34.8 GB was mostly shapes nobody
#: had inferred. A total is a fact about the pad itself, so it catches whatever
#: filled it — including the 4.94 GB ``node_modules`` even had its name never
#: been listed. Set far above any pad this scheme exists for (the intended
#: material across the WHOLE fleet's pads measured 3.4 GB before this policy, so
#: a quarter of a gigabyte in ONE pad is still generous), because a backstop that
#: refuses real work is one the fleet routes around.
SCRATCHPAD_TOTAL_BUDGET_BYTES = 256 * 1024 * 1024

#: The bounds of the configurable cap (``session.scratchpad.max_bytes``), in
#: bytes. The FLOOR is not zero on purpose: a pad is the destination the
#: refusal sentence sends work to, so a cap that leaves no room would make the
#: scheme unusable rather than safer. The CEILING is the shipped default times
#: 32 — a pad holding this much is a tree by any measure, and a cap above it
#: would only exist to let one session exhaust the disk before the entry cap
#: fires. The settings row carries the same pair, and
#: ``test_settings_io`` pins the two spellings to each other.
SCRATCHPAD_MAX_BYTES_FLOOR = 16 * 1024 * 1024
SCRATCHPAD_MAX_BYTES_CEILING = 8 * 1024 * 1024 * 1024


def scratchpad_size_text(value: int, *, attributive: bool = False) -> str:
    """``value`` in the unit its reader parses without dividing.

    MiB once the value is at least one — FLOORED, so a ``≥`` claim never
    overstates the walk's lower bound — and bytes below that, which is where a
    test-scale pad lives and where ``0 MiB`` would be a worse sentence than the
    number itself. ``attributive`` spells the bytes arm as the noun modifier
    (``8,191-byte``) that "over its ___ budget" needs; the MiB arm needs no
    separator (``256 MiB budget``).

    This display helper lives beside the budget policy because both the shell
    audit and the write crossing advisory need the SAME rendering; the policy
    thresholds themselves stay exact bytes.
    """
    mib = 1024 * 1024
    if value >= mib:
        return f"{value // mib:,} MiB"
    return f"{value:,}-byte" if attributive else f"{value:,} bytes"


def scratchpad_budget_bytes() -> int:
    """The pad's total cap in bytes: the configured value, else the DEFAULT.

    ``session.scratchpad.max_bytes`` is read through the same
    ``ConfigManager.get_nested_value`` tuple the settings registry writes, on
    EVERY call rather than cached: the value is what a running session's next
    write must obey, and a cache would make an operator's edit invisible until
    a relaunch — the promise the row's LIVE scope makes.

    The module constant is returned when the key is absent or unusable, and it
    is read through the module global at call time so a test that patches
    ``SCRATCHPAD_TOTAL_BUDGET_BYTES`` (all the budget fixtures do) keeps
    steering every arm. An int outside the documented range is CLAMPED rather
    than ignored: the floors and ceilings are the reader's defence against a
    hand-edited ``config.yml``, and honouring the direction the value asks for
    is what keeps a smaller (safer) cap mean what it says.

    Import-light by construction: ``config``/``paths`` are imported lazily
    because this module is loaded on the write path of every tool and the
    budget is only consulted when a pad is actually addressed.
    """
    try:
        from local_operator.config import ConfigManager
        from local_operator.paths import config_dir

        configured = ConfigManager(config_dir()).get_nested_value(
            ("session", "scratchpad", "max_bytes"), None
        )
    except Exception:  # noqa: BLE001 — an unreadable config keeps the default
        return SCRATCHPAD_TOTAL_BUDGET_BYTES
    if isinstance(configured, bool) or not isinstance(configured, int):
        return SCRATCHPAD_TOTAL_BUDGET_BYTES
    return max(SCRATCHPAD_MAX_BYTES_FLOOR, min(SCRATCHPAD_MAX_BYTES_CEILING, configured))


#: How many directory entries the budget walk visits before it stops and refuses
#: anyway. The walk runs on EVERY write and its input is a tree the caller may have
#: filled by accident, so it must be BOUNDED — and the bound is an entry count
#: rather than a timeout because a count is the same on every machine.
#:
#: 20,000 is two orders of magnitude past the tens of entries a pad holds, so a
#: walk that reaches it has found a tree, which is the shape being refused; the
#: WORK is bounded with it. The BOUND is not the whole cost, though, and the
#: honest ceiling is per write rather than per pad: measured on this host at
#: 10.5-42 us per entry under fleet load (11.1 us over a directory of 20,000,
#: 223 ms; 29.2 us over one of 19,999, 744 ms for the check), of which 584 ms
#: was the bare scandir+lstat floor (17.3 ms with no stats at all) — so the walk
#: adds essentially nothing over reading the directory, the spread is load rather
#: than the walk, and a pad just UNDER the cap pays it on every write.
SCRATCHPAD_BUDGET_SCAN_ENTRIES = 20_000

#: The soft warning fires only on the write that carries a pad across this
#: percentage. Three quarters leaves real runway for the agent to clean up before
#: the hard cap refuses a write, without advising on routine small pads.
SCRATCHPAD_SOFT_WARNING_PERCENT = 75

#: The sentence EVERY content refusal ends with: where the material DOES belong.
#: A refusal that only says no sends the agent to the next-worst place — the
#: user's working directory — which is the littering the scheme exists to
#: prevent, so the alternative is part of the refusal rather than a note beside
#: it. It is built to read after every arm: the segments, the extensions, the
#: ceiling and the unplaceable path each end with it and add no tail of their own,
#: because a second copy of the alternatives inline is a second copy that drifts.
#: Hence it names each home by the material rather than by the rule that refused
#: it — a large shaped extract is not build output, and a sentence that called it
#: that would send the caller to the wrong place. ``mktemp -d`` with no template
#: lands in ``$TMPDIR``, NOT ``/tmp``: macOS's ``com.apple.tmp_cleaner`` prunes
#: ``/tmp`` entries older than three days, so a template carrying that directory
#: is the one way to put a live session's scratch under a reaper. The worktree
#: is SITED because a bare ``<path>`` read as "any path", the pad included: 33
#: worktrees sat in session pads by 2026-11-13, where the guard never grants
#: ledger ownership (the state root is excluded), so their creators could not
#: remove them as their own.
SCRATCHPAD_ELSEWHERE = (
    "The pad is for scratch you will read back in this session: a dependency tree or build "
    "output belongs in a git worktree (`git worktree add <repo>/.worktrees/<name>`, never "
    "in a pad), and a throwaway binary, an archive or an oversized extract in "
    "`bash mktemp -d`, which lands in $TMPDIR rather than /tmp."
)

#: The SAME alternative said shorter, for the sentence whose audience is a
#: card row rather than prose: where :data:`SCRATCHPAD_ELSEWHERE` costs 302
#: cells, this costs 60.
#:
#: It exists because the two tails are drawn for different readers. Every
#: :data:`SCRATCHPAD_ELSEWHERE` consumer is a ``write``/``edit`` REFUSAL — read
#: as prose and whole — while :func:`scratchpad_refusal`'s line is painted as a
#: captured row in a TUI card bounded by rows and cells (design review round 1,
#: D1: the long tail started past cell 140 on those lines, past every standard
#: width; since the ``[scratch]``-led carve-out those rows wrap inside
#: ``REASON_MAX_ROWS``/``REASON_MAX_CELLS``, review round 2, so the short tail
#: is what keeps the whole sentence inside that budget). So the audit sentence
#: composes the same refused-name CLAUSE — the finding and the rule, which must
#: never drift — with one of the short tails below, and the refusals keep the
#: long one: the tails differ only in how much of the alternative is spelled
#: out, never in what was refused or why.
SCRATCHPAD_ELSEWHERE_SHORT = "build/dependency trees belong in a git worktree, not the pad"

#: The suffix arm's own short tail, and it is its own because the tree remedy
#: points an archive at the wrong home: this arm's material — compiled,
#: archived and model artefacts — is what :data:`SCRATCHPAD_ELSEWHERE`'s long
#: tail files under "a throwaway binary, an archive", sent to ``bash mktemp
#: -d`` rather than a git worktree (design review round 2, D1-r2, whose frame
#: showed the shared tree tail landing on the archive arm). Same scale as
#: :data:`SCRATCHPAD_ELSEWHERE_SHORT` — 70 cells against 60 — so the composed
#: line stays inside the card's budget the same way, and the same discipline:
#: the finding leads, the home follows, never the other way round.
SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT = (
    "a throwaway binary or archive belongs in `bash mktemp -d`, not the pad"
)


def _relative_parts(path: Path, root: Path) -> tuple[str, ...] | None:
    """The segments of ``path`` BELOW ``root``, or ``None`` when they cannot be related.

    The comparison must judge only what is below the root, because ``path`` is
    absolute and a pad routinely sits under a directory that is itself named
    like a refused one — a session store inside a ``build/`` tree, a worktree
    under ``target/`` — and judging the whole path would refuse every write in
    that pad.

    The resolved second attempt is for the other direction, and it is not
    hypothetical: ``_scratchpad_root`` returns the context's string as a plain
    ``Path`` while the parsed target is ``Path.resolve()``d, so a session
    directory reached through a symlink (``/tmp`` is ``/private/tmp`` on macOS)
    shares no textual prefix with it.

    When neither attempt relates the two the answer is ``None``, and the caller
    REFUSES — never the bare file name. Returning ``(path.name,)`` there fails
    OPEN for the segment arm: ``node_modules/x.js`` would be judged on ``x.js``
    alone and allowed, which is exactly the outcome this function exists to
    prevent. ``parse_scratchpad_url`` has already proven containment before the
    check runs, so ``None`` is unreachable through the tools and is here as
    defence in depth for a direct caller.
    """
    try:
        return path.relative_to(root).parts
    except ValueError:
        pass
    try:
        return path.resolve().relative_to(root.resolve()).parts
    except (OSError, RuntimeError, ValueError):
        return None


def scratchpad_contains(path: Path, root: Path) -> bool:
    """Whether ``path`` can be placed inside the pad at ``root``.

    The public half of :func:`_relative_parts` for callers that must decide
    whether the pad policy applies AT ALL before judging (the shell
    pre-execution refusal and the browser screenshot destination): a path the
    two cannot relate is not evidence about this pad, so those callers skip it
    rather than refusing a file that merely lives somewhere else.
    """
    return _relative_parts(path, root) is not None


def stat_allocated_bytes(info: os.stat_result) -> int:
    """Allocated bytes on disk for ``info`` (``st_blocks * 512`` on POSIX).

    ``os.stat_result.st_blocks`` is Unix-only and raises ``AttributeError`` on
    Windows. Fall back there to ``0`` for directories and apparent ``st_size``
    for other entries. Explicitly tests ``blocks is not None`` rather than
    truthiness so POSIX sparse files with ``st_blocks == 0`` stay ``0``.
    """
    blocks = getattr(info, "st_blocks", None)
    if blocks is not None:
        return int(blocks) * 512
    return 0 if stat.S_ISDIR(info.st_mode) else info.st_size


def _pad_bytes_below(root: Path, replaced: Path | None, budget: int, cap: int) -> tuple[int, bool]:
    """``(bytes under ``root`` excluding a file at ``replaced``, whether the walk hit ``cap``)``.

    ``replaced`` may be ``None`` for a plain FOOTPRINT
    (:func:`scratchpad_footprint`), which excludes nothing: the audits ask what
    the pad holds, not what a write would leave it holding.

    Stops as soon as ``budget`` is exceeded — the rest of the tree cannot change
    the answer — and at ``cap`` entries otherwise, so the cost of measuring is a
    bound and not a property of whatever a shell left in the pad.

    The unit is ALLOCATED bytes (``st_blocks``), not apparent length, because the
    budget exists for the shared volume: a sparse 268 MB entry the disk never
    held must not refuse every later write, and ``du`` — what an operator will
    compare against — reports the same number. A hardlink is still counted under
    each of its names, which is the conservative direction and the only case
    where the total exceeds what the volume stores.

    Iterative rather than recursive: the depth is bounded only by the entry cap,
    and a stack of one directory per entry is what keeps a pad shaped like a
    single deep chain from meeting the interpreter's recursion limit first. A
    symlink is never followed (a pad may hold one pointing out of it; it is
    ``resolve`` that refuses a write through one) and an entry that cannot be
    read contributes 0 rather than failing a write over a directory listing.
    """
    total = 0
    seen = 0
    stack = [root]
    while stack:
        try:
            entries = os.scandir(stack.pop())
        except OSError:
            continue
        with entries:
            for entry in entries:
                seen += 1
                if seen > cap:
                    return total, True
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                        continue
                    if (
                        replaced is not None
                        and entry.name == replaced.name
                        and entry.path == str(replaced)
                    ):
                        # An overwrite REPLACES these bytes rather than adding to
                        # them, so counting them and then adding the payload would
                        # refuse a write that leaves the pad SMALLER. The caller
                        # spells ``replaced`` from the scan root for exactly this
                        # comparison, and the name is tested first so the walk
                        # pays one string compare per entry rather than a join.
                        continue
                    total += stat_allocated_bytes(entry.stat(follow_symlinks=False))
                except OSError:
                    continue
                if total > budget:
                    return total, False
    return total, False


def scratchpad_footprint(root: Path, budget: int | None = None) -> tuple[int, bool, bool]:
    """``(bytes, over budget, truncated)`` for the pad at ``root``.

    The READER side of the content policy: the write tools REFUSE the material
    before it lands (:func:`check_scratchpad_write`). The shell has both arms —
    the pre-execution refusal in ``tools.builtin._bash_pad_precheck`` stops a
    CREATING command on an over-cap pad before the child exists, and this
    footprint is what the after-the-fact channel uses for a command that ran
    anyway (a read, a shrink, a destination the scan could not resolve).
    Both thresholds and the comparison are the write path's own
    (:func:`scratchpad_budget_bytes`, :data:`SCRATCHPAD_BUDGET_SCAN_ENTRIES`),
    so the line a shell result carries cannot disagree with the refusal the next
    ``write`` would raise.

    ``bytes`` is a LOWER BOUND when ``over budget`` is true: the walk stops the
    moment the budget is crossed (:func:`_pad_bytes_below`), because the rest of
    the tree cannot change the answer — more precision would cost a full walk of
    the pad's worst state to say the same thing. It is the walk's allocated-bytes
    unit, and a truncated walk reports what it counted before the entry cap.
    ``budget`` is the cap to judge against; the caller passes the one it read
    (:func:`scratchpad_budget_bytes`) when it also has to PRINT the number, so
    a run does not read the config twice for one sentence. ``None`` reads it
    here.
    """
    cap = scratchpad_budget_bytes() if budget is None else budget
    held, truncated = _pad_bytes_below(root, None, cap, SCRATCHPAD_BUDGET_SCAN_ENTRIES)
    return held, held > cap, truncated


def _refused_name_clause(below: tuple[str, ...]) -> tuple[str, str] | None:
    """The CLAUSE every refusal sentence is built from, and the arm that matched,
    or ``None``.

    Names WHAT is refused and the rule its name breaks — ``"'build' is a build
    or dependency directory"`` — with no verdict and no tail, because two
    sentences compose around it and must agree about the finding: the write
    refusal (:func:`check_scratchpad_write`, via :func:`_content_refusal`) and
    the shell audit (:func:`scratchpad_refusal`, with one of the two short
    tails below). A second hand-written copy is how the two would drift apart
    about what a refused name is; only the tail and the audience they are drawn
    for may differ.

    The second element — ``"segment"`` or ``"suffix"`` — is the ARM that
    matched, carried because the audit tails the two differently: a refused
    TREE's home is a git worktree while a refused ARCHIVE's is ``bash mktemp
    -d`` (design review round 2, D1-r2), and re-deriving which arm fired in the
    caller would be the drifting copy this clause exists to prevent. The write
    path reads the clause and ignores the arm: its long tail names both homes
    already.

    Parent parts are judged by :func:`_is_refused_segment` and the LEAF by
    :func:`_refused_suffix`, and never the other way round: the dot after a
    token at a leaf is a file TYPE (``out.json``, ``build.log`` are ordinary
    scratch) while in a parent it is a qualifier (``out/…``, ``build/…`` are
    the trees) — and a write cannot name a directory, so a leaf is always a
    file name.
    """
    for segment in below[:-1]:
        if _is_refused_segment(segment):
            return f"'{segment}' is a build or dependency directory", "segment"
    suffix = _refused_suffix(below[-1]) if below else None
    if suffix is not None:
        return f"'{suffix}' is a compiled, archived or model artefact", "suffix"
    return None


def _content_refusal(below: tuple[str, ...]) -> str | None:
    """The write path's full refusal sentence for a path ``below`` the pad,
    or ``None``: the shared clause, the verdict, and the long tail.

    Byte-frozen where it is read: ``write``/``edit`` refusals carry this
    sentence, and only the tail composition is allowed to differ between the
    channels (see :func:`_refused_name_clause`).
    """
    matched = _refused_name_clause(below)
    if matched is None:
        return None
    # The arm is the audit's business — its two short tails differ by it; the
    # write refusal keeps ONE long tail that already names both homes.
    clause, _arm = matched
    return f"{clause}, not scratch. {SCRATCHPAD_ELSEWHERE}"


def scratchpad_refusal(path: Path, root: Path) -> str | None:
    """The shell audit's sentence for ``path`` under ``root``, or ``None``.

    The clause the write path refuses with, COMPOSED FOR THE CARD the audit's
    line lands in (``tools.builtin._bash_pad_write_check``): the finding leads —
    the refused segment or suffix, not the address — then the SHORT tail for
    the material's own home (:data:`SCRATCHPAD_ELSEWHERE_SHORT` for a tree,
    :data:`SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT` for a compiled, archived or
    model artefact — design review round 2, D1-r2), with the pad-RELATIVE path
    in the closing parenthesis. Two measured reasons, design review round 1
    (D1/D2): a leading absolute path pushed the actionable half past the card's
    crop at every standard width, and the long tail cost cells the crop never
    gave back. The clause itself is shared, so the advisory and the next
    ``write``'s refusal cannot disagree about what was refused; which arm
    matched is carried by the clause builder, so the two cannot disagree about
    which home to name either.

    ``None`` also when ``path`` cannot be placed inside ``root`` — unlike the
    write path, which refuses an unplaceable path, the audit can only report,
    and a path it cannot relate to this pad is not evidence about it.
    """
    below = _relative_parts(path, root)
    if below is None:
        return None
    matched = _refused_name_clause(below)
    if matched is None:
        return None
    clause, arm = matched
    tail = SCRATCHPAD_ELSEWHERE_ARTEFACT_SHORT if arm == "suffix" else SCRATCHPAD_ELSEWHERE_SHORT
    return f"{clause} — {tail} ({'/'.join(below)})."


def check_scratchpad_write(path: Path, root: Path, url: str, size: int | None = None) -> str | None:
    """Refuse build output, or advise on the write that crosses 75% of the cap.

    Raises :class:`ScratchpadContentError` on a refused DIRECTORY segment, a
    refused suffix on the file name, a ``size`` over
    :data:`SCRATCHPAD_MAX_WRITE_BYTES`, a write that would take the pad past
    :data:`SCRATCHPAD_TOTAL_BUDGET_BYTES`, a pad too wide to finish measuring
    (:data:`SCRATCHPAD_BUDGET_SCAN_ENTRIES`), or a path that cannot be placed
    inside the pad. ``url`` is echoed so the refusal names the address the caller
    actually typed, and every refusal ends with :data:`SCRATCHPAD_ELSEWHERE`,
    which is where the material belongs instead.

    An allowed write returns ``None`` below the soft threshold. It returns one
    ``[scratch]`` advisory only when the true pre-write total was below 75% and
    ``would_hold`` reaches or exceeds it: a stateless CROSSING, not a flag or a
    warning on every later write, so the agent gets one nudge rather than repeat
    nagging. The 75%
    threshold leaves a quarter of the cap as cleanup runway before the hard
    refusal. ``would_hold`` and the budget are the same integer byte totals the
    refusal uses. The soft left side adds the replaced file's allocated bytes
    back to ``held`` — which the hard cap deliberately excludes — so an overwrite
    cannot masquerade as a fresh crossing. The advisory is built only after the
    over-cap arm has raised; its percentage and remaining headroom therefore
    cannot disagree with the refusal thresholds, and an exactly-full allowed pad
    reports zero headroom.

    ``size`` is the payload's length in BYTES. It is optional for an edit's
    address/name preflight, before its hunks have been applied. Once the final
    result is known, the edit checks its encoded length under the file lock and
    before mutation, using the same replacement accounting as ``write``.
    Both tools pass bytes and not characters: every ceiling here is about what
    lands on the shared disk.

    READS ARE DELIBERATELY NOT GATED. Pads written before this policy are full of
    exactly these names, and their owner is the agent cleaning them up: a gate on
    ``read`` would strand the very files it is meant to help retire, leaving only
    a shell (given the absolute path) as the way in.
    """
    below = _relative_parts(path, root)
    if below is None:
        raise ScratchpadContentError(
            f"{url}: this write could not be placed inside the pad, so it is refused "
            f"rather than judged. {SCRATCHPAD_ELSEWHERE}"
        )
    # The name arms sentence from ONE clause (``_refused_name_clause``, wrapped
    # here in ``_content_refusal``) so the write refusal and the shell audit's
    # line cannot drift apart; the clause's docstring owns why parent parts and
    # the leaf are judged by different rules.
    refusal = _content_refusal(below)
    if refusal is not None:
        raise ScratchpadContentError(f"{url}: {refusal}")
    if size is not None and size > SCRATCHPAD_MAX_WRITE_BYTES:
        raise ScratchpadContentError(
            f"{url}: {size} bytes is over the {SCRATCHPAD_MAX_WRITE_BYTES}-byte ceiling for a "
            f"single write. {SCRATCHPAD_ELSEWHERE}"
        )
    # Spelled from ``root`` rather than used as ``path``: the walk enumerates
    # ``root``, so the file it must recognise as the one being REPLACED has to be
    # spelled from the same string. ``path`` is resolved and the root need not be
    # — on macOS that is ``/private/var`` against ``/var``, which silently drops
    # the exclusion and then refuses an overwrite that SHRINKS the pad. That
    # matters beyond tidiness: a pad over its total would otherwise be writable
    # only from a shell, which is the route around the pad this policy exists to
    # avoid.
    replaced = root.joinpath(*below)
    budget = scratchpad_budget_bytes()
    held, truncated = _pad_bytes_below(root, replaced, budget, SCRATCHPAD_BUDGET_SCAN_ENTRIES)
    if truncated:
        # The walk stopped counting, so the pad is refused on the SHAPE of what
        # it holds rather than on its size: 20,000 entries is a tree.
        raise ScratchpadContentError(
            f"{url}: this pad holds more than {SCRATCHPAD_BUDGET_SCAN_ENTRIES:,} entries, which "
            f"is a tree rather than a pad. {SCRATCHPAD_ELSEWHERE}"
        )
    would_hold = held + (size or 0)
    if would_hold > budget:
        raise ScratchpadContentError(
            f"{url}: the pad holds {held:,} bytes, so this write would leave it holding "
            f"{would_hold:,} — over the {budget:,}-byte ceiling for a "
            f"pad. {SCRATCHPAD_ELSEWHERE}"
        )
    try:
        replaced_stat = replaced.stat(follow_symlinks=False)
        replaced_allocated = (
            0 if stat.S_ISDIR(replaced_stat.st_mode) else stat_allocated_bytes(replaced_stat)
        )
    except OSError:
        # The budget walk likewise treats an entry it cannot stat as zero.
        replaced_allocated = 0
    # Keep the refusal's replacement exclusion above, but reconstruct the actual
    # pad-before total for the soft left side. Without these bytes, overwriting
    # one large file on an already-warned pad looks like a NEW crossing each time.
    held_before = held + replaced_allocated
    if (
        held_before * 100 < budget * SCRATCHPAD_SOFT_WARNING_PERCENT
        and would_hold * 100 >= budget * SCRATCHPAD_SOFT_WARNING_PERCENT
    ):
        percent = would_hold * 100 // budget
        return (
            f"[scratch] The pad is {percent}% full "
            f"({scratchpad_size_text(budget - would_hold)} left) — remove the biggest file "
            f"first; {SCRATCHPAD_ELSEWHERE_SHORT}."
        )
    return None
