"""Shared YAML safe-loading helper backed by libyaml's ``CSafeLoader``.

Why this module exists:
    PyYAML's ``yaml.safe_load`` always instantiates the pure-Python
    ``SafeLoader`` (~6-7x slower than libyaml's C ``CSafeLoader`` on this
    repo's ``config.yml``, ``team.yml``, ``agent.yml``, and ``SKILL.md``
    frontmatter). Both loaders construct from the identical SAFE tag set and
    raise the same ``yaml.YAMLError`` subclasses.
"""

from __future__ import annotations

from typing import IO, Any

import yaml

#: LibYAML C safe loader when compiled in, else pure-Python ``SafeLoader``.
SAFE_LOADER: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

_DEFAULT_SAFE_LOAD = yaml.safe_load


def yaml_safe_load(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """Parse one YAML document with :data:`SAFE_LOADER` (``CSafeLoader`` when available).

    Preserves test monkeypatches on :func:`yaml.safe_load` via a single
    pointer-identity check on the unpatched fast path.
    """
    if yaml.safe_load is not _DEFAULT_SAFE_LOAD:
        return yaml.safe_load(stream)
    return yaml.load(stream, Loader=SAFE_LOADER)  # noqa: S506 — SAFE_LOADER is CSafe/SafeLoader
