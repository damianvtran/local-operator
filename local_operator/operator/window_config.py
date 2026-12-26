"""Reader for ``operator.presence_window_s`` in ``config.yml``.

WHY THIS IS ITS OWN TINY MODULE. Three callers need the same effective value
and none may pay a heavy import or disagree on malformed input: the runtime
(`server._presence_window_s`, per challenge mint and per signature check), the
signer (`sign.sign_challenge`, when the caller did not negotiate a window), and
`operator_authority_report` (status reporting). It imports only `verify` and
`paths` at module scope and reads `config.yml` lazily through
`read_config_values`, which memoises the YAML parse on `fstat` — so an unchanged
config costs one file open/stat and an edit is visible on the VERY NEXT check
with no TTL lag.

FAIL-SAFE ON CORRUPTION. A missing `operator.presence_window_s` key defaults to
`DEFAULT_PRESENCE_WINDOW_S` (900 s). A present value that is not an `int`
(including `bool`, `None`, floats and strings), a non-dict `operator` section, or
an unreadable/unparseable `config.yml` returns ``0`` (window DISABLED): corruption
must tighten presence enforcement, never loosen it. Valid ints are clamped to
`[0, PRESENCE_WINDOW_S]` — config can never raise the hard 900 s ceiling, and
`0` immediately disables warm-window acceptance on every runtime.
"""

from __future__ import annotations

from pathlib import Path

from local_operator.operator.verify import PRESENCE_WINDOW_S
from local_operator.paths import config_dir

#: The consumer-side default for `operator.presence_window_s` when the key is
#: absent. Pinned against `settings_io.BY_KEY["operator.presence_window_s"].default`
#: by `tests/unit/test_settings_io.py::test_every_default_matches_its_consumer`.
DEFAULT_PRESENCE_WINDOW_S: int = PRESENCE_WINDOW_S


def effective_config_window_s(config_root: Path | None = None) -> int:
    """Effective configured Touch ID window in seconds, clamped to `[0, 900]`.

    ``config_root`` overrides the directory holding `config.yml` (defaults to
    `paths.config_dir()`). Never raises: read/parse/shape failures return `0`.
    """
    from local_operator.config import read_config_values

    root = Path(config_root) if config_root is not None else config_dir()
    values = read_config_values(root)
    if values is None:
        # File exists (or stat failed) but is unreadable/corrupt: tighten.
        # Note read_config_values returns {} for an absent file or absent `values`.
        return 0
    operator = values.get("operator", None)
    if operator is None and "operator" not in values:
        return DEFAULT_PRESENCE_WINDOW_S
    if not isinstance(operator, dict):
        return 0
    if "presence_window_s" not in operator:
        return DEFAULT_PRESENCE_WINDOW_S
    raw = operator["presence_window_s"]
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    return max(0, min(PRESENCE_WINDOW_S, raw))
