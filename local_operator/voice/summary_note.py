"""The turn note that asks the agent for a ``Spoken:`` paragraph.

Two notes share one mechanism. While the voice slot is held, the provider
request for a prompt that was DICTATED carries one extra paragraph telling the
agent the user is listening and asking it to end its reply with a short
``Spoken:`` paragraph that ``speakable`` then selects
(``docs/design/voice-spoken-summary.md``). With the ``voice.summary_always``
setting on, a real user prompt (typed or dictated) in a person-facing session
carries a second, lighter note asking for that paragraph only on a meaningful
final reply, so a reply can be played back even with voice off.

Model-facing prompt machinery, so it is English by design (AGENTS.md: model-
facing prompts are exempt from the keyed-copy rule), and ``Spoken:`` is a
protocol label that is never translated.

The note is NEVER stored. ``Session._with_voice_note`` appends it, as one
ephemeral message, to the request-local copy of the history before each
provider call, so no row, preview, replay or compaction ever contains it and
the cached prompt prefix is untouched.
"""

from __future__ import annotations

from pathlib import Path

#: One paragraph, parenthesised like the other harness notes that ride a turn.
VOICE_SUMMARY_NOTE = (
    "(The user dictated this message by voice and is listening to your reply. "
    "End your reply with a final paragraph that starts with `Spoken:`. Write at "
    "most two plain sentences for the ear, under 300 characters (about 45 "
    "words): no code, no URLs, no markdown, no list. Say the point of the "
    "reply, in the language the user is speaking. Keep the word `Spoken:` "
    "exactly as written. Do this even when the reply is short.)"
)

#: The ``voice.summary_always`` arm's note: the user turned the setting on, so a
#: real user prompt is asked for the same paragraph only when the reply is worth
#: hearing. Same parenthesised shape as :data:`VOICE_SUMMARY_NOTE` so a turn
#: carries exactly one note in the same voice; the threshold and the skips are
#: the design's D2 wording.
SUMMARY_ALWAYS_NOTE = (
    "(The user turned on spoken summaries. Add `Spoken:` only to your final reply "
    "of this turn, and only if it is more than about 60 words or reports work "
    "done. Skip it for questions back, one-line acks and errors. When you add "
    "it, write a final paragraph that starts with `Spoken:`: under 300 "
    "characters (about 45 words), plain sentences for the ear, no code, no "
    "URLs, no markdown, no list, in the language the user is writing in. Keep "
    "the word `Spoken:` exactly as written.)"
)

#: ``voice.summary_always`` (``local_operator/settings_io.py``) as the gate
#: reads it. A literal here, not an import of ``settings_io``: this module stays
#: cheap on the prompt path, and ``tests/unit/test_settings_io.py`` pins the
#: registry default against :data:`DEFAULT_SUMMARY_ALWAYS`.
SUMMARY_ALWAYS_KEY = "voice.summary_always"
DEFAULT_SUMMARY_ALWAYS = False


def always_summary_eligible(
    *,
    person_host: bool,
    harness_injected: bool,
    machine_input: bool,
    input_surface: str | None,
    subagent: bool,
) -> bool:
    """Whether a prompt is a real person's and so may earn the summary-always note.

    The facts are the ones ``Session.prompt`` holds at admission. Never
    eligible:

    * a host that does not put a person in front of the session
      (``owner_prompt_consent`` — false for the scheduler's unattended run, the
      SDK, the evaluation arms and the legacy chat facade);
    * a harness-injected row (goal loop/judge, recovery chrome);
    * machine input (an agent-shell ``lop exec``);
    * a subagent run (its launch prompt is the parent's words);
    * a prompt whose connection-derived surface is not a person's own: a mesh
      peer's attach is ``remote`` and a local daemon dial (``lop send``, a CLI
      carrier) is ``unknown``; ``tui``, ``desktop`` and ``mobile`` are the
      person's surfaces. ``None`` is the in-process default, which is ``tui``.
      Unknown fails closed: no note.

    Wakes, monitors and scheduled follow-ups never reach this question: they
    enter ``_prompt_messages``, and the scheduler's run has no person host.
    """
    if not person_host or harness_injected or machine_input or subagent:
        return False
    return (input_surface or "tui") in {"tui", "desktop", "mobile"}


def summary_always_enabled(config_dir: Path | str) -> bool:
    """Whether ``voice.summary_always`` is ON in ``config_dir``'s config, now.

    Read from disk per prompt (``read_config_values``) for the reason
    ``voice/provider.py:configured_provider`` gives: the section is LIVE, and
    the write usually happens in another process (the TUI's settings page, the
    desktop's settings route, ``lop config edit``), which never refreshes this
    session's in-memory copy. A file that cannot be read or parsed right now
    (``None``), a missing file, a missing key or a value ``strict_bool`` cannot
    parse all read as OFF: the note costs output tokens on every reply, so the
    safe direction is today's behaviour.
    """
    from local_operator.config import read_config_values

    try:
        values = read_config_values(Path(config_dir))
    except TypeError:  # a config_dir that is not path-like (a test double)
        return DEFAULT_SUMMARY_ALWAYS
    if values is None:
        return DEFAULT_SUMMARY_ALWAYS
    section = values.get("voice")
    raw = section.get("summary_always") if isinstance(section, dict) else None
    if raw is None:
        return DEFAULT_SUMMARY_ALWAYS
    from local_operator.settings_io import strict_bool

    return strict_bool(raw, DEFAULT_SUMMARY_ALWAYS)
