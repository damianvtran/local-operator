"""Raw-text tripwire for shell expansions the delete walker does not examine.

WHY (stopgap): ``resolve.py``'s walker models the common substitution and
process-substitution positions, but several shell expansion constructs still
hide a body it never walks — a substitution in an input/read-write/fd-dup or
here-string redirect word, a backtick body ending in a separator, a
substitution inside ``$(( ))`` arithmetic or an array subscript, ``exec``
re-pointing a descriptor a later shell reads, an interpreter fed generated
text, and an unparenthesised ``case`` arm inside a substitution. A delete
hidden in one of them ranked LOW and ran without a judge. Until the general
expansion-body walk lands (``docs/design/guard-expansion-walk.md``),
:func:`scan` answers two coarse questions about the RAW text and
``classify_bash`` raises a LOW verdict to HIGH when both are yes. It only
ever raises LOW; it never lowers a tier.

Data refinements (measured against benign twins, the committed corpus and a
day of real calls; see the PR that added this file):

* Bodies of QUOTED heredocs (``<<'EOF'``/``<<"EOF"``) are data bash never
  expands, so they are removed before either question is asked. Their
  boundaries come from :func:`~local_operator.tools.search_guard.lex` — the
  one structural scanner every bash guard shares — not from a regex: a regex
  boundary missed bodies whose quotes nest inside a substitution.
* An array subscript counts only when it HOLDS a substitution
  (``a[$(…)]``), not whenever a substitution sits near ``[[``/``test``.
* ``case`` counts only when a delete-capable word sits INSIDE a
  ``case … esac`` span and a substitution opens before it: a complete
  ``$(case a in a) echo;; esac)`` beside an ordinary ``rm -f x`` leaves
  the delete where the walker already ranks it, so it stays LOW.

NOT covered: trap action strings. ``trap`` is deliberately no trigger here
(literal or built at run time): the ordinary ``X=$(mktemp -d TEMPLATE); trap
'rm -rf -- "$X"' EXIT`` cleanup would rank HIGH, because a templated mktemp
path has no freshness proof even inline. Covering traps needs that proof
carried into a trap walk, which belongs to the general expansion-body walk.

The construct patterns deliberately over-approximate (they also match inside
quotes): a false match costs a judge call only when a delete-capable word is
present as well, and the measured rate of that on real calls is well under 1%.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from local_operator.guardrails.resolve import _DELETE_WORD_RE
from local_operator.tools.search_guard import lex

#: The judge-facing reason. Generic on purpose: it names the shape, never a
#: spelling, and reads the same whichever construct matched.
REASON = "contains a shell expansion the guard cannot examine and a delete-capable command"

#: ``git … clean`` (``git -C x clean -fdx``) is delete-capable too; the
#: resolver's delete-word set has no git subcommands.
_GIT_CLEAN_RE = re.compile(r"\bgit\b[^;|&\n]*\bclean\b")

#: An opening command substitution: ``$(`` that is not ``$((``, or a backtick.
_SUB = r"(?:\$\((?!\()|`)"
_HAS_SUB_RE = re.compile(_SUB + r"|<\(|>\(")

#: Constructs whose body the walker may not reach, keyed by a generic name.
_CONSTRUCTS: dict[str, re.Pattern[str]] = {
    # Any backtick: a body ending in ``;`` or a newline is not walked.
    "backtick": re.compile(r"`"),
    # Arithmetic (``$((``, ``$[``, ``((``, ``let``) with a substitution later on.
    "arithmetic": re.compile(r"(?:\$\(\(|\$\[|\(\(|\blet\s)(?=[\s\S]*" + _SUB + ")"),
    # A redirect whose target word holds a substitution or process substitution.
    "redirect_word": re.compile(
        r"(?:<<<|<>|<&|>&|>\||&>>?|\d*>>?|\d*<)\s*[\"']?[^\s;|&]*?(?:"
        + _SUB
        + r"|<\(|>\(|\$\{[^}]*\$\()"
    ),
    # ``exec`` re-pointing a descriptor or stdin that a later command reads.
    "exec_redirect": re.compile(r"\bexec\s+(?:\d+|\{\w+\})?[<>]"),
    # A shell or ``eval``/``source`` with generated text somewhere after it.
    "shell_fed": re.compile(
        r"\b(?:bash|sh|zsh|dash|ksh|eval|source)\b(?=[\s\S]*(?:<\(|<<<|<&|" + _SUB + "))"
    ),
    # An array subscript holding a substitution (``a[$(…)]``).
    "subscript": re.compile(r"[A-Za-z_]\w*\[[^\]]*" + _SUB),
}
#: ``case`` / ``esac`` as words; the span between them is the arms' text.
_CASE_RE = re.compile(r"(?<![\w.-])case(?![\w.-])")
_ESAC_RE = re.compile(r"(?<![\w.-])esac(?![\w.-])")


@dataclass
class Scan:
    #: Generic names of the unexamined constructs found (empty: none).
    constructs: list[str] = field(default_factory=list)
    #: A delete-capable word appears outside quoted-heredoc data.
    delete_word: bool = False

    @property
    def fires(self) -> bool:
        return bool(self.constructs) and self.delete_word


def without_quoted_heredoc_data(command: str) -> str:
    """``command`` with every quoted heredoc body removed (structural, via lex)."""
    spans = lex(command).quoted_body_spans
    if not spans:
        return command
    parts: list[str] = []
    last = 0
    for start, end in sorted(spans):
        if start < last:
            continue  # defensive: spans never overlap
        parts.append(command[last:start])
        last = end
    parts.append(command[last:])
    return "".join(parts)


def _delete_word(text: str) -> bool:
    return bool(_DELETE_WORD_RE.search(text) or _GIT_CLEAN_RE.search(text))


def _case_arm_delete(text: str) -> bool:
    """A delete word inside a ``case … esac`` span that follows a substitution.

    Bash ends ``$(case x in x) …`` at the arm's ``)`` in the walker's reading,
    so the arms are text it never ranks. Only a delete word INSIDE the span
    is hidden there; one outside is an ordinary command the walker saw. An
    unterminated span runs to the end of the text (fail closed).
    """
    first_sub = _HAS_SUB_RE.search(text)
    if first_sub is None:
        return False
    for m in _CASE_RE.finditer(text, first_sub.start()):
        end = _ESAC_RE.search(text, m.end())
        if _delete_word(text[m.end() : end.start() if end else len(text)]):
            return True
    return False


def scan(command: str) -> Scan:
    """Answer the tripwire's questions about ``command``'s raw text."""
    text = without_quoted_heredoc_data(command)
    found = [name for name, rx in _CONSTRUCTS.items() if rx.search(text)]
    if _case_arm_delete(text):
        found.append("case_in_substitution")
    return Scan(
        constructs=found,
        delete_word=_delete_word(text),
    )
