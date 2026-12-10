# Guard: one walk for every shell expansion body

Status: proposal · Base: `4a16a3705` (origin/main) · Related: PR #5070 (redirect process substitution)

## Problem as found

The dangerous-delete check runs only the code that `_segment` (resolve.py:5245) hands to
`_isolated_walk`: the `substitutions` of ordinary **words** (resolve.py:5302-5305), the bodies of
unquoted heredocs (`_walk_heredoc_substitutions`, resolve.py:6126), and shell stdin bodies
(`_walk_stdin_bodies`, resolve.py:6162). Every other place bash runs code is collected or dropped
ad hoc, so a delete there ranks LOW and runs without a judge. Root causes on main, by class:

| Class | Construct | Where the body is lost |
|---|---|---|
| A | `$(…)`/backtick in a `<`, `<>`, `<&`/`>&`, `<<<` redirect word | redirect loop (resolve.py:5308-5327) expands only output words, for their path; `substitutions` are never walked |
| B | backtick body ending in `;`/newline | `lex` splits inside an unquoted substitution on purpose (search_guard.py:410-412); `scan`'s backtick reader is a bare `find` (resolve.py:578), so the cut body is `broken` and unwalked |
| C | `$(…)` inside `$(( ))` | `_read_dollar` replaces the arithmetic body with a `"\x01arith"` marker (resolve.py:307-311) |
| D | `exec` re-pointing an fd/stdin a later shell reads | no fd model; the later shell reads data not in the text |
| E | interpreter fed generated text | `_source` (resolve.py:6189) models only `echo`/`printf` producers; other routes rank by `_DELETE_WORD_RE`, which has no `git clean` |
| F | unparenthesised `case` arm inside a substitution | `_read_sub` (resolve.py:225) counts the arm's `)` as the closing paren |
| G | literal `trap` action string | `_trap_or_alias_call` (resolve.py:4973) handles a one-word function name only |
| H | code in `[[`/`test -v` array subscripts and `[[` arithmetic operands | quoted operand text is never treated as arithmetic |

Measured on main with an isolated HOME: all 11,928 fuzz cases for A–E rank LOW, and so do all 45
F/G/H probes (each verified to run its payload in bash 5.2.15).

## (a) One general pass

One body collector, one walker, called once per segment:

1. **Collect in `scan`/`expand_one`.** Every `_Part` of kind `sub`/`proc` keeps its body text.
   Arithmetic keeps its body instead of the marker and is re-scanned for substitutions. Backticks
   use a nesting- and escape-aware reader. `_read_sub` and `lex` learn `case … in … esac`, so an arm's
   `)` does not close the substitution.
2. **Hoist in the lexer.** #5070 already hoists a redirect substitution's whole body from the
   original text before `lex` cuts it at `;`/`|`. Generalise that to every `$(`, backtick and
   process substitution in any position; this closes B and the R10 split-body cases.
3. **Walk in `_segment`.** A new `_walk_expansion_bodies(raw_words, redirects, heredocs, depth)`
   walks, in a child shell, every body from words, **all** redirect words (heredoc delimiters
   excepted), unquoted heredoc bodies, here-string words, arithmetic (`$(( ))`, `(( ))`, `let`,
   `$[ ]`), array subscripts in `[[`/`test` `-v` and arithmetic operands, and literal `trap` actions.
   An EXIT trap is walked once at end of shell, as `_run_trapped_functions` (resolve.py:5020) does
   for function traps.
4. **Fail closed, the existing way.** A body that cannot be read (unbalanced, unreadable heredoc,
   non-literal `trap` action, fd re-pointing, interpreter stdin from a non-literal producer) adds an
   `opaque_reasons` entry, and `classify_targets` lifts that to at least HIGH (classify.py:4679-4680).
   Like `_unseen_script` (resolve.py:6166), the entry is gated on a delete word in the text, where
   the word list is `_DELETE_WORD_RE` plus `git … clean`.

**Becomes redundant and is deleted:** the word-substitution loop (resolve.py:5302-5305),
`_walk_heredoc_substitutions`, #5070's `_walk_redirect_process_substitutions`, the
`"\x01arith"` marker, and the stopgap below. The R10 nested-body dedup in `walk` (resolve.py:4587-4613)
is a candidate, but only once hoisting is uniform.

## (b) False-positive budget (LOW→HIGH must stay under 1% of each set's LOW)

| Set | n | LOW on main | General pass, prototype |
|---|---|---|---|
| Fuzz harmless twins (gen_benign) | 52,305 | 41,102 (11,203 already HIGH) | 0 |
| `loop_cd_base_ranks.json` | 227 | 147 | 0 |
| Real `bash` calls, this node, 24 h (235 transcripts) | 11,589 | 11,021 | 107 (**0.97%**) |

Prototype: each executed body (not single-quoted or quoted-heredoc data) is ranked in its command's
context by the real classifier, plus the gated unknowable rule. Of the 107 real-command raises:

- 84 are literal EXIT-trap cleanups. In 78 of them every variable the trap uses comes from `mktemp`.
  All 84 commands also `cd`, and 58 use a `set` form other than `set -euo pipefail`, which drops the
  fresh-directory proof (resolve.py:5390). The same delete written inline already ranks HIGH on main.
- 7 come from subscripts, 5 from other bodies, and 11 from the D/E rule.

Ungated, D/E/non-literal G alone would add 51 (0.46%), so the gate is required.
Prototype catch: 10,126/11,928. All 1,802 misses are single-quoted `-c`/`eval` scripts that the
prototype blanks. The real pass reaches them through `_shell` → `walk`, which projects to 11,928/11,928.

**The judge:** a raised command goes to the forked, context-free judge (judge.py:1-16). It is one
tool-less model call with a bounded brief (command ≤2,000 chars, user ≤1,000, intent ≤300). The
timeout is `guardrails.judge_timeout_s`, default 30 s (judge.py:30, check.py:222). It **fails closed**:
a timeout, an error or an off-contract answer blocks the call. This node logged no judge latencies, so
the cost per call is not measured here. On a flaky judge, every raise is a block, not a delay.
During this measurement the judge failed to give a verdict twice, on read-only scripts.

## (c) Stopgap tripwire (can merge today)

Placement: `walk`, at depth 0, beside the existing raw-text check on unterminated text
(resolve.py:4630). If the text holds an unmodelled construct AND a delete word, append an opaque
reason. The result is HIGH.

| Variant | Twins | Corpus | Real 24 h | Catch (A–E, F/G/H probes) |
|---|---|---|---|---|
| V0, as briefed: any construct, `_DELETE_WORD_RE` anywhere | 0 | 0 | 259 (**2.35%**) | 10,884/11,928 (no `git clean` word); 11,928 with it |
| V1 + quoted-heredoc bodies are data, H = "subscript holding a substitution", `git … clean` word | 0 | 0 | 121 (1.10%) | 11,925/11,928; F/G/H 45/45 |
| **V2 = V1, literal `trap` actions walked instead of tripped** | 0 | 0 | **42 (0.38%)** | 11,925/11,928; F 10/10, H 20/20; G by the walk |

The three V1/V2 misses are C cases where the prototype's regex took quote-nested text for a quoted
heredoc. Use `lex`'s structural heredoc reading, not a regex. G under V2 comes from step 3's literal
trap walk (G probes 15/15). Recommend V2.

## (d) Statically unknowable: D, E and part of G

D (later shell reads an fd re-pointed earlier), E (interpreter reads a producer's output) and
non-literal `trap` actions cannot be known statically. The text that runs is computed at run time.

- **General pass:** HIGH (opaque reason) when a delete word appears anywhere in the command, otherwise LOW.
- **Stopgap:** the same rule.
- **Residual risk, accepted:** a producer that assembles a delete word without spelling it stays LOW.

A literal `trap` string and an `echo`/`printf`/literal-heredoc producer are knowable, so they are walked.

**Decision (coordinator): literal trap bodies stay judged (option ii).** The reason a mktemp-backed EXIT-trap cleanup ranks HIGH when its body is walked is not templated mktemp. #4116 already proves a templated scratch `mktemp -d` in `_fresh_directory_assignment` (resolve.py:5850). The blocker is that `_fresh_errexit_scope` (resolve.py:1083) lists `trap` among its forbidden words (resolve.py:1110), so no command that sets a trap ever gets that proof. Measured on the stopgap tree, walking literal trap bodies raises 74 of 11,330 LOW journal commands (0.65%) to the judge. That cost is accepted. Revisit only after a week of judge-telemetry counts shows that 0.65% is material. The change would then be its own PR under its own security review, carrying #4116's fresh-directory mark into the EXIT-trap walk. It must never widen `_is_mktemp` (resolve.py:1136), which would add new LOW paths that #5068's no-lower-than-base rule forbids.

## (e) Slicing — 5 PRs, in this order

Every PR keeps the **no-tier-drop invariant**: across the four sets (twins, corpus, real 24 h
journal, dangerous A–H), no command ranks lower than on its base. Each slice also gates on
LOW→HIGH < 1% of LOW on each benign set, and on its target class lifted to ≥ HIGH for 100% of fuzz cases.

1. **Stopgap V2** (tripwire + literal trap walk) — gate: twins/corpus 0, journal ≤ 0.5%, A–H catch ≥ 99.9%.
2. **#5070 merges as is**, then the general collector/hoist (steps 1–2) and `_walk_expansion_bodies`
   (step 3) replace the word loop, heredoc walker and #5070's walker. This covers A, B and C.
   Gate: A/B/C 100%; journal delta vs PR 1 ≤ +0.3 pt.
3. **`case`-aware `_read_sub`/`lex`** (F) — gate: F 100%, corpus 0, no change on twins.
4. **Arithmetic operands and subscripts** (H) — gate: H 100%; journal ≤ +0.1 pt.
5. **Retire the tripwire.** Remove each construct from it once its slice is green. D/E/non-literal G stay on
   the gated opaque rule. Gate: catch unchanged, journal rate ≤ PR 1's.

## Risks to watch in rollout

- The real-command rate (0.97%) sits near the ceiling. Re-measure on each slice's head, not once.
- Fresh-directory proofs dropped after `cd`/`set` drive most trap raises. A separate fix there
  would lower the rate, but it is not part of this design.
- Raises on a host whose judge is unavailable become blocks. Watch `judge unavailable` refusals.
- Delete-word gating is a heuristic, and its residual risk is stated in (d).
