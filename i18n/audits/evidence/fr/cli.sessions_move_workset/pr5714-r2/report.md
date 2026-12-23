# fr: PR #5714 move working-set copy, second independent audit (pr5714-r2)

Auditor: i18n-auditor (lopdev) session 6780035d1ba9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model. First auditor: session 48866a2987c9, same model.
Scope: 32 strings of `cli.sessions_move_workset` at 6849b019c0b2: every key PR #5714 adds or changes, and the first audit's 6 corrections (2 of them reworded by the translator since). 4 existing sibling string(s) with the same defect were corrected as well.

Found 0 BLOCKER, 7 MAJOR, 11 MINOR. All are fixed; 8 change or clarify meaning, the rest are wording, terms, register or typography.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `withheld_secret` | MAJOR | meaning | "retenu" also means "selected" in French, so a file that stays behind could read as one chosen to travel; now "non envoyé". |
| `withheld_history` | MAJOR | meaning | "retenu" also means "selected" in French, so a file that stays behind could read as one chosen to travel; now "non envoyé". |
| `withheld_unscannable` | MAJOR | meaning | "retenu" also means "selected" in French, so a file that stays behind could read as one chosen to travel; now "non envoyé". |
| `withheld_more` | MAJOR | meaning | "retenu" also means "selected" in French, so a file that stays behind could read as one chosen to travel; now "non envoyé". |
| `unsaved_counts` | MAJOR | meaning | "non validé" reads as "not approved" on a confirmation screen, and the fr guide rejects "validation" for commit; now "non commité". |
| `brings_summary` | MAJOR | meaning | "non validé" reads as "not approved" on a confirmation screen, and the fr guide rejects "validation" for commit; now "non commité". Existing key on the same screen. |
| `help_dry_run` | MAJOR | meaning | "non validé" reads as "not approved" on a confirmation screen, and the fr guide rejects "validation" for commit; now "non commité". Existing key, kept in step. |
| `cannot_send_how` | MINOR | wording | "déplacer sans un dossier" has no object and echoes "without a single folder". |
| `yes_named` | MINOR | meaning | "it prints" attached to the wrong flag or to nothing; names --dry-run as the shipped yes_cwd_unknown does. |
| `branches_more` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `branches_stay` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `cannot_send` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `mentioned_unsaved` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `owner_outdated` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `plan_stopped` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `reason.history_unscannable` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `stashes_stay` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |
| `still_running` | MINOR | typography | Plain space before : or ; let the mark wrap onto its own line; the fr guide requires U+202F. |

- `withheld_secret`
  - before: retenu (ressemble à un secret) : {path}
  - after: non envoyé (ressemble à un secret) : {path}
- `withheld_history`
  - before: retenu (contenu ressemblant à un secret dans des commits non poussés) : {path}
  - after: non envoyé (contenu ressemblant à un secret dans des commits non poussés) : {path}
- `withheld_unscannable`
  - before: retenu (impossible de vérifier s’il contient des secrets : binaire ou plus de 1 Mo) : {path}
  - after: non envoyé (impossible de vérifier s’il contient des secrets : binaire ou plus de 1 Mo) : {path}
- `withheld_more`
  - before: autres fichiers retenus : {count} ; --json les liste tous
  - after: autres fichiers non envoyés : {count} ; --json les liste tous
- `unsaved_counts`
  - before: fichiers non validés : {files}, commits absents de tout dépôt distant : {commits}
  - after: fichiers non commités : {files}, commits absents de tout dépôt distant : {commits}
- `brings_summary`
  - before: {worktrees, plural, one {# worktree} other {# worktrees}} · {commits, plural, one {# commit non poussé} other {# commits non poussés}} · {files, plural, one {# fichier non validé} other {# fichiers non validés}} · {size}
  - after: {worktrees, plural, one {# worktree} other {# worktrees}} · {commits, plural, one {# commit non poussé} other {# commits non poussés}} · {files, plural, one {# fichier non commité} other {# fichiers non commités}} · {size}
- `help_dry_run`
  - before: afficher les fichiers de travail de la conversation (worktrees git, travail non poussé ou non validé) concernés par ce déplacement, sans rien déplacer
  - after: afficher les fichiers de travail de la conversation (worktrees git, travail non poussé ou non commité) concernés par ce déplacement, sans rien déplacer
- `cannot_send_how`
  - before: Relancez l’aperçu, ou ajoutez --leave-folder PATH pour déplacer sans un dossier et le laisser sur {source}.
  - after: Relancez l’aperçu, ou ajoutez --leave-folder PATH pour déplacer la conversation sans ce dossier et le laisser sur {source}.
- `yes_named`
  - before: --yes n’a rien confirmé : des commandes de cette conversation nomment des dossiers de {source} qui contiennent du travail non enregistré ou qui n’ont pas pu être vérifiés, et un déplacement les y laisse. Rien n’a été déplacé. Examinez-les avec --dry-run, puis relancez avec --confirm-working-set et le digest affiché, ou avec --without-working-set.
  - after: --yes n’a rien confirmé : des commandes de cette conversation nomment des dossiers de {source} qui contiennent du travail non enregistré ou qui n’ont pas pu être vérifiés, et un déplacement les y laisse. Rien n’a été déplacé. Examinez-les avec --dry-run, puis relancez avec --confirm-working-set et le digest qu’affiche --dry-run, ou avec --without-working-set.
- `branches_more`
  - before: non affichées : {count} de plus ; --json les liste toutes
  - after: non affichées : {count} de plus ; --json les liste toutes
- `branches_stay`
  - before: {repo} : ces branches locales ont des commits absents de tout dépôt distant. Elles ne sont pas déplacées et restent sur {source} : {branches}
  - after: {repo} : ces branches locales ont des commits absents de tout dépôt distant. Elles ne sont pas déplacées et restent sur {source} : {branches}
- `cannot_send`
  - before: Rien n’a été déplacé. L’aperçu indiquait que ces dossiers seraient envoyés vers {device}, mais c’est impossible. Tout est encore sur {source} :
  - after: Rien n’a été déplacé. L’aperçu indiquait que ces dossiers seraient envoyés vers {device}, mais c’est impossible. Tout est encore sur {source} :
- `mentioned_unsaved`
  - before: Non inclus, car cette conversation ne fait que mentionner ces dossiers ou les nommer dans une commande. Ils restent sur {source}, et chacun contient du travail non enregistré ou n’a pas pu être vérifié :
  - after: Non inclus, car cette conversation ne fait que mentionner ces dossiers ou les nommer dans une commande. Ils restent sur {source}, et chacun contient du travail non enregistré ou n’a pas pu être vérifié :
- `owner_outdated`
  - before: {device} utilise une version de lop trop ancienne pour indiquer quel travail un déplacement y laisserait : rien n’a été déplacé. Mettez lop à jour sur {device}, puis réessayez.
  - after: {device} utilise une version de lop trop ancienne pour indiquer quel travail un déplacement y laisserait : rien n’a été déplacé. Mettez lop à jour sur {device}, puis réessayez.
- `plan_stopped`
  - before: Les fichiers de travail n’ont pas été envoyés. Rien n’a été déplacé : vous avez confirmé leur envoi vers {device}, mais il ne peut plus les recevoir ; la conversation et ses fichiers sont donc toujours sur {source}.
  - after: Les fichiers de travail n’ont pas été envoyés. Rien n’a été déplacé : vous avez confirmé leur envoi vers {device}, mais il ne peut plus les recevoir ; la conversation et ses fichiers sont donc toujours sur {source}.
- `reason.history_unscannable`
  - before: ses commits non poussés contiennent des fichiers dans lesquels on ne peut pas chercher de secrets (binaires ou trop volumineux) ; poussez-les d’abord
  - after: ses commits non poussés contiennent des fichiers dans lesquels on ne peut pas chercher de secrets (binaires ou trop volumineux) ; poussez-les d’abord
- `stashes_stay`
  - before: {repo} : les modifications mises de côté avec git stash ne sont pas déplacées et restent sur {source} (stashes : {count})
  - after: {repo} : les modifications mises de côté avec git stash ne sont pas déplacées et restent sur {source} (stashes : {count})
- `still_running`
  - before: Le déplacement vers {device} est toujours en cours et peut se terminer tout seul. Ne le relancez pas. Pour vérifier, exécutez `lop sessions --peer {device} --all` : quand {session} y apparaît, le déplacement est terminé.
  - after: Le déplacement vers {device} est toujours en cours et peut se terminer tout seul. Ne le relancez pas. Pour vérifier, exécutez `lop sessions --peer {device} --all` : quand {session} y apparaît, le déplacement est terminé.

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: 8e82b2685dfc8051dbe8f9f0866929622abff59bc10e7da6a930e732f230b668
