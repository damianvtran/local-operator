# ur: PR #5714 move working-set copy, second independent audit (pr5714-r2)

Auditor: i18n-auditor (lopdev) session 6780035d1ba9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model. First auditor: session 48866a2987c9, same model.
Scope: 32 strings of `cli.sessions_move_workset` at 6849b019c0b2: every key PR #5714 adds or changes, and the first audit's 11 corrections (2 of them reworded by the translator since).

Found 0 BLOCKER, 0 MAJOR, 7 MINOR. All are fixed; 3 change or clarify meaning, the rest are wording, terms, register or typography.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `mentioned_unsaved` | MINOR | meaning | "it could not be checked" could mean the unsaved work; now the folder. |
| `withheld_unscannable` | MINOR | wording | Calque "examined for secrets"; names the file so the gender agrees. |
| `reason.history_unscannable` | MINOR | wording | Same calque. |
| `branches_stay` | MINOR | term | Same word for a remote as unsaved_counts. |
| `branches_more` | MINOR | wording | Ungrammatical when the count is 1; label form as in withheld_more. |
| `cannot_send_how` | MINOR | meaning | "without a folder" could read as "without any folder"; now "so that folder stays and the move goes without it". |
| `yes_named` | MINOR | meaning | "it prints" attached to the wrong flag or to nothing; names --dry-run as the shipped yes_cwd_unknown does. |

- `mentioned_unsaved`
  - before: شامل نہیں ہیں، کیونکہ اس گفتگو میں ان فولڈروں کا صرف ذکر ہوا ہے یا کسی کمانڈ میں ان کا نام آیا ہے۔ یہ {source} پر ہی رہیں گے، اور ہر ایک میں غیر محفوظ شدہ کام ہے یا اسے جانچا نہیں جا سکا:
  - after: شامل نہیں ہیں، کیونکہ اس گفتگو میں ان فولڈروں کا صرف ذکر ہوا ہے یا کسی کمانڈ میں ان کا نام آیا ہے۔ یہ {source} پر ہی رہیں گے، اور ہر ایک میں غیر محفوظ شدہ کام ہے یا وہ فولڈر جانچا نہیں جا سکا:
- `withheld_unscannable`
  - before: روکا گیا (رازوں کے لیے جانچا نہیں جا سکتا: بائنری یا 1 MB سے بڑی): {path}
  - after: روکا گیا (رازوں کی جانچ نہیں ہو سکتی: بائنری یا 1 MB سے بڑی فائل): {path}
- `reason.history_unscannable`
  - before: اس کے غیر push شدہ commits میں ایسی فائلیں ہیں جنہیں رازوں کے لیے جانچا نہیں جا سکتا (بائنری یا بہت بڑی)؛ پہلے انہیں push کریں
  - after: اس کے غیر push شدہ commits میں ایسی فائلیں ہیں جن میں رازوں کی جانچ نہیں ہو سکتی (بائنری یا بہت بڑی)؛ پہلے انہیں push کریں
- `branches_stay`
  - before: {repo}: ان لوکل برانچز میں ایسے commits ہیں جو کسی remote پر نہیں ہیں۔ یہ منتقل نہیں ہوتیں اور {source} پر ہی رہیں گی: {branches}
  - after: {repo}: ان لوکل برانچز میں ایسے commits ہیں جو کسی ریموٹ پر نہیں ہیں۔ یہ منتقل نہیں ہوتیں اور {source} پر ہی رہیں گی: {branches}
- `branches_more`
  - before: مزید {count} نہیں دکھائی گئیں؛ --json سب دکھاتا ہے
  - after: نہ دکھائی گئی مزید برانچز: {count}؛ --json سب دکھاتا ہے
- `cannot_send_how`
  - before: پیش منظر دوبارہ چلائیں، یا کسی فولڈر کے بغیر منتقل کرنے اور اسے {source} پر چھوڑنے کے لیے --leave-folder PATH شامل کریں۔
  - after: پیش منظر دوبارہ چلائیں، یا --leave-folder PATH شامل کریں تاکہ وہ فولڈر {source} پر ہی رہے اور منتقلی اس کے بغیر ہو۔
- `yes_named`
  - before: --yes نے تصدیق نہیں کی: اس گفتگو کی کمانڈز {source} پر ایسے فولڈروں کا نام لیتی ہیں جن میں غیر محفوظ شدہ کام ہے یا جنہیں جانچا نہیں جا سکا، اور منتقلی انہیں وہیں چھوڑ دیتی ہے۔ کچھ بھی منتقل نہیں ہوا۔ انہیں --dry-run سے دیکھیں، پھر --confirm-working-set اور اس کے دکھائے گئے digest کے ساتھ، یا --without-working-set کے ساتھ دوبارہ چلائیں۔
  - after: --yes نے تصدیق نہیں کی: اس گفتگو کی کمانڈز میں {source} کے ایسے فولڈروں کے نام ہیں جن میں غیر محفوظ شدہ کام ہے یا جنہیں جانچا نہیں جا سکا، اور منتقلی انہیں وہیں چھوڑ دیتی ہے۔ کچھ بھی منتقل نہیں ہوا۔ انہیں --dry-run سے دیکھیں، پھر --confirm-working-set اور --dry-run کے دکھائے ہوئے ڈائجسٹ کے ساتھ، یا --without-working-set کے ساتھ دوبارہ چلائیں۔

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: 660fa0e1c742e1cd3a31a681b3556c2a8edc794bc2f96b57ae88772590929eab
