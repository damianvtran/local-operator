# ur: PR #5714 move working-set copy, independent audit (pr5714-r1)

Auditor: i18n-auditor (lopdev) session 48866a2987c9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model.
Scope: the 20 keys PR #5714 adds to `cli.sessions_move_workset`, at 74afac8a2f. The other 117 keys are byte-identical to the certified catalogue (en d782f1de).

Found 0 BLOCKER, 8 MAJOR, 3 MINOR in 11 of 20 strings. All are fixed; 7 of the fixes change or clarify meaning, not only wording.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `reason.left_by_choice` | MINOR | wording | Agrees with the sibling reasons, or replaces a calque. |
| `reason.already_merged` | MAJOR | meaning | "کچھ بھی غیر محفوظ نہیں" reads as "nothing is unsafe"; now "no unsaved work". Glossary: merge stays Latin. |
| `unsaved_counts` | MAJOR | wording | Glossary: commit stays Latin. |
| `unclear_lead` | MAJOR | meaning | "غیر محفوظ" normally means "unsafe"; now "غیر محفوظ شدہ" (not saved). |
| `unclear_how` | MINOR | wording | Natural purpose clause / house style for directives and spacing. |
| `mentioned_unsaved` | MAJOR | meaning | "ہر چیز … محفوظ نہیں" can read as "nothing is safe elsewhere"; now "some of it has not been saved elsewhere". |
| `mentioned_unchecked` | MAJOR | meaning | "غیر محفوظ" normally means "unsafe"; now "غیر محفوظ شدہ" (not saved). |
| `mentioned_unsaved_elsewhere` | MAJOR | meaning | "غیر محفوظ" normally means "unsafe"; now "غیر محفوظ شدہ" (not saved). |
| `withheld_more` | MINOR | wording | The old wording was ungrammatical when the count is 1. |
| `unknown_transcript` | MAJOR | meaning | "اور کچھ بھی منتقل نہیں ہوا" can read as "nothing ELSE was moved"; split. "تاریخ" also means date, now "ہسٹری". Names {source}. |
| `yes_unclear` | MAJOR | meaning | "غیر محفوظ" normally means "unsafe"; now "غیر محفوظ شدہ" (not saved). |

- `reason.left_by_choice`
  - before: آپ نے اسے وہیں چھوڑنا چنا
  - after: آپ نے اسے وہیں چھوڑنے کا فیصلہ کیا
- `reason.already_merged`
  - before: اس کی تبدیلیاں پہلے ہی ضم ہو چکی ہیں اور اس میں کچھ بھی غیر محفوظ نہیں
  - after: اس کی تبدیلیاں پہلے ہی merge ہو چکی ہیں اور اس میں کوئی غیر محفوظ شدہ کام نہیں
- `unsaved_counts`
  - before: بغیر کمٹ فائلیں: {files}، کسی ریموٹ پر نہ موجود کمٹس: {commits}
  - after: غیر commit شدہ فائلیں: {files}، ایسے commits جو کسی ریموٹ پر نہیں: {commits}
- `unclear_lead`
  - before: اس گفتگو نے {source} پر ان فولڈروں میں کمانڈز چلائیں۔ ان میں غیر محفوظ کام ہے اور lop نہیں بتا سکتا کہ یہ اسی گفتگو کے ہیں یا نہیں۔ جب تک آپ ہر ایک کا فیصلہ نہ کریں، منتقلی رکی رہے گی:
  - after: اس گفتگو نے {source} پر ان فولڈروں میں کمانڈز چلائیں۔ ان میں غیر محفوظ شدہ کام ہے اور lop نہیں بتا سکتا کہ یہ اسی گفتگو کے ہیں یا نہیں۔ جب تک آپ ہر ایک کا فیصلہ نہ کریں، منتقلی رکی رہے گی:
- `unclear_how`
  - before: ہر فولڈر کے لیے، بھیجنے کو --take-folder PATH یا وہیں چھوڑنے کو --leave-folder PATH شامل کریں۔
  - after: ہر فولڈر کو بھیجنے کے لیے --take-folder PATH یا وہیں چھوڑنے کے لیے --leave-folder PATH شامل کریں۔
- `mentioned_unsaved`
  - before: اس گفتگو میں صرف ذکر ہوا، اس لیے شامل نہیں، لیکن ان کی ہر چیز کہیں اور محفوظ نہیں۔ یہ {source} پر ہی رہیں گے:
  - after: اس گفتگو میں ان کا صرف ذکر ہوا ہے، اس لیے یہ شامل نہیں ہیں، لیکن ان میں کچھ ایسا ہے جو کہیں اور محفوظ نہیں کیا گیا۔ یہ {source} پر ہی رہیں گے:
- `mentioned_unchecked`
  - before: {path}  (جانچا نہ جا سکا کہ اس میں غیر محفوظ کام ہے یا نہیں)
  - after: {path}  (جانچا نہیں جا سکا کہ اس میں غیر محفوظ شدہ کام ہے یا نہیں)
- `mentioned_unsaved_elsewhere`
  - before: اس گفتگو میں صرف مذکور کچھ فولڈروں میں غیر محفوظ کام ہو سکتا ہے۔ وہ {source} پر ہی رہیں گے؛ کون سے ہیں، یہ دیکھنے کے لیے وہاں منتقلی کا پیش منظر چلائیں۔
  - after: جن فولڈروں کا اس گفتگو میں صرف ذکر ہوا ہے، ان میں سے کچھ میں غیر محفوظ شدہ کام ہو سکتا ہے۔ وہ {source} پر ہی رہیں گے؛ کون سے ہیں، یہ دیکھنے کے لیے وہاں منتقلی کا پیش منظر چلائیں۔
- `withheld_more`
  - before: اور اسی وجہ سے {count} مزید روکے گئے؛ --json سب دکھاتا ہے
  - after: اسی وجہ سے روکی گئی مزید فائلیں: {count}؛ --json سب دکھاتا ہے
- `unknown_transcript`
  - before: {source} پر اس گفتگو کی تاریخ پڑھی نہ جا سکی، اس لیے اس کی ورکنگ فائلیں نامعلوم ہیں اور کچھ بھی منتقل نہیں ہوا۔ گفتگو منتقل کرنے اور تمام ورکنگ فائلیں وہیں چھوڑنے کے لیے --without-working-set کے ساتھ دوبارہ چلائیں۔
  - after: {source} پر اس گفتگو کی ہسٹری پڑھی نہیں جا سکی، اس لیے اس کی ورکنگ فائلیں نامعلوم ہیں۔ کچھ بھی منتقل نہیں ہوا۔ گفتگو منتقل کرنے اور تمام ورکنگ فائلیں {source} پر ہی چھوڑنے کے لیے --without-working-set کے ساتھ دوبارہ چلائیں۔
- `yes_unclear`
  - before: --yes نے تصدیق نہیں کی: اس گفتگو نے {source} پر غیر محفوظ کام والے فولڈروں میں کمانڈز چلائیں اور lop نہیں بتا سکتا کہ وہ اسی کے ہیں یا نہیں۔ کچھ بھی منتقل نہیں ہوا۔ ہر ایک کے لیے --take-folder یا --leave-folder سے فیصلہ کریں۔
  - after: --yes نے تصدیق نہیں کی: اس گفتگو نے {source} پر ایسے فولڈروں میں کمانڈز چلائیں جن میں غیر محفوظ شدہ کام ہے، اور lop نہیں بتا سکتا کہ وہ اسی گفتگو کے ہیں یا نہیں۔ کچھ بھی منتقل نہیں ہوا۔ ہر ایک کے لیے --take-folder یا --leave-folder سے فیصلہ کریں۔

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: 35c63e144ac43e89c5c8620fbfcbc56c4b7d42a6ad602b972400f4acc163f6d9
