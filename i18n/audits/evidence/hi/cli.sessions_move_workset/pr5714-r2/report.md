# hi: PR #5714 move working-set copy, second independent audit (pr5714-r2)

Auditor: i18n-auditor (lopdev) session 6780035d1ba9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model. First auditor: session 48866a2987c9, same model.
Scope: 32 strings of `cli.sessions_move_workset` at 6849b019c0b2: every key PR #5714 adds or changes, and the first audit's 14 corrections (2 of them reworded by the translator since). 1 existing sibling string(s) with the same defect were corrected as well.

Found 0 BLOCKER, 2 MAJOR, 7 MINOR. All are fixed; 5 change or clarify meaning, the rest are wording, terms, register or typography.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `reason.history_unscannable` | MAJOR | meaning | "इसके बिना push किए" reads first as "pushed without it", the opposite of unpushed; now says the commits are not pushed yet. |
| `reason.history_secret` | MAJOR | meaning | "इसके बिना push किए" reads first as "pushed without it", the opposite of unpushed; now says the commits are not pushed yet. Existing sibling key. |
| `withheld_unscannable` | MINOR | wording | Calque "examined for secret" and broken gender agreement. |
| `mentioned_unsaved` | MINOR | meaning | "it could not be checked" could mean the unsaved work; now the folder. |
| `branches_stay` | MINOR | wording | Oblique plural, and the same words for commits and remote as unsaved_counts. |
| `branches_more` | MINOR | wording | Ungrammatical when the count is 1; label form as in withheld_more. |
| `cannot_send` | MINOR | term | One word for preview across the move strings. |
| `cannot_send_how` | MINOR | meaning | "without a folder" could read as "without any folder"; now "so that folder stays and the move goes without it". One word for preview. |
| `yes_named` | MINOR | meaning | "it prints" attached to the wrong flag or to nothing; names --dry-run as the shipped yes_cwd_unknown does. |

- `reason.history_unscannable`
  - before: इसके बिना push किए गए commit में ऐसी फ़ाइलें हैं जिन्हें सीक्रेट के लिए जाँचा नहीं जा सकता (बाइनरी या बहुत बड़ी); पहले उन्हें push करें
  - after: इसके जो commits अभी push नहीं हुए हैं, उनमें ऐसी फ़ाइलें हैं जिनमें सीक्रेट की जाँच नहीं हो सकती (बाइनरी या बहुत बड़ी); पहले उन्हें push करें
- `reason.history_secret`
  - before: इसके बिना push किए commits में सीक्रेट जैसी सामग्री है; पहले उन्हें push करें या दोबारा लिखें
  - after: इसके जो commits अभी push नहीं हुए हैं, उनमें सीक्रेट जैसी सामग्री है; पहले उन्हें push करें या दोबारा लिखें
- `withheld_unscannable`
  - before: रोका गया (सीक्रेट के लिए जाँचा नहीं जा सकता: बाइनरी या 1 MB से बड़ी): {path}
  - after: रोका गया (सीक्रेट की जाँच नहीं हो सकती: बाइनरी या 1 MB से बड़ी फ़ाइल): {path}
- `mentioned_unsaved`
  - before: शामिल नहीं हैं, क्योंकि इस बातचीत में इन फ़ोल्डरों का सिर्फ़ ज़िक्र हुआ है या किसी कमांड में इनका नाम आया है। ये {source} पर ही रहेंगे, और हर एक में बिना सहेजा काम है या उसे जाँचा नहीं जा सका:
  - after: शामिल नहीं हैं, क्योंकि इस बातचीत में इन फ़ोल्डरों का सिर्फ़ ज़िक्र हुआ है या किसी कमांड में इनका नाम आया है। ये {source} पर ही रहेंगे, और हर एक में बिना सहेजा काम है या वह फ़ोल्डर जाँचा नहीं जा सका:
- `branches_stay`
  - before: {repo}: इन लोकल ब्रांच में ऐसे commit हैं जो किसी remote पर नहीं हैं। ये मूव नहीं होतीं और {source} पर ही रहेंगी: {branches}
  - after: {repo}: इन लोकल ब्रांचों में ऐसे commits हैं जो किसी रिमोट पर नहीं हैं। ये मूव नहीं होतीं और {source} पर ही रहेंगी: {branches}
- `branches_more`
  - before: {count} और नहीं दिखाई गईं; --json सभी दिखाता है
  - after: न दिखाई गई अन्य ब्रांचें: {count}; --json सभी दिखाता है
- `cannot_send`
  - before: कुछ भी मूव नहीं हुआ। प्रीव्यू में बताया गया था कि ये फ़ोल्डर {device} पर भेजे जाएँगे, लेकिन इन्हें भेजा नहीं जा सकता। सब कुछ अब भी {source} पर है:
  - after: कुछ भी मूव नहीं हुआ। पूर्वावलोकन में बताया गया था कि ये फ़ोल्डर {device} पर भेजे जाएँगे, लेकिन इन्हें भेजा नहीं जा सकता। सब कुछ अब भी {source} पर है:
- `cannot_send_how`
  - before: प्रीव्यू फिर से चलाएँ, या किसी फ़ोल्डर के बिना मूव करने और उसे {source} पर छोड़ने के लिए --leave-folder PATH जोड़ें।
  - after: पूर्वावलोकन फिर से चलाएँ, या --leave-folder PATH जोड़ें ताकि वह फ़ोल्डर {source} पर ही रहे और मूव उसके बिना हो।
- `yes_named`
  - before: --yes ने पुष्टि नहीं की: इस बातचीत की कमांड {source} पर ऐसे फ़ोल्डरों का नाम लेती हैं जिनमें बिना सहेजा काम है या जिन्हें जाँचा नहीं जा सका, और मूव करने पर वे वहीं रह जाते हैं। कुछ भी मूव नहीं हुआ। उन्हें --dry-run से देखें, फिर --confirm-working-set और उसमें दिखे digest के साथ, या --without-working-set के साथ दोबारा चलाएँ।
  - after: --yes ने पुष्टि नहीं की: इस बातचीत की कमांड में {source} के ऐसे फ़ोल्डरों के नाम हैं जिनमें बिना सहेजा काम है या जिन्हें जाँचा नहीं जा सका, और मूव करने पर वे वहीं रह जाते हैं। कुछ भी मूव नहीं हुआ। उन्हें --dry-run से देखें, फिर --confirm-working-set और --dry-run के दिखाए डाइजेस्ट के साथ, या --without-working-set के साथ दोबारा चलाएँ।

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: c7e670bf589733cae99f5e5e18f0c02735cdef87fa1080dd3dcbf47d3c4385f6
