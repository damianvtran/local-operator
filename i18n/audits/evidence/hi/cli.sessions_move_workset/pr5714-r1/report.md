# hi: PR #5714 move working-set copy, independent audit (pr5714-r1)

Auditor: i18n-auditor (lopdev) session 48866a2987c9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model.
Scope: the 20 keys PR #5714 adds to `cli.sessions_move_workset`, at 74afac8a2f. The other 117 keys are byte-identical to the certified catalogue (en d782f1de).

Found 0 BLOCKER, 4 MAJOR, 10 MINOR in 14 of 20 strings. All are fixed; 2 of the fixes change or clarify meaning, not only wording.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `reason.left_by_choice` | MINOR | wording | Agrees with the sibling reasons, or replaces a calque. |
| `reason.already_merged` | MAJOR | wording | Glossary: merge stays Latin; shipped word for unsaved. |
| `unsaved_counts` | MAJOR | wording | Glossary: commit stays Latin. |
| `unclear_lead` | MINOR | wording | Shipped word for unsaved; verb agreement. |
| `unclear_how` | MINOR | wording | Natural purpose clause / house style for directives and spacing. |
| `mentioned_unsaved` | MAJOR | meaning | "हर चीज़ … नहीं है" can read as "nothing is saved elsewhere"; now "some of it is not saved elsewhere". |
| `mentioned_unchecked` | MINOR | wording | Shipped word for unsaved. |
| `mentioned_unsaved_elsewhere` | MINOR | wording | Rebuilt an ungrammatical opening; shipped words for unsaved and preview. |
| `withheld_more` | MINOR | wording | The old wording was ungrammatical when the count is 1. |
| `unknown_transcript` | MAJOR | meaning | "और कुछ भी मूव नहीं हुआ" can read as "nothing ELSE was moved"; split into its own sentence, and names {source}. |
| `help_take_folder` | MINOR | wording | Shipped word for preview / repeatable; house spacing. |
| `preview_progress` | MINOR | wording | Shipped form of seconds and ellipsis. |
| `preview_failed` | MINOR | wording | Shipped word for preview. |
| `yes_unclear` | MINOR | wording | Shipped word for unsaved; verb agreement. |

- `reason.left_by_choice`
  - before: आपने इसे वहीं छोड़ना चुना
  - after: आपने इसे वहीं छोड़ने का फ़ैसला किया
- `reason.already_merged`
  - before: इसके बदलाव पहले ही मर्ज हो चुके हैं और इसमें कुछ भी असहेजा नहीं है
  - after: इसके बदलाव पहले ही merge हो चुके हैं और इसमें बिना सहेजा कोई काम नहीं है
- `unsaved_counts`
  - before: बिना कमिट की फ़ाइलें: {files}, किसी रिमोट पर नहीं गए कमिट: {commits}
  - after: बिना commit की फ़ाइलें: {files}, ऐसे commits जो किसी रिमोट पर नहीं हैं: {commits}
- `unclear_lead`
  - before: इस बातचीत ने {source} पर इन फ़ोल्डरों में कमांड चलाए। इनमें असहेजा काम है और lop नहीं बता सकता कि ये इसी बातचीत के हैं या नहीं। जब तक आप हर एक के बारे में तय नहीं करते, मूव रुका रहेगा:
  - after: इस बातचीत ने {source} पर इन फ़ोल्डरों में कमांड चलाईं। इनमें बिना सहेजा काम है और lop नहीं बता सकता कि ये इसी बातचीत के हैं या नहीं। जब तक आप हर एक के बारे में तय नहीं करते, मूव रुका रहेगा:
- `unclear_how`
  - before: हर फ़ोल्डर के लिए, भेजने को --take-folder PATH या वहीं छोड़ने को --leave-folder PATH जोड़ें।
  - after: हर फ़ोल्डर को भेजने के लिए --take-folder PATH या वहीं छोड़ने के लिए --leave-folder PATH जोड़ें।
- `mentioned_unsaved`
  - before: इस बातचीत में सिर्फ़ ज़िक्र हुआ, इसलिए शामिल नहीं, लेकिन इनकी हर चीज़ कहीं और सहेजी हुई नहीं है। ये {source} पर ही रहेंगे:
  - after: इस बातचीत में इनका सिर्फ़ ज़िक्र हुआ है, इसलिए ये शामिल नहीं हैं, लेकिन इनमें कुछ ऐसा है जो कहीं और सहेजा नहीं गया है। ये {source} पर ही रहेंगे:
- `mentioned_unchecked`
  - before: {path}  (जाँचा नहीं जा सका कि इसमें असहेजा काम है या नहीं)
  - after: {path}  (जाँचा नहीं जा सका कि इसमें बिना सहेजा काम है या नहीं)
- `mentioned_unsaved_elsewhere`
  - before: इस बातचीत में सिर्फ़ ज़िक्र हुए कुछ फ़ोल्डरों में असहेजा काम हो सकता है। वे {source} पर ही रहेंगे; कौन-से हैं, यह देखने के लिए वहाँ मूव का प्रीव्यू चलाएँ।
  - after: जिन फ़ोल्डरों का इस बातचीत में सिर्फ़ ज़िक्र हुआ है, उनमें से कुछ में बिना सहेजा काम हो सकता है। वे {source} पर ही रहेंगे; कौन-से हैं, यह देखने के लिए वहाँ मूव का पूर्वावलोकन चलाएँ।
- `withheld_more`
  - before: और इसी वजह से {count} और रोके गए; --json सभी दिखाता है
  - after: इसी वजह से रोकी गई अन्य फ़ाइलें: {count}; --json सभी दिखाता है
- `unknown_transcript`
  - before: {source} पर इस बातचीत का इतिहास पढ़ा नहीं जा सका, इसलिए इसकी वर्किंग फ़ाइलें अज्ञात हैं और कुछ भी मूव नहीं हुआ। बातचीत को मूव करने और सारी वर्किंग फ़ाइलें वहीं छोड़ने के लिए --without-working-set के साथ फिर चलाएँ।
  - after: {source} पर इस बातचीत का इतिहास पढ़ा नहीं जा सका, इसलिए इसकी वर्किंग फ़ाइलें अज्ञात हैं। कुछ भी मूव नहीं हुआ। बातचीत को मूव करने और सारी वर्किंग फ़ाइलें {source} पर ही छोड़ने के लिए --without-working-set के साथ फिर चलाएँ।
- `help_take_folder`
  - before: यह फ़ोल्डर भेजें, जिसे प्रीव्यू बातचीत से जोड़ नहीं सका (दोहराया जा सकता है)
  - after: यह फ़ोल्डर भेजें, जिसे पूर्वावलोकन बातचीत से जोड़ नहीं सका (दोहराया जा सकता है)
- `preview_progress`
  - before: वर्किंग फ़ाइलों की जाँच अभी जारी है ({seconds} से॰)…
  - after: वर्किंग फ़ाइलों की जाँच अभी जारी है ({seconds} सेकंड)…
- `preview_failed`
  - before: प्रीव्यू पूरा नहीं हुआ, इसलिए इस बातचीत की वर्किंग फ़ाइलें अज्ञात हैं। कुछ भी मूव नहीं हुआ।
  - after: पूर्वावलोकन पूरा नहीं हुआ, इसलिए इस बातचीत की वर्किंग फ़ाइलें अज्ञात हैं। कुछ भी मूव नहीं हुआ।
- `yes_unclear`
  - before: --yes ने पुष्टि नहीं की: इस बातचीत ने {source} पर असहेजे काम वाले फ़ोल्डरों में कमांड चलाए और lop नहीं बता सकता कि वे इसी के हैं या नहीं। कुछ भी मूव नहीं हुआ। हर एक के लिए --take-folder या --leave-folder से तय करें।
  - after: --yes ने पुष्टि नहीं की: इस बातचीत ने {source} पर ऐसे फ़ोल्डरों में कमांड चलाईं जिनमें बिना सहेजा काम है, और lop नहीं बता सकता कि वे इसी बातचीत के हैं या नहीं। कुछ भी मूव नहीं हुआ। हर एक के लिए --take-folder या --leave-folder से तय करें।

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: b80a1a8a33d0639b328f9533da55a105ef67497cfde5f486a6a38e074b495c92
