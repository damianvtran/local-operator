# vi: PR #5714 move working-set copy, second independent audit (pr5714-r2)

Auditor: i18n-auditor (lopdev) session 6780035d1ba9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model. First auditor: session 48866a2987c9, same model.
Scope: 32 strings of `cli.sessions_move_workset` at 6849b019c0b2: every key PR #5714 adds or changes, and the first audit's 6 corrections (0 of them reworded by the translator since). 2 existing sibling string(s) with the same defect were corrected as well.

Found 0 BLOCKER, 4 MAJOR, 2 MINOR. All are fixed; 6 change or clarify meaning, the rest are wording, terms, register or typography.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `withheld_secret` | MAJOR | meaning | "giữ lại" is this catalogue's word for keeping something, so a file that is not sent could read as kept; now "không gửi". Existing key, same list. |
| `withheld_history` | MAJOR | meaning | "giữ lại" is this catalogue's word for keeping something, so a file that is not sent could read as kept; now "không gửi". Existing key, same list. |
| `withheld_unscannable` | MAJOR | meaning | "giữ lại" is this catalogue's word for keeping something, so a file that is not sent could read as kept; now "không gửi". "không kiểm tra được bí mật" also presupposed a secret; now "whether it contains one". |
| `withheld_more` | MAJOR | meaning | "giữ lại" is this catalogue's word for keeping something, so a file that is not sent could read as kept; now "không gửi". |
| `reason.history_unscannable` | MINOR | meaning | "không kiểm tra được bí mật" also presupposed a secret; now "whether it contains one". |
| `yes_named` | MINOR | meaning | "it prints" attached to the wrong flag or to nothing; names --dry-run as the shipped yes_cwd_unknown does. |

- `withheld_secret`
  - before: giữ lại (trông như bí mật): {path}
  - after: không gửi (trông như bí mật): {path}
- `withheld_history`
  - before: giữ lại (commit chưa push có nội dung trông như bí mật): {path}
  - after: không gửi (commit chưa push có nội dung trông như bí mật): {path}
- `withheld_unscannable`
  - before: giữ lại (không kiểm tra được bí mật: tệp nhị phân hoặc lớn hơn 1 MB): {path}
  - after: không gửi (không kiểm tra được có chứa bí mật hay không: tệp nhị phân hoặc lớn hơn 1 MB): {path}
- `withheld_more`
  - before: và {count} mục khác bị giữ lại; --json liệt kê tất cả
  - after: và {count} tệp khác không được gửi; --json liệt kê tất cả
- `reason.history_unscannable`
  - before: các commit chưa push của nó có tệp không kiểm tra được bí mật (tệp nhị phân hoặc quá lớn); hãy push chúng trước
  - after: các commit chưa push của nó có tệp không kiểm tra được có chứa bí mật hay không (tệp nhị phân hoặc quá lớn); hãy push chúng trước
- `yes_named`
  - before: --yes chưa xác nhận: các lệnh trong cuộc trò chuyện này nêu tên những thư mục trên {source} có phần việc chưa lưu hoặc không kiểm tra được, và việc chuyển sẽ để chúng lại đó. Chưa có gì được chuyển. Hãy xem chúng bằng --dry-run, rồi chạy lại với --confirm-working-set và digest được in ra, hoặc với --without-working-set.
  - after: --yes chưa xác nhận: các lệnh trong cuộc trò chuyện này nêu tên những thư mục trên {source} có phần việc chưa lưu hoặc không kiểm tra được, và việc chuyển sẽ để chúng lại đó. Chưa có gì được chuyển. Hãy xem chúng bằng --dry-run, rồi chạy lại với --confirm-working-set và digest mà --dry-run hiển thị, hoặc với --without-working-set.

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: 67e733a68c1b4809eb11d46790ba6d47303ae88e5b1d024b9a070070d38c73a2
