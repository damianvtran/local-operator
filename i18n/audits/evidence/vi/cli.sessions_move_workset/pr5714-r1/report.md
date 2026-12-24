# vi: PR #5714 move working-set copy, independent audit (pr5714-r1)

Auditor: i18n-auditor (lopdev) session 48866a2987c9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model.
Scope: the 20 keys PR #5714 adds to `cli.sessions_move_workset`, at 74afac8a2f. The other 117 keys are byte-identical to the certified catalogue (en d782f1de).

Found 0 BLOCKER, 2 MAJOR, 4 MINOR in 6 of 20 strings. All are fixed; 5 of the fixes change or clarify meaning, not only wording.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `reason.already_merged` | MINOR | wording | Idiom and agreement with the sibling reasons; Latin merge where the glossary keeps it. |
| `mentioned_unchecked` | MAJOR | meaning | Said the unsaved work could not be checked, asserting there is some; now "whether there is any". |
| `unknown_transcript` | MINOR | meaning | "ở đó" could point at the destination; names {source}. |
| `preview_failed` | MAJOR | meaning | "chưa hoàn tất" reads as "not finished yet"; now "could not be finished". |
| `yes_unclear` | MINOR | meaning | "nó" was ambiguous; names the conversation. |
| `subagents_stay` | MINOR | meaning | Promised the NEXT update; now "an update". |

- `reason.already_merged`
  - before: các thay đổi đã được hợp nhất và không còn gì chưa lưu
  - after: các thay đổi của nó đã được merge và không còn gì chưa lưu
- `mentioned_unchecked`
  - before: {path}  (không kiểm tra được phần việc chưa lưu)
  - after: {path}  (không kiểm tra được có phần việc chưa lưu hay không)
- `unknown_transcript`
  - before: Không đọc được lịch sử của cuộc trò chuyện này trên {source}, nên không biết các tệp làm việc của nó và chưa có gì được chuyển. Chạy lại với --without-working-set để chuyển cuộc trò chuyện và để lại mọi tệp làm việc ở đó.
  - after: Không đọc được lịch sử của cuộc trò chuyện này trên {source}, nên không rõ nó có những tệp làm việc nào và chưa có gì được chuyển. Chạy lại với --without-working-set để chuyển cuộc trò chuyện và để lại mọi tệp làm việc trên {source}.
- `preview_failed`
  - before: Bản xem trước chưa hoàn tất, nên không biết các tệp làm việc của cuộc trò chuyện này. Chưa có gì được chuyển.
  - after: Không hoàn tất được bản xem trước, nên không rõ cuộc trò chuyện này có những tệp làm việc nào. Chưa có gì được chuyển.
- `yes_unclear`
  - before: --yes không xác nhận: cuộc trò chuyện này đã chạy lệnh trong các thư mục trên {source} có phần việc chưa lưu, và lop không xác định được chúng có thuộc về nó hay không. Chưa có gì được chuyển. Hãy quyết định từng thư mục bằng --take-folder hoặc --leave-folder.
  - after: --yes chưa xác nhận: cuộc trò chuyện này đã chạy lệnh trong các thư mục trên {source} có phần việc chưa lưu, và lop không xác định được chúng có thuộc về cuộc trò chuyện hay không. Chưa có gì được chuyển. Hãy quyết định từng thư mục bằng --take-folder hoặc --leave-folder.
- `subagents_stay`
  - before: Cuộc trò chuyện của tác nhân con trên {source}: {count}. Việc chuyển sẽ bỏ chúng lại nên tạm thời bị từ chối. Bản cập nhật sắp tới sẽ chuyển được cả chúng. Với --keep, bản sao được tạo mà không có chúng.
  - after: Cuộc trò chuyện của tác nhân con trên {source}: {count}. Việc chuyển sẽ bỏ chúng lại nên tạm thời bị từ chối. Khả năng chuyển chúng cùng cuộc trò chuyện sẽ có trong một bản cập nhật. Với --keep, bản sao được tạo mà không có chúng.

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: 37673946f582b92994954219085c58b86118996cba4762eef13c64e6a9b5575f
