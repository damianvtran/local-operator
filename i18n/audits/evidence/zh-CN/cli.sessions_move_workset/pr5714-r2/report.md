# zh-CN: PR #5714 move working-set copy, second independent audit (pr5714-r2)

Auditor: i18n-auditor (lopdev) session 6780035d1ba9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model. First auditor: session 48866a2987c9, same model.
Scope: 34 strings of `cli.sessions_move_workset` at 6849b019c0b2: every key PR #5714 adds or changes, and the first audit's 15 corrections (3 of them reworded by the translator since).

Found 0 BLOCKER, 0 MAJOR, 2 MINOR. All are fixed; 1 change or clarify meaning, the rest are wording, terms, register or typography.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `still_running` | MINOR | register | The zh-CN guide bans 请不要; "要检查" was a calque. |
| `yes_named` | MINOR | meaning | "it prints" attached to the wrong flag or to nothing; names --dry-run as the shipped yes_cwd_unknown does. 摘要 is the shipped word for digest. |

- `still_running`
  - before: 向{device}的移动仍在进行，可能会自行完成。请不要重新开始。要检查，请运行`lop sessions --peer {device} --all`：当{session}出现在列表中时，移动就已完成。
  - after: 向{device}的移动仍在进行，可能会自行完成。请勿重新发起。如需检查，请运行`lop sessions --peer {device} --all`：当{session}出现在列表中时，移动就已完成。
- `yes_named`
  - before: --yes未确认：此对话的命令中提到了{source}上含有未保存工作或无法检查的文件夹，而移动会把它们留在那里。没有移动任何内容。请先用--dry-run查看，然后使用--confirm-working-set和它显示的digest重新运行，或使用--without-working-set。
  - after: --yes未确认：此对话的命令中提到了{source}上含有未保存工作或无法检查的文件夹，而移动会把它们留在那里。没有移动任何内容。请先用--dry-run查看，然后使用--confirm-working-set加上--dry-run显示的摘要重新运行，或使用--without-working-set重新运行。

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: b952450e420357d3a20e273076ad0a804b3cc14ca7f3de8dd80db9a8f1e18336
