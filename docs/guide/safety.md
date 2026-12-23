<!-- Moved verbatim from the project README (2026-11-08 README refresh); the README now links here. -->

# Safety Model

- **Approval modes.** Read-only tools always run. Tools that write files or
  execute commands follow the approval mode:
  - **Ask** shows the exact command and waits for your answer. Scheduling a
    `wake` is write tier too, because it arms unattended future execution.
  - **Auto** runs them without prompts.
- **What a new install does.** Since v0.118.13, a clean install (desktop or
  terminal) lets a request you type on that computer run without asking.
  Everything else still waits for you until you choose Auto yourself:
  scheduled (wake) and monitor runs, replies and actions prompted by a
  teammate's message (Team Bridge, in an open session or from the background
  chief of staff), goal and loop continuations, prompts from another device,
  and sensitive file references. If such a turn needs approval while you are
  away, it stalls at the prompt until you answer from the phone or `/resume`.
  An install that existed before that version, with no saved setting, keeps
  Ask, and so does a computer joined to a device network (`lop network`).
- **Choosing the mode.** Type `/approvals ask` or `/approvals auto` for this
  conversation (`/approvals default ask` or `/approvals default auto` saves
  it for new sessions), use the **Approvals** control beside the model and
  effort pickers in the desktop app (this session or the default), or start
  with `--yolo`. Auto you choose also covers scheduled runs and teammates'
  replies.
- **Visible receipts.** Every tool call leaves a card or one-line receipt in
  the transcript. There is no invisible action, and a peer message from
  another session is a distinct inbound card, never disguised as your turn.
- **Roles that cannot escalate.** A tool-restricted role keeps read-only reach
  but cannot enable new MCP tools, and neither can anything it delegates to.
- **Loopback only.** Peer messaging, the mobile daemon, and the browser bridge
  all bind to loopback and authenticate; the trust boundary is your OS account.
- **Local-first options.** Run a local model and disable web search
  (`lop search off`) and fetch (`lop fetch set enabled off`) for a setup
  where no prompt leaves the machine. Web search is on by default.
- **MCP trust model.** Project-supplied MCP configs are treated as trusted
  input and warned about on first connect. See [docs/mcp.md](../../docs/mcp.md)
  for the trust model.
- **Credential hygiene.** Provider keys live in a local file, are entered
  through masked prompts, and are kept out of transcripts. A secret handed over
  with `/credential` becomes a chip rather than text; the composer's own paste
  key (`Ctrl+V` on macOS) is not a hand-over, and it inserts the value as
  ordinary text. Provider logins stay in `auth.db`, and everything you save with
  `lop secret` lives in the encrypted long-term store. See
  [Credentials and secrets](configuration.md#credentials-and-secrets).
- **A shell's environment is a policy, not an accident.** A command the model
  runs sees your environment by default (`shell_environment.mode: inherit`); a
  server-owned run sets `allowlist`, so the provider key that session launched
  with is not readable from that shell. See
  [What the agent's shell may see](configuration.md#what-the-agents-shell-may-see).
- **Endpoint protection.** A full install registers per-user services, which
  behaviour-based EDR can read as persistence. See
  [docs/ENDPOINT_PROTECTION.md](../../docs/ENDPOINT_PROTECTION.md) for the inventory
  of what is installed and persisted, how the artefacts are signed, and how to
  allow-list by path.
