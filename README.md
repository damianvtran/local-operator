<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./static/local-operator-icon-2-dark-clear.png">
  <source media="(prefers-color-scheme: light)" srcset="./static/local-operator-icon-2-light-clear.png">
  <img alt="Local Operator logo"
       src="./static/local-operator-icon-2-light-clear.png">
</picture>

<h1 align="center">Local Operator</h1>

<p align="center"><b>An open-source AI agent hub: organizations of collaborating agents that run on your own machine, around the clock.</b></p>

<p align="center">
  <a href="https://pypi.org/project/local-operator/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/local-operator"></a>
  <a href="./LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/damianvtran/local-operator"></a>
  <a href="https://github.com/damianvtran/local-operator-ui/releases/latest"><img alt="Desktop app latest release" src="https://img.shields.io/github/v/release/damianvtran/local-operator-ui?label=desktop%20app"></a>
</p>

**Local Operator** is the runtime that hosts, supervises and connects your
agents. One session plans its work, runs tools, browses and remembers what it
did. Give it a team and it becomes a manager that delegates to
tool-restricted workers, messages sibling sessions in other repos, schedules
its own follow-ups and picks them back up after you close the terminal. It
runs on your machine, asks before it writes or executes when you set Ask,
draws on the ChatGPT, Claude, Kimi, Grok, Z.AI and Qwen subscriptions you
already pay for, and is MIT licensed.

## Get it

| Surface | Where |
| --- | --- |
| **Desktop app** (macOS, Windows, Linux) | [Latest release](https://github.com/damianvtran/local-operator-ui/releases/latest) (always the newest build) · [project website](https://local-operator.com/download) · or via npm, [below](#install-the-desktop-app-from-npm) |
| **Terminal UI (TUI)** (macOS, Linux, Windows) | One-line installer, [below](#install-the-terminal-ui) |
| **Phone** | [`lop mobile`](#phone-access) web relay, available now · native [iOS/Android app](https://github.com/damianvtran/local-operator-mobile) **in development**, not yet in any app store |
| **Browser extension** | [Chrome Web Store](https://chromewebstore.google.com/detail/local-operator/omibaecbjdhgbbcedbnnnmjpmopfheof): let agents drive the Chromium browser you already use |

### Install the desktop app from npm

```bash
npx local-operator-ui
```

### Install the terminal UI

No Python needed: the installers use [uv](https://docs.astral.sh/uv/), which
brings Python 3.12+.

macOS / Linux:

```bash
curl -LsSf https://raw.githubusercontent.com/damianvtran/local-operator/main/scripts/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/damianvtran/local-operator/main/scripts/install.ps1 | iex"
```

With a package manager:

```bash
uv tool install local-operator    # or: pipx install local-operator
```

## Quickstart

```bash
lop                  # opens the setup screen
/login radient       # recommended: one browser sign-in, many models, no API key needed
```

`/login` also lists every subscription (ChatGPT, Claude, SuperGrok, Kimi, Z.AI),
API key (OpenAI, Anthropic, xAI, Google, DeepSeek, OpenRouter, Mistral, Qwen)
and local server (LM Studio, Ollama, vLLM, llama.cpp). After sign-in **Aida**,
your chief of staff, says hello and helps you set up your first agents and
teams. `esc` stops the agent, `/help` lists commands, `lop update` upgrades.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./static/team-run-hero-2x-dark.webp">
    <source media="(prefers-color-scheme: light)" srcset="./static/team-run-hero-2x-light.webp">
    <img src="./static/team-run-hero-2x-light.webp" alt="Local Operator desktop demo: the sidebar lists agents and teams including product-team with Checkout recovery pinned, the manager coordinates checkout recovery across coder, designer, and reviewer subagents, the right-hand Overview card tracks the active project, 3 running subagents, pull request #418, and files, and a follow-up draft is open in the inset composer." width="720">
  </picture>
</p>
<p align="center"><i>Staged desktop UI demo: the Product team’s manager splits checkout recovery work among coding, design, and review agents while the right-hand Overview card tracks active subagents, PR #418, and touched files.</i></p>

<p align="center">
  <img src="./static/tui-welcome.png" alt="The Local Operator terminal UI welcome screen with tips and the composer ready for a first prompt" width="860">
</p>
<p align="center"><i>Terminal UI (TUI)</i></p>

More → [getting started](docs/guide/getting-started.md) (plain `pip`,
local models, first-run details) · [why Local Operator](docs/guide/overview.md)

**Sections:**
[Desktop app](#desktop-app) ·
[Agent organizations](#agent-organizations) ·
[Agent mesh](#agent-mesh) ·
[Always on](#always-on) ·
[Phone access](#phone-access) ·
[Subscriptions and providers](#subscriptions-and-providers) ·
[Benchmarks](#benchmarks) ·
[Terminal UI](#terminal-ui) ·
[Safety](#safety-model)

## Desktop app

The desktop app, [Local Operator UI](https://github.com/damianvtran/local-operator-ui),
drives the same sessions, teams, schedules and configuration as the TUI, and
adds what a terminal cannot draw:

- a Chromium **browser pane** the agent can drive, with approval before it acts on a page;
- a **file canvas** for markdown, code, HTML, images, PDFs, spreadsheets, audio and video;
- **pages** for agents, teams, projects, schedules, the Agent Hub, the mesh and settings, behind a command palette.

The app bundles its own backend (or uses an existing `lop` install). It checks
GitHub Releases for new versions and installs one when you confirm.

<p align="center">
  <img src="./static/ui-media-in-conversation.png" alt="A desktop app conversation with images inline: a pasted chart, a collapsed work summary and rendered bar chart above the agent's write-up, and the right-hand Overview card listing the generated chart and report files" width="720">
</p>

More → [desktop app guide](docs/guide/desktop-app.md)

## Agent organizations

- **Subagents** fan parallel work out into background workers; a live dock
  shows each worker's status, spend and progress.
- **Roles are capability boundaries**: a `reviewer` keeps read and test access
  but loses the tools to edit what it reviews, and the restriction is
  inherited at any depth. Starter roles (`reviewer`, `coder`, `architect`,
  `manager`, `designer`, `scout`, `ux-reviewer`, …) ship in the package.
- **Teams** are saved rosters (a manager plus members) with a *collaboration*
  brief and a *project* brief; swap the project brief to staff a different
  product. Teams nest; `/team chart <name>` draws the org chart.
- `/team <name> <request>` hands a request to a team; `lop agents` and
  `lop teams` manage them from a shell.

<p align="center">
  <img src="./static/ui-subagents.png" alt="The desktop app's right-hand canvas during a fan-out: tabbed concurrent subagents beside the parent conversation, with the active reviewer tab showing its role, elapsed time, context use, spend, live transcript, and a composer to message the subagent directly" width="720">
</p>

<p align="center">
  <img src="./static/ui-teams.png" alt="The desktop app's Teams view with release-crew open: its manager, members with counts, model and effort override table, purpose, collaboration instructions, and an inline composer to ask for changes" width="720">
</p>

More → [organizations guide](docs/guide/organizations.md#agent-organizations) ·
[agents](local_operator/guides/agents/GUIDE.md) · [teams](local_operator/guides/teams/GUIDE.md)

## Cross-agent messaging

A manager peeks at, questions, steers, pauses and resumes its workers through
`hub`. Independent sessions in different repos message each other with `send`
(`lop send` from a shell): leave a note, wake an idle peer, or redirect one
mid-turn. Every delivery leaves a receipt on both ends; it is loopback only and
bounded by your OS account.

```bash
lop sessions                                              # every session on this machine
lop send "release cutter" --wake "the deploy finished; verify prod"
```

More → [cross-agent communication](docs/guide/organizations.md#cross-agent-communication) ·
[peer-messaging guide](local_operator/guides/peer-messaging/GUIDE.md)

## Agent mesh

`lop network` pairs your own machines into a peer-to-peer **mesh**: their
sessions appear in one sidebar, and you can start, move, warm or stop a session
on another device without leaving yours. Pairing is a single-use token plus a
code two people compare on two screens; logins are brokered, not copied.

```bash
lop network init devmesh && lop network invite --role drive   # on the owning device
lop network join @/path/to/token                              # on the other device
```

<p align="center">
  <img src="./static/tui-mesh-sidebar.png" alt="The Local Operator sidebar with another device's running sessions grouped under that device's heading beside this device's own sessions" width="720">
</p>

More → [mesh walkthrough](docs/guide/mesh.md) · [network guide](local_operator/guides/network/GUIDE.md)

## Always on

- **Wakes** schedule future turns and persist; on macOS a wake supervisor fires
  them even after the terminal is closed (`lop wake status`).
- **Background jobs** (`task`, `bash background=true`) report back on their
  own; `wait` blocks until something settles instead of polling.
- `lop exec --background` detaches a whole task; paused subagents resume
  after a restart.
- The **mobile daemon** keeps every session reachable from your phone.

<p align="center">
  <img src="./static/ui-schedules.png" alt="The desktop app's Schedules page listing recurring wakes by conversation with their cadence and next run" width="720">
</p>

More → [always-on guide](docs/guide/always-on.md)

## Phone access

`lop mobile install` runs a supervised daemon that serves a phone web client
for every `lop` session on the machine: watch transcripts stream, steer a
turn, switch model, run slash commands, drill into subagents and start new
sessions. It binds loopback only; reach it remotely through a
[Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/)
with Access, or [Tailscale](https://tailscale.com/). Or just ask the agent to
*"set up phone access"*.

The native [Local Operator Mobile](https://github.com/damianvtran/local-operator-mobile)
app for iOS and Android talks to the same relay. It is **in development**: no
build is published in any app store yet.

<table width="100%">
  <tr>
    <td align="center" valign="top"><img src="./static/mobile-relay-list.png" alt="The lop mobile web relay on a phone: the Conversations list with All, Needs you · 2 and Unread · 2 filters, Pinned and Active sections whose rows carry tags, working spinners, new, not answering and 2 asks markers, and a New button" width="300"></td>
    <td align="center" valign="top"><img src="./static/mobile-relay-session.png" alt="The lop mobile web relay on a phone: the Relay redesign review session, Working · 1m41s, with a transcript of code and measurement tables, a pinned working line with Stop, chips for 1 question, Agents 1/3 · 1 failed and Tasks 2/6, and the Steer the agent composer showing the model, context use and spend" width="300"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><i>Web relay (<code>lop mobile</code>), available now</i></td>
  </tr>
</table>

<table width="100%">
  <tr>
    <td align="center" valign="top"><img src="./static/mobile-app-sessions.png" alt="The native Local Operator Mobile app: the conversations drawer with running and older sessions across several computers (Studio mini, Laptop, Build mini), the computer switcher, Team Bridge, and an Inbox, Past, Projects, Schedules and Library bar" width="300"></td>
    <td align="center" valign="top"><img src="./static/mobile-app-session.png" alt="The native Local Operator Mobile app: the Refactor the relay client session, Working · 2m 09s, with tool rows, a cross-session message from the release owner, parent and subagent hand-offs, a pinned working line with stop, Tasks 3/5 and Agents 1/6 strips, 2 queued messages, and the composer with a mic button" width="300"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><i>Native app, in development (not yet in any store)</i></td>
  </tr>
</table>

More → [phone access](docs/guide/phone-access.md) · [mobile reference](docs/mobile.md)

## Browser extension

The free [Local Operator extension](https://chromewebstore.google.com/detail/local-operator/omibaecbjdhgbbcedbnnnmjpmopfheof)
lets the `browser` tool drive Chrome, Edge, Arc or Brave with your real logins,
through a loopback bridge pinned to your extension by a pairing code. The agent
asks before reaching a new site.

```bash
lop browser install && lop browser pair   # then enter the code in the extension popup
```

More → [browser extension](docs/guide/browser-extension.md) · [browser tool reference](docs/BROWSER.md)

## Subscriptions and providers

Sign in with accounts you already have. Two accounts on one provider form a
rotation pool; when a pool is spent, the request walks your model fallback
chain. `/usage` shows quota windows and spend, `/failovers` the cascade.

| Provider | Sign in / key |
| --- | --- |
| ChatGPT / OpenAI | `lop login openai` (Plus/Pro; `openai-device` headless), or `OPENAI_API_KEY` |
| Claude / Anthropic | `lop login anthropic` (Pro/Max), or `ANTHROPIC_API_KEY` |
| Claude on Amazon Bedrock | `lop login bedrock` (Bedrock API key), `AWS_BEARER_TOKEN_BEDROCK`, or an AWS role ([guide](docs/providers/BEDROCK.md)) |
| Kimi (Moonshot) | `lop login kimi` / `kimi-wechat`, or `KIMI_API_KEY` |
| Grok / xAI | `lop login xai-oauth`, or `XAI_API_KEY` |
| Z.AI (GLM) | `lop login zai-oauth` (GLM Coding Plan), or `ZAI_API_KEY` |
| Qwen (Alibaba) | `lop login alibaba-token-plan-oauth`, or API key |
| Meta Muse Code (unofficial) | `lop login meta-muse` ([limitations](docs/META_MUSE.md)) |
| Meta Model API (pay-as-you-go) | `lop login meta`, or `META_API_KEY` ([guide](docs/META_MODEL_API.md)) |
| Google Gemini · DeepSeek · Mistral | `GOOGLE_AI_STUDIO_API_KEY` · `DEEPSEEK_API_KEY` · `MISTRAL_API_KEY` |
| OpenRouter · Radient | `OPENROUTER_API_KEY` · `lop login radient` (automatic per-step model selection) |
| LM Studio, Ollama, vLLM, llama.cpp, OpenAI-compatible | `/login`, your own server, optional token ([guide](docs/LOCAL_PROVIDERS.md)) |

The prompt is laid out for provider prompt caches: a stable prefix,
cache-aware pruning of stale tool output, a longer Anthropic cache window for
large contexts, and lazily loaded skills and MCP tools.

More → [subscriptions and failover](docs/guide/subscriptions.md) ·
[providers](docs/guide/providers.md) · [cache efficiency](docs/guide/cache-efficiency.md) ·
[Radient](docs/guide/radient.md)

## Benchmarks

Running the same frontier models under a matched setup (`stock` native tools
plus shared pinned `desktop_mcp`, secondary native-product tier, not an
official XLANG leaderboard submission), Local Operator cuts provider spend
substantially on [OSWorld 2.1](benchmarks/osworld_2_1/README.md) (`408`
episodes on `local-operator 0.134.10`, official `claude-sonnet-4.6` judge,
exact OpenRouter metered USD), while accuracy deltas remain statistically
inconclusive (`ns`) at `K = 1` (full-suite accuracy superiority is not claimed
under [`PROTOCOL.md §5`](benchmarks/osworld_2_1/v2.1/matched-offline82/PROTOCOL.md)):

- **Primary `offline-82`:** On Claude Sonnet 5.5 (`82/82` pairs vs. Claude
  Code `2.1.337`), Local Operator cut wire cost by **`−30.0%`** (`$59.25` vs.
  `$84.59`, `p = 1.0e-5 ***`) and wall time by **`−22.7%`** (`p = 0.0086 **`),
  finishing at `39.0%` vs. `37.8%` strict binary (`+1.2 pp ns`) and `72.7%` vs.
  `69.8%` mean partial (`+2.9 pp ns`), or **`−32.1%`** lower cost per solved
  task (`$1.85` vs. `$2.73`). On strictly blinded `unexposed-62` (`62/62`
  pairs), cost fell **`−27.0%`** (`p = 0.00175 **`) with `40.3%` vs. `41.9%`
  binary (`−1.6 pp ns`) and `+2.5 pp` partial (`ns`). On GPT-6.2 Sol (`offline-82`
  vs. Codex CLI `0.174.0`), an upstream OpenAI HTTP 403 block halted Block 1
  after `27` clean early-finishing pairs: wire cost fell **`−26.8%`**
  (`p = 9.0e-5 ***`), while truncated observed accuracy finished lower
  (`−3.7 pp` binary `ns`, `−9.4 pp` partial `ns`; full-82 Sol accuracy remains
  unconfirmed).
- **Complete `Dev20` dual-model canary (`exposed-20` dev cohort, `20/20` pairs
  per model, never pooled with `offline-82`):** Local Operator led both Claude
  Code on Sonnet 5.5 (`−39.9%` cost `p = 0.0018 **`, `+15.0 pp` binary `ns`,
  `+8.8 pp` partial `ns`) and Codex CLI on GPT-6.2 Sol (`−11.9%` cost `ns`,
  `+15.0 pp` binary `ns`, `+16.2 pp` partial `ns`).

![OSWorld 2.1 Gen 35 same-model head-to-head comparison: local-operator 0.134.10 vs. Claude Code 2.1.337 (Claude Sonnet 5.5) and Codex CLI 0.174.0 (GPT-6.2 Sol) across Mean Wire Cost per Task, Strict Binary Completion, and Mean Partial Score with 95% CIs and paired permutation significance brackets.](benchmarks/osworld_2_1/v2.1/matched-offline82/figures/fig1_headline_bars.svg)
*Same-model OSWorld 2.1 comparison (`local-operator 0.134.10` vs. Claude Code `2.1.337` and Codex CLI `0.174.0`): wire cost, strict binary completion, and mean partial score with arm-level 95% CIs and paired `cPerm` p-values.*

More → [OSWorld 2.1 results, frontier matrix & credential-free replay](benchmarks/osworld_2_1/README.md) ·
[automation pipeline benchmark (`0.4864×` cost vs. Claude Code)](benchmarks/automation_pipeline/README.md) ·
[benchmark catalog](benchmarks/README.md)

## Terminal UI

A full-screen [Textual](https://textual.textualize.io/) app: every tool call is
an expandable card or a one-line receipt, approvals show the exact command, and
the status line tracks step, tokens and cost.

<p align="center">
  <img src="./static/tui-subagents.png" alt="The terminal UI with a manager session and concurrent workers in the subagent dock, each showing elapsed time, context use and cost, above a shared to-do list" width="720">
</p>

| Command / key | What it does |
| --- | --- |
| `/model`, `/effort`, `/fast` | Switch model · reasoning effort (`shift+tab` cycles) · fast mode |
| `/approvals` | Whether tools ask first (`ask` / `auto`) |
| `/resume`, `/new`, `/reload`, `/update` | Past sessions · fresh conversation · relaunch · upgrade |
| `/goal`, `/loop` | Set an objective a judge checks each turn · iterate toward it |
| `/team`, `/skills`, `/mcp`, `/search` | Teams · loaded skills · MCP servers · web-search providers |
| `/usage`, `/context`, `/session`, `/failovers` | Quota and spend · context contents · session cost · model cascade |
| `/credential` | Hand over a secret as a masked chip the model never reads |
| `/network`, `/move` | Mesh peers and sessions · move a session between devices |
| `/btw`, `f8` | Side question off the record · aside without losing your draft |
| `$<skill>` | Run a named skill on the rest of the line |
| `esc` · `ctrl+b` · `ctrl+t` / `ctrl+g` | Stop the agent · sidebar · to-do list / subagent panel |

Type while the agent works and your message lands as steering at its next step.

More → [TUI tour, full command and key tables](docs/guide/tui.md)

## What the agent can do

`bash`, a persistent Python `eval`, `read`/`write`/`edit`/`glob`/`grep`/`lsp`,
load-balanced `web_search` (free providers first), `web_fetch`, `browser`,
`todo`, `ask`, `secret`, and the organization tools (`task`, `hub`, `jobs`,
`wait`, `send`, `agent`, `team`, `wake`). Skills (`SKILL.md` folders) are
indexed semantically and load on demand; MCP servers load tool schemas only
when enabled.

More → [tools, web search, skills and MCP](docs/guide/tools.md) · [MCP reference](docs/mcp.md)

## Headless and server

```bash
lop exec "summarize the failures in ./test.log"          # exit code 0 = success
lop exec "review the change" --team release --background
lop serve                                                # FastAPI on 127.0.0.1:1111
```

More → [headless and server modes](docs/guide/headless-and-server.md) ·
[exec reference](docs/EXEC.md) · [SDK](docs/SDK.md)

## Configuration and credentials

Configuration lives in `~/.local-operator/config.yml` (`lop config list`, or
`/settings` in the TUI); machine-wide instructions in
`~/.local-operator/system_prompt.md`, plus `~/.agents/AGENTS.md` if present.
Provider keys (`lop credential`), OAuth logins (`lop login`), session
credentials (`/credential`) and the AES-256-GCM encrypted long-term store
(`lop secret`) are separate, each with its own guarantees and limits.
Optional extras (`server`, `mcp`, `images`, `tokenizer`, `fetch`, `lsp`, `all`),
Nix and Docker are covered too.

More → [installation options, configuration, credentials and shell environment](docs/guide/configuration.md)

## Safety model

- **You choose Ask or Auto**: in Ask mode writes and commands show the exact
  command and wait. On a new install, requests you type run without asking;
  scheduled runs and teammates' replies still wait. See [Safety](docs/guide/safety.md).
- **Visible receipts** for every tool call; peer messages arrive as distinct cards.
- **Roles cannot escalate**, and neither can anything they delegate to.
- **Loopback only**: peer messaging, the mobile daemon and the browser bridge
  bind to loopback and authenticate.
- **Local-first option**: a local model with `lop search off` and
  `lop fetch set enabled off` keeps every prompt on the machine.

More → [safety model](docs/guide/safety.md) · [endpoint protection](docs/ENDPOINT_PROTECTION.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for bug reports, development setup and
pull requests; [AGENTS.md](./AGENTS.md) is the working guide for agents
changing this codebase, and [docs/REWRITE.md](./docs/REWRITE.md) covers the
architecture. The [documentation map](docs/README.md),
[evaluation catalog](evals/README.md) and [benchmark catalog](benchmarks/README.md)
index current guidance, reusable tooling and historical records.

## Credits

Local Operator's implementation was shaped by studying these open-source
projects; thank you to their authors and contributors:
[opencode](https://github.com/anomalyco/opencode) (Dax Raad and the Anomaly team) ·
[oh-my-pi](https://github.com/can1357/oh-my-pi) (Can Bölük), building on
[Pi](https://github.com/earendil-works/pi) (Mario Zechner) ·
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (DeepSeek AI; not reviewed or endorsed by them) ·
[pstack](https://github.com/cursor/plugins/tree/main/pstack) (Lauren Tan) ·
[superpowers](https://github.com/obra/superpowers) (Jesse Vincent) ·
[anthropics/skills](https://github.com/anthropics/skills) (Anthropic) ·
[ux-ui-agent-skills](https://github.com/plugin87/ux-ui-agent-skills) (plugin87) ·
[claude-skills](https://github.com/jezweb/claude-skills) (Jeremy Dawes) ·
[agent-config](https://github.com/event4u-app/agent-config) (event4u-app) ·
[platform-design-skills](https://github.com/ehmo/platform-design-skills) (ehmo) ·
[microsoft/skills](https://github.com/microsoft/skills) (Microsoft) ·
[Vercel design.md](https://vercel.com/design.md) & [Web Interface Guidelines](https://vercel.com/design/guidelines) (Vercel; not reviewed or endorsed by them) ·
[mattpocock/skills](https://github.com/mattpocock/skills) (Matt Pocock) ·
[awesome-agent-skills](https://github.com/VoltAgent/awesome-agent-skills) (VoltAgent).
What each one informed, and a note on reuse and credit:
[credits in full](docs/guide/credits.md).

Session voice credits [qwen-audio-agent](https://github.com/QwenAudio/qwen-audio-agent) (QwenAudio),
[speech-to-speech](https://github.com/huggingface/speech-to-speech) (Hugging Face), the Qwen3-TTS, Parakeet and
Smart Turn models, and [Silero VAD](https://github.com/snakers4/silero-vad) (Silero Team); not reviewed or endorsed
by them. Speech runs through Radient or your own ElevenLabs key; see [credits in full](docs/guide/credits.md#session-voice).

Core contributor: Damian Tran &lt;[damian@gominerva.com](mailto:damian@gominerva.com)&gt;.

## License

MIT. See [LICENSE](LICENSE).
