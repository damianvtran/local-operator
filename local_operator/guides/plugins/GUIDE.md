---
name: plugins
summary: Set up the built-in Gmail and Outlook account plugins.
description: Connect, install, or sign in to the curated Gmail / Google Workspace and Outlook / Microsoft 365 plugins. Enable native plugins, choose mail permissions, add another account, and finish OAuth in the operator's local browser. Not for ordinary inbox reads/sends, account repair, or external MCP installs.
---

# Set up Gmail or Outlook in Local Operator

This guide is for the first-party native `google-workspace` and `microsoft-365` plugins. They're packaged with Local Operator: no download, `npx`, server URL, or change to `mcp.json` is needed. For a third-party server, use `guide://mcp` instead.

## Connect an account

1. Work from a local desktop or TUI conversation on the computer running Local Operator. The operator can say **“Connect my Gmail”**, **“Set up my Google Workspace account”**, **“Connect my Outlook”**, or **“Sign in to my Microsoft 365 account”**. An install-only request (“Install Gmail”) is not permission to start sign-in. A subagent, scheduled run, or request relayed from another session cannot connect an account for the operator.
2. Read `tool://plugins`. Call `plugins` with `op=list` to see both native plugins, which ones are enabled, connected account counts, the default mail bundles, optional bundles, and MCP availability. For enablement only, call `op=install` with the plugin ID. For account setup, tell the operator they'll choose the account and finish consent in their browser, then call `op=connect` with the plugin ID. It enables the plugin if needed. If an account is already connected, it does not open another sign-in by default.
3. The operator chooses the account and permissions in the system browser. While the tool is running, finish on the browser page; the conversation resumes when Local Operator receives the callback. Stop the turn to cancel. **Never ask for a password, a sign-in URL, a browser callback URL, a one-time code, a token, or a client secret in chat, tool arguments, or an `ask`.**
4. Wait for the tool's final status. `installed` means enabled, not signed in; `needs_oauth` means a usable mail grant was not confirmed. `connected` refers to the stored account, not every optional permission: check `missing_bundles` and the `mount` status before claiming a capability is ready. If it returns an `mcp_resource`, read `mcp://google-workspace` or `mcp://microsoft-365`, then read only the detail pages for needed tools. Those native tools are available in the same session without loading all schemas or reconnecting unrelated servers.

## Keep permissions and accounts intentional

- **Gmail / Google Workspace:** `gmail_read_draft` is the default. It requests Gmail read and compose scopes; Google's compose scope itself allows sending. The plugin's separate `gmail_send` bundle requests sending and message modification. Other supported opt-ins are `calendar` and `drive`; no full-Drive grant is requested here.
- **Outlook / Microsoft 365:** `mail_read_draft` is the default. Microsoft grants `Mail.ReadWrite` for mail and drafts, not `Mail.Send`. Supported opt-ins are `mail_send`, `calendar`, `onedrive`, and `sharepoint`. Your organization may require approval for selected access.
- Only include `optional_bundles` when the operator explicitly names them in the same setup request, for example **“Connect my Outlook including calendar”**. You may decline individual permissions in the provider's consent screen. Do not widen scopes to work around a missing permission.
- To add a different account, the operator can say **“Connect another Gmail account”** or **“Add a second Outlook account.”** Use `op=connect` with `add_account=true` and let the operator choose the other identity in the browser. Existing accounts and their grants are left intact. Selecting an existing identity does not replace its grant. This tool does not reset, remove, reauthenticate, or upgrade existing accounts.

## If setup cannot finish

- **Browser unavailable or callback unreachable:** no sign-in is waiting after the tool returns. Open a desktop or TUI conversation on the computer with your browser and repeat the explicit request. Don't run this flow over SSH or from a phone, forward the callback, or paste it into chat. When the provider screen shows a decline or the turn was stopped, retry only if the operator asks.
- **`unavailable_config`:** the installation is not a completed account connection. Google needs the Local Operator OAuth broker to enable Google Workspace, or an authorized Google Desktop OAuth client supplied by the operator (`LOCAL_OPERATOR_GOOGLE_OAUTH_CLIENT_ID` and `LOCAL_OPERATOR_GOOGLE_OAUTH_CLIENT_SECRET` in the Local Operator runtime environment). The packaged Microsoft public client uses the registered `http://localhost` root redirect and requires no secret; an approved custom public Desktop Entra client (`LOCAL_OPERATOR_MS_OAUTH_CLIENT_ID`, optionally `LOCAL_OPERATOR_MS_OAUTH_TENANT_ID`) uses `http://localhost/callback`. Your organization can still restrict delegated permissions or block sign-in. Don't set or ask for credential values in chat; an operator or administrator must configure the provider before retrying. Don't substitute a different client registration.
- **`shadowed`:** an existing same-name MCP declaration wins. Local Operator does not rename, edit, install over it, or attach its credentials to that server. **`suppressed`** or **`no_tools`** means current MCP policy blocks the native server or its tools. Consult `guide://mcp` for configuration precedence and filtering. Don't bypass the operator's MCP policy.
