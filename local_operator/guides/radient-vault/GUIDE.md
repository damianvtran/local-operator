---
name: radient-vault
description: "Use a credential a teammate shared in Radient Vault, or one kept there for another machine; your own credentials stay in the local secret store."
requires: radient-vault
---

# Reading and sharing credentials with Radient Vault

The local encrypted store (`secret` store/retrieve, `lop secret`) stays the default. Use Vault
only for credentials a teammate shares, for sharing with teammates, or for another machine.

## Read one

`secret(op='vault_resolve', vault_id='vlt_…', item_id='vit_…', name='DEPLOY_KEY')`

Take ids from the user, a Team Bridge `vault_items` pill, or a Console item link; never guess.
The **session credential** is `$RADIENT_VAULT_<NAME>` in `bash` or `secrets["RADIENT_VAULT_<NAME>"]`
in `eval` (with `RADIENT_VAULT_<NAME>_USERNAME` when present). They are never shown to you or saved
locally and last only for this session. Never echo, write to disk, or paste them.

## Share one (blind upload)

With a **share (write)** grant on a specific vault, blindly share an existing credential:
`secret(op='vault_share', source_secret='TOKEN', vault_id='vlt_…', name='Deploy Token', kind='token', ttl_seconds=3600)`

- `source_secret` names an existing session or `lop secret` credential (session first); **never pass a
  raw `value`** (refused before any store or network call).
- Optional `source_username_secret` or non-secret `username` (mutually exclusive) and `ttl_seconds`
  (`0` durable or `60..2592000` within grant cap).
- Prompts for metadata-only confirmation (person-only for `lop secret`), returns only
  `{vault_id, item_id, expires_at}`, and attaches to Team Bridge `dm`/`channel_post` via `vault_items`.

## Refusals & revocation

Native: Run `lop vault enroll`, activate in Console **Devices**, then separately approve access
in **Agent access**. Run `lop vault connect --sync` (or `lop vault connect`); compare fingerprints
and send existing approvals from **Sync approved Vault access**. If activation changed, enroll,
activate, re-approve, then sync. Retry once after verified sync; writes need write approval.
Legacy: `lop vault connect` opens approval; `--sync` is browser-free. Revoke in **Agent access**.
On `"isn't available yet"`, stop.
