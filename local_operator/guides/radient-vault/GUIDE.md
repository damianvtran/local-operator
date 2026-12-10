---
name: radient-vault
description: "Use a credential a teammate shared in Radient Vault, or one kept there for another machine; your own credentials stay in the local secret store."
requires: radient-vault
---

# Reading and sharing credentials with Radient Vault

The local encrypted store (`secret` store/retrieve, `lop secret`) stays the default for every
credential you or the user keep. Use Vault only for a value a teammate shared, one you are sharing
with teammates, or one kept for another machine.

## Read one

`secret(op='vault_resolve', vault_id='vlt_…', item_id='vit_…', name='DEPLOY_KEY')`

Take ids from the user, a Team Bridge `vault_items` pill, or the console link (`…/vaults/<vlt_>/items/<vit_>`)
as `item_id`; never guess one. The value lands as a **session credential** at `$RADIENT_VAULT_<NAME>`
in `bash` and `secrets["RADIENT_VAULT_<NAME>"]` in `eval` (plus `RADIENT_VAULT_<NAME>_USERNAME` when
present). Both are never shown to you, last for this session only, and are not saved locally; never
echo, write to disk, or paste them.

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

On a new native device, run `lop vault enroll`; sign in to the same Team in Console on that device.
Run `lop vault connect`, compare fingerprints, approve, then retry once. Revoke in **Agent access**.
For existing grants, `lop vault connect --sync` is read-only: native uses **Sync approved access**
in Console; legacy is browser-free. On `"isn't available yet"`, stop.
