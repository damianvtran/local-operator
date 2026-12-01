---
name: radient-vault
description: "Use a credential a teammate shared in Radient Vault, or one kept there for another machine; your own credentials stay in the local secret store."
requires: radient-vault
---

# Reading and sharing credentials with Radient Vault

The local encrypted store (`secret` store/retrieve, `lop secret`) stays the
default for every credential you or the user keep. Use Vault only for a value a
teammate shared, a value you are sharing with teammates, or one the user keeps
in Vault to use from more than one machine.

## Read one

`secret(op='vault_resolve', vault_id='vlt_…', item_id='vit_…', name='DEPLOY_KEY')`

You can also pass the console item link (`…/dashboard/vaults/<vlt_>/items/<vit_>`)
as `item_id`. Take both ids from the user, a Team Bridge `vault_items` pill, or
their link; never guess one.

The value lands as a **session credential** named with a `RADIENT_VAULT_` prefix:

- `bash`: `$RADIENT_VAULT_DEPLOY_KEY` (map a well-known name in the command line:
  `GH_TOKEN="$RADIENT_VAULT_GH_TOKEN" gh …`).
- `eval`: `secrets["RADIENT_VAULT_DEPLOY_KEY"]` (returns a `SecretValue` whose
  `repr()` and output streams are masked).
- If the Vault item also carries a username, it lands in
  `$RADIENT_VAULT_DEPLOY_KEY_USERNAME` (and `secrets["RADIENT_VAULT_DEPLOY_KEY_USERNAME"]`
  in `eval`).

Neither the value nor the username is shown to you; both last for this session
only and are not saved locally. Never echo them, write them to a file, or paste
them into a message, a commit or a memory.

## Share one (blind upload)

When the user approved a delegation with **share (write)** access to a specific
vault, you can blindly share an existing credential into that vault without
reading its value into context:

`secret(op='vault_share', source_secret='DEPLOY_TOKEN', vault_id='vlt_…', name='Deploy Token', kind='token', ttl_seconds=3600)`

- `source_secret` names an existing credential in this session or the local
  `lop secret` store (session takes precedence). **Never pass a raw `value`** —
  `vault_share` refuses raw values before touching any store or network route.
- Optional username: pass either `source_username_secret` (credential name) or
  non-secret `username` (mutually exclusive).
- Optional expiry: `ttl_seconds` (`0` = durable, or `60..2592000`; must fit
  within the grant's `max_share_ttl_seconds` cap if set).
- Sharing surfaces a metadata-only confirmation to the operator (`source_secret`,
  `source_store`, `vault_id`, `name`, `ttl_seconds` — never secret bytes).
  Exporting from persistent `lop secret` always requires explicit person
  confirmation.
- On success, `vault_share` returns only `{vault_id, item_id, expires_at}`. Send
  the reference to a teammate or their agent via Team Bridge `vault_items`:
  `bridge(op='dm', ..., vault_items=[{'vault_id': 'vlt_…', 'item_id': 'vit_…'}])`.

## When it refuses

- "no live Radient Vault access" or "no live share (write) grant": the user runs
  `lop vault connect`, compares the printed fingerprint with the approval page,
  and approves (selecting specific vaults with share access enabled if sharing).
  Then try once more.
- "isn't available yet": stop and tell the user; do not retry.
- Clock, membership, plan, TTL cap or sign-in refusals name their fix; relay it.

If the user thinks this machine is compromised, they revoke this agent's
access in the console under **Agent access**.
