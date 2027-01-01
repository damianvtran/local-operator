"""Stage static, reviewed enrollment copy in the unsigned key agent. No renderer."""

from __future__ import annotations

import hashlib
import json
import plistlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from local_operator.i18n import catalogues  # noqa: E402
from scripts.i18n import ledger  # noqa: E402

NAMESPACE = "operator.cloud_enrollment"
# Keep the signing job Python/stdlib-only. The native test checks this inventory
# against CloudHostRelease.disclosure + scopes, not just against English.
KEYS = (
    "code",
    "enroll",
    "confirm",
    "cancel",
    "presence",
    "account_id",
    "tenant_id",
    "fingerprint",
    "root.presence",
    "not_after_ms",
    "policy_digest",
    "expires_at_ms",
    "transaction_sha256",
    "approve_once",
    "loosen_session",
)


def table(locale: str, raw: bytes) -> bytes:
    messages = json.loads(raw)
    if not isinstance(messages, dict) or messages.keys() != {f"{NAMESPACE}.{k}" for k in KEYS}:
        raise ValueError(f"wrong enrollment disclosure inventory: {locale}")
    entries = {}
    for key in KEYS:
        message = messages[f"{NAMESPACE}.{key}"]
        # The native consumer displays literals, never ICU arguments or key names.
        if (
            not isinstance(message, str)
            or message.strip() in ("", key, f"{NAMESPACE}.{key}")
            or "{" in message
            or "}" in message
        ):
            raise ValueError(f"invalid enrollment disclosure: {locale}/{key}")
        entries[key] = message
    data = plistlib.dumps(entries, fmt=plistlib.FMT_BINARY)
    if len(data) > 64 << 10:
        raise ValueError(f"oversized enrollment disclosure: {locale}")
    return data


def stage(resources: Path) -> None:
    if any(resources.glob("*.lproj")) or (resources / "CloudEnrollment.strings").exists():
        raise ValueError("refusing existing disclosure or localization in staging directory")
    manifest = json.loads((ROOT / "i18n/languages.json").read_bytes())
    locales = [row["code"] for row in manifest["languages"]]
    shipped = json.loads((ROOT / "local_operator/i18n/data/shipped.json").read_bytes())
    if "en" not in locales or locales != shipped["locales"]:
        raise ValueError("enrollment requires every supported locale to be shipped")

    # Last receipt wins. Bind the *translated bytes* too: a fresh English hash
    # alone cannot tell whether someone changed a translation after its audit.
    audits = {r["locale"]: r for r in ledger.load_entries(ROOT) if r["namespace"] == NAMESPACE}
    copy = {locale: catalogues.catalogue_bytes(locale, NAMESPACE) for locale in locales}
    source = hashlib.sha256(copy["en"]).hexdigest()
    tables = {}
    for locale, raw in copy.items():
        audit = audits.get(locale, {})
        if locale != "en" and (
            audit.get("status") != "passed"
            or audit.get("source_sha256") != source
            or audit.get("target_sha256") != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError(f"missing or stale enrollment disclosure audit: {locale}")
        tables[locale] = table(locale, raw)

    # No partial set on a failed audit, no root table shadowing a localization.
    for locale, data in tables.items():
        directory = resources / f"{locale}.lproj"
        directory.mkdir()
        (directory / "CloudEnrollment.strings").write_bytes(data)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
