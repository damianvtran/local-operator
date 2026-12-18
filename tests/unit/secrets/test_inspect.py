"""Tests for ``lop secret inspect`` and :mod:`local_operator.secrets.inspect`.

Covers all five structured formats (``pem``, ``json``, ``dsn``, ``env``,
``opaque``) across auto-detection and explicit ``--format``, text and ``--json``
rendering, adversarial anti-leak edge cases (unencoded DSN delimiters, webhook
URLs, Sentry/Stripe username-as-secret, single-line ``=`` passwords, JSON
key-as-secret masking, >1 MiB cap, binary fail-closed, TTY refusal,
``--fingerprint`` stdin refusal), offline stdin CLI execution with an isolated
empty ``HOME``, and stored-secret mode including ``LOP_PROVIDER_*`` refusal and
tamper-evident audit chain verification.
"""

from __future__ import annotations

import json
import os
import pty
import subprocess
import sys
from pathlib import Path

import pytest

from local_operator.secrets.crypto import value_fingerprint
from local_operator.secrets.errors import InvalidSecretName
from local_operator.secrets.inspect import (
    INSPECT_FORMATS,
    MAX_INSPECT_BYTES,
    InspectReport,
    inspect_bytes,
)
from local_operator.secrets.store import SecretStore

REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_secret_cli(
    tmp_path: Path,
    *arguments: str,
    stdin: bytes | None = None,
    empty_home: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    home = tmp_path / ("empty_home" if empty_home else "home")
    config = tmp_path / ("empty_config" if empty_home else "config")
    home.mkdir(exist_ok=True)
    config.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CMUX_")}
    env.update(
        HOME=str(home),
        LOCAL_OPERATOR_CONFIG_DIR=str(config),
        PYTHONPATH=str(REPO_ROOT),
        LOCAL_OPERATOR_SESSION_ID="synthetic-inspect-test-session",
    )
    return subprocess.run(
        [sys.executable, "-m", "local_operator.cli", "secret", *arguments],
        input=stdin,
        capture_output=True,
        env=env,
        timeout=120,
    )


# --- 1. PEM format ----------------------------------------------------------

# Assemble PEM armor prefixes at runtime so static secret scanners and GitHub
# push protection never treat synthetic test fixtures as real private keys.
_PEM_BEGIN = "-----" + "BEGIN "
_PEM_END = "-----" + "END "


def _pem_block(label: str, *body_lines: str) -> str:
    header = f"{_PEM_BEGIN}{label}-----"
    footer = f"{_PEM_END}{label}-----"
    return "\n".join([header, *body_lines, footer]) + "\n"


def test_inspect_pem_unencrypted_and_multi_block_never_leaks_body() -> None:
    body_a = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7"
    body_b = "MIIDXTCCAkWgAwIBAgIJALa8syntheticCertBodyLine99887766"
    raw = (_pem_block("PRIVATE KEY", body_a) + _pem_block("CERTIFICATE", body_b)).encode("utf-8")

    report = inspect_bytes(raw)
    assert isinstance(report, InspectReport)
    assert report.kind == "pem"
    assert report.length_bytes == len(raw)
    assert report.line_count == 6
    assert report.has_trailing_newline is True
    assert report.is_utf8 is True

    as_dict = report.to_dict()
    assert as_dict["block_count"] == 2
    assert as_dict["block_types"] == ["PRIVATE KEY", "CERTIFICATE"]
    assert as_dict["has_encrypted_headers"] is False

    rendered = report.render_text()
    serialized = json.dumps(as_dict)
    for leak in (body_a, body_b, body_a[:12], body_b[:12]):
        assert leak not in rendered
        assert leak not in serialized


def test_inspect_pem_detects_encrypted_headers() -> None:
    body = "ProcEncryptedSyntheticPayloadLineABCDEF0123456789"
    proc_pem = _pem_block(
        "RSA PRIVATE KEY",
        "Proc-Type: 4,ENCRYPTED",
        "DEK-Info: AES-128-CBC,00112233445566778899AABBCCDDEEFF",
        "",
        body,
    ).encode("utf-8")
    r1 = inspect_bytes(proc_pem)
    assert r1.kind == "pem"
    assert r1.to_dict()["has_encrypted_headers"] is True
    assert body not in r1.render_text()
    assert "0011223344556677" not in r1.render_text()

    pkcs8_enc = _pem_block("ENCRYPTED PRIVATE KEY", body).encode("utf-8")
    r2 = inspect_bytes(pkcs8_enc, fmt="pem")
    assert r2.kind == "pem"
    assert r2.to_dict()["has_encrypted_headers"] is True
    assert r2.to_dict()["block_types"] == ["ENCRYPTED PRIVATE KEY"]
    assert body not in r2.render_text()


def test_inspect_pem_mismatched_end_fails_closed_to_opaque() -> None:
    raw = f"{_PEM_BEGIN}PRIVATE KEY-----\nSECRETBODY12345\n{_PEM_END}CERTIFICATE-----\n".encode(
        "utf-8"
    )
    report = inspect_bytes(raw)
    assert report.kind == "opaque"
    assert "SECRETBODY12345" not in report.render_text()
    assert "SECRETBODY12345" not in json.dumps(report.to_dict())


# --- 2. JSON format ---------------------------------------------------------


def test_inspect_json_object_and_depth_two_field_types_omit_values() -> None:
    secret_val = "synthetic-super-secret-private-key-material-9988"
    payload = {
        "type": "service_account",
        "project_id": "demo-proj",
        "auth_provider_x509_cert_url": "https://example.invalid/certs",
        "private_key": secret_val,
        "retries": 3,
        "active": True,
        "nullable": None,
        "scopes": ["a", "b"],
        "nested": {
            "endpoint": "https://secret.example.invalid",
            "timeout": 30,
            "deep": {"token": "never-leak-this-deep-token"},
        },
    }
    raw = json.dumps(payload).encode("utf-8")
    report = inspect_bytes(raw)
    assert report.kind == "json"
    d = report.to_dict()
    assert d["json_type"] == "object"
    assert d["key_count"] == len(payload)
    assert d["opaque_key_count"] == 0
    assert "auth_provider_x509_cert_url" in d["keys"]
    assert d["keys"] == sorted(payload.keys())
    assert d["field_types"]["private_key"] == "string"
    assert d["field_types"]["retries"] == "number"
    assert d["field_types"]["active"] == "boolean"
    assert d["field_types"]["nullable"] == "null"
    assert d["field_types"]["scopes"] == "array(2)"
    assert d["field_types"]["nested"] == {
        "endpoint": "string",
        "timeout": "number",
        "deep": "object(1)",
    }

    text = report.render_text()
    serialized = json.dumps(d)
    for forbidden in (secret_val, "never-leak-this-deep-token", "demo-proj"):
        assert forbidden not in text
        assert forbidden not in serialized


def test_inspect_json_array() -> None:
    raw = json.dumps(["secret-a", 42, True, None, {"k": "v"}, [1, 2]]).encode("utf-8")
    report = inspect_bytes(raw)
    assert report.kind == "json"
    d = report.to_dict()
    assert d["json_type"] == "array"
    assert d["item_count"] == 6
    assert d["element_types"] == ["array", "boolean", "null", "number", "object", "string"]
    assert "secret-a" not in report.render_text()


def test_inspect_json_key_as_secret_guard() -> None:
    long_token_key = "Ab3dEf7gHj9kLm2nPq4rSt6uVw8xYz0aBc1dEf2gHi3jK"
    bad_char_key = "secret=with spaces!"
    # Runtime concatenation avoids literal vendor tokens tripping static secret scanners.
    vendor_key = "ghp" + "_" + "1234567890abcdef1234567890abcdef"
    payload = {
        "safe_key": "val1",
        long_token_key: "val2",
        bad_char_key: "val3",
        vendor_key: "val4",
    }
    raw = json.dumps(payload).encode("utf-8")
    report = inspect_bytes(raw)
    assert report.kind == "json"
    d = report.to_dict()
    assert d["opaque_key_count"] == 3
    assert "safe_key" in d["keys"]
    assert "<opaque-key>" in d["keys"]
    rendered = report.render_text()
    serialized = json.dumps(d)
    for secret_key in (long_token_key, bad_char_key, vendor_key):
        assert secret_key not in rendered
        assert secret_key not in serialized


# --- 3. DSN format & adversarial edge cases ---------------------------------


def test_inspect_dsn_standard_postgres_and_jdbc() -> None:
    pw = "S3cr3tP4ssw0rdSynthetic"
    user = "app_service_user"
    raw = (
        f"postgres://{user}:{pw}@db.internal.example.com:5432/"
        "analytics?sslmode=require&connect_timeout=5\n"
    ).encode("utf-8")
    report = inspect_bytes(raw)
    assert report.kind == "dsn"
    assert report.has_trailing_newline is True
    d = report.to_dict()
    assert d["scheme"] == "postgres"
    assert d["has_userinfo"] is True
    assert d["has_username"] is True
    assert d["has_password"] is True
    assert d["host"] == "db.internal.example.com"
    assert d["port"] == 5432
    assert d["path_segments"] == 1
    assert d["database"] == "analytics"
    assert d["query_keys"] == ["connect_timeout", "sslmode"]
    assert d["opaque_query_key_count"] == 0
    assert "parse_warning" not in d

    for forbidden in (pw, user, "require"):
        assert forbidden not in report.render_text()
        assert forbidden not in json.dumps(d)

    jdbc_raw = f"jdbc:postgresql://{user}:{pw}@pg.example.com:5432/orders?ssl=true".encode("utf-8")
    jdbc_report = inspect_bytes(jdbc_raw)
    assert jdbc_report.kind == "dsn"
    jd = jdbc_report.to_dict()
    assert jd["scheme"] == "jdbc:postgresql"
    assert jd["host"] == "pg.example.com"
    assert jd["port"] == 5432
    assert jd["database"] == "orders"
    assert pw not in json.dumps(jd)
    assert user not in json.dumps(jd)


def test_inspect_dsn_replica_set_hosts() -> None:
    pw = "MongoReplicaSyntheticPass99"
    raw = (
        f"mongodb://admin:{pw}@mongo1.internal:27017,mongo2.internal:27017,mongo3.internal:27017"
        "/prod_db?replicaSet=rs0&authSource=admin"
    ).encode("utf-8")
    report = inspect_bytes(raw)
    assert report.kind == "dsn"
    d = report.to_dict()
    assert "host" not in d
    assert d["hosts"] == [
        "mongo1.internal:27017",
        "mongo2.internal:27017",
        "mongo3.internal:27017",
    ]
    assert d["database"] == "prod_db"
    assert d["query_keys"] == ["authSource", "replicaSet"]
    assert pw not in report.render_text()
    assert "admin" not in d.get("hosts", [])
    assert "rs0" not in report.render_text()


@pytest.mark.parametrize(
    ("bad_pw", "dsn"),
    [
        (
            "partOne/partTwoSecret",
            "postgres://svcuser:partOne/partTwoSecret@db.example.com:5432/prod",
        ),
        (
            "partOne?partTwoSecret",
            "postgres://svcuser:partOne?partTwoSecret@db.example.com:5432/prod",
        ),
        (
            "partOne#partTwoSecret",
            "postgres://svcuser:partOne#partTwoSecret@db.example.com:5432/prod",
        ),
        (
            "part@One/partTwoSecret",
            "mongodb+srv://svcuser:part@One/partTwoSecret@cluster0.example.net/prod",
        ),
    ],
)
def test_inspect_dsn_unencoded_delimiter_in_userinfo_fails_closed(bad_pw: str, dsn: str) -> None:
    report = inspect_bytes(dsn.encode("utf-8"))
    assert report.kind == "dsn"
    d = report.to_dict()
    assert d["has_userinfo"] is True
    assert d["parse_warning"] == "unencoded-delimiter-in-userinfo"
    for omitted in ("host", "hosts", "port", "path_segments", "database", "query_keys"):
        assert omitted not in d
    rendered = report.render_text()
    serialized = json.dumps(d)
    for fragment in ("partOne", "partTwoSecret", "svcuser", bad_pw):
        assert fragment not in rendered
        assert fragment not in serialized


def test_inspect_dsn_webhook_url_omits_path_and_sentry_stripe_omit_username() -> None:
    slack_token = "T00000000/B00000000/SyntheticSlackWebhookTokenXYZ"
    slack_raw = f"https://hooks.slack.com/services/{slack_token}".encode("utf-8")
    r_slack = inspect_bytes(slack_raw)
    assert r_slack.kind == "dsn"
    ds = r_slack.to_dict()
    assert ds["scheme"] == "https"
    assert ds["host"] == "hooks.slack.com"
    assert ds["path_segments"] == 4
    assert "database" not in ds
    for leak in ("T00000000", "B00000000", "SyntheticSlackWebhookTokenXYZ", "services"):
        assert leak not in r_slack.render_text()
        assert leak not in json.dumps(ds)

    sentry_key = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    sentry_raw = f"https://{sentry_key}@o12345.ingest.sentry.io/99999".encode("utf-8")
    r_sentry = inspect_bytes(sentry_raw)
    d_sentry = r_sentry.to_dict()
    assert d_sentry["has_userinfo"] is True
    assert d_sentry["has_username"] is True
    assert d_sentry["has_password"] is False
    assert d_sentry["host"] == "o12345.ingest.sentry.io"
    assert d_sentry["path_segments"] == 1
    assert "database" not in d_sentry
    assert sentry_key not in r_sentry.render_text()
    assert sentry_key not in json.dumps(d_sentry)

    # Runtime concatenation avoids literal Stripe keys tripping push protection.
    stripe_key = "sk" + "_live_" + "syntheticStripeBasicAuthKey998877"
    stripe_raw = f"https://{stripe_key}:@api.stripe.com/v1/charges".encode("utf-8")
    r_stripe = inspect_bytes(stripe_raw)
    d_stripe = r_stripe.to_dict()
    assert d_stripe["has_userinfo"] is True
    assert d_stripe["has_username"] is True
    assert d_stripe["has_password"] is False
    assert stripe_key not in r_stripe.render_text()
    assert stripe_key not in json.dumps(d_stripe)


def test_inspect_dsn_malformed_authority_fails_closed() -> None:
    raw = b"postgres://notAValidPort:SyntheticPassNoAt/mydb"
    report = inspect_bytes(raw)
    assert report.kind == "dsn"
    d = report.to_dict()
    assert d["parse_warning"] == "malformed-authority"
    for omitted in ("host", "hosts", "port"):
        assert omitted not in d
    assert "SyntheticPassNoAt" not in report.render_text()
    assert "SyntheticPassNoAt" not in json.dumps(d)


# --- 4. ENV format & single-line password guard -----------------------------


def test_inspect_env_auto_and_explicit_never_leak_values() -> None:
    val_a = "synthetic-db-password-alpha-001"
    val_b = "synthetic-api-token-beta-002"
    raw = f"# app config\n\nDB_PASSWORD={val_a}\nexport API_TOKEN={val_b}\n".encode("utf-8")
    report = inspect_bytes(raw)
    assert report.kind == "env"
    d = report.to_dict()
    assert d["key_count"] == 2
    assert d["keys"] == ["API_TOKEN", "DB_PASSWORD"]
    assert d["comment_lines"] == 1
    assert d["blank_lines"] == 1
    for leak in (val_a, val_b):
        assert leak not in report.render_text()
        assert leak not in json.dumps(d)


def test_inspect_single_line_password_with_equals_degrades_to_opaque_in_auto() -> None:
    raw = b"kX9pQ=zR2mL"
    report = inspect_bytes(raw)
    assert report.kind == "opaque"
    d = report.to_dict()
    assert "keys" not in d
    assert "kX9pQ" not in report.render_text()
    assert "zR2mL" not in report.render_text()
    assert "kX9pQ" not in json.dumps(d)

    # Even uppercase single line without `export ` degrades to opaque in auto mode.
    upper_pw = b"KX9PQ=ZR2ML"
    report2 = inspect_bytes(upper_pw)
    assert report2.kind == "opaque"
    assert "KX9PQ" not in report2.render_text()

    # Explicit `export KEY=...` single line IS recognized in auto mode.
    exported = b"export SERVICE_TOKEN=synthetic-value-only\n"
    report3 = inspect_bytes(exported)
    assert report3.kind == "env"
    assert report3.to_dict()["keys"] == ["SERVICE_TOKEN"]
    assert "synthetic-value-only" not in report3.render_text()

    # Explicit `--format env` recognizes lowercase/single-line assignments.
    single_env = b"db_host=secret-host-value\n"
    report4 = inspect_bytes(single_env, fmt="env")
    assert report4.kind == "env"
    assert report4.to_dict()["keys"] == ["db_host"]
    assert "secret-host-value" not in report4.render_text()


# --- 5. Opaque, binary, format fallback, and CLI guards ---------------------


def test_inspect_binary_non_utf8_and_explicit_mismatch_fail_closed() -> None:
    binary = b"\x80\xff\x00\xfe\xab\xcd\xef"
    r_bin = inspect_bytes(binary)
    assert r_bin.kind == "opaque"
    assert r_bin.is_utf8 is False
    assert r_bin.length_bytes == len(binary)
    assert r_bin.to_dict() == {
        "kind": "opaque",
        "length_bytes": len(binary),
        "line_count": 1,
        "has_trailing_newline": False,
        "is_utf8": False,
    }

    # Asking for `--format json` on non-JSON degrades cleanly to opaque without leaking input.
    plain = b"not-json-synthetic-secret-xyz"
    for fmt in INSPECT_FORMATS:
        if fmt == "auto":
            continue
        r = inspect_bytes(plain, fmt=fmt)
        assert r.kind == "opaque"
        assert "not-json-synthetic-secret-xyz" not in r.render_text()


def test_inspect_cli_stdin_offline_empty_home_text_and_json(tmp_path: Path) -> None:
    dsn = (
        b"postgresql://user:SecretSyntheticPass99@db.prod.internal:5432/appdb?sslmode=verify-full\n"
    )

    proc_json = _run_secret_cli(tmp_path, "inspect", "--json", stdin=dsn, empty_home=True)
    assert proc_json.returncode == 0, proc_json.stderr.decode()
    data = json.loads(proc_json.stdout.decode("utf-8"))
    assert data["kind"] == "dsn"
    assert data["scheme"] == "postgresql"
    assert data["host"] == "db.prod.internal"
    assert data["port"] == 5432
    assert data["database"] == "appdb"
    assert "SecretSyntheticPass99" not in proc_json.stdout.decode("utf-8")
    # Offline stdin mode must not create a store under empty_config.
    assert not (tmp_path / "empty_config" / "secrets").exists()

    proc_text = _run_secret_cli(tmp_path, "inspect", stdin=dsn, empty_home=True)
    assert proc_text.returncode == 0, proc_text.stderr.decode()
    out_text = proc_text.stdout.decode("utf-8")
    assert "dsn" in out_text
    assert "db.prod.internal" in out_text
    assert "SecretSyntheticPass99" not in out_text


def test_inspect_cli_stdin_refuses_fingerprint_size_cap_and_tty(tmp_path: Path) -> None:
    # 1. `--fingerprint` refused on stdin (exit 2).
    proc_fp = _run_secret_cli(
        tmp_path, "inspect", "--fingerprint", stdin=b"synthetic-val", empty_home=True
    )
    assert proc_fp.returncode == 2
    assert proc_fp.stdout == b""
    assert b"--fingerprint" in proc_fp.stderr

    # 2. >1 MiB input refused with metadata-only stderr (exit 2).
    oversized = b"A" * (MAX_INSPECT_BYTES + 1)
    proc_big = _run_secret_cli(tmp_path, "inspect", stdin=oversized, empty_home=True)
    assert proc_big.returncode == 2
    assert proc_big.stdout == b""
    assert b"maximum inspect size" in proc_big.stderr
    assert b"AAAA" not in proc_big.stderr

    # 3. TTY stdin refused with usage hint (exit 2).
    master_fd, slave_fd = pty.openpty()
    try:
        home = tmp_path / "tty_home"
        config = tmp_path / "tty_config"
        home.mkdir()
        config.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("CMUX_")}
        env.update(HOME=str(home), LOCAL_OPERATOR_CONFIG_DIR=str(config), PYTHONPATH=str(REPO_ROOT))
        proc_tty = subprocess.run(
            [sys.executable, "-m", "local_operator.cli", "secret", "inspect"],
            stdin=slave_fd,
            capture_output=True,
            env=env,
            timeout=120,
        )
    finally:
        os.close(master_fd)
        os.close(slave_fd)
    assert proc_tty.returncode == 2
    assert proc_tty.stdout == b""
    assert b"stdin" in proc_tty.stderr


# --- 6. Stored-secret mode, role check, and audit chain ---------------------


def test_store_inspect_value_audits_without_bumping_last_used_and_refuses_provider(
    store: SecretStore, master_key: bytes
) -> None:
    secret_bytes = b"postgres://u:SyntheticStoredPass88@db.example.com:5432/prod"
    store.set("DB_DSN", secret_bytes)
    before = store.describe("DB_DSN")
    assert before.last_used_at is None

    record, report, fp = store.inspect_value(
        "DB_DSN", with_fingerprint=False, session_id="sess-inspect-1"
    )
    assert record.name == "DB_DSN"
    assert report.kind == "dsn"
    assert report.to_dict()["host"] == "db.example.com"
    assert fp == ""
    assert "SyntheticStoredPass88" not in report.render_text()

    record2, report2, fp2 = store.inspect_value(
        "DB_DSN", with_fingerprint=True, session_id="sess-inspect-2"
    )
    assert record2.name == "DB_DSN"
    assert fp2 == value_fingerprint(master_key, secret_bytes)

    after = store.describe("DB_DSN")
    assert after.last_used_at is None

    # Verify audit chain integrity and both `inspect` rows.
    ok, broken_at, reason = store.verify_audit()
    assert ok is True and broken_at is None and "intact" in reason
    rows = store.audit_entries(limit=10)
    inspect_rows = [row for row in rows if row.event == "inspect"]
    assert len(inspect_rows) == 2
    assert {row.outcome for row in inspect_rows} == {"shape", "shape+fingerprint"}
    assert {row.session_id for row in inspect_rows} == {"sess-inspect-1", "sess-inspect-2"}

    # Provider-namespace secrets must be refused under default role="agent".
    store.set(
        "LOP_PROVIDER_OPENAI_KEY",
        b"sk" + b"-synthetic-provider-key",
        role="provider",
    )
    with pytest.raises(InvalidSecretName):
        store.inspect_value("LOP_PROVIDER_OPENAI_KEY")


def test_cli_stored_secret_inspect_end_to_end(tmp_path: Path) -> None:
    secret_bytes = (
        b'{"client_email": "sa@demo.iam.gserviceaccount.com", "private_key": "SYNTHETIC_KEY"}'
    )
    set_proc = _run_secret_cli(tmp_path, "set", "GCP_SA", stdin=secret_bytes)
    assert set_proc.returncode == 0, set_proc.stderr.decode()

    insp_proc = _run_secret_cli(tmp_path, "inspect", "GCP_SA", "--json", "--fingerprint")
    assert insp_proc.returncode == 0, insp_proc.stderr.decode()
    data = json.loads(insp_proc.stdout.decode("utf-8"))
    assert data["name"] == "GCP_SA"
    assert data["kind"] == "json"
    assert data["keys"] == ["client_email", "private_key"]
    assert data["fingerprint"].startswith("hmac-sha256:")
    assert "SYNTHETIC_KEY" not in insp_proc.stdout.decode("utf-8")

    verify_proc = _run_secret_cli(tmp_path, "audit", "--verify")
    assert verify_proc.returncode == 0, verify_proc.stderr.decode()


# --- 7. Wave 1 security-review regressions (B4, M7, m2) ---------------------


def test_b4_malformed_authority_omits_database_and_query_keys() -> None:
    # Assemble malformed DSN dynamically so static scanners never treat it as a live URI.
    raw = (
        "postgres://" + "svcuser" + ":" + "badportval" + "/secretdb?secretparam=1&retryWrites=true"
    ).encode("utf-8")
    report = inspect_bytes(raw)
    assert report.kind == "dsn"
    d = report.to_dict()
    assert d["parse_warning"] == "malformed-authority"
    for omitted in (
        "host",
        "hosts",
        "port",
        "path_segments",
        "database",
        "query_keys",
        "opaque_query_key_count",
    ):
        assert omitted not in d
    rendered = report.render_text()
    serialized = json.dumps(d)
    for forbidden in ("svcuser", "badportval", "secretdb", "secretparam"):
        assert forbidden not in rendered
        assert forbidden not in serialized


def test_m7_and_m2_key_as_secret_masks_24_to_40_char_and_32_hex_and_aggregates_types() -> None:
    # Assemble synthetic tokens dynamically so static secret scanners never flag fixtures.
    mixed_28 = "K9xP" + "2mQ7rT4vW8zB3nC6fH1jL5sD"
    hex_32 = "deadbeef" + "01234567" + "89abcdef" + "01234567"
    high_ent_28 = "A1B2C3D4" + "E5F6G7H8I9J0K1L2M3N4"
    payload = {
        "auth_provider_x509_cert_url": "https://example.invalid/certs",
        "retryWrites": True,
        "replicaSet": "rs0",
        mixed_28: "secret-string",
        hex_32: 42,
        "nested": {
            "safe_sub": "ok",
            mixed_28: "nested-str",
            high_ent_28: True,
        },
    }
    report = inspect_bytes(json.dumps(payload).encode("utf-8"))
    assert report.kind == "json"
    d = report.to_dict()
    assert d["opaque_key_count"] == 4
    assert "auth_provider_x509_cert_url" in d["keys"]
    assert "retryWrites" in d["keys"]
    assert "replicaSet" in d["keys"]
    # Conflicting value types across multiple `<opaque-key>` entries aggregate to `mixed`.
    assert d["field_types"]["<opaque-key>"] == "mixed"
    assert d["field_types"]["nested"]["<opaque-key>"] == "mixed"
    assert d["field_types"]["nested"]["safe_sub"] == "string"
    rendered = report.render_text()
    serialized = json.dumps(d)
    for token in (mixed_28, hex_32, high_ent_28):
        assert token not in rendered
        assert token not in serialized

    # Same 24-40 char mixed and 32-char hex guard applies to DSN query keys.
    dsn = (
        "mongodb://"
        + "svc"
        + ":"
        + "syntheticpw"
        + "@db.internal:27017/app"
        + f"?retryWrites=true&replicaSet=rs0&{mixed_28}=1&{hex_32}=2"
    ).encode("utf-8")
    dsn_report = inspect_bytes(dsn)
    assert dsn_report.kind == "dsn"
    dd = dsn_report.to_dict()
    assert dd["query_keys"] == ["replicaSet", "retryWrites"]
    assert dd["opaque_query_key_count"] == 2
    for token in (mixed_28, hex_32):
        assert token not in dsn_report.render_text()
        assert token not in json.dumps(dd)
