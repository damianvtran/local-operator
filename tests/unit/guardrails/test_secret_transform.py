"""Tests for the pre-execution secret-transform-leak guardrail.

Verifies:
- Exact 2026-12-16 incident command blocked pre-execution in both
  ``check_tool_call`` and ``preview_tool_call`` with byte-identical stamped text.
- All external secret sources (``kubectl``, ``oc``, ``aws secretsmanager``,
  ``aws ssm --with-decryption``, ``gcloud``, ``vault``, ``op``, macOS
  ``security``, ``lop secret get`` + transform, ``lop secret run -- env``,
  ``printenv <CRED>``) paired with fail-open text transforms, variable
  capture+print, same-command file redirect+read/transform, and bare single-value
  decoder stdout.
- Full false-positive allowlist (``lop secret inspect``, key-only ``jq``/``yq``,
  ``LENGTH_ONLY``, real consumers, bare ``kubectl -o yaml``, verbatim
  ``echo "$(lop secret get X)"``, non-secret env inspection, file redirects
  without read-back).
- ``secret_sinks.scan_command`` clears taint across ``| lop secret inspect``.
- ``check_tool_call`` <-> ``preview_tool_call`` parity and rule attribution.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.guardrails.check import (
    BLOCK_MARKER,
    REFUSAL_SCOPE,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.preview import (
    BUILTIN_REFUSE_SECRET_TRANSFORM,
    preview_tool_call,
)
from local_operator.guardrails.secret_transform import (
    SECRET_TRANSFORM_RULE,
    check_secret_transform_leak,
)
from local_operator.harness.secret_sinks import scan_command


def _ctx(tmp_path: Path) -> CallContext:
    return CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=str(tmp_path / "scratchpad"),
        session_id="synthetic-transform-guard-test",
    )


# --- 1. Exact 2026-12-16 incident command & check/preview parity ------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "incident_cmd",
    [
        (
            'raw="$(kubectl get secret app-secrets -n prod '
            "-o jsonpath='{.data.MONGO_DSN}' | base64 -d)\"\n"
            "echo \"scheme: $(printf '%s' \"$raw\" | sed -E 's|://.*||')\"\n"
            "echo \"host: $(printf '%s' \"$raw\" | sed -E 's|.*@([^/?]+).*|\\1|')\""
        ),
        (
            'raw="$(kubectl get secret app-secrets -n prod '
            "-o jsonpath='{.data.MONGO_DSN}' | base64 -d)\"; "
            "echo \"scheme: $(printf '%s' \"$raw\" | sed -E 's|://.*||')\""
        ),
    ],
)
async def test_incident_2026_12_16_blocked_with_check_and_preview_parity(
    tmp_path: Path, incident_cmd: str
) -> None:
    ctx = _ctx(tmp_path)
    settings = GuardSettings(enabled=False, rules_dirs=())
    args = {"command": incident_cmd}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_rule == SECRET_TRANSFORM_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    assert report.builtin_risk == "HIGH"

    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == SECRET_TRANSFORM_RULE
    assert outcome.risk == "high"
    assert outcome.text == report.builtin_text
    assert outcome.text.startswith(f"{BLOCK_MARKER} {SECRET_TRANSFORM_RULE} (block):")
    assert "lop secret inspect" in outcome.text
    assert REFUSAL_SCOPE in outcome.text
    raw_hit = check_secret_transform_leak(incident_cmd)
    assert raw_hit is not None
    assert raw_hit[0].endswith(REFUSAL_SCOPE)


# --- 2. All external sources x fail-open sinks ------------------------------


@pytest.mark.parametrize(
    "command",
    [
        # kubectl / oc secret decode -> fail-open transforms & bare stdout
        "kubectl get secret db-creds -n prod -o jsonpath='{.data.DSN}' | base64 -d",
        "kubectl get secret db-creds -o go-template='{{index .data \"DSN\" | base64decode}}'",
        "oc get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | sed -E 's|://.*||'",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | gsed 's/a/b/'",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | awk -F@ '{print $2}'",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | gawk '{print $1}'",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | cut -d@ -f2",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | tr ':' '\\n'",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | rev",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | strings",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | od -An -tx1",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | xxd",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | hexdump -C",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | head -c 16",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | tail -c 16",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | grep postgres",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | rg mongodb",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | base64",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | fold -w 8",
        "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | perl -pe 's/a/b/'",
        (
            "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | "
            "python3 -c 'import sys; print(sys.stdin.read()[:10])'"
        ),
        (
            "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | "
            'node -e \'console.log(require("fs").readFileSync(0,"utf8"))\''
        ),
        (
            "kubectl get secret db-creds -o jsonpath='{.data.DSN}' | base64 -d | "
            "ruby -e 'puts STDIN.read[0,8]'"
        ),
        # Parameter slicing inside emitter
        'raw="$(kubectl get secret db -o jsonpath=\'{.data.K}\' | base64 -d)"; echo "${raw:0:8}"',
        'raw="$(kubectl get secret db -o jsonpath=\'{.data.K}\' | base64 -d)"; echo "${raw#*@}"',
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "printf '%s\\n' \"${raw%%/*}\""
        ),
        # Variable capture + print (external secrets)
        'raw="$(kubectl get secret db -o jsonpath=\'{.data.K}\' | base64 -d)"; echo "$raw"',
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "printf '%s' \"$raw\""
        ),
        'raw="$(kubectl get secret db -o jsonpath=\'{.data.K}\' | base64 -d)"; cat <<< "$raw"',
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "printf '%s' \"$raw\" | tee /tmp/out.txt"
        ),
        "read -r raw < <(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d); echo \"$raw\"",
        # Same-command file redirect + fail-open transform / read-back
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && sed 's/a/b/' /tmp/x",
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x; "
            "cat /tmp/x | tr -d '\\n'"
        ),
        # Unquoted heredoc printing a captured external secret
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"\n"
            "cat <<EOF\n$raw\nEOF"
        ),
        # AWS Secrets Manager & SSM Parameter Store
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text | sed 's/foo/bar/'"
        ),
        (
            "aws --region us-east-1 secretsmanager get-secret-value --secret-id prod/db "
            "| jq -r '.SecretString' | cut -d@ -f2"
        ),
        (
            's="$(aws secretsmanager get-secret-value --secret-id prod/db '
            '--query SecretString --output text)"; echo "$s"'
        ),
        "aws ssm get-parameter --name /prod/db_pass --with-decryption --output text | head -c 10",
        "aws ssm get-parameters-by-path --path /prod/ --with-decryption | awk '{print $2}'",
        # GCP
        "gcloud secrets versions access latest --secret=prod-db-dsn",
        "gcloud secrets versions access latest --secret=prod-db-dsn | sed -E 's|.*@||'",
        "gcloud iam service-accounts keys create - --iam-account=sa@demo.iam.gserviceaccount.com",
        (
            "gcloud iam service-accounts keys create - "
            "--iam-account=sa@demo.iam.gserviceaccount.com | head -n 5"
        ),
        'tok="$(gcloud auth print-access-token)"; echo "${tok:0:12}"',
        'tok="$(gcloud auth application-default print-access-token)"; echo "$tok"',
        # Vault / 1Password / macOS Keychain
        "vault kv get -field=password secret/prod/db | rev",
        "vault read secret/prod/db | grep password",
        "op read op://prod/db/password | cut -c1-8",
        "op item get prod-db --reveal | sed -n '1,5p'",
        "security find-generic-password -s app -w | xxd",
        "security find-internet-password -s api.example.com -w | head -c 8",
        # `lop secret get` paired with fail-open transforms / slicing
        "lop secret get DB_DSN | sed -E 's|://.*||'",
        "lop secret get DB_DSN | awk -F@ '{print $2}'",
        "lop secret get DB_DSN | rev",
        'raw="$(lop secret get DB_DSN)"; echo "${raw:0:8}"',
        "raw=\"$(lop secret get DB_DSN)\"; printf '%s' \"$raw\" | tr ':' ' '",
        # `lop secret run -- env` + fail-open transform
        "lop secret run --secret DB_PASS -- env | sed 's/a/b/'",
        "lop secret run --secret DB_PASS -- env | grep DB_PASS",
        "lop secret run --secret DB_PASS -- printenv DB_PASS | cut -c1-6",
        # Targeted env dumpers (`printenv <CRED>`, `kubectl/docker exec env`, `env | grep`)
        "printenv MONGO_DSN | sed -E 's|.*@||'",
        "printenv MONGO_DSN | cut -d= -f1",
        'v="$(printenv DATABASE_PASSWORD)"; echo "$v"',
        "kubectl exec deploy/api -- env | sed 's/a/b/'",
        "docker exec api env | awk '{print $2}'",
        "env | grep -i secret | sed 's/foo/bar/'",
        "env | grep -E 'TOKEN|PASS|DSN' | cut -d= -f2",
        # Wrappers (env / command / timeout / sudo)
        "timeout 10 kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | sed 's/a/b/'",
        "KUBECONFIG=/tmp/k command kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | rev",
        # Non-key-only jq value dereference or comma smuggling
        "kubectl get secret db -o json | jq '.data | keys, .data.PASSWORD'",
        "kubectl get secret db -o json | jq -r '.data.PASSWORD | @base64d'",
    ],
)
def test_secret_transform_blocks_dangerous_commands(command: str) -> None:
    hit = check_secret_transform_leak(command)
    assert hit is not None, f"expected block for: {command}"
    refusal_text, targets = hit
    assert refusal_text.startswith(f"{BLOCK_MARKER} {SECRET_TRANSFORM_RULE} (block):")
    assert "lop secret inspect" in refusal_text
    assert refusal_text.endswith(REFUSAL_SCOPE)
    assert targets


# --- 3. Full false-positive allowlist ---------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        # Safe `lop secret inspect` sinks
        "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d | lop secret inspect",
        (
            "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d "
            "| local-operator secret inspect --json"
        ),
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text | lop secret inspect"
        ),
        "gcloud secrets versions access latest --secret=db-dsn | lop secret inspect --json",
        "printenv MONGO_DSN | lop secret inspect",
        "lop secret get DB_DSN | lop secret inspect --json | jq .host",
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d)\"; "
            "printf '%s' \"$raw\" | lop secret inspect"
        ),
        # Key-name-only `jq` / `yq`
        "kubectl get secret db -o jsonpath='{.data}' | jq 'keys'",
        "kubectl get secret db -o json | jq -r '.data | keys[]'",
        "kubectl get secret db -o json | jq '.data | keys_unsorted'",
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "| jq '.SecretString | fromjson | keys'"
        ),
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text | jq 'fromjson | keys'"
        ),
        # `LENGTH_ONLY` sinks
        "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d | wc -c",
        "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d | shasum -a 256",
        "gcloud secrets versions access latest --secret=db-dsn | sha256sum",
        # Direct real consumers (pipe or variable/subst interpolation)
        "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d | mongosh",
        "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d | psql",
        (
            "kubectl get secret db -o jsonpath='{.data.TOKEN}' | base64 -d "
            "| docker login -u _ --password-stdin"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.KEY}' | base64 -d "
            "| kubectl create secret generic dst --from-file=k=/dev/stdin"
        ),
        "kubectl get secret db -o jsonpath='{.data.KEY}' | base64 -d | lop secret set IMPORTED_KEY",
        (
            'curl -H "Authorization: Bearer $(lop secret get API_TOKEN)" '
            "https://api.example.com/health"
        ),
        'curl -H "Authorization: Bearer $(gcloud auth print-access-token)" https://api.example.com',
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d)\"; "
            "psql \"$raw\" -c 'SELECT 1'"
        ),
        (
            'raw="$(aws secretsmanager get-secret-value --secret-id prod/db '
            '--query SecretString --output text)"; mongosh "$raw"'
        ),
        # Bare kubectl secret object & metadata-only queries (stay on masked advisory / allowed)
        "kubectl get secret db -o yaml",
        "kubectl get secret db -o json",
        "kubectl get secret db -o name | sed 's|secret/||'",
        "kubectl get secret db -o jsonpath='{.metadata.name}' | tr 'a-z' 'A-Z'",
        "aws secretsmanager describe-secret --secret-id prod/db | jq .Name",
        "aws secretsmanager list-secrets | grep prod",
        "aws ssm get-parameter --name /prod/nonsecret | jq .Parameter.Value",
        # Verbatim `lop secret get` print stays on `secret_sinks.py` warn+preregister path
        'echo "$(lop secret get API_TOKEN)"',
        'raw="$(lop secret get API_TOKEN)"; echo "$raw"',
        # Non-secret env inspection & key-only env extractors
        "printenv PATH",
        "printenv HOME",
        "printenv PATH | tr ':' '\\n'",
        "env | cut -d= -f1",
        "env | awk -F= '{print $1}'",
        "env | sed -E 's/=.*//'",
        "kubectl exec deploy/api -- env | cut -d= -f1",
        "docker exec api env | awk -F= '{print $1}'",
        "lop secret run --secret DB_PASS -- env | cut -d= -f1",
        "env | grep -i secret | cut -d= -f1",
        "env | grep -i node",
        "env | grep -i node | sed 's/a/b/'",
        "env | sort",
        "set -euo pipefail",
        # File redirects without same-command read/transform back to stdout
        (
            "gcloud iam service-accounts keys create /tmp/sa.json "
            "--iam-account=sa@demo.iam.gserviceaccount.com"
        ),
        "kubectl get secret db -o jsonpath='{.data.SA}' | base64 -d > /tmp/sa.json",
        (
            "aws secretsmanager get-secret-value --secret-id prod/sa "
            "--query SecretString --output text > /tmp/sa.json"
        ),
        # Variable reassigned to clean literal before printing
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "raw='clean'; echo \"$raw\""
        ),
        # Quoted heredoc does not expand `$raw`
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"\n"
            "cat <<'EOF'\n$raw\nEOF"
        ),
        # Non-secret ordinary commands & broken quotes (fail-open on LexFault for non-lop)
        "ls -la && git status",
        "echo 'unterminated quote with kubectl",
    ],
)
def test_secret_transform_allows_safe_commands(command: str) -> None:
    assert check_secret_transform_leak(command) is None, f"false positive on: {command}"


# --- 4. `secret_sinks.py` clears taint across `lop secret inspect` ----------


@pytest.mark.parametrize(
    "command",
    [
        "lop secret get DB_DSN | lop secret inspect",
        "lop secret get DB_DSN | lop secret inspect --json | jq .host",
        "lop secret get DB_DSN | local-operator secret inspect --json | jq -r .scheme",
        "lop secret get DB_DSN | python3 -m local_operator.cli secret inspect --json | jq .port",
    ],
)
def test_secret_sinks_clears_taint_through_lop_secret_inspect(command: str) -> None:
    result = scan_command(command)
    assert result.verdict == "consumer", f"unexpected verdict for {command}: {result}"
    assert result.findings == ()
    assert not result.refused
    assert not result.blocking
    assert not result.advisory


def test_secret_sinks_still_refuses_jq_without_secret_inspect() -> None:
    result = scan_command("lop secret get DB_DSN | jq .host")
    assert result.verdict == "printing"
    assert result.refused
    assert result.blocking


# --- 5. `check_tool_call` <-> `preview_tool_call` byte-identity parity ------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "aws secretsmanager get-secret-value --secret-id prod/db --output text | sed 's/a/b/'",
        "gcloud secrets versions access latest --secret=prod-db",
        "lop secret get DB_DSN | rev",
        "printenv MONGO_DSN | awk -F@ '{print $2}'",
    ],
)
async def test_check_and_preview_are_byte_identical_for_secret_transform(
    tmp_path: Path, command: str
) -> None:
    ctx = _ctx(tmp_path)
    settings = GuardSettings(enabled=True, rules_dirs=())
    args = {"command": command}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == SECRET_TRANSFORM_RULE
    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_text == outcome.text
