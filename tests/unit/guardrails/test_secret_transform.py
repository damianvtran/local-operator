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

import time
from pathlib import Path

import pytest

from local_operator.guardrails import secret_transform as secret_transform_module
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
    _PREFILTER_RE,
    SECRET_TRANSFORM_RULE,
    _extract_shell_c_script,
    _parse_env_argv,
    _substitute_xargs_placeholder,
    _word_has_outer_expansion,
    check_secret_transform_leak,
)
from local_operator.harness.secret_sinks import (
    LexFault,
    _Word,
    scan_command,
    tokenize_shell,
)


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


# --- 6. Wave 1 security-review regression suite (B1-B3, M1-M6) --------------


def test_b1_prefilter_linear_time_and_global_flags() -> None:
    # Linear-time prefilter: must not exhibit catastrophic ReDoS backtracking.
    evil_60 = "op " + "--a " * 60 + "x"
    evil_200 = "op " + "--a " * 200 + "x"
    t0 = time.perf_counter()
    assert _PREFILTER_RE.search(evil_60) is not None
    assert _PREFILTER_RE.search(evil_200) is not None
    prefilter_ms = (time.perf_counter() - t0) * 1000
    assert prefilter_ms < 5.0, f"_PREFILTER_RE took {prefilter_ms:.2f} ms"

    t1 = time.perf_counter()
    assert check_secret_transform_leak(evil_60) is None
    assert check_secret_transform_leak(evil_200) is None
    total_ms = (time.perf_counter() - t1) * 1000
    assert total_ms < 50.0, f"check_secret_transform_leak took {total_ms:.2f} ms"

    # Global flags before subcommands must still be classified (never skipped).
    for cmd in (
        "vault -address https://v kv get -field=password secret/db | sed 's/a/b/'",
        "vault kv -mount=secret get -field=password db | sed 's/a/b/'",
        "security -v find-generic-password -s app -w | sed 's/a/b/'",
        "op -v read op://prod/db/pass | sed 's/a/b/'",
    ):
        assert check_secret_transform_leak(cmd) is not None, f"expected block: {cmd}"


@pytest.mark.parametrize(
    "command",
    [
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| python3 -c'import sys; print(sys.stdin.read())' -m local_operator.cli secret inspect"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| python3 -uc'import sys; print(sys.stdin.read())' "
            "-m local_operator.cli secret inspect"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| python3 -c '-1; import sys; print(sys.stdin.read())' "
            "-m local_operator.cli secret inspect"
        ),
        (
            "lop secret get DB_DSN "
            "| python3 -c'import sys; print(sys.stdin.read())' -m local_operator.cli secret inspect"
        ),
        (
            "lop secret get DB_DSN "
            "| python3 -uc'import sys; print(sys.stdin.read())' "
            "-m local_operator.cli secret inspect"
        ),
        (
            "lop secret get DB_DSN "
            "| python3 -c '-1; import sys; print(sys.stdin.read())' "
            "-m local_operator.cli secret inspect"
        ),
    ],
)
def test_b2_python_c_cannot_spoof_secret_inspect(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"
    if "lop secret get" in command:
        result = scan_command(command)
        assert result.verdict == "printing"
        assert result.refused
        assert result.blocking


@pytest.mark.parametrize(
    "command",
    [
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| python3 -u -W ignore -m local_operator.cli secret inspect --json"
        ),
        (
            "lop secret get DB_DSN "
            "| python3 -u -B -Wignore -X utf8 -m local_operator.cli secret inspect --json "
            "| jq .host"
        ),
    ],
)
def test_b2_allowlisted_python_flags_before_m_remain_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None
    if "lop secret get" in command:
        result = scan_command(command)
        assert result.verdict == "consumer"
        assert not result.refused


@pytest.mark.parametrize(
    "command",
    [
        "kubectl get secret db -o json | jq --arg a keys '.data.PASS'",
        "kubectl get secret db -o json | jq --argjson a keys '.data.PASS'",
        "kubectl get secret db -o json | jq --rawfile a /tmp/f '.data.PASS'",
        "kubectl get secret db -o json | jq --slurpfile a /tmp/f '.data.PASS'",
        "kubectl get secret db -o json | jq --argfile a /tmp/f '.data.PASS'",
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text | jq --arg a 'fromjson | keys' '.SecretString'"
        ),
        "kubectl get secret db -o json | jq -rf script.jq",
        "kubectl get secret db -o json | jq -crfm script.jq",
        "kubectl get secret db -o json | jq --from-file=script.jq",
        "kubectl get secret db -o json | yq -rf script.yq",
    ],
)
def test_b3_jq_yq_two_arg_flags_and_from_file_clusters_blocked(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"


@pytest.mark.parametrize(
    "command",
    [
        "kubectl get secret db -o json | jq -r '.data | keys[]'",
        "kubectl get secret db -o json | jq --arg ignored x 'keys'",
        "kubectl get secret db -o json | jq --arg ignored x '.data | keys'",
    ],
)
def test_b3_jq_key_only_with_arg_remains_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None


@pytest.mark.asyncio
async def test_m1_check_and_preview_precedence_parity_with_dangerous_delete(
    tmp_path: Path,
) -> None:
    ctx = _ctx(tmp_path)
    settings = GuardSettings(enabled=True, rules_dirs=())

    # 1. `dangerous-delete (review)` + `secret-transform-leak`: deterministic
    # secret-transform-leak wins in BOTH `check_tool_call` and `preview_tool_call`
    # with byte-identical stamped text and ZERO judge calls.
    review_and_leak = (
        "rm -f /Users/damian/nonexistent-parity-probe-xyz && "
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | sed 's/a/b/'"
    )
    args = {"command": review_and_leak}
    judge_calls: list[tuple[str, str]] = []

    async def spy_judge(system: str, prompt: str) -> str:
        judge_calls.append((system, prompt))
        return "ALLOW"

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome_none = await check_tool_call("bash", args, ctx, judge=None, settings=settings)
    outcome_spy = await check_tool_call("bash", args, ctx, judge=spy_judge, settings=settings)

    assert judge_calls == []
    assert report.action == "refuse"
    assert report.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    for outcome in (outcome_none, outcome_spy):
        assert outcome is not None and outcome.blocked is True
        assert outcome.rule == SECRET_TRANSFORM_RULE
        assert outcome.text == report.builtin_text

    # 2. Hard deterministic `secret-transform-leak` precedes System 1
    #    `dangerous-delete` review in BOTH preview and check_tool_call with zero
    #    model calls (secret-transform never leaks a command into a model).
    critical_and_leak = (
        "rm -rf ~/.local-operator && "
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | sed 's/a/b/'"
    )
    crit_args = {"command": critical_and_leak}
    crit_report = preview_tool_call("bash", crit_args, ctx, settings=settings)
    crit_outcome = await check_tool_call("bash", crit_args, ctx, judge=spy_judge, settings=settings)

    assert judge_calls == []
    assert crit_report.action == "refuse"
    assert crit_report.rule == SECRET_TRANSFORM_RULE
    assert crit_report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    assert crit_outcome is not None and crit_outcome.blocked is True
    assert crit_outcome.rule == SECRET_TRANSFORM_RULE
    assert crit_outcome.text == crit_report.builtin_text


@pytest.mark.parametrize(
    "command",
    [
        # M2: Subshell and brace-group pipeline taint propagation
        "(kubectl get secret db -o jsonpath='{.data.DSN}') | base64 -d | sed 's/a/b/'",
        "{ kubectl get secret db -o jsonpath='{.data.DSN}'; } | base64 -d | sed 's/a/b/'",
        (
            "(aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text) | sed 's/a/b/'"
        ),
        "(printenv MONGO_DSN) | sed 's/.*@//'",
        "(lop secret get DB_DSN) | rev",
        # M3: xargs, env -S, stdout-writing sed -i, eval
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | xargs",
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | xargs echo",
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | xargs -I{} echo {}",
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | xargs -0 -n 1 sed 's/a/b/'",
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | env -S \"sed 's/a/b/'\"",
        "env -S \"kubectl get secret db -o jsonpath='{.data.K}'\" | base64 -d | sed 's/a/b/'",
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i '' 'w /dev/stdout' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i '' 's/a/b/p' /tmp/x"
        ),
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "eval 'echo \"$raw\"'"
        ),
        # M4: sh -c / bash -c nested $(...) and positional params $0/$1/$@
        "bash -c \"echo $(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"",
        'bash -c "echo \'$(kubectl get secret db -o jsonpath=\\"{.data.K}\\" | base64 -d)\'"',
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            'bash -c \'echo "$1" | sed s/a/b/\' _ "$raw"'
        ),
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            'sh -c \'echo "$@"\' _ "$raw"'
        ),
        # M5: bare declare/export/readonly/typeset -p, printenv VAR, heredoc subst, loop, array
        "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; declare -p",
        "export raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; export -p",
        (
            "readonly raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "readonly -p"
        ),
        (
            "typeset raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "typeset -p"
        ),
        "export raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; printenv raw",
        "cat <<EOF\n$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\nEOF",
        (
            'while read -r line; do echo "$line"; done '
            "< <(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)"
        ),
        ("arr=($(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)); " 'echo "${arr[0]}"'),
        # M6: env key-only file-operand bypass + kubectl go-template data bypass
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "env | cut -d= -f1 /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "env | awk -F= '{print $1}' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "env | sed -E 's/=.*//' /tmp/x"
        ),
        "kubectl get secret db -o go-template='{{index . \"data\"}}' | sed 's/a/b/'",
        (
            "kubectl get secret db -o go-template='{{.metadata.name}} {{index . \"data\"}}' "
            "| sed 's/a/b/'"
        ),
    ],
)
def test_m2_to_m6_bypass_vectors_blocked(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"


@pytest.mark.parametrize(
    "command",
    [
        # M2 safe
        "(kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d) | lop secret inspect",
        "{ kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d; } | lop secret inspect",
        # M3 safe
        "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d | xargs -I{} mongosh {}",
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i '' 's/a/b/' /tmp/x"
        ),
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "eval 'mongosh \"$raw\"'"
        ),
        # M4 safe
        (
            "raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            'bash -c \'mongosh "$1"\' _ "$raw"'
        ),
        "bash -c \"mongosh $(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"",
        # M5 safe
        "declare -p",
        "export -p",
        (
            "export raw=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\"; "
            "printenv raw | lop secret inspect"
        ),
        "cat <<'EOF'\n$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\nEOF",
        (
            'while read -r line; do mongosh "$line" && echo ok; done '
            "< <(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)"
        ),
        (
            "arr=($(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)); "
            'mongosh "${arr[0]}"'
        ),
        # M6 safe
        "env | cut -d= -f1",
        "kubectl get secret db -o go-template='{{.metadata.name}}' | tr 'a-z' 'A-Z'",
    ],
)
def test_m2_to_m6_safe_counterexamples_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None, f"false positive on: {command}"


# --- 7. Wave 2 security review regressions (W2-1 .. W2-4) -------------------


@pytest.mark.parametrize(
    "command",
    [
        # W2-1: `python3 -i` / `-ui` / `PYTHONINSPECT=1` enters REPL on piped stdin
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| python3 -i -m local_operator.cli secret inspect --help"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| python3 -ui -m local_operator.cli secret inspect --help"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| PYTHONINSPECT=1 python3 -m local_operator.cli secret inspect --help"
        ),
        "lop secret get DB_DSN | python3 -i -m local_operator.cli secret inspect --help",
        "lop secret get DB_DSN | python3 -ui -m local_operator.cli secret inspect --help",
        (
            "lop secret get DB_DSN "
            "| PYTHONINSPECT=1 python3 -m local_operator.cli secret inspect --help"
        ),
    ],
)
def test_w2_1_python_interactive_mode_cannot_bypass_secret_inspect(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"
    if "lop secret get" in command:
        result = scan_command(command)
        assert result.verdict != "consumer", f"expected refusal, got {result}"
        assert result.verdict == "printing"
        assert result.refused
        assert result.blocking


def test_w2_1_python_unbuffered_m_secret_inspect_remains_allowed() -> None:
    command = "lop secret get DB_DSN | python3 -u -m local_operator.cli secret inspect"
    assert check_secret_transform_leak(command) is None
    result = scan_command(command)
    assert result.verdict == "consumer"
    assert not result.refused


@pytest.mark.parametrize(
    "command",
    [
        # W2-2: xargs -I/-J/--replace/-i placeholder taint into sh -c / bash -c / eval
        "printenv MONGO_DSN | xargs -I{} sh -c 'echo {}'",
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| xargs -I{} bash -c 'echo {} | sed s/a/b/'"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| xargs -I VAL sh -c 'printf \"%s\\n\" VAL'"
        ),
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text | xargs -J{} sh -c 'echo {}'"
        ),
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text | xargs --replace sh -c 'echo {}'"
        ),
        (
            "aws secretsmanager get-secret-value --secret-id prod/db "
            "--query SecretString --output text | xargs --replace={} sh -c 'echo {}'"
        ),
        "printenv MONGO_DSN | xargs -i sh -c 'echo {}'",
        "printenv MONGO_DSN | xargs -I{} eval 'echo {}'",
        "printenv MONGO_DSN | xargs -I{} env sh -c 'echo {}'",
        "printenv MONGO_DSN | xargs -I{} sh -c \"echo '{}'\"",
        "printenv MONGO_DSN | xargs -I{} env -S \"sh -c 'echo {}'\"",
        "printenv MONGO_DSN | xargs -I{} sh -c 'echo \"$1\"' _ {}",
        # W2-3: BSD `sed -i <ext>` ambiguity bypasses
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i d 'w /dev/stdout' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i .bak 'w /dev/stdout' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i .bak 's/a/b/p' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -Ei d 'w /dev/stdout' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i --debug 's/a/b/' /tmp/x"
        ),
        # W2-4: strict metadata-only allowlist for kubectl get secret -o ...
        (
            "kubectl get secret db -o go-template='{{.metadata.name}} {{printf \"%#v\" .}}' "
            "| sed 's/a/b/'"
        ),
        (
            "kubectl get secret db -o go-template='{{.metadata.name}} {{$x := .}}{{$x}}' "
            "| sed 's/a/b/'"
        ),
        (
            "kubectl get secret db -o go-template='{{.metadata.name}} {{. | printf \"%v\"}}' "
            "| sed 's/a/b/'"
        ),
        "kubectl get secret db -o go-template='{{.}}' | sed 's/a/b/'",
        "kubectl get secret db -o jsonpath='{.metadata.name} {@}' | sed 's/a/b/'",
        "kubectl get secret db -o jsonpath='{.metadata.name} {$}' | sed 's/a/b/'",
        "kubectl get secret db -o jsonpath='{.}' | sed 's/a/b/'",
        "kubectl get secret db -o jsonpath-as-json='{.}' | sed 's/a/b/'",
        "kubectl get secret db -o template='{{.}}' | sed 's/a/b/'",
        "kubectl get secret db -o custom-columns=ALL:. | sed 's/a/b/'",
        "kubectl get secret db -o custom-columns=NAME:.metadata.name,ALL:. | sed 's/a/b/'",
        "kubectl get secret db -o go-template-file=/tmp/tpl | sed 's/a/b/'",
        "kubectl get secret db -o jsonpath-file=/tmp/jp | sed 's/a/b/'",
        "kubectl get secret db -o custom-columns-file=/tmp/cols | sed 's/a/b/'",
    ],
)
def test_w2_2_to_w2_4_bypass_vectors_blocked(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"


def test_w2_3_bsd_sed_i_ambiguity_also_refused_by_secret_sinks() -> None:
    command = "lop secret get DB_DSN > /tmp/x && sed -i d 'w /dev/stdout' /tmp/x"
    assert check_secret_transform_leak(command) is not None
    result = scan_command(command)
    assert result.refused
    assert result.blocking


@pytest.mark.parametrize(
    "command",
    [
        # W2-2 safe counterexamples
        "printf 'hello\\n' | xargs -I{} sh -c 'echo {}'",
        "printenv PATH | xargs -I{} sh -c 'echo {}'",
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| xargs -I{} sh -c 'mongosh \"{}\"'"
        ),
        # W2-3 safe counterexamples
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i '' 's/a/b/' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i.bak 's/a/b/' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i 's/a/b/' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed --in-place 's/a/b/' /tmp/x"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed --in-place=.bak 's/a/b/' /tmp/x"
        ),
        # W2-4 safe counterexamples
        "kubectl get secret db -o jsonpath='{.metadata.name}' | sed 's/a/b/'",
        (
            "kubectl get secrets -o jsonpath='{range .items[*]}{.metadata.name}{\"\\n\"}{end}' "
            "| sed 's/a/b/'"
        ),
        "kubectl get secret db -o go-template='{{.metadata.name}} {{.type}}' | sed 's/a/b/'",
        (
            "kubectl get secrets "
            "-o go-template='{{range .items}}{{.metadata.name}}{{\"\\n\"}}{{end}}' "
            "| sed 's/a/b/'"
        ),
        "kubectl get secret db -o custom-columns=NAME:.metadata.name,TYPE:.type | sed 's/a/b/'",
    ],
)
def test_w2_2_to_w2_4_safe_counterexamples_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None, f"false positive on: {command}"


# --- 8. Round-3 security review regressions (W3-1 .. W3-3, PR #5386) ---------
#
# Round-3 review (PR #5386, comment 7789332112) found three nearby bypasses that
# were deferred to a follow-up. Every value below is synthetic; each shape was
# real-run once with a synthetic env value / `kubectl create --dry-run=client
# --save-config` object to confirm the leak before the fix.

# W3-1: `xargs` rewrites `\{}` to `\<value>` before the inner shell parses it,
# so the backslash only quotes the first byte and the value still prints.
_W3_1_BACKSLASH_PLACEHOLDER = [
    "printenv MONGO_DSN | xargs -I{} sh -c 'echo \\{}'",
    (
        "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d "
        "| xargs -I{} sh -c 'echo \\{} | rev'"
    ),
    "printenv MONGO_DSN | xargs -I{} eval 'echo \\{}'",
    "printenv MONGO_DSN | xargs -I{} sh -c 'echo \"\\{}\"'",
    "printenv MONGO_DSN | xargs -I VAL bash -c 'printf \"%s\\n\" \\VAL'",
    # An escaped backslash before the placeholder still leaves it live.
    "printenv MONGO_DSN | xargs -I{} sh -c 'echo \\\\{} | rev'",
    "printenv MONGO_DSN | xargs --replace sh -c 'echo \\{} | rev'",
]

# W3-2: a placeholder inside a per-command assignment (`env VAR={}` or a leading
# `VAR={}`) binds the secret to that variable.
_W3_2_ENV_ASSIGNMENT = [
    "printenv MONGO_DSN | xargs -I{} env VAR={} sh -c 'echo \"$VAR\"'",
    "printenv MONGO_DSN | xargs -I{} env VAR={} sh -c 'echo \"$VAR\" | rev'",
    "printenv MONGO_DSN | xargs -I{} env VAR={} printenv VAR",
    "printenv MONGO_DSN | xargs -I{} env -u HOME VAR={} sh -c 'echo \"$VAR\"'",
    "printenv MONGO_DSN | xargs -I{} VAR={} sh -c 'echo \"$VAR\"'",
    "printenv MONGO_DSN | xargs -I{} env VAR=prefix-{} sh -c 'echo \"$VAR\" | rev'",
    "printenv MONGO_DSN | xargs -I{} env -S \"VAR={} sh -c 'echo \\$VAR | rev'\"",
    # Quote-split placeholders reach `xargs` as `VAR={}` after quote removal.
    'printenv MONGO_DSN | xargs -I{} env VAR={""} sh -c \'echo "$VAR" | rev\'',
    "printenv MONGO_DSN | xargs -I{} env VAR={'}' sh -c 'echo \"$VAR\" | rev'",
    "printenv MONGO_DSN | xargs -I{} env VAR=$(echo {}) sh -c 'echo \"$VAR\" | rev'",
    # Bare `env VAR={}` dumps its own tainted binding.
    "printenv MONGO_DSN | xargs -I{} env VAR={} | rev",
    "env FOO=\"$(kubectl get secret db -o jsonpath='{.data.K}' | base64 -d)\" | rev",
]

# W3-3: `kubectl apply` / `--save-config` copies the whole Secret, base64 `data`
# included, into `metadata.annotations["kubectl.kubernetes.io/last-applied-configuration"]`.
_W3_3_KUBECTL_METADATA = [
    (
        "kubectl get secret db -o jsonpath='{.metadata.annotations."
        "kubectl\\.kubernetes\\.io/last-applied-configuration}' "
        "| jq -r .data.DSN | base64 -d"
    ),
    "kubectl get secret db -o jsonpath='{.metadata.annotations}' | sed 's/a/b/'",
    "kubectl get secret db -o go-template='{{.metadata.annotations}}' | sed 's/a/b/'",
    "kubectl get secret db -o custom-columns=A:.metadata.annotations | sed 's/a/b/'",
    "kubectl get secret db -o jsonpath='{.metadata}' | sed 's/a/b/'",
    "kubectl get secret db -o go-template='{{.metadata}}' | sed 's/a/b/'",
    "kubectl get secret db -o custom-columns=M:.metadata | sed 's/a/b/'",
    "kubectl get secret db -o jsonpath=\"{.metadata['annotations']}\" | sed 's/a/b/'",
    "kubectl get secrets -o jsonpath='{.items[*].metadata.annotations}' | sed 's/a/b/'",
    "kubectl get secret db -o jsonpath='{.metadata.managedFields}' | sed 's/a/b/'",
    (
        "kubectl get secret db -o go-template="
        "'{{printf \"%v\" .metadata.annotations}}' | sed 's/a/b/'"
    ),
    "kubectl get secret db -o jsonpath='{.metadata.labels[*]}' | sed 's/a/b/'",
    "kubectl get secret db -o jsonpath='{.metadata.labels..data}' | sed 's/a/b/'",
    # A key-listing idiom is allowed for KEY names only: printing the bound value
    # variable, printing a variable outside the range, or binding one name twice
    # stays blocked as secret-bearing.
    (
        "kubectl get secret db -o go-template="
        "'{{range $k, $v := .data}}{{$v}}{{\"\\n\"}}{{end}}' | sed 's/a/b/'"
    ),
    (
        "kubectl get secret db -o go-template="
        "'{{range $k, $k := .data}}{{$k}}{{\"\\n\"}}{{end}}' | sed 's/a/b/'"
    ),
    "kubectl get secret db -o go-template='{{range $k := .data}}{{end}}{{$k}}' | sed 's/a/b/'",
    # Single-variable `range $v := .data` binds the map VALUE in Go templates.
    (
        "kubectl get secret db -o go-template="
        "'{{range $v := .data}}{{$v}}{{\"\\n\"}}{{end}}' | sed 's/a/b/'"
    ),
    "kubectl get secret db -o go-template='{{$k := .data}}{{$k}}' | sed 's/a/b/'",
]


@pytest.mark.parametrize(
    "command", [*_W3_1_BACKSLASH_PLACEHOLDER, *_W3_2_ENV_ASSIGNMENT, *_W3_3_KUBECTL_METADATA]
)
def test_w3_bypass_vectors_blocked(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"


@pytest.mark.parametrize(
    "command",
    [
        # W3-1/W3-2 benign xargs controls
        "ls | xargs -I{} echo {}",
        "ls | xargs -n1 echo",
        "printf 'hello\\n' | xargs -I{} sh -c 'echo \\{}'",
        "printenv PATH | xargs -I{} sh -c 'echo \\{} | rev'",
        "printenv PATH | xargs -I{} env VAR={} sh -c 'echo \"$VAR\" | rev'",
        "ls | xargs -I{} env VAR={} sh -c 'echo \"$VAR\" | rev'",
        "env FOO=bar | grep FOO",
        "env FOO=bar sh -c 'echo $FOO | rev'",
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| xargs -I{} env VAR={} sh -c 'mongosh \"$VAR\"'"
        ),
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d "
            "| xargs -I{} sh -c 'mongosh \\{}'"
        ),
        # `sed -i ''` rotation stays exempt
        (
            "kubectl get secret db -o jsonpath='{.data.K}' | base64 -d > /tmp/x && "
            "sed -i '' 's/a/b/' /tmp/x"
        ),
        # W3-3 metadata scalars, labels, and the existing benign templates
        "kubectl get secret db -o jsonpath='{.metadata.name}' | sed 's/a/b/'",
        "kubectl get secret db -o go-template='{{.metadata.name}} {{.type}}' | sed 's/a/b/'",
        "kubectl get secret db -o custom-columns=NAME:.metadata.name,TYPE:.type | sed 's/a/b/'",
        (
            "kubectl get secrets -o go-template='{{range .items}}{{.metadata.name}}{{end}}' "
            "| sed 's/a/b/'"
        ),
        (
            "kubectl get secret db -o jsonpath='{.metadata.namespace} {.metadata.uid} "
            "{.metadata.creationTimestamp} {.metadata.resourceVersion} "
            "{.metadata.generation} {.kind} {.apiVersion} {.immutable}' | sed 's/a/b/'"
        ),
        "kubectl get secret db -o jsonpath='{.metadata.labels}' | sed 's/a/b/'",
        (
            "kubectl get secret db "
            "-o jsonpath='{.metadata.labels.app\\.kubernetes\\.io/name}' | sed 's/a/b/'"
        ),
        (
            "kubectl get secret db "
            "-o jsonpath=\"{.metadata.labels['app.kubernetes.io/name']}\" | sed 's/a/b/'"
        ),
        "kubectl get secret db -o go-template='{{.metadata.labels.app}}' | sed 's/a/b/'",
        (
            "kubectl get secret db -o go-template="
            "'{{printf \"%s %s\" .metadata.namespace .metadata.uid}}' | sed 's/a/b/'"
        ),
        # Key-name-only Go-template iteration over `.data` — the go-template
        # spelling of the prescribed `-o jsonpath='{.data}' | jq 'keys'` route.
        (
            "kubectl get secret db -o go-template="
            "'{{range $k, $_ := .data}}{{$k}}{{\"\\n\"}}{{end}}' | grep -i firebase | head -20"
        ),
        "kubectl get secret db -o custom-columns=NS:.metadata.namespace,UID:{.metadata.uid}",
    ],
)
def test_w3_safe_counterexamples_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None, f"false positive on: {command}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        _W3_1_BACKSLASH_PLACEHOLDER[0],
        _W3_2_ENV_ASSIGNMENT[1],
        _W3_3_KUBECTL_METADATA[0],
    ],
)
async def test_w3_check_and_preview_are_byte_identical(tmp_path: Path, command: str) -> None:
    ctx = _ctx(tmp_path)
    settings = GuardSettings(enabled=True, rules_dirs=())
    args = {"command": command}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_text == outcome.text


@pytest.mark.parametrize(
    ("script", "placeholder"),
    [
        ("echo \\{}", "{}"),
        ("echo \\\\{} | rev", "{}"),
        ("echo \"\\{}\" '{}' {}", "{}"),
        ('printf "%s\\n" \\VAL VAL', "VAL"),
        ("echo \\{}{}\\{}", "{}"),
        ("echo aaa \\aaa", "aa"),
    ],
)
def test_w3_1_placeholder_substitution_is_exhaustive(script: str, placeholder: str) -> None:
    # Every occurrence `xargs` would rewrite (`str.count` semantics) must become a
    # synthetic reference; the raw placeholder must not survive outside them.
    out, replaced, exhaustive = _substitute_xargs_placeholder(script, placeholder, "__lop_x")
    assert replaced and exhaustive
    residue = out.replace("'\"${__lop_x}\"'", "").replace("${__lop_x}", "")
    assert placeholder not in residue
    assert out.count("${__lop_x}") == script.count(placeholder)


@pytest.mark.parametrize(
    "command",
    [
        # Consumers are allowed when substitution is complete, so a block here can
        # only come from the fail-closed branch.
        "printenv MONGO_DSN | xargs -I{} sh -c 'mongosh {}'",
        "printenv MONGO_DSN | xargs -I{} eval 'mongosh {}'",
    ],
)
def test_w3_1_non_exhaustive_placeholder_substitution_fails_closed(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    assert check_secret_transform_leak(command) is None

    def _drops_occurrences(script: str, placeholder: str, var_key: str) -> tuple[str, bool, bool]:
        return script, False, False

    monkeypatch.setattr(
        secret_transform_module, "_substitute_xargs_placeholder", _drops_occurrences
    )
    assert check_secret_transform_leak(command) is not None


# --- 9. Round-4 review regressions (W4-1, W4-2, PR #5394) ----------------------
#
# Wave 1 on PR #5394 (comment 7791834121). Every shape below was real-run once
# with a synthetic `MONGO_DSN` value or a `kubectl create secret --dry-run=client`
# object (empty KUBECONFIG) to confirm the leak before the fix.

# W4-1: `xargs` substitutes into the argv the OUTER shell produced, so a
# placeholder (or an `-I` option) built by `$X`, `$(...)`, backticks, `~`, globs
# or brace lists is invisible to a scan of the source text.
_W4_1_OUTER_PLACEHOLDER = [
    "X='{}'; printenv MONGO_DSN | xargs -I{} sh -c \"echo $X | rev\"",
    "printenv MONGO_DSN | xargs -I{} sh -c \"echo $(printf '{}') | rev\"",
    "P='{}'; printenv MONGO_DSN | xargs -I \"$P\" sh -c 'echo {} | rev'",
    "X='{}'; printenv MONGO_DSN | xargs -I{} env VAR=$X sh -c 'echo \"$VAR\" | rev'",
    ("printenv MONGO_DSN | xargs -I{} env VAR=\"$(printf '{%s}')\" " "sh -c 'echo \"$VAR\" | rev'"),
    # Script words are code: an outer expansion can inject a whole pipeline.
    "X='{}; echo {} | rev'; printenv MONGO_DSN | xargs -I{} sh -c \"mongosh $X\"",
    "X='{}'; printenv MONGO_DSN | xargs -I{} eval \"echo $X | rev\"",
    "X='{}'; printenv MONGO_DSN | xargs -I{} env -S \"sh -c 'echo $X | rev'\"",
    "printenv MONGO_DSN | xargs -I{} sh -c `printf 'echo {} | rev'`",
    # The `-I` value or a whole option word produced by the outer shell.
    "P='{}'; printenv MONGO_DSN | xargs -I$P sh -c 'echo {} | rev'",
    "P='{}'; printenv MONGO_DSN | xargs --replace=$P sh -c 'echo {} | rev'",
    "OPT='-I{}'; printenv MONGO_DSN | xargs \"$OPT\" sh -c 'echo {} | rev'",
    # Data operands (`$1`, assignment values) built by the outer shell.
    "X='{}'; printenv MONGO_DSN | xargs -I{} sh -c 'echo \"$1\" | rev' _ $X",
    "printenv MONGO_DSN | xargs -I{} env VAR={'{',}} sh -c 'echo \"$VAR\" | rev'",
    "HOME='{}'; printenv MONGO_DSN | xargs -I{} env VAR=~ sh -c 'echo \"$VAR\" | rev'",
]

_W4_DECODED = "kubectl get secret db -o jsonpath='{.data.DSN}' | base64 -d"

# W4-2: bare `env NAME=<secret>` prints the operand's own value (`NAME=<value>`),
# exactly like `printenv NAME`; plus `env -` (POSIX `env -i`).
_W4_2_BARE_ENV_OPERAND = [
    f"{_W4_DECODED} | xargs -I{{}} env -i VAR={{}}",
    f"{_W4_DECODED} | xargs -I{{}} env VAR={{}}",
    f"{_W4_DECODED} | xargs -I{{}} env -u HOME VAR={{}}",
    f"{_W4_DECODED} | xargs -I{{}} env -i VAR={{}} env",
    (
        "aws secretsmanager get-secret-value --secret-id prod/db "
        "--query SecretString --output text | xargs -I{} env -i VAR={}"
    ),
    f'env -i VAR="$({_W4_DECODED})"',
    f"{_W4_DECODED} | xargs -I{{}} env - VAR={{}}",
    "printenv MONGO_DSN | xargs -I{} env - VAR={} sh -c 'echo \"$VAR\" | rev'",
    "printenv MONGO_DSN | xargs -I{} env - VAR={} | rev",
]


@pytest.mark.parametrize("command", [*_W4_1_OUTER_PLACEHOLDER, *_W4_2_BARE_ENV_OPERAND])
def test_w4_bypass_vectors_blocked(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"


@pytest.mark.parametrize(
    "command",
    [
        # W4-2 benign `env` forms
        "env",
        "env | grep PATH",
        "env -i PATH=/usr/bin make",
        "env FOO=bar cmd",
        "env - PATH=/usr/bin make",
        "env FOO=bar",
        # W4-1: outer expansions with UNTAINTED xargs stdin stay untouched
        "X='{}'; ls | xargs -I{} sh -c \"echo $X | rev\"",
        "P='{}'; ls | xargs -I \"$P\" sh -c 'echo {} | rev'",
        "ls | xargs \"$OPT\" sh -c 'echo {} | rev'",
        'ls | xargs -I{} sh -c "mv {} $DEST"',
        "ls | xargs -I{} env VAR=$HOME sh -c 'echo \"$VAR\" | rev'",
        "find . -name '*.log' | xargs -I{} sh -c \"gzip {}\"",
        "printenv PATH | xargs -I \"$P\" sh -c 'echo {} | rev'",
        # W4-1: secret stdin into a consumer with plain placeholders / data vars
        'printenv MONGO_DSN | xargs -I{} sh -c "mongosh {}"',
        "printenv MONGO_DSN | xargs -I{} sh -c 'mongosh {}'",
        "printenv MONGO_DSN | xargs -I{} env VAR=$HOME sh -c 'mongosh \"$VAR\"'",
    ],
)
def test_w4_safe_counterexamples_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None, f"false positive on: {command}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        _W4_1_OUTER_PLACEHOLDER[0],
        _W4_2_BARE_ENV_OPERAND[0],
        _W4_2_BARE_ENV_OPERAND[6],
    ],
)
async def test_w4_check_and_preview_are_byte_identical(tmp_path: Path, command: str) -> None:
    ctx = _ctx(tmp_path)
    settings = GuardSettings(enabled=True, rules_dirs=())
    args = {"command": command}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_text == outcome.text


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("{}", False),
        ("'{}'", False),
        ("-I{}", False),
        ('"mongosh {}"', False),
        ("'echo $X'", False),
        ("VAR={}", False),
        ("$X", True),
        ('"$P"', True),
        ('"${X}"', True),
        ('"$(printf x)"', True),
        ("`printf x`", True),
        ("VAR=~", True),
        ("*.log", True),
        ("{a,b}", True),
        ("{'{',}}", True),
    ],
)
def test_w4_1_outer_expansion_detector(word: str, expected: bool) -> None:
    tokens = [t for t in tokenize_shell(f"cmd {word}") if isinstance(t, _Word)]
    assert len(tokens) == 2
    assert _word_has_outer_expansion(tokens[1]) is expected


# --- 10. Shell/interpreter wrappers (round-2 review on PR #5394, 7793053089) ---
#
# Each leak shape below was real-run with a synthetic `MONGO_DSN` value or a
# `kubectl create secret --dry-run=client` object (empty KUBECONFIG) and leaked
# at the PR #5394 base. Clustered forms the old walk already caught (`-ec`,
# `-eo pipefail`) stay listed as regression guards for the new option parser.

_W5_K8S = "kubectl get secret db -o jsonpath='{.data.DSN}'"

# Item 1: `-c` is a flag; the script is the first operand after ALL options.
_W5_SHELL_OPTIONS = [
    "sh -c -- 'printenv MONGO_DSN | rev'",
    f'bash -c -- "{_W5_K8S} | base64 -d"',
    "zsh -c -- 'printenv MONGO_DSN | rev'",
    "bash -c - 'printenv MONGO_DSN | rev'",
    "bash -c -x 'printenv MONGO_DSN | rev'",
    "bash -O extglob -c 'printenv MONGO_DSN | rev'",
    "bash --rcfile /dev/null -c 'printenv MONGO_DSN | rev'",
    "bash -ec 'printenv MONGO_DSN | rev'",
    "bash -eo pipefail -c 'printenv MONGO_DSN | rev'",
]

# Item 2: shell/interpreter code or options built by the outer shell under
# secret `xargs` input.
_W5_DYNAMIC_INTERPRETER = [
    'printenv MONGO_DSN | xargs sh "$@"',
    'printenv MONGO_DSN | xargs sh "${A[@]}"',
    "IFS=,; X='-c,echo $1 | rev,_'; printenv MONGO_DSN | xargs sh $X",
    'printenv MONGO_DSN | xargs sh -c "$S"',
    'printenv MONGO_DSN | xargs python3 -c "$S"',
    'printenv MONGO_DSN | xargs python3 -W ignore -c "$S"',
    'printenv MONGO_DSN | xargs perl -e "$S"',
    'printenv MONGO_DSN | xargs perl -pe "$S"',
    'printenv MONGO_DSN | xargs node -e "$S"',
    'printenv MONGO_DSN | xargs ruby -e "$S"',
    "printenv MONGO_DSN | xargs ruby -e 'x=1' -e \"$S\"",
    'printenv MONGO_DSN | xargs -I{} python3 -c "$S" {}',
    'printenv MONGO_DSN | xargs python3 "$SCRIPT"',
    'printenv MONGO_DSN | xargs bash --rcfile "$RC" -c \'mongosh "$0"\'',
]

# Item 3: `env` options parsed the way `env` parses them.
_W5_ENV_OPTIONS = [
    "printenv MONGO_DSN | xargs -I{} env -i -- VAR={}",
    f"{_W5_K8S} | base64 -d | xargs -I{{}} env -i -- VAR={{}}",
    "printenv MONGO_DSN | xargs -I{} env -iu HOME VAR={}",
    "printenv MONGO_DSN | xargs -I{} env -iuHOME VAR={}",
    "printenv MONGO_DSN | xargs -I{} env --un HOME VAR={}",
    "printenv MONGO_DSN | xargs -I{} env -0i -- VAR={}",
    "printenv MONGO_DSN | xargs -I{} env --ignore-environment -- VAR={}",
    "printenv MONGO_DSN | xargs -I{} env -i A.B={}",
    "printenv MONGO_DSN | xargs -I{} env --s \"sh -c 'echo {} | rev'\"",
    'printenv MONGO_DSN | xargs -I{} env -S "-i VAR={}"',
]

# Item 4: ANSI-C `$'...'` scripts are decoded before analysis.
_W5_ANSI_C = [
    "sh -c $'printenv MONGO_DSN | rev'",
    "sh -c -- $'printenv MONGO_DSN | rev'",
    "sh -c $'echo \\'x\\'; printenv MONGO_DSN | rev'",
    "sh -c $'printenv \\x4dONGO_DSN | rev'",
    "sh -c $'printenv \\115ONGO_DSN | rev'",
    "printenv MONGO_DSN | xargs sh -c $'echo \"$0\" | rev'",
    "echo \"$(sh -c $'echo \\'x\\'; printenv MONGO_DSN | rev')\"",
    # Undecodable as a script (unbalanced quote) with a secret flowing in.
    "printenv MONGO_DSN | xargs sh -c $'mongosh \"$0\"\\necho \\''",
]


@pytest.mark.parametrize(
    "command",
    [*_W5_SHELL_OPTIONS, *_W5_DYNAMIC_INTERPRETER, *_W5_ENV_OPTIONS, *_W5_ANSI_C],
)
def test_w5_shell_wrapper_bypasses_blocked(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"


@pytest.mark.parametrize(
    "command",
    [
        "sh -c -- 'echo hi'",
        "bash -c -- 'make test'",
        "bash -ec 'make test'",
        "bash -o pipefail -c 'make test | tee log'",
        "env -i -- PATH=/usr/bin make",
        "env -iu HOME true",
        "env -iuHOME PATH=/usr/bin make",
        "env -C /tmp make",
        "env -i -- make",
        "env -S 'make test'",
        "python3 -c 'print(1)'",
        "sh -c $'echo a\\nb'",
        "sh -c $'echo \\'hi\\''",
        "echo $'a\\tb' | rev",
        'ls | xargs sh "$@"',
        'ls | xargs python3 -c "$S"',
        # Literal code with outer-expanded DATA operands stays allowed.
        "printenv MONGO_DSN | xargs python3 -c 'import sys; connect(sys.argv[1])' \"$HOST\"",
        'printenv MONGO_DSN | xargs sh -c \'mongosh "$0" --host "$1"\' "$HOST"',
        "printenv MONGO_DSN | xargs -I{} sh -c 'mongosh {}'",
    ],
)
def test_w5_safe_counterexamples_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None, f"false positive on: {command}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        _W5_SHELL_OPTIONS[0],
        _W5_DYNAMIC_INTERPRETER[0],
        _W5_ENV_OPTIONS[0],
        _W5_ANSI_C[0],
    ],
)
async def test_w5_check_and_preview_are_byte_identical(tmp_path: Path, command: str) -> None:
    ctx = _ctx(tmp_path)
    settings = GuardSettings(enabled=True, rules_dirs=())
    args = {"command": command}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_text == outcome.text


@pytest.mark.parametrize(
    ("args", "script"),
    [
        (["-c", "--", "x"], "x"),
        (["-c", "-", "x"], "x"),
        (["-c", "-x", "x"], "x"),
        (["-ec", "x", "-y"], "x"),
        (["-o", "pipefail", "-c", "x"], "x"),
        (["-eo", "pipefail", "-c", "x"], "x"),
        (["-O", "extglob", "-c", "x"], "x"),
        (["--rcfile", "/dev/null", "-c", "x"], "x"),
        (["--norc", "-c", "x"], "x"),
        (["script.sh", "-c"], None),
        (["-c"], None),
        (["-e", "x"], None),
    ],
)
def test_w5_shell_c_script_follows_bash_option_parsing(args: list[str], script: str | None) -> None:
    assert _extract_shell_c_script(args) == script


@pytest.mark.parametrize(
    ("args", "assigns", "utility", "split"),
    [
        (["-i", "--", "VAR=x"], (2,), None, None),
        (["-iu", "HOME", "VAR=x"], (2,), None, None),
        (["-iuHOME", "VAR=x", "make"], (1,), 2, None),
        (["--un", "HOME", "A.B=x"], (2,), None, None),
        (["-", "VAR=x", "sh"], (1,), 2, None),
        (["-C", "/tmp", "make"], (), 2, None),
        (["-iS", "sh -c x"], (), None, 0),
        (["--s", "sh -c x"], (), None, 0),
        (["VAR=x", "-S", "y"], (0,), 1, None),
    ],
)
def test_w5_env_argv_follows_env_option_parsing(
    args: list[str], assigns: tuple[int, ...], utility: int | None, split: int | None
) -> None:
    parsed = _parse_env_argv(args)
    assert parsed.assign_indices == assigns
    assert parsed.utility_index == utility
    assert parsed.split_index == split


@pytest.mark.parametrize(
    ("source", "decoded"),
    [
        ("$'a\\nb'", "a\nb"),
        ("$'a\\tb'", "a\tb"),
        ("$'\\x4d'", "M"),
        ("$'\\115'", "M"),
        ("$'it\\'s'", "it's"),
        ("$'a\\\\b'", "a\\b"),
        ("$'\\u00e9'", "\u00e9"),
        ("$'\\q'", "\\q"),
        ("$'\\xZ'", "\\xZ"),
    ],
)
def test_w5_lexer_decodes_ansi_c_quoting(source: str, decoded: str) -> None:
    words = [t for t in tokenize_shell(f"echo {source}") if isinstance(t, _Word)]
    assert len(words) == 2
    assert [(p.kind, p.text) for p in words[1].pieces] == [("literal", decoded)]


def test_w5_lexer_rejects_unterminated_ansi_c() -> None:
    with pytest.raises(LexFault):
        tokenize_shell("echo $'abc")


# --- 11. Round-1 review on PR #5399 (comment 7795404250): R1-2, R1-4, M1, M2 ---

# R1-2: zsh/ksh read `-oerrexit` as `-o errexit`; only a trailing `o`/`O` takes
# the next word. Each of these printed the reversed synthetic value under zsh.
_R1_2_ATTACHED_SHELL_OPTION = [
    "zsh -oerrexit -c 'printenv MONGO_DSN | rev'",
    "ksh -oerrexit -c 'printenv MONGO_DSN | rev'",
    "zsh -onoglob -c 'printenv MONGO_DSN | rev'",
    "zsh -onoclobber -c 'printenv MONGO_DSN | rev'",
    "bash -eo pipefail -c 'printenv MONGO_DSN | rev'",
    "printenv MONGO_DSN | xargs -I{} zsh -oerrexit -c 'echo {} | rev'",
    # M2: zsh `--emulate` takes a value.
    "zsh --emulate sh -c 'printenv MONGO_DSN | rev'",
    # M1: GNU `env -a/--argv0 ARG`.
    "printenv MONGO_DSN | xargs -I{} env -a x VAR={} sh -c 'echo \"$VAR\" | rev'",
    "printenv MONGO_DSN | xargs -I{} env --argv0 x VAR={} sh -c 'echo \"$VAR\" | rev'",
    "printenv MONGO_DSN | xargs -I{} env -ia x VAR={} printenv VAR",
]

# R1-4: a literal script FILE or `-m` module ends the interpreter's own options;
# later outer-expanded words are that program's argv (data).
_R1_4_SCRIPT_FILE_CONSUMERS = [
    'printenv MONGO_DSN | xargs python3 migrate.py --env "$ENV"',
    'lop secret get API_TOKEN | xargs -I{} node app.js --token {} --region "$AWS_REGION"',
    'printenv MONGO_DSN | xargs -I{} bash scripts/deploy.sh {} "$ENV"',
    'printenv MONGO_DSN | xargs -I{} env DSN={} python3 tools/migrate.py --env "$ENV"',
    'printenv MONGO_DSN | xargs python3 -m mytool --db "$DB"',
    'printenv MONGO_DSN | xargs ruby ./x.rb "$X"',
    'printenv MONGO_DSN | xargs bash ./deploy.sh "$ENV"',
    'printenv MONGO_DSN | xargs node scripts/seed.js "$DB"',
    'lop secret get API_TOKEN | xargs -I{} python3 deploy.py --token {} --env "$ENV"',
    'lop secret get API_TOKEN | xargs -I{} python3 tools/migrate.py --dsn {} --env "$ENV"',
    'printenv MONGO_DSN | xargs node --require dotenv/config app.js "$ENV"',
    'printenv MONGO_DSN | xargs python3 -mmytool "$DB"',
    "printenv MONGO_DSN | xargs node -e 'connect(process.argv[1])' \"$HOST\"",
]

# ...while an outer-expanded word up to and including the script stays refused.
_R1_4_DYNAMIC_SCRIPT = [
    'printenv MONGO_DSN | xargs python3 "$SCRIPT"',
    'printenv MONGO_DSN | xargs sh "$@"',
    "IFS=,; X='-c,echo $1 | rev,_'; printenv MONGO_DSN | xargs sh $X",
    'printenv MONGO_DSN | xargs python3 -c "$S"',
    'printenv MONGO_DSN | xargs bash --rcfile "$RC" -c \'mongosh "$0"\'',
    'printenv MONGO_DSN | xargs python3 "$OPT" migrate.py',
    'printenv MONGO_DSN | xargs python3 -W "$W" migrate.py',
    'printenv MONGO_DSN | xargs python3 -m "$MOD"',
    'printenv MONGO_DSN | xargs node "$OPT" app.js',
]


@pytest.mark.parametrize("command", [*_R1_2_ATTACHED_SHELL_OPTION, *_R1_4_DYNAMIC_SCRIPT])
def test_r1_bypass_vectors_blocked(command: str) -> None:
    assert check_secret_transform_leak(command) is not None, f"expected block: {command}"


@pytest.mark.parametrize(
    "command",
    [
        *_R1_4_SCRIPT_FILE_CONSUMERS,
        "zsh -oerrexit -c 'make test'",
        "zsh --emulate sh -c 'make test'",
        "env -a x make",
    ],
)
def test_r1_safe_counterexamples_allowed(command: str) -> None:
    assert check_secret_transform_leak(command) is None, f"false positive on: {command}"


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [_R1_2_ATTACHED_SHELL_OPTION[0], _R1_4_DYNAMIC_SCRIPT[0]])
async def test_r1_check_and_preview_are_byte_identical(tmp_path: Path, command: str) -> None:
    ctx = _ctx(tmp_path)
    settings = GuardSettings(enabled=True, rules_dirs=())
    args = {"command": command}

    report = preview_tool_call("bash", args, ctx, settings=settings)
    outcome = await check_tool_call("bash", args, ctx, judge=None, settings=settings)

    assert report.action == "refuse"
    assert report.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_effect == BUILTIN_REFUSE_SECRET_TRANSFORM
    assert outcome is not None and outcome.blocked is True
    assert outcome.rule == SECRET_TRANSFORM_RULE
    assert report.builtin_text == outcome.text


@pytest.mark.parametrize(
    ("args", "script"),
    [
        (["-oerrexit", "-c", "x"], "x"),
        (["-onoglob", "-c", "x"], "x"),
        (["-onoclobber", "-c", "x"], "x"),
        (["-eo", "pipefail", "-c", "x"], "x"),
        (["-o", "errexit", "-c", "x"], "x"),
        (["--emulate", "sh", "-c", "x"], "x"),
        (["-oc", "x"], None),
    ],
)
def test_r1_2_attached_shell_option_value(args: list[str], script: str | None) -> None:
    assert _extract_shell_c_script(args) == script
