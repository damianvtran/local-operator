"""Exercise the native ceremony without credentials, hardware, UI or a network.

The public, historical transaction is shared with agent-server's
TestNativeEnrollmentVector. Only the OS and independent protected inputs are
injected; signatures here are existing fixture bytes, not freshly issued.
"""

from __future__ import annotations

import base64
import hashlib
import json
import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

from local_operator.operator import keychain, trust, verify

_HERE = Path(__file__).resolve().parent
_MAC = _HERE.parents[2] / "packaging" / "macos"
_SOURCE = _MAC / "lop-keyagent" / "CloudEnrollment.swift"
_RELEASE = _SOURCE.with_name("CloudHostRelease.swift")
_INSPECT = _MAC / "inspect_cloud_host.swift"
_VECTOR = _HERE / "fixtures" / "cloud-host-enrollment-v1.json"


def test_possession_is_for_exact_enrollment_not_installed_presence() -> None:
    vector = json.loads(_VECTOR.read_bytes())
    tx = vector["transaction"]
    canonical = json.dumps(tx, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == vector["transaction_sha256"]
    assert hashlib.sha256(bytes.fromhex(vector["code"])).hexdigest() == tx["plan"]["code_hash"]
    point = base64.urlsafe_b64decode(tx["plan"]["signer"]["spki"] + "=")
    assert verify.key_id_for(point) == tx["plan"]["key_id"]
    signature = bytes.fromhex(vector["possession"])
    for domain, expected in [(b"enroll-possession", True), (b"installed-presence", False)]:
        valid = verify.verify_signature(
            spki=point, message=b"lop-cloud-" + domain + b"-v1\0" + canonical, signature=signature
        )
        assert valid is expected


def test_native_ceremony_remains_separate_from_signed_helper() -> None:
    assert _SOURCE.is_file(), "missing separate native enrollment producer"
    assert _RELEASE.is_file() and _INSPECT.is_file(), "missing offline release inspector"
    assembly = (_MAC / "assemble_keyagent_bundle.sh").read_text()
    for path in (_SOURCE, _RELEASE, _INSPECT):
        assert path.name not in assembly
    assert "CloudEnrollment" not in (_SOURCE.parent / "se-keyagent.c").read_text()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS native SDK")
def test_native_ceremony(tmp_path: Path) -> None:
    vector = json.loads(_VECTOR.read_bytes())
    point = base64.urlsafe_b64decode(vector["transaction"]["plan"]["signer"]["spki"] + "=")
    # Use the actual installer serialization; this file is NOT a trusted anchor.
    anchor = trust.anchor_bytes(
        trust.OperatorAnchor(
            key_id=verify.key_id_for(point),
            spki=point,
            backend=keychain.SECURE_ENCLAVE,
            presence=True,
            created_at=1798750000,
            admission=trust.ADMISSION_LISTED,
        )
    )
    (tmp_path / "anchor.json").write_bytes(anchor)
    app_id = plistlib.loads((_MAC / "keyagent.entitlements").read_bytes())[
        "com.apple.application-identifier"
    ]
    assert app_id in _RELEASE.read_text()
    # Reproduce the fixed-width App Attest commitment independently of Swift.
    expected = (
        b"lop-cloud-macos-enrollment-v1\0"
        + b"\x01" * 32
        + b"\x02" * 20
        + hashlib.sha256(anchor).digest()
        + bytes.fromhex(vector["transaction_sha256"])
        + hashlib.sha256(bytes.fromhex(vector["possession"])).digest()
    )
    (tmp_path / "expected-hash").write_bytes(hashlib.sha256(expected).digest())
    env = {"HOME": str(tmp_path), "TMPDIR": str(tmp_path), "PATH": "/usr/bin:/bin"}
    # Exercise the actual unsigned resources with Foundation, without launching
    # the bundle. Copy alone must not make this untrusted app eligible.
    untrusted = tmp_path / "unverified.app"
    resources = untrusted / "Contents" / "Resources"
    resources.mkdir(parents=True)
    subprocess.run(
        [sys.executable, "-IBS", _MAC / "stage_cloud_disclosures.py", resources],
        env=env,
        check=True,
        cwd=tmp_path,
    )
    binary = tmp_path / "ceremony"
    # Only the test executable targets 14: CLT 27 lacks x86_64 slices in its
    # Swift concurrency backdeployment archives. The shipping C helper is unchanged.
    for arch in ("arm64", "x86_64"):
        subprocess.run(
            [
                "/usr/bin/xcrun",
                "swiftc",
                "-warnings-as-errors",
                "-parse-as-library",
                "-module-cache-path",
                str(tmp_path / "modules"),
                "-target",
                f"{arch}-apple-macosx14.0",
                str(_SOURCE),
                str(_RELEASE),
                str(_HERE / "CloudEnrollmentTests.swift"),
                "-o",
                str(binary.with_suffix(f".{arch}")),
            ],
            env=env,
            check=True,
            cwd=tmp_path,
        )
    subprocess.run(
        ["/usr/bin/lipo", "-create", "ceremony.arm64", "ceremony.x86_64", "-output", "ceremony"],
        env=env,
        check=True,
        cwd=tmp_path,
    )
    slices = subprocess.check_output(
        ["/usr/bin/lipo", "-archs", "ceremony"], env=env, cwd=tmp_path, text=True
    )
    assert sorted(slices.split()) == ["arm64", "x86_64"]
    checked = subprocess.run(
        [binary, _VECTOR, resources], env=env, check=True, cwd=tmp_path, capture_output=True
    )
    assert checked.stdout == b"offline enrollment checks passed\n"
    assert checked.stderr == b""

    # Build the release tool without enrollment or the C key agent. An
    # executable-shaped input must never be launched to discover support.
    inspector = tmp_path / "inspect"
    subprocess.run(
        [
            "/usr/bin/xcrun",
            "swiftc",
            "-warnings-as-errors",
            "-parse-as-library",
            "-module-cache-path",
            str(tmp_path / "modules"),
            str(_RELEASE),
            str(_INSPECT),
            "-o",
            str(inspector),
        ],
        env=env,
        check=True,
        cwd=tmp_path,
    )
    exe = untrusted / "Contents" / "MacOS" / "lop-keyagent"
    exe.parent.mkdir(parents=True)
    info = (_SOURCE.parent / "Info.plist").read_bytes()
    (untrusted / "Contents" / "Info.plist").write_bytes(info)
    exe.write_text("#!/bin/sh\ntouch unexpected-execution\n")
    exe.chmod(0o755)
    for target in (untrusted, tmp_path / "missing.app"):
        result = subprocess.run(
            [str(inspector), str(target)], env=env, cwd=tmp_path, capture_output=True
        )
        assert result.returncode == 1
        assert json.loads(result.stdout) == {
            "cdhash": {},
            "disclosure": "unverified",
            "app_attest": "unverified",
            "eligibility": "unsupported",
        }
        assert result.stderr == b""
    assert not (tmp_path / "unexpected-execution").exists()
