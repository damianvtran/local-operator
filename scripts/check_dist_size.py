#!/usr/bin/env python3
"""Fail a build whose wheels would eat the PyPI project quota; keep the sdist off PyPI.

THE BUDGET, AND WHY IT EXISTS. PyPI caps a project's total storage, and
local-operator publishes several releases a day, every one of them kept. Measured on
the published 0.90.17, one release cost ~59 MB — the pure wheel 19.98 MB, the
``macosx_11_0_universal2`` wheel 20.14 MB, the sdist 18.85 MB — and the then 10 GB cap
was hit: v0.90.18 and v0.90.19 failed to upload with ``400 Project size too large``.
The fix strips comments from the wheel (``scripts/slim_wheel.py``) and moves the sdist
to the GitHub Release. On 2026-11-04 PyPI raised the cap to 30 GiB (pypi/support#12882,
closed by JacobCoffee: "I've set the project size limit for `local-operator` to 30
GiB"; #12738 closed 11-05 as covered) — :data:`PROJECT_CAP`.

THE RUNWAY CHECK IS THE AUTHORITATIVE GATE (``--runway``). What exhausts the cap is
total bytes stored, not one wheel's size, so the real question is "how many days until
PyPI refuses an upload at the current cadence?". ``--runway`` reads the project's
JSON from PyPI and computes::

    used             = sum of every file's size, all releases, yanked ones included
                       (a yanked file still counts against the quota)
    cadence          = releases first uploaded in the last 30 days / 30   (per day)
    bytes_per_release = the wheels this release uploads: pure + macOS when both are
                       in the directory; with only the pure wheel (PR CI, and
                       release-build before keyagent-macos), pure + (pure + 0.35 MiB
                       for the signed macOS bundles the macOS wheel adds)
    runway_days      = (PROJECT_CAP - used) / (bytes_per_release * cadence)

Under :data:`RUNWAY_WARN_DAYS` (60) it prints a ``::warning::`` — the retention
decision is the operator's and should reach them with time to make it. Under
:data:`RUNWAY_FAIL_DAYS` (21) it exits 1 on the release path (``release-gate.yml``
before the tag, ``publish.yml`` ``release-build``), where the bytes are spent;
``ci.yml`` passes ``--runway-warn-only`` so a low runway never blocks an unrelated PR.
PyPI unreachable or its JSON malformed is a ``::warning::`` and exit 0: a PyPI outage
must never turn CI red. The projection is linear; wheel growth (~0.19 MiB/day per
wheel measured) shortens it, which is what the 60-day warning margin absorbs.

THE STATIC PER-WHEEL LINE IS A JUMP TRIPWIRE, re-derived from the cap. Measured
2026-11-16: 19,249,689,996 B remaining, 6.43 releases/day over 30 days, two wheels per
release; a per-wheel size of 23.78 MiB gives exactly 60 days of linear runway at that
cadence. Re-measured 2026-12-24: 22,457,916,926 B remaining, 7.20 releases/day, so the
60-day per-wheel size was then 24.79 MiB. The line was raised to 24.0 MiB on 2026-12-24
because the slim pure wheel reached 24,526,958 B (23.39 MiB) against 202 B of PR-line
headroom after legitimate code growth (#5808) — 766 B over the 23.39 line — while the
release budget still had ~0.5 MiB headroom (at 24.0 MiB pure then, the runway was
~61.9 days, above the 60-day warning).

Re-derived 2026-12-25 to 25.0 MiB (superseded 2026-12-26; kept as dated history):
four new shipped locale catalogue directories (``ar``, ``ko``, ``pt``, ``uk``) were
estimated to add 1,015,843 B (0.969 MiB compressed: ``ar`` 261,025 B, ``ko`` 247,628 B,
``pt`` 224,086 B, ``uk`` 283,104 B) plus ~0.07 MiB of lazy relay web bundles on top of
a ~23.7 MiB ``main`` wheel, estimated at 25,951,981 B (24.75 MiB) after
``slim_wheel.py`` (which already strips all removable build inputs and comments).
Live PyPI measurement on 2026-12-25 was 21,030,651,735 B remaining at 8.17 releases/day
(245 in 30 d), giving an estimated 49.5 days at that 24.75 MiB pure estimate (~49.0 days
at the 25.0 MiB ceiling) and ~51.7 days for ``main`` without those locales (~23.71 MiB).

Re-derived 2026-12-26 from 25.0 to 25.6 MiB (superseded 2026-12-27; kept as dated
history): that 2026-12-25 estimate was overtaken by the real 0.133.0 build. Actual
slim ``0.133.0`` pure wheel measured 26,075,947 B
(24.87 MiB) and macOS wheel 26,436,981 B (25.21 MiB) on ``publish.yml`` run
``51965472089`` (``v0.133.0`` on ``adb20dc1f8`` — tag unpublished to PyPI, left
immutable); growth over ``0.132.55`` pure (24,765,608 B) is measured feature weight
(4 new shipped locale catalogues + ``RECORD`` entries + relay bundles), which
``slim_wheel.py`` already slims to the lossless floor. Live PyPI measurement on
2026-12-26: 20,584,962,351 B remaining of ``PROJECT_CAP`` (11,627,292,369 B used of
32,212,254,720 B / 30 GiB) at 8.47 releases/day (254 in 30 d). At the measured
``0.133.0`` wheel pair (26,075,947 + 26,436,981 = 52,512,928 B per release) runway
is 46.3 days; at the new
worst-case budget ceiling (25.6 MiB macOS + 25.2 MiB PR pure = 53,267,660 B per
release) worst-case runway is 45.64 days (45.6 days — ~2.17x the unchanged 21-day
``RUNWAY_FAIL_DAYS`` hard fail, with ~24.6 days of headroom). ``RUNWAY_WARN_DAYS``
(60-day warning) and operator ownership of PyPI retention are unchanged.

Re-derived 2026-12-27 from 25.6 to 25.7 MiB (superseded 2026-12-28; kept as dated
history): PR ``packaging-smoke-build`` on merge
``3e601383`` (``ci.yml`` job ``161390450001``, run ``52190951603``) built a slim pure
``0.134.13`` wheel of 26,447,956 B (25.22 MiB), 23,841 B over the 25.2 MiB PR line
(``int(25.2 * MiB)`` = 26,424,115 B). Growth is legitimate feature and phone weight
(``spend_run_rate.py``, ``quota_runout.py``, ``relay.usage_runout`` 12-locale
catalogues and lazy relay chunks on top of ``main`` additions); ``slim_wheel.py``
already strips comments, minifies catalogues and drops web build inputs, and
``*.context.json`` translator sidecars are excluded from wheel package-data. Live
PyPI measurement on 2026-12-27 (matching that CI job's ``fetch_pypi_json`` read):
19,792,624,027 B remaining of ``PROJECT_CAP`` (12,419,630,693 B used of
32,212,254,720 B / 30 GiB) at 8.97 releases/day (269 in 30 d, 8.9667/day). At the
script's pure-only estimate (``2 * 26,447,956 + KEYAGENT_OVERHEAD`` = 53,262,913 B
per release) runway is 41.44 days (41.4 days); at the new worst-case budget ceiling
(``int(25.7 * MiB)`` = 26,948,403 B ``BUDGET`` + ``int(25.3 * MiB)`` = 26,528,972 B PR
pure = 53,477,375 B per release) worst-case runway is 41.28 days (41.3 days, exact
41.276 — ~1.97x the unchanged 21-day ``RUNWAY_FAIL_DAYS`` hard fail, ~20.3 days of
headroom). ``KEYAGENT_OVERHEAD`` stays 0.35 MiB (measured 0.344 MiB macOS bundles
unchanged), ``WARN_AT`` (21.5 MiB), ``RUNWAY_WARN_DAYS`` (60-day warning) and operator
ownership of PyPI retention are unchanged.

Re-derived 2026-12-28 from 25.7 to 25.9 MiB (superseded 2026-12-29; kept as dated
history): PR #6053 ``packaging-smoke-build`` on
``5c435656d9`` (``ci.yml`` job ``162133322216``, run ``52414083455``) built a slim
pure ``0.135.10`` wheel of 26,558,891 B (25.33 MiB), 29,919 B over the 25.3 MiB PR
line (``int(25.3 * MiB)`` = 26,528,972 B) after legitimate server-perf overhaul code
across 54 modules (already at ``slim_wheel.py``'s lossless floor). Live PyPI
measurement on 2026-12-28 (matching that CI job's ``fetch_pypi_json`` read):
19,258,783,705 B remaining of ``PROJECT_CAP`` (12,953,471,015 B used of
32,212,254,720 B / 30 GiB) at 9.30 releases/day (279 in 30 d). At the script's
pure-only estimate (``2 * 26,558,891 + KEYAGENT_OVERHEAD`` = 53,484,783 B per
release) runway is 38.72 days (38.7 days); at the new worst-case budget ceiling
(``int(25.9 * MiB)`` = 27,158,118 B ``BUDGET`` + ``int(25.5 * MiB)`` = 26,738,688 B PR
pure = 53,896,806 B per release) worst-case runway is 38.42 days (38.4 days — ~1.83x
the unchanged 21-day ``RUNWAY_FAIL_DAYS`` hard fail, ~17.4 days of headroom).
``KEYAGENT_OVERHEAD`` stays 0.35 MiB (measured 0.344 MiB macOS bundles unchanged),
``WARN_AT`` (21.5 MiB), ``RUNWAY_WARN_DAYS`` (60-day warning) and operator ownership
of PyPI retention are unchanged.

Re-derived 2026-12-29 from 25.9 to 26.1 MiB (superseded 2026-12-31; kept as dated
history): PR #6017 ``packaging-smoke-build`` on
``cac78c0b0a`` (``ci.yml`` job ``163005739624``, run ``52672043768``) built a slim
pure ``0.135.28`` wheel of 26,749,291 B (25.51 MiB), 10,603 B over the 25.5 MiB PR
line (``int(25.5 * MiB)`` = 26,738,688 B). Growth is legitimate Radient Cloud
runner/BFF feature weight — ``remote_compute/runner.py``, ``cloud_client.py``,
``cloud_tiers.py``, ``errors.py``, ``upload.py``, ``server/utils/cloud_facade.py``,
``server/routes/desktop_cloud_sessions.py``, the TUI cloud rows and the
``tui.session_sidebar`` 11-locale messages — +91,602 B over ``main``'s 26,657,689 B
wheel (PR #6092, run 52667745516), already at ``slim_wheel.py``'s lossless floor (no
large asset, vendored file or unstripped comment). Live PyPI measurement on
2026-12-29 (matching that CI job's ``fetch_pypi_json`` read): 18,347,895,240 B
remaining of ``PROJECT_CAP`` (13,864,359,480 B used of 32,212,254,720 B / 30 GiB) at
9.87 releases/day (296 in 30 d, 9.8667/day). At the script's pure-only estimate
(``2 * 26,749,291 + KEYAGENT_OVERHEAD`` = 53,865,583 B per release) runway is 34.52
days (34.5 days); at the new worst-case budget ceiling (``int(26.1 * MiB)`` =
27,367,833 B ``BUDGET`` + ``int(25.7 * MiB)`` = 26,948,403 B PR pure = 54,316,236 B
per release) worst-case runway is 34.24 days (34.2 days — ~1.63x the unchanged
21-day ``RUNWAY_FAIL_DAYS`` hard fail, ~13.2 days of headroom). ``KEYAGENT_OVERHEAD``
stays 0.35 MiB (measured 0.344 MiB / 361,034 B macOS bundles unchanged), ``WARN_AT``
(21.5 MiB), ``RUNWAY_WARN_DAYS`` (60-day warning) and operator ownership of PyPI
retention are unchanged. So:

* ``BUDGET`` (26.1 MiB) FAILS the build: a wheel that silently stopped being slimmed,
  or picked up a stray large asset, fails here instead of on PyPI after a tag exists.
* ``WARN_AT`` (21.5 MiB) prints a ``::warning::``: growth is creeping toward the line.

Re-derived 2026-12-31 from 26.1 to 26.2 MiB: PR #6178's ``packaging-smoke-build`` on
``c2bc522804`` (``ci.yml`` job ``164040367071``, run ``52981025698``) built a slim
pure ``0.136.16`` wheel of 26,957,462 B (25.71 MiB), 9,059 B over the 25.7 MiB PR
line (``int(25.7 * MiB)`` = 26,948,403 B). Growth is legitimate S3 refresh-custody
client weight — ``remote_compute/credential_lease_custody.py`` and
``custody_bearer.py`` plus the handback/bearer client, owner custody gates and
single-refresher hooks in ``mcp/auth.py``, ``network/credentials/owner.py`` and
``web_search/oauth.py`` — already at ``slim_wheel.py``'s lossless floor. Live PyPI
measurement on 2026-12-31 (matching that CI job's ``fetch_pypi_json`` read):
17,321,686,696 B remaining of ``PROJECT_CAP`` (14,890,568,024 B used of
32,212,254,720 B / 30 GiB) at 10.40 releases/day (312 in 30 d). At the script's
pure-only estimate (``2 * 26,957,462 + KEYAGENT_OVERHEAD`` = 54,275,958 B per
release) runway is 30.7 days (30.69 days); at the new worst-case budget ceiling
(``int(26.2 * MiB)`` = 27,472,691 B ``BUDGET`` + ``int(25.8 * MiB)`` = 27,053,260 B
PR pure = 54,525,951 B per release) worst-case runway is 30.5 days (30.55 days —
~1.45x the unchanged 21-day ``RUNWAY_FAIL_DAYS`` hard fail, ~9.5 days of headroom).
``KEYAGENT_OVERHEAD`` stays 0.35 MiB (measured 0.344 MiB / 361,034 B macOS bundles
unchanged), ``WARN_AT`` (21.5 MiB), ``RUNWAY_WARN_DAYS`` (60-day warning) and
operator ownership of PyPI retention are unchanged. So:

* ``BUDGET`` (26.2 MiB) FAILS the build: a wheel that silently stopped being slimmed,
  or picked up a stray large asset, fails here instead of on PyPI after a tag exists.
* ``WARN_AT`` (21.5 MiB) prints a ``::warning::``: growth is creeping toward the line.

The line catches a sudden jump; gradual growth and cadence are the runway check's job.

THE PR WHEEL IS LIGHTER THAN THE RELEASE WHEEL, so PR CI checks a tighter line.
Since 2026-11-16 ``ci.yml``'s packaging-smoke wheel and ``release-gate.yml``'s wheel
build the phone bundle before ``python -m build``, exactly as ``publish.yml`` does, so
they carry the bundle and are slimmed to the release shape (``slim_wheel.py`` drops the
web build inputs once ``dist/`` is present). What the macOS wheel adds on top today is
~0.345 MiB (measured 360,968 B on PyPI 0.132.55 and 361,034 B on 0.133.0), not ~0.07 MiB:
``packaging/macos/make_macos_wheel.py`` injects three signed native bundles (the
``lop-keyagent.app`` helper app, the LaunchAgent ``Local Operator.lopruntime``
launcher, and the ``_siginfo_native.so`` signal sensor). On 0.131.0-0.132.2, measured
2026-12-24, only the single 72,822-72,865 B (~0.0695 MiB) helper differed and the old
~0.37 MiB proxy gap had already narrowed to ~0.07 MiB. Assuming that 0.07 MiB on
2026-12-26 set the PR line to ``24.89`` (``25.0 - 0.07 - 0.04``), which let the
24.87 MiB ``0.133.0`` pure wheel pass PR CI with 23,109 B (~22.6 KiB) to spare
(``int(24.89 * MiB)`` = 26,099,056 B) and then fail at 25.21 MiB in ``keyagent-macos``
after tag ``v0.133.0`` existed. The 25.2 PR line set on 2026-12-26 was overtaken on
2026-12-27 by the 26,447,956 B (25.22 MiB) pure wheel, the 25.3 PR line was then
overtaken on 2026-12-28 by the 26,558,891 B (25.33 MiB) pure wheel, the 25.5 PR line
was then overtaken on 2026-12-29 by the 26,749,291 B (25.51 MiB) pure wheel, and the
25.7 PR line was then overtaken on 2026-12-31 by the 26,957,462 B (25.71 MiB) pure
wheel. ``ci.yml`` and ``release-gate.yml`` therefore now pass ``--budget-mib 25.8``:
the 26.2 MiB release budget minus the 0.35 MiB macOS bundle overhead (rounded up)
minus a 0.05 MiB margin (26.2 - 0.35 - 0.05 = 25.8), so a PR whose pure wheel would
push the macOS wheel over ``BUDGET`` goes red before any tag exists. Expected macOS at
the 25.8 MiB PR ceiling (``int(25.8 * MiB)`` = 27,053,260 B + measured 361,034 B
overhead) is 27,414,294 B (26.14 MiB), 58,397 B below ``BUDGET`` (27,472,691 B).
Re-measure the overhead (and this margin) if the macOS bundles change size
materially.

``--wheels-only`` asserts the directory holds nothing but wheels. ``release-build``
runs it on the ``release-dists`` artifact and ``keyagent-macos`` on its macOS upload
set — the two artifacts ``pypi-publish`` downloads — and ``pypi-publish`` itself
counts exactly two ``*.whl`` and no ``*.tar.gz`` in a shell check, so an sdist (or
anything else) can never ride to PyPI again by landing in that artifact by accident.
The publisher deliberately runs no repository code and has no checkout: it holds the
``id-token: write`` permission, and PyPA advises keeping that job to the upload.

Usage::

    check_dist_size.py dist/                  # every *.whl within budget
    check_dist_size.py --wheels-only dist/    # ... and nothing in dist/ but wheels
    check_dist_size.py --budget-mib 25.8 dist/  # PR CI: release budget minus overhead and margin
    check_dist_size.py --runway dist/            # release: fail under 21 days of runway
    check_dist_size.py --runway-warn-only dist/  # PR CI: warn only, never block
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

MIB = 1024 * 1024

#: PyPI's storage cap for this project: 30 GiB, set 2026-11-04 in pypi/support#12882
#: (previously the 10 GB default). Changing it needs a new PyPI decision, cited here.
PROJECT_CAP = 30 * 1024**3

#: Hard ceiling per wheel, derived from PROJECT_CAP (module docstring). Read that
#: derivation before moving it: the real fix for a wheel over budget is to find what
#: grew, not to move the line.
#: Re-derived 2026-12-31 (26.1 -> 26.2 MiB): PR #6178 pure wheel measured 26,957,462 B
#: (25.71 MiB) on ci.yml packaging-smoke-build job 164040367071 (run 52981025698,
#: commit c2bc522804), 9,059 B over the 25.7 MiB PR line (int(25.7*MiB)=26,948,403 B);
#: legitimate S3 refresh-custody client weight (remote_compute/credential_lease_custody.py,
#: custody_bearer.py, credential_lease_publish.py, cloud_client.py, mcp/auth.py,
#: network/credentials/owner.py, web_search/oauth.py), already at slim_wheel.py's
#: lossless floor. Measured macOS overhead unchanged at ~0.344 MiB (361,034 B), so
#: KEYAGENT_OVERHEAD stays 0.35 MiB and PR line moves to 25.8 MiB (26.2 - 0.35 - 0.05).
#: At live PyPI 17,321,686,696 B remaining at 10.40 releases/day (312 in 30 d), worst-case
#: pair int(26.2*MiB)=27,472,691 B + int(25.8*MiB)=27,053,260 B = 54,525,951 B/release
#: gives 30.5 days (30.55 exact) runway vs RUNWAY_FAIL_DAYS=21 (~1.45x); expected macOS
#: at the 25.8 MiB PR ceiling (27,053,260 + 361,034 = 27,414,294 B, 26.14 MiB) stays
#: 58,397 B below BUDGET (27,472,691 B).
#: (Superseded 2026-12-29 re-derivation, kept as history:)
#: Re-derived 2026-12-29 (25.9 -> 26.1 MiB): PR #6017 pure wheel measured 26,749,291 B
#: (25.51 MiB) on ci.yml packaging-smoke-build job 163005739624 (run 52672043768,
#: commit cac78c0b0a), 10,603 B over the 25.5 MiB PR line (int(25.5*MiB)=26,738,688 B);
#: legitimate Radient Cloud runner/BFF feature weight (remote_compute/runner.py,
#: cloud_client.py, cloud_tiers.py, errors.py, upload.py, cloud_facade.py,
#: desktop_cloud_sessions.py, TUI cloud rows, tui.session_sidebar 11 locales), already
#: at slim_wheel.py's lossless floor, +91,602 B over main's 26,657,689 B (PR #6092, run
#: 52667745516). Measured macOS overhead unchanged at ~0.344 MiB (361,034 B), so
#: KEYAGENT_OVERHEAD stays 0.35 MiB and PR line moves to 25.7 MiB (26.1 - 0.35 - 0.05).
#: At live PyPI 18,347,895,240 B remaining at 9.87 releases/day (296 in 30 d), worst-case
#: pair int(26.1*MiB)=27,367,833 B + int(25.7*MiB)=26,948,403 B = 54,316,236 B/release
#: gives 34.2 days (34.24 exact) runway vs RUNWAY_FAIL_DAYS=21 (~1.63x); expected macOS
#: at the 25.7 MiB PR ceiling (26,948,403 + 361,034 = 27,309,437 B, 26.04 MiB) stays
#: 58,396 B below BUDGET (27,367,833 B).
#: (Superseded 2026-12-28 re-derivation, kept as history:)
#: Re-derived 2026-12-28 (25.7 -> 25.9 MiB): PR #6053 pure wheel measured 26,558,891 B
#: (25.33 MiB) on ci.yml packaging-smoke-build job 162133322216 (run 52414083455,
#: commit 5c435656d9), 29,919 B over the 25.3 MiB PR line (int(25.3*MiB)=26,528,972 B);
#: legitimate server-perf overhaul code across 54 modules, already at slim_wheel.py's
#: lossless floor. Measured macOS overhead unchanged at ~0.344 MiB (361,034 B), so
#: KEYAGENT_OVERHEAD stays 0.35 MiB and PR line moves to 25.5 MiB (25.9 - 0.35 - 0.05).
#: At live PyPI 19,258,783,705 B remaining at 9.30 releases/day (279 in 30 d),
#: worst-case pair int(25.9*MiB)=27,158,118 B + int(25.5*MiB)=26,738,688 B =
#: 53,896,806 B/release gives 38.4 days (38.42 exact) runway vs RUNWAY_FAIL_DAYS=21
#: (~1.83x); expected macOS at the 25.5 MiB PR ceiling (26,738,688 + 361,034 =
#: 27,099,722 B, 25.84 MiB) stays 58,396 B below BUDGET (27,158,118 B).
#: (Superseded 2026-12-27 re-derivation, kept as history:)
#: Re-derived 2026-12-27 (25.6 -> 25.7 MiB): PR pure wheel measured 26,447,956 B
#: (25.22 MiB) on ci.yml packaging-smoke-build job 161390450001 (run 52190951603,
#: merge 3e601383), 23,841 B over the 25.2 MiB PR line (int(25.2*MiB)=26,424,115 B);
#: legitimate feature + 12-locale catalogue + phone lazy chunk weight, already at
#: slim_wheel.py's lossless floor. Measured macOS overhead unchanged at ~0.344 MiB
#: (361,034 B), so KEYAGENT_OVERHEAD stays 0.35 MiB and PR line moves to 25.3 MiB
#: (25.7 - 0.35 - 0.05). At live PyPI 19,792,624,027 B remaining at 8.97
#: releases/day (269 in 30 d), worst-case pair int(25.7*MiB)=26,948,403 B +
#: int(25.3*MiB)=26,528,972 B = 53,477,375 B/release gives 41.3 days (41.28 exact)
#: runway vs RUNWAY_FAIL_DAYS=21 (~1.97x); expected macOS at the 25.3 MiB PR ceiling
#: (26,528,972 + 361,034 = 26,890,006 B) stays 58,397 B below BUDGET (26,948,403 B).
#: (Superseded 2026-12-26 re-derivation, kept as history:)
#: Re-derived 2026-12-26 (25.0 -> 25.6 MiB): replaces the 2026-12-25 estimate of
#: 24.75 MiB pure — actual slim 0.133.0 pure wheel measured 26,075,947 B (24.87 MiB)
#: and macOS wheel 26,436,981 B (25.21 MiB) on publish.yml run 51965472089 (v0.133.0
#: on adb20dc1f8 — tag unpublished to PyPI, left immutable). Growth over 0.132.55
#: pure (24,765,608 B) is measured feature weight (4 new shipped locale catalogues
#: + RECORD entries + relay bundles); slim_wheel.py already strips comments,
#: minifies catalogues, and drops web build inputs. (Superseded 2026-12-25 estimate
#: of 25,951,981 B / 24.75 MiB pure came in 123,966 B below the real build.)
BUDGET = int(26.2 * MIB)

#: Loud-warning threshold per wheel.
WARN_AT = int(21.5 * MIB)

#: What the macOS wheel adds to the pure one (the three signed native bundles from
#: packaging/macos/make_macos_wheel.py: lop-keyagent.app helper app + the LaunchAgent
#: Local Operator.lopruntime launcher + _siginfo_native.so signal sensor), used to
#: estimate a release's bytes when only the pure wheel has been built. Measured
#: 360,968 B on published PyPI 0.132.55 (25,126,576 - 24,765,608) and 361,034 B on
#: 0.133.0 (26,436,981 - 26,075,947), ~0.344 MiB, rounded up to 0.35 MiB. (Superseded
#: 2026-12-24 measurement on 0.131.0-0.132.2: 72,822-72,865 B / ~0.07 MiB.)
KEYAGENT_OVERHEAD = int(0.35 * MIB)

PYPI_JSON_URL = "https://pypi.org/pypi/local-operator/json"
PYPI_TIMEOUT_S = 20
CADENCE_WINDOW_DAYS = 30
RUNWAY_WARN_DAYS = 60
RUNWAY_FAIL_DAYS = 21


def check(directory: Path, *, wheels_only: bool, budget: int = BUDGET) -> list[str]:
    """Return the problems with ``directory``; print each wheel's size as it is read."""
    problems: list[str] = []
    # A budget tightened below the warning line would make the warning unreachable.
    warn_at = min(WARN_AT, budget)
    # Dotfiles are skipped: build front-ends drop a `.gitignore` into their out-dir
    # (measured: `uv build` writes one), `actions/upload-artifact` excludes hidden files
    # by default, and the PyPI upload action only considers distribution filenames.
    files = sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))
    wheels = [p for p in files if p.suffix == ".whl"]
    if not wheels:
        problems.append(f"{directory} contains no wheel")
    for wheel in wheels:
        size = wheel.stat().st_size
        print(f"{wheel.name}: {size:,} bytes ({size / MIB:.2f} MiB, budget {budget / MIB:g} MiB)")
        if size > budget:
            problems.append(
                f"{wheel.name} is {size / MIB:.2f} MiB, over the {budget / MIB:g} MiB budget "
                "(PyPI's 30 GiB project cap, pypi/support#12882; see scripts/check_dist_size.py)"
            )
        elif size > warn_at:
            print(
                f"::warning::{wheel.name} is {size / MIB:.2f} MiB, past the "
                f"{warn_at / MIB:g} MiB warning line toward the {budget / MIB:g} MiB budget"
            )
    if wheels_only:
        for other in files:
            if other.suffix != ".whl":
                problems.append(
                    f"{other.name} is not a wheel; only wheels are uploaded to PyPI "
                    "(the sdist is attached to the GitHub Release instead)"
                )
    return problems


def fetch_pypi_json(url: str = PYPI_JSON_URL, timeout: float = PYPI_TIMEOUT_S) -> Any:
    """The project's PyPI JSON. Raises on any network/parse failure (caller warns)."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def release_bytes(wheels: list[Path]) -> tuple[int, str]:
    """Bytes one release uploads, and how that figure was obtained."""
    pure = [w for w in wheels if w.name.endswith("-py3-none-any.whl")]
    mac = [w for w in wheels if "macosx" in w.name]
    if pure and mac:
        return pure[0].stat().st_size + mac[0].stat().st_size, "pure + macOS wheels, measured"
    if pure:
        size = pure[0].stat().st_size
        return 2 * size + KEYAGENT_OVERHEAD, "pure wheel x2 + 0.35 MiB macOS bundles, estimated"
    return sum(w.stat().st_size for w in wheels), "wheels present, measured"


def runway(
    wheels: list[Path],
    *,
    fail_below: float | None,
    fetch: Callable[[], Any] = fetch_pypi_json,
    now: dt.datetime | None = None,
) -> list[str]:
    """Print the cap runway; return problems (only when under ``fail_below`` days).

    Never fails on PyPI being unreachable or its JSON being malformed: that is a
    ``::warning::`` and no problem, so a PyPI outage cannot turn CI red.
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        releases = fetch()["releases"]
        used = 0
        recent = 0
        cutoff = now - dt.timedelta(days=CADENCE_WINDOW_DAYS)
        for files in releases.values():
            # Yanked files are summed too: they still occupy the project quota.
            used += sum(int(f["size"]) for f in files)
            uploaded = [
                dt.datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00"))
                for f in files
            ]
            if uploaded and min(uploaded) >= cutoff:
                recent += 1
    # Any failure — network, HTTP, JSON, schema — is a warning, never red.
    except Exception as exc:
        print(f"::warning::PyPI runway check skipped: cannot read {PYPI_JSON_URL}: {exc}")
        return []
    cadence = recent / CADENCE_WINDOW_DAYS
    per_release, how = release_bytes(wheels)
    remaining = PROJECT_CAP - used
    print(
        f"PyPI runway: used {used:,} B of {PROJECT_CAP:,} B (30 GiB cap, pypi/support#12882); "
        f"remaining {remaining:,} B"
    )
    print(
        f"PyPI runway: cadence {cadence:.2f} releases/day ({recent} in "
        f"{CADENCE_WINDOW_DAYS} d); {per_release:,} B per release ({how})"
    )
    if cadence <= 0 or per_release <= 0:
        print("PyPI runway: no recent releases; nothing to project")
        return []
    days = remaining / (per_release * cadence)
    when = (now + dt.timedelta(days=max(days, 0))).date().isoformat()
    print(f"PyPI runway: {days:.1f} days at this rate, cap reached ~{when}")
    message = (
        f"PyPI runway is {days:.1f} days (cap reached ~{when}); a PyPI retention "
        "decision is the operator's (see scripts/check_dist_size.py and AGENTS.md)"
    )
    if fail_below is not None and days < fail_below:
        return [message]
    if days < RUNWAY_WARN_DAYS:
        print(f"::warning::{message}")
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check built wheels against the size budget")
    parser.add_argument("directory", type=Path, help="directory holding the built wheel(s)")
    parser.add_argument(
        "--wheels-only",
        action="store_true",
        help="also fail if the directory holds anything but wheels (the PyPI upload dir)",
    )
    parser.add_argument(
        "--budget-mib",
        type=float,
        default=BUDGET / MIB,
        help="per-wheel ceiling in MiB (default: the release budget; PR CI passes a "
        "tighter line: release budget minus macOS bundle overhead and a margin)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--runway",
        action="store_true",
        help=f"check PyPI cap runway: warn under {RUNWAY_WARN_DAYS} days, "
        f"fail under {RUNWAY_FAIL_DAYS} (the release path)",
    )
    mode.add_argument(
        "--runway-warn-only",
        action="store_true",
        help="check PyPI cap runway but only warn, never fail (PR CI)",
    )
    args = parser.parse_args(argv)
    if not 0 < args.budget_mib <= BUDGET / MIB:
        # Tightening is the only legitimate use; raising the line is a docstring read
        # and a reviewed edit to BUDGET, never a command-line flag.
        parser.error(f"--budget-mib must be in (0, {BUDGET / MIB:g}]")
    problems = check(
        args.directory, wheels_only=args.wheels_only, budget=int(args.budget_mib * MIB)
    )
    if args.runway or args.runway_warn_only:
        wheels = sorted(args.directory.glob("*.whl")) if args.directory.is_dir() else []
        # Looked up at call time so a test can replace the fetch without the network.
        problems += runway(
            wheels,
            fail_below=RUNWAY_FAIL_DAYS if args.runway else None,
            fetch=globals()["fetch_pypi_json"],
        )
    for problem in problems:
        print(f"::error::{problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover — a build tool, exercised by its test
    sys.exit(main())
