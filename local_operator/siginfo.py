"""WHO sent this termination signal — the one fact a signal's TARGET has never
been able to record.

WHY THIS MODULE EXISTS. On 2026-10-30 at 21:57:52 -0400 twelve background exec
workers, at least five session runtimes and two ``lop serve`` daemons all took a
SIGTERM inside 1.33 s (``~/.local-operator/logs/exec-jobs.jsonl``, jobs
ecf65e7945f9, 4ccb31a83f15, c3a13a730695 and nine more). Every one of those
arrival rows says the same thing:

    "sender": {"state": "unavailable", "reason": "no-siginfo",
               "could_be": "same-uid-or-root"}

and there is no ``logs/stop-sweeps.jsonl``, so the stop ladder never ran and
nobody staged a marker. The fleet was killed by somebody, and the product could
not name them — which makes every recurrence unfalsifiable: the same receipt
would be written whether the sender was the desktop app being force-quit, a
terminal, or a stray ``killall``.

WHY IT WAS NOT NAMEABLE. The handler CPython installs for a Python-level signal
handler is a plain ``sa_handler`` (``void (*)(int)``, no ``SA_SIGINFO``), so the
kernel's ``siginfo_t`` — which carries the sender's pid and uid — is discarded
in the C layer before any Python code runs. ``asyncio``'s
``loop.add_signal_handler`` sits on top of exactly that (``signal.signal`` plus a
wakeup fd), so the runtime's own SIGTERM path inherits the gap. The portable
alternatives are absent where it matters: on this host (macOS 27.0.1, CPython
3.12.13) ``signal.sigwaitinfo`` and ``signal.sigtimedwait`` do not exist, and
``sigwait`` returns only the signal number. ``SA_SIGINFO`` is the only
interface that carries a sender, so this module installs one — over the
handler that already owns the signal, without taking the signal away from it.

WHAT IT DOES. :func:`arm` installs a native SA_SIGINFO wrapper **after**
the product registers its ordinary handler. The first delivery publishes the
sender in lock-free storage. Every delivery calls the saved plain C handler
on the interrupted thread, with the original mask and restart semantics. No
signal is sent back to the process. CPython sets its pending flag and writes
its wakeup fd as usual; only later does :func:`take` claim the facts, once.

WHY NATIVE EVEN FOR ONE DELIVERY. A ctypes callback runs PyGILState_Ensure
before the first Python instruction. On 2026-12-16 a SIGTERM interrupted a
runtime in drop_gil while it held the GIL mutex. The callback waited on the
very same mutex for over ten hours, freezing even the watchdog. Neither a
smaller Python callback nor a timeout can fix that. The handler in
``packaging/macos/siginfo.c`` has no Python dependency; ctypes only loads it
and makes calls from ordinary Python code. With no usable native library we
leave the platform action untouched and report no sender.

WHAT IT CAN STILL NOT SAY, and must not pretend to:

* **SIGKILL, a crash, a power loss**: no handler runs, so nothing here can be
  called. Those stay on the acting party's stop marker or on no evidence at all.
* **A kernel-originated signal** carries ``si_pid == 0`` (measured: a
  ``setitimer`` SIGALRM delivers ``si_pid 0, si_uid 0, si_code 0``). A pid of 0
  means "the kernel", NOT "process zero", and :func:`take` reports it that
  way; the receipt renders such a delivery as unattributed rather than printing
  "pid 0".
* **Which thread** was chosen by the kernel, on a delivery that is already over
  by the time it is read. Not recorded, not claimed.

PLATFORM SUPPORT IS SPLIT ON PURPOSE. ``siginfo_t``'s sender fields sit after
three ints on both Darwin and Linux, but the offsets differ: Darwin has no
padding (``si_pid`` at word 3), while Linux's ``asm-generic`` layout — used by
x86_64 and aarch64 — puts a pad word there (``si_pid`` at word 4). Both layouts
are written down in :data:`_LAYOUTS` and pinned by unit tests, but only
``darwin`` is ARMED, because that is the only layout this change could execute
against a real kernel: a wrong offset would print a confidently false pid into an
incident report, which is worse than today's "unavailable". Armed stays a
frozenset for that reason — adding Linux is a small, tested change, not a
rewrite.

The shared library is built at install or release time, never at boot.
Every public function degrades to ``None``/``False`` on failure.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import sys
import threading
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Darwin sys/signal.h. Only wrap an ordinary persistent one-argument action.
SA_RESETHAND = 0x0004
SA_NODEFER = 0x0010
SA_SIGINFO = 0x0040


#: ``signal.SIG_DFL``/``signal.SIG_IGN`` as ``sigaction`` carries them, kept
#: PRIVATE: a public ``siginfo.SIG_DFL`` would invite callers to reach for this
#: module where the stdlib constant is the right one. These two are the actions no
#: receipt can be written under (see :func:`arm`).
_SIG_DFL = 0
_SIG_IGN = 1

#: Word indices into the ``siginfo_t`` a ``SA_SIGINFO`` handler is given.
#:
#: ``{"signo": 0, "errno": 1, "code": 2}`` is shared. The sender pair is not:
#: Darwin's ``struct __siginfo`` (``sys/signal.h``) declares ``si_pid``/``si_uid``
#: immediately after ``si_code`` (words 3 and 4), while Linux's ``asm-generic``
#: layout — what x86_64 and aarch64 use — inserts ``int __pad0`` to 16-byte align
#: the ``_sifields`` union, so the same pair is words 4 and 5. Reading the wrong
#: pair yields a plausible-looking wrong uid, which is why the platform is a
#: lookup rather than an assumption.
_LAYOUTS: dict[str, dict[str, int]] = {
    # measured on this host: a child's ``kill(2)`` gave si_pid == child pid and
    # si_uid == 501, i.e. the documented offsets are the ones the kernel fills.
    "darwin": {"signo": 0, "errno": 1, "code": 2, "pid": 3, "uid": 4},
    # from the asm-generic layout; NOT executed by this change (see the module
    # docstring on why only Darwin is armed).
    "linux": {"signo": 0, "errno": 1, "code": 2, "pid": 4, "uid": 5},
}

#: The platforms this module will actually arm. See the module docstring: an
#: unexecuted layout must degrade to "unavailable", not to a guessed pid.
_ARMED_PLATFORMS = frozenset({"darwin"})


class _SigActionDarwin(ctypes.Structure):
    """Darwin's ``struct sigaction``: handler union, ``sigset_t`` (a uint32), flags.

    Layout from ``sys/signal.h``; 16 bytes. Getting this wrong would install a
    handler with a corrupted mask/flags, so the fields are spelled out rather
    than approximated with an opaque buffer.
    """

    _fields_ = [
        ("handler", ctypes.c_void_p),
        ("mask", ctypes.c_uint32),
        ("flags", ctypes.c_int),
    ]


#: Per-platform ``sigaction`` structures. A platform missing here cannot be
#: armed — :func:`arm` returns ``False`` and the receipt says "unavailable".
_STRUCTS: dict[str, type[ctypes.Structure]] = {"darwin": _SigActionDarwin}

# Serialise configuration only. The signal frame never enters Python and
# retains no references to this dictionary, even across disarm or teardown.
_LOCK = threading.RLock()
_SAVED: dict[int, Any] = {}


@lru_cache(maxsize=1)
def _native() -> ctypes.CDLL | None:
    """Load only the packaged library, never a system or working-directory name.

    Darwin source builds use setuptools' extension suffix. The universal2
    release uses plain .so because the sensor does not link a Python ABI.
    """
    directory = Path(__file__).resolve().parent
    for suffix in EXTENSION_SUFFIXES:
        path = directory / f"_siginfo_native{suffix}"
        try:
            if not path.is_file():
                continue
            library = ctypes.CDLL(str(path))
            library.lop_siginfo_prepare.argtypes = [ctypes.c_int, ctypes.c_void_p]
            library.lop_siginfo_prepare.restype = ctypes.c_int
            library.lop_siginfo_capture.restype = None
            library.lop_siginfo_size.argtypes = []
            library.lop_siginfo_size.restype = ctypes.c_size_t
            library.lop_siginfo_take.argtypes = [ctypes.c_int, ctypes.c_void_p]
            library.lop_siginfo_take.restype = ctypes.c_int
            return library
        except (AttributeError, OSError):
            logger.debug("siginfo: native sensor unavailable", exc_info=True)
    return None


#: ``libc``, resolved once. ``None`` means "no ctypes/libc on this host", which
#: every caller treats as "cannot capture".
_LIBC: Any | None = None
_LIBC_TRIED = False


def _libc() -> Any | None:
    """``libc``, with ``sigaction``'s return type declared, or ``None``. Never raises.

    ``find_library("c")`` is the portable spelling; ``CDLL(None)`` (the running
    program's own symbols, which on Darwin re-export libSystem) is the fallback
    for a host where that lookup fails. Resolved ONCE: a boot path may arm
    several signals, and a failing lookup must not be retried on a signal path.

    ONLY ``restype`` IS DECLARED, deliberately. ``sigaction``'s arguments are
    pointers to a PLATFORM-SPECIFIC ``struct sigaction``, so declaring
    ``argtypes`` for one layout makes another platform's call fail at the ctypes
    boundary (``expected LP_c_void_p instance``) — an instrument that reports
    "cannot capture" on every platform but the one its author tested. Leaving the
    pointer arguments undeclared passes ``byref`` of the layout this platform
    chose, which is what :data:`_STRUCTS` exists for.
    """
    global _LIBC, _LIBC_TRIED
    if _LIBC_TRIED:
        return _LIBC
    _LIBC_TRIED = True
    try:
        name = ctypes.util.find_library("c")
        lib = ctypes.CDLL(name, use_errno=True) if name else ctypes.CDLL(None, use_errno=True)
        lib.sigaction.restype = ctypes.c_int
        _LIBC = lib
    except Exception:  # noqa: BLE001 — no libc means "no capture", never a boot failure
        logger.debug("siginfo: libc/sigaction unavailable; sender capture disabled", exc_info=True)
        _LIBC = None
    return _LIBC


def _struct_type() -> type[ctypes.Structure] | None:
    return _STRUCTS.get(sys.platform)


SENSOR_ENV = "LOCAL_OPERATOR_SIGINFO_SENSOR"
_OFF_VALUES = frozenset({"off", "0", "false", "no"})


def _disabled_by_env() -> bool:
    """True when ``LOCAL_OPERATOR_SIGINFO_SENSOR`` is off/0/false/no (any case).

    Evaluated at call time, before looking up either library. No setting can
    opt back into entering Python from a signal frame.
    """
    return os.environ.get(SENSOR_ENV, "").strip().lower() in _OFF_VALUES


def supported() -> bool:
    """Whether this process can capture a sender at all. Never raises.

    False on an unverified platform or when ``LOCAL_OPERATOR_SIGINFO_SENSOR`` is
    switched off (see :func:`_disabled_by_env`); the env check short-circuits
    before any libc lookup so an off sensor touches no ctypes machinery.
    """
    if _disabled_by_env():
        return False
    try:
        return (
            sys.platform in _ARMED_PLATFORMS
            and _struct_type() is not None
            and _native() is not None
            and _libc() is not None
        )
    except Exception:  # noqa: BLE001 — capture must not be a boot dependency
        logger.debug("siginfo: sender capture unavailable", exc_info=True)
        return False


def armed(sig: int) -> bool:
    """Whether a sensor was installed for ``sig`` and not disarmed."""
    try:
        return int(sig) in _SAVED
    except Exception:  # noqa: BLE001
        return False


def _read(info: int | None, expected_signo: int) -> dict[str, int] | None:
    """The sender facts in one ``siginfo_t``, or ``None`` when they are not readable.

    STRICT ON THE ONE FIELD THAT VALIDATES THE POINTER: ``si_signo`` is word 0 on
    every layout here, so a ``siginfo_t`` whose ``si_signo`` disagrees with the
    signal being delivered is not a ``siginfo_t`` — the capture is refused rather
    than reported. The rest is defensive: a ``ValueError``/``OSError`` out of
    ctypes is "no facts", never an exception on a signal path.
    """
    layout = _LAYOUTS.get(sys.platform)
    if layout is None or not info:
        return None
    try:
        words = ctypes.cast(info, ctypes.POINTER(ctypes.c_int32))
        # Bound explicitly: a truncated buffer would otherwise read whatever
        # follows it, and the sender pair is exactly the read that must not be
        # invented.
        values = {key: int(words[index]) for key, index in layout.items()}
    except Exception:  # noqa: BLE001 — a signal path never propagates
        return None
    if values["signo"] != int(expected_signo):
        return None
    return {
        "signo": values["signo"],
        "pid": values["pid"],
        "uid": values["uid"],
        "code": values["code"],
    }


def take(sig: int) -> dict[str, int] | None:
    """The sender facts for the FIRST delivery of ``sig`` — CLAIMED ONCE, then gone.

    ``pid`` is the sending PROCESS (``si_pid``) and ``uid`` its real uid
    (``si_uid``); ``code`` is ``si_code`` verbatim, recorded rather than
    interpreted because its meaning is origin-dependent (``kill(2)`` measured
    ``0`` on Darwin, where the userspace headers spell ``SI_USER`` as 0x10001,
    and a kernel timer measured ``0`` too — so the code alone cannot tell a
    sender from the kernel; the pid can, and 0 there means "the kernel").

    THE CALLER MUST READ ``pid == 0`` AS "NO SENDER", not as process zero.

    The native slot is claimed once. Reusing the first sender for a subsequent
    delivery would be worse than the receipt saying "unavailable".
    """
    try:
        number = int(sig)
        if number not in _SAVED:
            return None
        native = _native()
        if native is None:
            return None
        info = ctypes.create_string_buffer(native.lop_siginfo_size())
        if native.lop_siginfo_take(number, info):
            return _read(ctypes.addressof(info), number)
    except Exception:  # noqa: BLE001 — a diagnostic must not break signal routing
        logger.debug("siginfo: sender capture failed", exc_info=True)
    return None


def arm(sig: int) -> bool:
    """Install one-shot sender capture AFTER CPython's handler. Never raises.

    The native wrapper calls the saved one-argument action directly. It must
    not replace a three-argument handler or change reset or reentrancy rules.

    * a ``SIG_DFL``/``SIG_IGN`` action is REFUSED, so "arm after the handler" is
      enforced by the code and not only by this paragraph: a process with no
      Python-level action has nothing that could ever read a capture, and arming
      over an ignore would convert a deliberate ignore into an action;
    * a caller that later REPLACES the action (``loop.remove_signal_handler``,
      a bare ``signal.signal``) takes the sensor with it. Nothing re-arms, and
      no receipt is harmed: the receipt for a signal that process no longer
      handles has nothing to say about the sender, and says ``no-siginfo``.

    Returns ``True`` when the sensor is now in place (armed here or already),
    ``False`` where it cannot be — a caller reads ``False`` as "this receipt
    keeps its old wording", never as an error.
    """
    try:
        number = int(sig)
    except Exception:  # noqa: BLE001
        return False
    with _LOCK:
        if number in _SAVED:
            return True
        if not supported():
            return False
        try:
            lib = _libc()
            struct = _struct_type()
            native = _native()
            if lib is None or struct is None or native is None:
                return False
            saved = struct()
            if lib.sigaction(number, None, ctypes.byref(saved)) != 0:
                logger.debug("siginfo: could not read the current action for %s", number)
                return False
            current = int(saved.handler or 0)
            if current in (_SIG_DFL, _SIG_IGN) or int(saved.flags) & (
                SA_SIGINFO | SA_RESETHAND | SA_NODEFER
            ):
                return False
            # The kernel may call the wrapper before sigaction returns. Both
            # the native chain and the Python reader must already be ready.
            if not native.lop_siginfo_prepare(number, current):
                return False
            sensor = struct(
                handler=ctypes.cast(native.lop_siginfo_capture, ctypes.c_void_p).value,
                mask=int(saved.mask),
                flags=int(saved.flags) | SA_SIGINFO,
            )
            _SAVED[number] = saved
            if lib.sigaction(number, ctypes.byref(sensor), None) != 0:
                _SAVED.pop(number, None)
                return False
            return True
        except Exception:  # noqa: BLE001 — arming must never fail a boot
            logger.debug("siginfo: arming the sender sensor failed", exc_info=True)
            return False


def disarm(sig: int) -> bool:
    """Remove our wrapper, never overwrite an action installed after us."""
    try:
        number = int(sig)
        with _LOCK:
            saved = _SAVED.get(number)
            if saved is None:
                return False
            lib = _libc()
            native = _native()
            if lib is None or native is None:
                return False
            current = type(saved)()
            if lib.sigaction(number, None, ctypes.byref(current)) != 0:
                return False
            if current.handler == ctypes.cast(native.lop_siginfo_capture, ctypes.c_void_p).value:
                if lib.sigaction(number, ctypes.byref(saved), None) != 0:
                    return False
            _SAVED.pop(number, None)
            return True
    except Exception:  # noqa: BLE001
        logger.debug("siginfo: disarming failed", exc_info=True)
        return False
