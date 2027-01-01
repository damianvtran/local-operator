"""Best-effort scheduling for the macOS serve loop, not the agents it hosts."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from typing import Any

#: The ``-c`` program the desktop app launches its managed backend with
#: (``SERVE_ENTRYPOINT`` in the app's ``src/main/backend/owned-serve-launch.ts``).
_DESKTOP_SERVE_PROGRAM = "from local_operator.cli import main"

# <sys/qos.h> and <mach/task_policy.h>. TASK_CATEGORY_POLICY carries one integer.
_USER_INITIATED = 0x19
_USER_INTERACTIVE = 0x21
_CATEGORY_POLICY = 1
_UNSPECIFIED = 0
_DEFAULT_APPLICATION = 7

#: Set to ``True`` ONLY when :func:`prioritize_serve_loop` succeeds in a
#: dedicated CLI/desktop ``lop serve`` process. Keeps tests and in-process CLI
#: callers from ever mutating thread QoS.
_SERVE_QOS_ACTIVE: bool = False
_WORKER_QOS_LOCK = threading.Lock()
_WORKER_SET_QOS: Any = None
_WORKER_SET_QOS_CHECKED: bool = False
_THREAD_BOOTSTRAP_LOCK = threading.Lock()
_THREAD_BOOTSTRAP_ORIG: Any = None
_THREAD_BOOTSTRAP_WRAPPER: Any = None


def _install_thread_bootstrap_hook() -> bool:
    """Install a one-time, idempotent wrapper on ``threading.Thread._bootstrap_inner``.

    Ensures EVERY Python thread spawned inside a ``lop serve`` process —
    including third-party pools (``anyio.WorkerThread``), child reapers, and
    ad-hoc daemon threads — promotes to ``QOS_CLASS_USER_INITIATED`` on startup,
    eliminating macOS XNU GIL priority inversion structurally rather than only
    at manually wired pool initializers.
    """
    global _THREAD_BOOTSTRAP_ORIG, _THREAD_BOOTSTRAP_WRAPPER
    with _THREAD_BOOTSTRAP_LOCK:
        if _THREAD_BOOTSTRAP_WRAPPER is not None:
            return True
        if not hasattr(threading.Thread, "_bootstrap_inner"):
            return False
        orig = getattr(threading.Thread, "_bootstrap_inner")

        def _qos_bootstrap_inner(self: threading.Thread) -> Any:
            try:
                prioritize_worker_thread()
            except Exception:  # noqa: BLE001 — never crash thread startup
                pass
            return orig(self)

        _THREAD_BOOTSTRAP_ORIG = orig
        _THREAD_BOOTSTRAP_WRAPPER = _qos_bootstrap_inner
        setattr(threading.Thread, "_bootstrap_inner", _qos_bootstrap_inner)
        return True


def _uninstall_thread_bootstrap_hook() -> bool:
    """Restore ``threading.Thread._bootstrap_inner`` (for tests and clean teardown)."""
    global _THREAD_BOOTSTRAP_ORIG, _THREAD_BOOTSTRAP_WRAPPER
    with _THREAD_BOOTSTRAP_LOCK:
        if _THREAD_BOOTSTRAP_WRAPPER is None:
            return False
        if getattr(threading.Thread, "_bootstrap_inner", None) is _THREAD_BOOTSTRAP_WRAPPER:
            setattr(threading.Thread, "_bootstrap_inner", _THREAD_BOOTSTRAP_ORIG)
        _THREAD_BOOTSTRAP_ORIG = None
        _THREAD_BOOTSTRAP_WRAPPER = None
        return True


def _get_worker_set_qos() -> Any:
    """Resolve and cache ``pthread_set_qos_class_self_np`` once per process."""
    global _WORKER_SET_QOS, _WORKER_SET_QOS_CHECKED
    if _WORKER_SET_QOS_CHECKED:
        return _WORKER_SET_QOS
    with _WORKER_QOS_LOCK:
        if _WORKER_SET_QOS_CHECKED:
            return _WORKER_SET_QOS
        try:
            lib = ctypes.CDLL(None)
            fn = lib.pthread_set_qos_class_self_np
            fn.argtypes = [ctypes.c_uint, ctypes.c_int]
            fn.restype = ctypes.c_int
            _WORKER_SET_QOS = fn
        except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
            _WORKER_SET_QOS = None
        _WORKER_SET_QOS_CHECKED = True
        return _WORKER_SET_QOS


def _relaunchable_argv() -> list[str] | None:
    """Stdlib-only ownership predicate shared with ``server.desktop``.

    Matches a dedicated CLI/module launch (``procname.is_own_launch()``) or
    the desktop app's ``-c`` serve entry point without importing FastAPI,
    Starlette, or Pydantic before macOS QoS elevation runs.
    """
    if os.name != "posix":
        return None
    argv = list(getattr(sys, "orig_argv", []) or [])
    if len(argv) < 2 or not sys.executable:
        return None
    from local_operator import procname

    if procname.is_own_launch():
        return argv
    for index, item in enumerate(argv[1:-1], start=1):
        if item == "-c":
            return argv if _DESKTOP_SERVE_PROGRAM in argv[index + 1] else None
    return None


def prioritize_serve_loop() -> bool:
    """Request user-initiated QoS only in a dedicated CLI or desktop serve process."""
    global _SERVE_QOS_ACTIVE
    if sys.platform != "darwin" or threading.current_thread() is not threading.main_thread():
        return False

    # Avoid importing ``local_operator.server.desktop`` (which pulls in FastAPI,
    # Starlette, and Pydantic) before elevating QoS. If ``desktop`` is already
    # loaded — e.g. in tests monkeypatching ``desktop._relaunchable_argv`` —
    # consult it so existing seams keep working unchanged.
    desktop_mod = sys.modules.get("local_operator.server.desktop")
    relaunchable = (
        desktop_mod._relaunchable_argv
        if desktop_mod is not None and callable(getattr(desktop_mod, "_relaunchable_argv", None))
        else _relaunchable_argv
    )
    # The same ownership boundary as re-exec: includes the desktop's ``-c``
    # entry point, excludes callers that merely invoke cli.main() in-process.
    if relaunchable() is None:
        return False
    try:
        lib = ctypes.CDLL(None)
        # Borrow our existing send right. No mach_thread_self() port to release.
        task = ctypes.c_uint.in_dll(lib, "mach_task_self_")
        applied = _apply_policy(lib, task)
        if applied:
            _SERVE_QOS_ACTIVE = True
            _install_thread_bootstrap_hook()
        return applied
    except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
        logging.getLogger(__name__).debug("serve scheduling unavailable", exc_info=True)
        return False


def prioritize_worker_thread() -> bool:
    """Promote a GIL-sharing ``lop serve`` worker or daemon thread to user-initiated QoS.

    Eliminates macOS XNU GIL priority inversion between ``MainThread`` (PRI 37,
    ``QOS_CLASS_USER_INITIATED``) and background/daemon threads inside
    ``lop serve`` (otherwise PRI 29-31, preempted behind competing ``PRI 31``
    batch workloads while holding CPython's GIL — CPython's ``take_gil`` uses
    ``pthread_cond_wait``, which has no priority inheritance on macOS).

    Strict boundary: no-op unless ``sys.platform == "darwin"`` and
    :func:`prioritize_serve_loop` already succeeded in this process
    (:data:`_SERVE_QOS_ACTIVE`), so tests and in-process CLI callers never
    mutate QoS. Never touches task category policy and never raises.
    """
    if sys.platform != "darwin" or not _SERVE_QOS_ACTIVE:
        return False
    try:
        set_qos = _get_worker_set_qos()
        if set_qos is None:
            return False
        return bool(set_qos(_USER_INITIATED, 0) == 0)
    except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
        logging.getLogger(__name__).debug("worker thread QoS unavailable", exc_info=True)
        return False


def _apply_policy(lib: ctypes.CDLL, task: ctypes.c_uint) -> bool:
    # Resolve all symbols before changing either policy. pthread_t is a pointer,
    # not ctypes' default int; the task port and message count are 32-bit names.
    uint, integer = ctypes.c_uint, ctypes.c_int
    uint_p, int_p = ctypes.POINTER(uint), ctypes.POINTER(integer)
    lib.pthread_self.argtypes = []
    lib.pthread_self.restype = ctypes.c_void_p
    lib.pthread_get_qos_class_np.argtypes = [ctypes.c_void_p, uint_p, int_p]
    lib.pthread_get_qos_class_np.restype = integer
    lib.pthread_set_qos_class_self_np.argtypes = [uint, integer]
    lib.pthread_set_qos_class_self_np.restype = integer
    lib.task_policy_get.argtypes = [uint, uint, int_p, uint_p, int_p]
    lib.task_policy_get.restype = integer
    lib.task_policy_set.argtypes = [uint, uint, int_p, uint]
    lib.task_policy_set.restype = integer

    def role() -> int | None:
        current, count, default = integer(), uint(1), integer()
        if lib.task_policy_get(
            task,
            _CATEGORY_POLICY,
            ctypes.byref(current),
            ctypes.byref(count),
            ctypes.byref(default),
        ):
            return None
        return current.value if count.value == 1 and not default.value else None

    def request() -> tuple[int, int] | None:
        qos, relative = uint(), integer()
        if lib.pthread_get_qos_class_np(
            lib.pthread_self(), ctypes.byref(qos), ctypes.byref(relative)
        ):
            return None
        return qos.value, relative.value

    # Leave explicit roles, lower QoS requests and relative demotions alone.
    # Never touch a QoS clamp. On exec the role survives but the initial thread
    # can be back at user-interactive, so renew the request even on role 7.
    if role() not in (_UNSPECIFIED, _DEFAULT_APPLICATION):
        return False
    target = (_USER_INITIATED, 0)
    if request() not in ((0, 0), target, (_USER_INTERACTIVE, 0)):
        return False
    if lib.pthread_set_qos_class_self_np(*target) or request() != target:
        return False

    # XNU osfmk/kern/task_policy.c caps an unclassified app at legacy priority
    # even after a successful pthread request. Only lift that ceiling AFTER the
    # loop is no longer asking for interactive; never claim foreground status.
    current = role()
    if current == _UNSPECIFIED:
        if lib.task_policy_set(
            task, _CATEGORY_POLICY, ctypes.byref(integer(_DEFAULT_APPLICATION)), 1
        ):
            return False
        current = role()
    return current == _DEFAULT_APPLICATION
