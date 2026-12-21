"""Best-effort scheduling for the macOS serve loop, not the agents it hosts."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading

# <sys/qos.h> and <mach/task_policy.h>. TASK_CATEGORY_POLICY carries one integer.
_USER_INITIATED = 0x19
_USER_INTERACTIVE = 0x21
_CATEGORY_POLICY = 1
_UNSPECIFIED = 0
_DEFAULT_APPLICATION = 7


def prioritize_serve_loop() -> bool:
    """Request user-initiated QoS only in a dedicated CLI or desktop serve process."""
    if sys.platform != "darwin" or threading.current_thread() is not threading.main_thread():
        return False

    from local_operator.server import desktop

    # The same ownership boundary as re-exec: includes the desktop's ``-c``
    # entry point, excludes callers that merely invoke cli.main() in-process.
    if desktop._relaunchable_argv() is None:
        return False
    try:
        lib = ctypes.CDLL(None)
        # Borrow our existing send right. No mach_thread_self() port to release.
        task = ctypes.c_uint.in_dll(lib, "mach_task_self_")
        return _apply_policy(lib, task)
    except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
        logging.getLogger(__name__).debug("serve scheduling unavailable", exc_info=True)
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
