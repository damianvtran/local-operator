/* Darwin only. This code can interrupt CPython *inside* drop_gil, while the
 * interrupted thread holds the mutex needed to acquire the GIL. No Python,
 * libffi trampoline, allocation, logging, or locking on the signal stack.
 * Chain directly to CPython's existing C handler: it sets the pending flag
 * and writes the wakeup fd. A second kill would race other deliveries and
 * could interrupt a different thread. Nothing here decides whether to stop.
 */
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>

_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && ATOMIC_POINTER_LOCK_FREE == 2,
               "signal capture requires always-lock-free atomics");

typedef void (*handler_t)(int);
enum { EMPTY, WRITING, READY, SPENT };

/* An action can still be executing when disarm returns. Never free its target
 * or depend on the lifetime of a Python object. The runtime arms once, after
 * installing its plain handler. Tests can disarm and re-arm between deliveries. */
static struct slot {
    _Atomic(handler_t) next;
    atomic_int state, pid, code;
    atomic_uint uid;
} slots[NSIG];

int lop_siginfo_prepare(int number, handler_t next) {
    if (number <= 0 || number >= NSIG || next == SIG_DFL || next == SIG_IGN || next == SIG_ERR)
        return 0;
    struct slot *s = &slots[number];
    atomic_store(&s->next, next);
    atomic_store(&s->state, EMPTY);
    return 1;
}

void lop_siginfo_capture(int number, siginfo_t *info, void *context) {
    (void)context;
    struct slot *s = &slots[number];
    handler_t next = atomic_load(&s->next);
    int expected = EMPTY;
    if (atomic_compare_exchange_strong(&s->state, &expected, WRITING)) {
        if (info && info->si_signo == number) {
            atomic_store(&s->pid, info->si_pid);
            atomic_store(&s->uid, info->si_uid);
            atomic_store(&s->code, info->si_code);
            atomic_store(&s->state, READY);
        } else {
            atomic_store(&s->state, SPENT);
        }
    }
    next(number);
}

/* The consumer runs off the signal stack. A second receipt must never borrow
 * the first sender, even if two readers race to claim it. */
size_t lop_siginfo_size(void) { return sizeof(siginfo_t); }

int lop_siginfo_take(int number, siginfo_t *out) {
    if (number <= 0 || number >= NSIG || !out) return 0;
    struct slot *s = &slots[number];
    int expected = READY;
    if (!atomic_compare_exchange_strong(&s->state, &expected, SPENT)) return 0;
    out->si_signo = number;
    out->si_pid = atomic_load(&s->pid);
    out->si_uid = atomic_load(&s->uid);
    out->si_code = atomic_load(&s->code);
    return 1;
}
