/* lop-keyagent — the presence-bearing process for the operator key.

   WHY THIS BINARY EXISTS AT ALL, and why it lives inside an .app.

   A Secure Enclave key can only live in the DATA-PROTECTION keychain, and that
   keychain admits a caller only when the caller's code signature carries the
   keychain entitlement AND a provisioning profile authorizes it. A Python
   interpreter cannot be signed with that profile: the runtime is installed by
   `uv tool install` / `pip`, on many hosts and at many paths, and the profile is
   bound to a bundle identifier. So a Python process can never create, find or
   use this key on any Mac, however correct its CoreFoundation calls are.

   Measured on macOS 27.0 (26A428), arm64, with the Developer ID identity this
   project ships under, one shape per row (probe: ~/tools/lop-signing/probe):

     adhoc bare tool, no entitlement                          -> -34018
     Developer ID bare tool, no entitlement                    -> -34018
     Developer ID bare tool + keychain-access-groups           -> SIGKILL (137)
     app bundle + entitlement + embedded profile               -> PASS
     bare tool + application-identifier only                   -> -34018
     bundle + application-identifier + embedded profile        -> PASS

   Two consequences are baked into this file:

   1. THE BUNDLE IS LOAD-BEARING. TN3137 says a command-line tool needs an
      app-like bundle to embed a profile, and the measurement above agrees: a
      bare Mach-O carrying the entitlement is refused (-34018) or killed.
   2. THE PROFILE IS LOAD-BEARING, AND ITS ABSENCE IS NOT AN ERROR. Without it,
      an *entitled* bundle is SIGKILLed by the kernel — nothing this program can
      catch, print or exit with, which is why the Python side verifies the bundle
      BEFORE exec'ing it (local_operator/operator/macos/keyagent.py).

   OWNERSHIP DISCIPLINE, which the Python twin of this sequence got wrong three
   times before it was deleted in favour of this file: every dictionary is built
   with the TYPED CoreFoundation callbacks (NULL callbacks retain nothing, and a
   generation dictionary so built SIGSEGVs inside SecKeyCreateRandomKey — 6 of 6
   runs, #1547); every object this program creates is released exactly once, by
   the scope that created it; the application tag is created ONCE in main() and
   outlives every ladder iteration, so a failed rung can never hand a released
   CFDataRef to the next one. `-fsanitize=address` runs over the create/exists/
   doctor path in CI, and the repeated-call loop is what makes leaks visible.

   THE OWNERSHIP MODEL IS ASSERTED IN THIS BINARY (`selftest`), not by a sanitizer:
   measured on macOS 27.0, `clang -fsanitize=address` links a runtime dyld refuses
   to load into a signed process ("Sanitizer load violates platform policy", exit
   134), and `leaks --atExit` reports "0 leaks" for a control binary that leaks
   4 KiB on purpose. A dead instrument returns a reading, so neither is used and
   the invariant is checked with CFGetRetainCount in `cmd_selftest` instead. The
   verb set is therefore seven: create, public, exists, sign, doctor, selftest,
   purge.

   WHAT THIS PROGRAM NEVER DOES. It never exports private key material: the only
   key it reads back is the PUBLIC half (SecKeyCopyPublicKey +
   SecKeyCopyExternalRepresentation), and a Secure Enclave key cannot export its
   private half in any case. It never signs anything but the bytes it is given on
   stdin — domain separation is the caller's job, because any framing here would
   be a second definition of the wire format. Its stdout is JSON on one line and
   nothing else; every diagnostic goes to stderr.

   It is a ONE-SHOT process: no daemon, no socket, no lifecycle, no shared state,
   so any leak is bounded by a process measured in milliseconds.

   Build (see .github/workflows/publish.yml, job `keyagent-macos`):
     clang -O2 -arch arm64 -arch x86_64 -mmacosx-version-min=11 \
       -o lop-keyagent se-keyagent.c -framework Security -framework CoreFoundation \
       -framework Foundation -framework LocalAuthentication
*/

#include <CoreFoundation/CoreFoundation.h>
#include <Security/SecAccessControl.h>
#include <Security/SecItem.h>
#include <Security/SecKey.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h> /* getpid(), for the doctor probe's unique tag */

/*: The protocol version, echoed in every reply. Helper and client ship in the
   same wheel, so a mismatch means a mixed or broken install, and the honest
   answer is to refuse rather than to interpret (exit 5). */
#define PROTOCOL 1

/*: The application tag the product's operator key is stored under. The Python
   side owns the same constant (keychain.APPLICATION_TAG) and always passes it
   with --tag; this is the default, and it is also the one tag `purge` refuses,
   so no code path — including this program run by hand — can delete the
   operator's real key. */
#define DEFAULT_TAG "com.local-operator.operator.v1"

/*: The dedicated tag for the Touch ID approval WINDOW key: a Secure Enclave
    P-256 key WITHOUT UserPresence ACL so approvals inside a fixed window (<= 900 s
    per main-key Touch ID gesture) do not raise another sheet. `window-ensure` is
    hard-locked to THIS tag and `create` refuses it, so neither tag can ever be
    created with the other's access-control policy. */
#define WINDOW_TAG "com.local-operator.operator.window.v1"

/*: Keychain item display labels (`kSecAttrLabel`). Metadata ONLY: a label never
    alters `kSecAttrAccessControl`, the tag, or the Touch ID ACL on the main key. */
#define MAIN_KEY_LABEL "Local Operator"
#define WINDOW_KEY_LABEL "Local Operator Approval Window"

static const char *label_for_tag(const char *tagtext) {
    return strcmp(tagtext, WINDOW_TAG) == 0 ? WINDOW_KEY_LABEL : MAIN_KEY_LABEL;
}

/*: Exit codes. See docs/design/operator-key-agent.md §4.3. */
#define EXIT_CANCELLED 2 /* the human cancelled the presence prompt (-128)    */
#define EXIT_NO_KEY 3    /* nothing stored under the tag (-25300)              */
#define EXIT_REFUSED 4   /* entitlement / signature / profile refused          */
#define EXIT_USAGE 5     /* protocol mismatch, bad verb, bad flag               */

/*: The protection classes, strictest FIRST — the same order the Python ladder
   documents (keychain.SecureEnclaveBackend.PROTECTION_LADDER). Measured under an
   entitled process: BOTH are accepted, so the order decides which one a key is
   actually made with, and the strictest one wins. */
static const char *const LADDER[] = {
    "kSecAttrAccessibleWhenPasscodeSetThisDeviceOnly",
    "kSecAttrAccessibleWhenUnlockedThisDeviceOnly",
};
#define LADDER_LEN ((int)(sizeof(LADDER) / sizeof(LADDER[0])))

/*: The most refusals one run can report: one per ladder rung, at each of two
   sites. A fixed array keeps this file allocation-free. */
#define MAX_REFUSALS (LADDER_LEN * 2)

typedef struct {
    const char *site;       /* "access control" | "key generation" | "signature" */
    const char *protection; /* the rung that refused, or "" where there is none */
    OSStatus status;
    char detail[512]; /* the framework's own sentence, truncated if huge */
} refusal_t;

/* ---------------------------------------------------------------------------
 * JSON output
 *
 * Hand-rolled because this program's whole output is five small objects and a
 * JSON library would be a build dependency. The escaping is the part that
 * matters: framework detail text routinely contains quotes, backslashes and, on
 * some paths, newlines, and a raw quote there would produce a reply the client
 * cannot parse — a failure that reads as a broken install.
 * ------------------------------------------------------------------------- */

static void json_string(const char *text) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
        switch (*p) {
            case '"': fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (*p < 0x20) {
                    printf("\\u%04x", (unsigned)*p);
                } else {
                    putchar(*p);
                }
        }
    }
    putchar('"');
}

/*: base64url, unpadded, written straight to stdout. Both payloads this program
   returns (a 65-byte P-256 point and a DER signature) are binary, and the client
   already speaks this alphabet for the wire format. */
static void json_b64url(const unsigned char *raw, size_t len) {
    static const char *alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    putchar('"');
    for (size_t i = 0; i < len; i += 3) {
        unsigned value = (unsigned)raw[i] << 16;
        int remaining = (int)(len - i);
        if (remaining > 1) value |= (unsigned)raw[i + 1] << 8;
        if (remaining > 2) value |= (unsigned)raw[i + 2];
        putchar(alphabet[(value >> 18) & 0x3F]);
        putchar(alphabet[(value >> 12) & 0x3F]);
        if (remaining > 1) putchar(alphabet[(value >> 6) & 0x3F]);
        if (remaining > 2) putchar(alphabet[value & 0x3F]);
    }
    putchar('"');
}

static const char *describe_status(OSStatus status) {
    switch (status) {
        case errSecSuccess: return "errSecSuccess";
        case errSecParam: return "errSecParam";
        case errSecItemNotFound: return "errSecItemNotFound";
        case errSecDuplicateItem: return "errSecDuplicateItem";
        case errSecUserCanceled: return "errSecUserCanceled";
        case errSecAuthFailed: return "errSecAuthFailed";
        case errSecMissingEntitlement: return "errSecMissingEntitlement";
        default: return "other";
    }
}

/*: One refusal, recorded from a CFErrorRef or from a bare OSStatus.
 *
 *  The DETAIL is read with CFErrorCopyDescription, and the error object is
 *  released here — the caller must not touch it afterwards. The code is captured
 *  BEFORE this call for the same reason: reading a released CFErrorRef's code is
 *  the use-after-free this repository already shipped once (#1547). */
static void record_refusal(refusal_t *refusal, const char *site, const char *protection,
                           OSStatus status, CFErrorRef err) {
    refusal->site = site;
    refusal->protection = protection;
    refusal->status = status;
    refusal->detail[0] = '\0';
    if (!err) {
        snprintf(refusal->detail, sizeof refusal->detail, "%s", describe_status(status));
        return;
    }
    CFStringRef text = CFErrorCopyDescription(err);
    if (text) {
        CFStringGetCString(text, refusal->detail, (CFIndex)sizeof refusal->detail,
                           kCFStringEncodingUTF8);
        CFRelease(text);
    }
    if (refusal->detail[0] == '\0') snprintf(refusal->detail, sizeof refusal->detail, "%s",
                                             describe_status(status));
}

/*: A failure reply, as docs/design/operator-key-agent.md §4.3 specifies it.
 *
 *  `site`/`status`/`detail` are the PRIMARY refusal — the last rung's, i.e. the
 *  one that ended the attempt — because that is what the Python diagnosis table
 *  is keyed on. `refusals` carries every rung's refusal as well, so the caller can
 *  build ONE message that names each protection class beside the refusal they
 *  shared instead of guessing which class produced the code it was handed. */
static void emit_failure(const refusal_t *refusals, int count, const refusal_t *primary) {
    printf("{\"ok\":false,\"protocol\":%d,\"site\":", PROTOCOL);
    json_string(primary->site);
    printf(",\"status\":%d,\"detail\":", (int)primary->status);
    json_string(primary->detail);
    if (count > 1) {
        fputs(",\"refusals\":[", stdout);
        for (int i = 0; i < count; i++) {
            if (i) putchar(',');
            fputs("{\"site\":", stdout);
            json_string(refusals[i].site);
            fputs(",\"protection\":", stdout);
            json_string(refusals[i].protection);
            printf(",\"status\":%d,\"detail\":", (int)refusals[i].status);
            json_string(refusals[i].detail);
            putchar('}');
        }
        putchar(']');
    }
    fputs("}\n", stdout);
}

static void emit_usage_error(const char *detail) {
    printf("{\"ok\":false,\"protocol\":%d,\"site\":\"usage\",\"status\":%d,\"detail\":",
           PROTOCOL, EXIT_USAGE);
    json_string(detail);
    fputs("}\n", stdout);
}

/* ---------------------------------------------------------------------------
 * The key: find, and the public half
 * ------------------------------------------------------------------------- */

/*: Best-effort `kSecAttrLabel` update for the key stored under `tag`.
 *
 *  Metadata-only `SecItemUpdate` (never touches `kSecAttrAccessControl`, never
 *  prompts). Its OSStatus is deliberately ignored: a label cosmetic must never
 *  fail a user's create, ensure or sign operation. */
static void set_item_label(CFDataRef tag, const char *label_cstr) {
    if (!tag || !label_cstr) return;
    CFStringRef label = CFStringCreateWithCString(NULL, label_cstr, kCFStringEncodingUTF8);
    if (!label) return;
    const void *qkeys[] = {kSecClass, kSecAttrApplicationTag, kSecAttrKeyType,
                           kSecMatchLimit};
    const void *qvalues[] = {kSecClassKey, tag, kSecAttrKeyTypeECSECPrimeRandom,
                             kSecMatchLimitOne};
    CFDictionaryRef query = CFDictionaryCreate(NULL, qkeys, qvalues, 4,
                                              &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
    const void *ukeys[] = {kSecAttrLabel};
    const void *uvalues[] = {label};
    CFDictionaryRef attrs = CFDictionaryCreate(NULL, ukeys, uvalues, 1,
                                              &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
    if (query && attrs) {
        (void)SecItemUpdate(query, attrs);
    }
    if (attrs) CFRelease(attrs);
    if (query) CFRelease(query);
    CFRelease(label);
}

/*: A fresh +1 retained LAContext carrying `reason` as `localizedReason`, or NULL
 *  when LocalAuthentication is unavailable (caller then signs with no context).
 *
 *  Passed via `kSecUseAuthenticationContext` on `SecItemCopyMatching` inside
 *  `cmd_sign` ONLY (macOS 11+): the returned SecKeyRef retains this context, so
 *  `SecKeyCreateSignature` shows its `localizedReason` on the Touch ID sheet.
 *  The context's auth-reuse duration is NEVER set, so it stays at the system
 *  default of 0 — zero reuse; every main-key signature requires a fresh gesture. */
static id make_auth_context(CFStringRef reason) {
    Class cls = objc_getClass("LAContext");
    if (!cls) return NULL;
    id alloced = ((id (*)(id, SEL))objc_msgSend)((id)cls, sel_registerName("alloc"));
    if (!alloced) return NULL;
    id ctx = ((id (*)(id, SEL))objc_msgSend)(alloced, sel_registerName("init"));
    if (!ctx) {
        ((void (*)(id, SEL))objc_msgSend)(alloced, sel_registerName("release"));
        return NULL;
    }
    if (reason) {
        ((void (*)(id, SEL, id))objc_msgSend)(
            ctx, sel_registerName("setLocalizedReason:"), (id)(void *)reason);
    }
    return ctx;
}

/*: The key stored under `tag`, or NULL with `*status` set.
 *
 *  The returned SecKeyRef is +1 (SecItemCopyMatching follows the CF ownership
 *  rule), so the caller releases it. The query deliberately does NOT set
 *  kSecUseDataProtectionKeychain: measured on this host through the entitled
 *  path, the round trip is identical with and without it (both the create this
 *  file does and this find), so carrying it would be an unvalidated attribute.
 *  What puts a Secure Enclave key in the data-protection keychain is
 *  kSecAttrTokenIDSecureEnclave, not this attribute.
 *
 *  `auth_context` (borrowed, not retained by this query) is added ONLY when
 *  non-NULL (`cmd_sign` with `--reason`); every other caller passes NULL and
 *  gets the exact original 5-key lookup unchanged. */
static SecKeyRef find_key(CFDataRef tag, CFTypeRef auth_context, OSStatus *status) {
    const void *keys[] = {kSecClass, kSecAttrApplicationTag, kSecAttrKeyType,
                          kSecReturnRef, kSecMatchLimit, kSecUseAuthenticationContext};
    const void *values[] = {kSecClassKey, tag, kSecAttrKeyTypeECSECPrimeRandom,
                            kCFBooleanTrue, kSecMatchLimitOne, auth_context};
    CFIndex count = auth_context != NULL ? 6 : 5;
    CFDictionaryRef query = CFDictionaryCreate(NULL, keys, values, count,
                                              &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
    CFTypeRef found = NULL;
    *status = SecItemCopyMatching(query, &found);
    CFRelease(query);
    if (*status == errSecSuccess && found) return (SecKeyRef)found;
    if (found) CFRelease(found);
    return NULL;
}

/*: The 65-byte uncompressed P-256 point of `key`'s public half, or NULL.
 *
 *  PUBLIC half only, by construction: SecKeyCopyPublicKey then
 *  SecKeyCopyExternalRepresentation. The returned CFDataRef is +1. */
static CFDataRef public_point(SecKeyRef key) {
    SecKeyRef public_key = SecKeyCopyPublicKey(key);
    if (!public_key) return NULL;
    CFErrorRef err = NULL;
    CFDataRef raw = SecKeyCopyExternalRepresentation(public_key, &err);
    if (err) CFRelease(err); /* released here, and never read afterwards */
    CFRelease(public_key);
    return raw;
}

/*: THE ACCESS-CONTROL FLAG PAIR, defined once for this whole file.
 *
 *  Apple's own symbols, never a shift literal: an earlier revision of the Python
 *  twin of this sequence shipped ``1<<0 | 1<<2``, which
 *  ``SecAccessControlCreateWithFlags`` refuses with errSecParam for every
 *  protection class, so key generation was never reached (#1547). The
 *  header-asserting unit test pins these two values against
 *  ``Security.framework/Headers/SecAccessControl.h``, and pins the fact that this
 *  file names the SYMBOLS rather than numbers. */
#define ACCESS_FLAGS (kSecAccessControlPrivateKeyUsage | kSecAccessControlUserPresence)

/*: Access flags for the WINDOW key ONLY: PrivateKeyUsage WITHOUT UserPresence.
    Symbolic SDK symbols, never shift literals, and never combined with
    UserPresence — a window key that carried UserPresence would prompt on every
    warm signature and defeat the window's purpose. */
#define WINDOW_ACCESS_FLAGS kSecAccessControlPrivateKeyUsage

/*: The access-control object for one ladder rung, or NULL with ``*err`` set.
 *
 *  Returns +1 (CF naming convention for a Create). The caller releases it, and
 *  releases ``*err`` if the call failed. */
static SecAccessControlRef make_access_control(int rung, CFErrorRef *err) {
    return SecAccessControlCreateWithFlags(
        NULL, /* kCFAllocatorDefault */
        (rung == 0) ? kSecAttrAccessibleWhenPasscodeSetThisDeviceOnly
                    : kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
        ACCESS_FLAGS, err);
}

/*: ``kSecPrivateKeyAttrs``: permanent, held under ``tag``, access-controlled by
 *  ``access``. Returns +1. */
static CFMutableDictionaryRef make_private_attrs(CFDataRef tag, SecAccessControlRef access) {
    CFMutableDictionaryRef attrs = CFDictionaryCreateMutable(
        NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(attrs, kSecAttrIsPermanent, kCFBooleanTrue);
    CFDictionarySetValue(attrs, kSecAttrApplicationTag, tag);
    CFDictionarySetValue(attrs, kSecAttrAccessControl, access);
    return attrs;
}

/*: The generation dictionary: EC P-256, on the Secure Enclave token, with
 *  ``private_attrs``. Returns +1. ``bits`` is consumed but not owned. */
static CFMutableDictionaryRef make_generation_dict(CFMutableDictionaryRef private_attrs,
                                                  CFNumberRef bits) {
    CFMutableDictionaryRef attrs = CFDictionaryCreateMutable(
        NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionarySetValue(attrs, kSecAttrKeyType, kSecAttrKeyTypeECSECPrimeRandom);
    CFDictionarySetValue(attrs, kSecAttrKeySizeInBits, bits);
    CFDictionarySetValue(attrs, kSecAttrTokenID, kSecAttrTokenIDSecureEnclave);
    CFDictionarySetValue(attrs, kSecPrivateKeyAttrs, private_attrs);
    return attrs;
}

/*: ``kSecAttrKeySizeInBits`` as a CFNumberRef. Returns +1. */
static CFNumberRef make_size_number(void) {
    int bits = 256;
    return CFNumberCreate(NULL, kCFNumberSInt32Type, &bits);
}

/* ---------------------------------------------------------------------------
 * The verbs
 * ------------------------------------------------------------------------- */

/*: One rung of the ladder: the access control, the attribute dictionaries, and the
 *  generation.
 *
 *  Returns the new key (+1, the CF naming convention) or NULL, ALWAYS setting
 *  `out->status` and filling the rest of `out` with the site, the rung and the
 *  framework's sentence when it failed. Recording the refusal is left to the caller
 *  because the two callers want different things: the ladder records every rung so
 *  one message can name each protection class beside the refusal they shared, while
 *  the duplicate-item case records nothing and reuses what is there.
 *
 *  Extracted so the doctor probe below runs THE SAME construction the ladder does —
 *  a probe that generated a key some other way would answer a question about itself
 *  rather than about `create`. */
static SecKeyRef generate_key(CFDataRef tag, int rung, refusal_t *out) {
    out->site = "key generation";
    out->protection = LADDER[rung];
    out->status = errSecParam;
    out->detail[0] = '\0';

    /* The access control object, built by the same helper the selftest asserts
       on (make_access_control), so the ownership model verified in CI is the
       ownership model this loop runs. */
    CFErrorRef access_err = NULL;
    SecAccessControlRef access = make_access_control(rung, &access_err);
    if (!access) {
        OSStatus status = access_err ? (OSStatus)CFErrorGetCode(access_err) : errSecParam;
        record_refusal(out, "access control", LADDER[rung], status, access_err);
        if (access_err) CFRelease(access_err);
        return NULL;
    }

    /* kSecPrivateKeyAttrs: permanent, the tag, the access control. */
    CFMutableDictionaryRef private_attrs = make_private_attrs(tag, access);
    /* The dictionary RETAINS access (typed callbacks), so this program's reference
       is released as soon as the dictionary holds it. */
    CFRelease(access);

    CFNumberRef size = make_size_number();
    CFMutableDictionaryRef attrs = make_generation_dict(private_attrs, size);
    /* Both were retained by the generation dictionary; this program's own
       references go now, which is why every release below is paired with exactly
       one creation. */
    CFRelease(size);
    CFRelease(private_attrs);

    CFErrorRef err = NULL;
    SecKeyRef key = SecKeyCreateRandomKey(attrs, &err);
    CFRelease(attrs);
    if (!key) {
        OSStatus status = err ? (OSStatus)CFErrorGetCode(err) : errSecParam;
        record_refusal(out, "key generation", LADDER[rung], status, err);
        if (err) CFRelease(err);
        return NULL;
    }
    return key;
}

/*: The {"ok":true,…,"spki":…[,"reused":…][,"rung":…]} reply.
 *
 *  TAKES OWNERSHIP of `point` and releases it, so every path that builds a point
 *  has exactly one release and there is one place the reply's shape is written.
 *
 *  `reused` is 1 or 0 for `create`, where the client reads it to tell "this call
 *  made the key" from "the tag already held one", and NEGATIVE for `public`, whose
 *  reply has never carried the field: adding it there would be a wire change
 *  nothing asked for. `rung` is the protection class a GENERATE achieved and is
 *  OMITTED rather than emptied for a key that was already there — an empty string
 *  would report a class that was never tried. */
static int emit_key_reply(CFDataRef point, int reused, const char *rung) {
    if (!point) {
        emit_usage_error("the key has no exportable public half");
        return EXIT_USAGE;
    }
    fputs("{\"ok\":true,\"protocol\":", stdout);
    printf("%d,\"spki\":", PROTOCOL);
    json_b64url((const unsigned char *)CFDataGetBytePtr(point),
                (size_t)CFDataGetLength(point));
    if (reused >= 0) {
        fputs(reused ? ",\"reused\":true" : ",\"reused\":false", stdout);
    }
    if (rung && rung[0]) {
        fputs(",\"rung\":", stdout);
        json_string(rung);
    }
    fputs("}\n", stdout);
    CFRelease(point);
    return 0;
}

/*: create — make the key if it is not there, and report the public half.
 *
 *  IDEMPOTENT BY TAG. A second call on a host that already has a key must not make
 *  a second key: the anchored contract is one key per machine, a new anchor
 *  invalidates every paired device's certificate, and the repository's rotation rule
 *  is "write a new key, install a new anchor" — not "delete the old one". So the
 *  tag is consulted FIRST and an existing item is returned with "reused":true.
 *
 *  WHY THE FIND COMES FIRST, and this is the measured reason (QA round 1, Q1): on
 *  this host ``SecKeyCreateRandomKey`` SUCCEEDS against a tag that already holds an
 *  item, handing back a FRESH public half with "reused":false while ``find_key``
 *  keeps resolving the tag to the FIRST key. Attempting the create first therefore
 *  did not reach the duplicate branch below at all: `create` and `public` described
 *  two different keys, and an anchor staged from ``create()``'s handle pinned a
 *  public half the key agent would never sign with — every signature then rejected
 *  against the installed anchor. One find first makes the three verbs agree on ONE
 *  key, and it is free on the common (fresh host) path: ``errSecItemNotFound`` needs
 *  no keychain context and raises no presence prompt — the very same query backs
 *  ``exists`` and ``public``, which are measured prompt-free. The
 *  ``errSecDuplicateItem`` branch below stays as a second line of defence for a
 *  platform that does refuse the duplicate outright. */
static int cmd_create(CFDataRef tag) {
    refusal_t refusals[MAX_REFUSALS];
    int count = 0;

    /* The query's own status is deliberately NOT surfaced (agent review round 2, R2-4).
       A refused query is not the same fact as "no item": a locked keychain answers
       errSecInteractionNotAllowed, and on the entitlement-gated path the answer can be
       errSecMissingEntitlement. Both are harmless HERE because the find is an optimisation
       and generation is the operation that diagnoses: the ladder below runs against the
       same keychain and reports its own refusal, which is the sentence an operator can act
       on. Carrying the query's status as a second refusal would put two diagnoses for one
       cause in front of the reader, so the status is accepted here and deliberately not
       reported. */
    OSStatus seen_status = errSecSuccess;
    SecKeyRef seen = find_key(tag, NULL, &seen_status);
    if (seen) {
        set_item_label(tag, MAIN_KEY_LABEL);
        CFDataRef point = public_point(seen);
        CFRelease(seen);
        return emit_key_reply(point, 1, NULL);
    }

    for (int i = 0; i < LADDER_LEN; i++) {
        refusal_t refusal = {0};
        SecKeyRef key = generate_key(tag, i, &refusal);
        if (!key) {
            if (refusal.status == errSecDuplicateItem) {
                /* A key is already stored under this tag — reached only on a
                   platform that refuses the duplicate — so report the one that is
                   there, and never a second key. */
                OSStatus found_status = errSecSuccess;
                SecKeyRef existing = find_key(tag, NULL, &found_status);
                if (!existing) {
                    refusal_t one = {0};
                    record_refusal(&one, "key lookup", "", found_status, NULL);
                    emit_failure(&one, 1, &one);
                    return EXIT_REFUSED;
                }
                set_item_label(tag, MAIN_KEY_LABEL);
                CFDataRef point = public_point(existing);
                CFRelease(existing);
                return emit_key_reply(point, 1, NULL);
            }
            refusals[count++] = refusal;
            continue;
        }
        set_item_label(tag, MAIN_KEY_LABEL);
        CFDataRef point = public_point(key);
        CFRelease(key);
        return emit_key_reply(point, 0, LADDER[i]);
    }

    /* Every rung refused. */
    emit_failure(refusals, count, &refusals[count - 1]);
    return EXIT_REFUSED;
}

/*: public / exists share the one query; the difference is what they report. */
static int cmd_public_or_exists(CFDataRef tag, int existence_only) {
    OSStatus status = errSecSuccess;
    SecKeyRef key = find_key(tag, NULL, &status);
    if (!key) {
        /* `exists` answers a QUESTION, so "there is none" is its success reply,
           not a failure: the caller that must tell the two apart is `public`,
           where errSecItemNotFound is exit 3 ("no operator key on this host"). */
        if (existence_only && status == errSecItemNotFound) {
            printf("{\"ok\":true,\"protocol\":%d,\"present\":false}\n", PROTOCOL);
            return 0;
        }
        refusal_t one = {0};
        record_refusal(&one, "key lookup", "", status, NULL);
        emit_failure(&one, 1, &one);
        return (status == errSecItemNotFound) ? EXIT_NO_KEY : EXIT_REFUSED;
    }
    if (existence_only) {
        CFRelease(key);
        printf("{\"ok\":true,\"protocol\":%d,\"present\":true}\n", PROTOCOL);
        return 0;
    }
    CFDataRef point = public_point(key);
    CFRelease(key);
    /* -1: `public` has never carried a `reused` field, and adding one would be a
       wire change nothing asked for. */
    return emit_key_reply(point, -1, NULL);
}

/*: sign — sign EXACTLY the bytes on stdin, and nothing else.
 *
 *  The message arrives on stdin rather than in argv because argv is world-readable
 *  through `ps` and the message carries a session id, a card id and a single-use
 *  challenge. This is the one verb that raises the presence sheet: it blocks in
 *  SecKeyCreateSignature until a human answers, and it deliberately has NO internal
 *  timeout — the caller bounds the wait (local_operator.operator.macos.keyagent
 *  SIGN_TIMEOUT_SECONDS), because only the caller knows what is at stake.
 *
 *  A cancelled sheet is exit 2 rather than a failure: the human said no, which is
 *  a normal outcome and is reported as "nothing was signed". */
static int cmd_sign(CFDataRef tag, const char *tagtext, const char *reason_cstr) {
    unsigned char *message = NULL;
    size_t length = 0;
    unsigned char buffer[8192];
    size_t got;
    while ((got = fread(buffer, 1, sizeof buffer, stdin)) > 0) {
        unsigned char *grown = realloc(message, length + got);
        if (!grown) {
            free(message);
            emit_usage_error("out of memory reading the message to sign");
            return EXIT_USAGE;
        }
        message = grown;
        memcpy(message + length, buffer, got);
        length += got;
    }

    /* Optional localized Touch ID reason via a fresh LAContext on the key lookup.
       Default auth-reuse duration is 0 (never modified), so this never relaxes
       the per-signature UserPresence requirement on the main key. */
    CFStringRef reason_cf = NULL;
    id ctx = NULL;
    if (reason_cstr != NULL) {
        reason_cf = CFStringCreateWithCString(NULL, reason_cstr, kCFStringEncodingUTF8);
        if (!reason_cf) {
            free(message);
            emit_usage_error("sign --reason must be valid UTF-8 text");
            return EXIT_USAGE;
        }
        ctx = make_auth_context(reason_cf);
    }

    OSStatus status = errSecSuccess;
    SecKeyRef key = find_key(tag, (CFTypeRef)ctx, &status);
    if (!key) {
        free(message);
        if (ctx) {
            ((void (*)(id, SEL))objc_msgSend)(ctx, sel_registerName("release"));
        }
        if (reason_cf) CFRelease(reason_cf);
        refusal_t one = {0};
        record_refusal(&one, "key lookup", "", status, NULL);
        emit_failure(&one, 1, &one);
        return (status == errSecItemNotFound) ? EXIT_NO_KEY : EXIT_REFUSED;
    }

    set_item_label(tag, label_for_tag(tagtext));

    CFDataRef payload = CFDataCreate(NULL, message, (CFIndex)length);
    free(message);
    CFErrorRef err = NULL;
    CFDataRef signature = SecKeyCreateSignature(
        key, kSecKeyAlgorithmECDSASignatureMessageX962SHA256, payload, &err);
    /* Released here, once, on both paths: the call does not take ownership.
       `ctx` must stay alive until AFTER SecKeyCreateSignature returns because
       the SecKeyRef retains it and signing uses it inside this call; it is then
       released exactly once here on both the success and refusal paths. */
    CFRelease(payload);
    CFRelease(key);
    if (ctx) {
        ((void (*)(id, SEL))objc_msgSend)(ctx, sel_registerName("release"));
    }
    if (reason_cf) CFRelease(reason_cf);
    if (!signature) {
        OSStatus refused = err ? (OSStatus)CFErrorGetCode(err) : errSecParam;
        refusal_t one = {0};
        record_refusal(&one, "signature", "", refused, err);
        if (err) CFRelease(err);
        emit_failure(&one, 1, &one);
        return (refused == errSecUserCanceled) ? EXIT_CANCELLED : EXIT_REFUSED;
    }
    printf("{\"ok\":true,\"protocol\":%d,\"signature\":", PROTOCOL);
    json_b64url((const unsigned char *)CFDataGetBytePtr(signature),
                (size_t)CFDataGetLength(signature));
    fputs("}\n", stdout);
    CFRelease(signature);
    return 0;
}

/*: doctor — what this installation can and cannot do, measured rather than claimed.
 *
 *  Four independent facts, none of which raises a prompt:
 *
 *   * `rung`   — the strictest protection class this process can build an access
 *                control object for. This is the measurement that would have caught
 *                the released flag-pair bug, now asked inside the entitled process
 *                instead of from an interpreter that could never use the answer.
 *   * `keychain` — whether the data-protection keychain answers this process at all
 *                (a query; errSecMissingEntitlement here means the entitlement is
 *                not in effect).
 *   * `profile` — whether this bundle carries its embedded provisioning profile.
 *                Reported because its absence is a kernel SIGKILL rather than an
 *                error, so the only place it can be *reported* is before exec.
 *   * `generation` — whether this process can actually CREATE in the
 *                data-protection keychain, under a throwaway tag of its own that it
 *                deletes again immediately.
 *
 *  WHY `generation` EXISTS, and why a read was not enough (QA round 1, Q4). The
 *  query above is answered -25300 to an UNENTITLED process as well as to an entitled
 *  one — that is the whole -25300 trap — so a bundle whose entitlement the OS will
 *  not honour reports `keychain":"ok"` and looks healthy, while `create` fails
 *  -34018. Measured on four bundles: the refused- and the mangled-entitlement cases
 *  both passed the old three checks. Generation is the operation the entitlement
 *  actually gates, so doctor performs it once and deletes the item at once: the tag
 *  is `<the tag it was given>.<pid>`, so two concurrent doctors cannot see each
 *  other's item, and nothing the operator owns is touched. */
static int cmd_doctor(CFDataRef tag, const char *tagtext) {
    const char *rung = "none";
    OSStatus rung_status = errSecParam;
    for (int i = 0; i < LADDER_LEN; i++) {
        CFErrorRef access_err = NULL;
        SecAccessControlRef access = SecAccessControlCreateWithFlags(
            NULL, (i == 0) ? kSecAttrAccessibleWhenPasscodeSetThisDeviceOnly
                           : kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
            kSecAccessControlPrivateKeyUsage | kSecAccessControlUserPresence, &access_err);
        if (access_err) CFRelease(access_err);
        if (access) {
            CFRelease(access);
            rung = LADDER[i];
            rung_status = errSecSuccess;
            break;
        }
    }

    OSStatus query_status = errSecSuccess;
    SecKeyRef key = find_key(tag, NULL, &query_status);
    if (key) CFRelease(key);

    char executable[4096];
    uint32_t size = (uint32_t)sizeof executable;
    int profile_ok = 0;
    if (_NSGetExecutablePath(executable, &size) == 0) {
        /* .../lop-keyagent.app/Contents/MacOS/lop-keyagent -> strip three components. */
        char *cursor = executable;
        for (int i = 0; i < 3; i++) {
            char *slash = strrchr(cursor, '/');
            if (!slash) break;
            *slash = '\0';
        }
        char profile[4096];
        snprintf(profile, sizeof profile, "%s/Contents/embedded.provisionprofile", executable);
        FILE *handle = fopen(profile, "rb");
        if (handle) {
            profile_ok = 1;
            fclose(handle);
        }
    }

    /* THE OS-GATED OPERATION — see the docstring above for why a read is not one.
       The tag is unique per process, so the item this makes can never be confused
       with another run's, and it is deleted on EVERY path out including the failed
       one (a delete of an item that was never made answers -25300, which is not an
       error for a cleanup). */
    char probe_tag[1024];
    snprintf(probe_tag, sizeof probe_tag, "%s.%d", tagtext, (int)getpid());
    OSStatus generation_status = errSecParam;
    CFDataRef probe = CFDataCreate(NULL, (const UInt8 *)probe_tag, (CFIndex)strlen(probe_tag));
    if (probe) {
        generation_status = errSecParam;
        for (int i = 0; i < LADDER_LEN; i++) {
            refusal_t refusal = {0};
            SecKeyRef made = generate_key(probe, i, &refusal);
            if (made) {
                CFRelease(made);
                generation_status = errSecSuccess;
                break;
            }
            generation_status = refusal.status;
        }
        const void *probe_keys[] = {kSecClass, kSecAttrApplicationTag};
        const void *probe_values[] = {kSecClassKey, probe};
        CFDictionaryRef sweep = CFDictionaryCreate(NULL, probe_keys, probe_values, 2,
                                                   &kCFTypeDictionaryKeyCallBacks,
                                                   &kCFTypeDictionaryValueCallBacks);
        SecItemDelete(sweep);
        CFRelease(sweep);
        CFRelease(probe);
    }

    int ok = (rung_status == errSecSuccess) && (query_status == errSecSuccess ||
                                                query_status == errSecItemNotFound) &&
             (generation_status == errSecSuccess);
    printf("{\"ok\":%s,\"protocol\":%d,\"rung\":", ok ? "true" : "false", PROTOCOL);
    json_string(rung);
    fputs(",\"keychain\":", stdout);
    json_string(query_status == errSecSuccess || query_status == errSecItemNotFound ? "ok"
                                                                                     : describe_status(query_status));
    /* The raw status travels beside the word: a caller that has to branch on it
       must not read prose, and a report should quote the number. */
    printf(",\"keychain_status\":%d,\"profile\":", (int)query_status);
    json_string(profile_ok ? "ok" : "missing");
    printf(",\"generation\":");
    json_string(generation_status == errSecSuccess ? "ok" : describe_status(generation_status));
    printf(",\"generation_status\":%d", (int)generation_status);
    /* A FAILING REPORT NAMES THE FACT THAT FAILED, because this reply is also the
       exception's detail on the client side (every non-zero exit becomes a
       KeyagentError), and "the key agent failed (refused)" without a cause is the
       generic copy this whole verb exists to replace. */
    if (!ok) {
        char detail[256];
        if (rung_status != errSecSuccess) {
            snprintf(detail, sizeof detail, "no protection class could be built (%s)",
                     describe_status(rung_status));
        } else if (query_status != errSecSuccess && query_status != errSecItemNotFound) {
            snprintf(detail, sizeof detail, "the keychain query was refused (%s)",
                     describe_status(query_status));
        } else {
            snprintf(detail, sizeof detail,
                     "the key agent could not create in the keychain, so its entitlement \
is not in effect (%s)",
                     describe_status(generation_status));
        }
        fputs(",\"detail\":", stdout);
        json_string(detail);
    }
    fputs("}\n", stdout);
    return ok ? 0 : EXIT_REFUSED;
}

/*: One asserted property of the ownership model, and the two numbers behind it. */
typedef struct {
    const char *name;
    long expected;
    long actual;
} selftest_check_t;

/*: The selftest's report: every check, its expectation and its reading. */
static void report_selftest(const selftest_check_t *checks, int count, int failed) {
    fputs("{\"ok\":", stdout);
    fputs(failed ? "false" : "true", stdout);
    printf(",\"protocol\":%d,\"checks\":[", PROTOCOL);
    for (int i = 0; i < count; i++) {
        if (i) putchar(',');
        fputs("{\"name\":", stdout);
        json_string(checks[i].name);
        printf(",\"expected\":%ld,\"actual\":%ld}", checks[i].expected, checks[i].actual);
    }
    fputs("]}\n", stdout);
}

/* ---------------------------------------------------------------------------
 * selftest — the C-side ownership check, and why it is NOT an ASan pass
 * ---------------------------------------------------------------------------
 *
 * WHAT WAS ASKED FOR HERE was an ASan/leaks pass over this binary in CI. Both
 * instruments are unavailable on the macOS this ships to, measured 2026-09-24 on
 * macOS 27.0 (26A428) — and the second one is the dangerous kind of unavailable:
 *
 *   - `clang -fsanitize=address` links libclang_rt.asan_osx_dynamic.dylib, and
 *     dyld REFUSES to load it into a signed process: "Sanitizer load violates
 *     platform policy", SIGABRT, exit 134. There is no ASan reading to trust.
 *   - `leaks --atExit` RUNS and prints a report, and says
 *     "0 leaks for 0 total leaked bytes" for a control binary that deliberately
 *     leaks 4 KiB. A dead instrument that returns a reading is worse than no
 *     instrument, so nothing may be concluded from its silence.
 *
 * So the ownership model is asserted IN THIS BINARY, with CFGetRetainCount —
 * CoreFoundation's own instrument for exactly this question. Two properties make
 * it a real check rather than a ritual:
 *
 *   1. the assertions are INVARIANTS (a dictionary retains what it holds, and
 *      releasing the dictionary returns that reference) rather than absolute
 *      counts, so a CoreFoundation that starts objects at a different count does
 *      not break them;
 *   2. they are made against the CONSTRUCTORS `create` ITSELF RUNS
 *      (make_access_control / make_private_attrs / make_generation_dict), so what
 *      CI verifies and what ships cannot diverge without editing both in one
 *      place.
 *
 * NO ENTITLEMENT, NO KEYCHAIN, NO PROMPT, NO WRITES: it creates no key and
 * touches no store, so CI can run it on the assembled binary before signing.
 */
static int cmd_selftest(CFDataRef tag) {
    selftest_check_t checks[12];
    int count = 0;
    int failed = 0;

#define CHECK(label, want, got)                                                                    \
    do {                                                                                           \
        checks[count].name = (label);                                                              \
        checks[count].expected = (long)(want);                                                     \
        checks[count].actual = (long)(got);                                                        \
        if ((long)(want) != (long)(got)) failed++;                                                 \
        count++;                                                                                   \
    } while (0)

    /* 1. THE FLAG PAIR, at both rungs, before any keychain is involved. This is
       the assertion that catches a transposed or guessed pair: the released build
       passed the framework a pair it refuses with errSecParam, so key generation
       was never reached at all. */
    CFErrorRef rung_err = NULL;
    SecAccessControlRef strict = make_access_control(0, &rung_err);
    if (rung_err) {
        CFRelease(rung_err);
        rung_err = NULL;
    }
    CHECK("rung 0 (passcode-set) accepts the flag pair", 1, strict != NULL);
    SecAccessControlRef relaxed = make_access_control(1, &rung_err);
    if (rung_err) {
        CFRelease(rung_err);
        rung_err = NULL;
    }
    CHECK("rung 1 (unlocked) accepts the flag pair", 1, relaxed != NULL);
    if (!strict || !relaxed) {
        /* Nothing to assert ownership over. Report and stop — releasing only what
           exists, because CFRelease(NULL) is a crash. */
        if (strict) CFRelease(strict);
        if (relaxed) CFRelease(relaxed);
        report_selftest(checks, count, failed);
        return EXIT_REFUSED;
    }

    /* 2. THE PRIVATE-ATTRIBUTE DICTIONARY, in create()'s exact order: it must
       RETAIN what it is handed (with NULL callbacks it would not, which is the
       SIGSEGV inside SecKeyCreateRandomKey measured 6/6 in #1547), and the
       program must then give up its OWN reference. */
    const CFIndex tag_base = CFGetRetainCount(tag);
    const CFIndex access_base = CFGetRetainCount(strict);
    CFMutableDictionaryRef private_attrs = make_private_attrs(tag, strict);
    CHECK("the private-attribute dictionary retains the tag", tag_base + 1, CFGetRetainCount(tag));
    CHECK("the private-attribute dictionary retains the access control", access_base + 1,
          CFGetRetainCount(strict));
    CFRelease(strict);
    /* The mirror of the check above: giving up OUR reference leaves exactly the
       dictionary's one, so a future edit that dropped this release would read 2.
       CFGetRetainCount cannot be called on a freed object, so this is the closest
       reading to "released exactly once" there is. */
    CHECK("the access control is held by the dictionary alone", access_base,
          CFGetRetainCount(strict));

    /* 3. THE SIZE NUMBER, whose historical defect was the mirror image: it was
       never released, because a docstring claimed the dictionary would do it.

       The number here is a FRACTIONAL DOUBLE (256.5) and not the 256 the product
       passes, because CoreFoundation serves an integral value as an IMMORTAL
       tagged object: measured on macOS 27.0, CFGetRetainCount reads LONG_MAX for
       kCFNumberSInt32Type 256, for kCFNumberLongType 2^40 AND for
       kCFNumberDoubleType 256.0, while a fractional double is an ordinary object
       with a count of 1. That measurement is itself the answer to part of the
       historical defect — a CFNumberRef the old ladder never released cannot have
       leaked, because the small integer in question has no reference to leak — so
       what is checked here is the DICTIONARY's ownership of a number (the code
       path that was wrong), on an object whose reference is countable. */
    double bits_value = 256.5; /* deliberately NOT a key size: see below */
    CFNumberRef size = CFNumberCreate(NULL, kCFNumberDoubleType, &bits_value);
    CHECK("the size number starts with one reference", 1, CFGetRetainCount(size));
    const CFIndex attrs_base = CFGetRetainCount(private_attrs);
    CFMutableDictionaryRef generation = make_generation_dict(private_attrs, size);
    CHECK("the generation dictionary retains the size number", 2, CFGetRetainCount(size));
    CHECK("the generation dictionary retains the private attributes", attrs_base + 1,
          CFGetRetainCount(private_attrs));
    CFRelease(size);
    CHECK("the size number is held by the dictionary alone", 1, CFGetRetainCount(size));
    CFRelease(private_attrs);
    CHECK("the private attributes are held by the generation dictionary alone", attrs_base,
          CFGetRetainCount(private_attrs));
    CFRelease(generation);

    /* 4. AND THE TAG SURVIVES EVERY LADDER ITERATION, which is what a released
       tag across iterations broke in the Python twin. main() owns it, so after
       two rungs of local objects the count is exactly where it started. */
    CHECK("the tag outlives the ladder with one reference", tag_base, CFGetRetainCount(tag));
    CFRelease(relaxed);

    report_selftest(checks, count, failed);
    return failed ? EXIT_REFUSED : 0;
}

/*: purge — remove the item stored under a TEST tag, and report SecItemDelete.
 *
 *  THIS IS NOT A PRODUCT VERB, and it cannot delete the operator's key: the tag
 *  DEFAULT_TAG is refused outright, so `lop operator purge` does not exist and
 *  `lop-keyagent purge --tag com.local-operator.operator.v1` fails with exit 5.
 *  It exists because deletion is gated by the SAME entitlement as creation — an
 *  unsigned process asking to delete the item gets errSecItemNotFound (-25300),
 *  measured — so without an entitled delete verb the keychain item a test or a QA
 *  run creates could never be removed, and this repository's rule is that an
 *  agent leaves nothing behind. The status is printed either way (errSecSuccess
 *  when something was deleted, errSecItemNotFound when there was nothing to
 *  delete) and "nothing was there" is not a failure for a cleanup verb. */
static int cmd_purge(CFDataRef tag, const char *tagtext) {
    if (strcmp(tagtext, DEFAULT_TAG) == 0) {
        emit_usage_error("purge refuses the operator's own application tag: the product has no "
                         "delete verb by design (rotation writes a new key and installs a new "
                         "anchor)");
        return EXIT_USAGE;
    }
    const void *keys[] = {kSecClass, kSecAttrApplicationTag};
    const void *values[] = {kSecClassKey, tag};
    CFDictionaryRef query = CFDictionaryCreate(NULL, keys, values, 2,
                                              &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
    OSStatus status = SecItemDelete(query);
    CFRelease(query);
    printf("{\"ok\":true,\"protocol\":%d,\"deleted\":%d}\n", PROTOCOL, (int)status);
    /* The human-readable form of the same number, for a log or a terminal. */
    fprintf(stderr, "SecItemDelete=%d (%s)\n", (int)status, describe_status(status));
    return 0;
}

/* --------------------------------------------------------------------------- */

/*: window-ensure — return (or create, prompt-free) the NON-presence window key.
 *
 *  HARD TAG GATE BEFORE ANY KEYCHAIN CALL. Without this refusal a caller could
 *  pass --tag com.local-operator.operator.v1 and pre-create (or confuse callers
 *  about) a tag without UserPresence ACL, silently downgrading the main
 *  operator key's presence boundary. Only WINDOW_TAG is accepted, and `create`
 *  in turn refuses WINDOW_TAG in main so the tag/ACL pairing cannot be inverted
 *  from either direction.
 *
 *  Borrows `tag` from main (never creates or releases the tag CFDataRef, matching
 *  cmd_create). Access control is kSecAttrAccessibleWhenUnlockedThisDeviceOnly
 *  with WINDOW_ACCESS_FLAGS, so creation and signing NEVER raise Touch ID. */
static int cmd_window_ensure(CFDataRef tag, const char *tagtext) {
    if (strcmp(tagtext, WINDOW_TAG) != 0) {
        emit_usage_error("window-ensure refuses any tag other than the dedicated window tag");
        return EXIT_USAGE;
    }

    OSStatus seen_status = errSecSuccess;
    SecKeyRef seen = find_key(tag, NULL, &seen_status);
    if (seen) {
        set_item_label(tag, WINDOW_KEY_LABEL);
        CFDataRef point = public_point(seen);
        CFRelease(seen);
        return emit_key_reply(point, 1, NULL);
    }

    refusal_t one = {0};
    CFErrorRef access_err = NULL;
    SecAccessControlRef access = SecAccessControlCreateWithFlags(
        NULL, kSecAttrAccessibleWhenUnlockedThisDeviceOnly, WINDOW_ACCESS_FLAGS, &access_err);
    if (!access) {
        OSStatus status = access_err ? (OSStatus)CFErrorGetCode(access_err) : errSecParam;
        record_refusal(&one, "access control", LADDER[1], status, access_err);
        if (access_err) CFRelease(access_err);
        emit_failure(&one, 1, &one);
        return EXIT_REFUSED;
    }

    CFMutableDictionaryRef private_attrs = make_private_attrs(tag, access);
    CFRelease(access);

    CFNumberRef size = make_size_number();
    CFMutableDictionaryRef attrs = make_generation_dict(private_attrs, size);
    CFRelease(size);
    CFRelease(private_attrs);

    CFErrorRef err = NULL;
    SecKeyRef key = SecKeyCreateRandomKey(attrs, &err);
    CFRelease(attrs);
    if (!key) {
        OSStatus status = err ? (OSStatus)CFErrorGetCode(err) : errSecParam;
        if (status == errSecDuplicateItem) {
            if (err) CFRelease(err);
            OSStatus found_status = errSecSuccess;
            SecKeyRef existing = find_key(tag, NULL, &found_status);
            if (!existing) {
                refusal_t lookup = {0};
                record_refusal(&lookup, "key lookup", "", found_status, NULL);
                emit_failure(&lookup, 1, &lookup);
                return EXIT_REFUSED;
            }
            set_item_label(tag, WINDOW_KEY_LABEL);
            CFDataRef point = public_point(existing);
            CFRelease(existing);
            return emit_key_reply(point, 1, NULL);
        }
        record_refusal(&one, "key generation", LADDER[1], status, err);
        if (err) CFRelease(err);
        emit_failure(&one, 1, &one);
        return EXIT_REFUSED;
    }

    set_item_label(tag, WINDOW_KEY_LABEL);
    CFDataRef point = public_point(key);
    CFRelease(key);
    return emit_key_reply(point, 0, LADDER[1]);
}


static void usage(void) {
    fputs("usage: lop-keyagent <create|public|exists|sign|window-ensure|doctor|selftest|purge>"
          " [--tag <tag>] [--reason <text>]\n"
          "  sign reads the message to sign from stdin; optional --reason <text>\n"
          "       sets the Touch ID sheet reason (1-256 UTF-8 bytes, sign only)\n"
          "  window-ensure ensures the non-presence window key (dedicated window tag only)\n"
          "  selftest asserts this binary's CoreFoundation ownership model (no keychain)\n",
          stderr);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        emit_usage_error("no verb given");
        usage();
        return EXIT_USAGE;
    }
    const char *verb = argv[1];
    const char *tagtext = DEFAULT_TAG;
    const char *reason = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--tag") == 0 && i + 1 < argc) {
            tagtext = argv[++i];
        } else if (strcmp(argv[i], "--reason") == 0 && i + 1 < argc) {
            reason = argv[++i];
        } else {
            emit_usage_error("unknown argument");
            usage();
            return EXIT_USAGE;
        }
    }

    /* --reason is sign-only and bounded BEFORE any keychain call is made. */
    if (reason != NULL && strcmp(verb, "sign") != 0) {
        emit_usage_error("--reason is accepted only by the sign verb");
        return EXIT_USAGE;
    }
    if (reason != NULL) {
        size_t rlen = strlen(reason);
        if (rlen < 1 || rlen > 256) {
            emit_usage_error("--reason must be 1 to 256 UTF-8 bytes");
            return EXIT_USAGE;
        }
        CFStringRef probe = CFStringCreateWithCString(NULL, reason, kCFStringEncodingUTF8);
        if (!probe) {
            emit_usage_error("--reason must be valid UTF-8 text");
            return EXIT_USAGE;
        }
        CFRelease(probe);
    }

    /* create must never mint the non-presence window tag, and window-ensure never
       mints any other tag: refuse BOTH before touching the keychain. Checked here
       (before CFDataCreate) so main's single CFRelease(tag) stays exact. */
    if (strcmp(verb, "create") == 0 && strcmp(tagtext, WINDOW_TAG) == 0) {
        emit_usage_error("create refuses the window tag: window-ensure owns its non-presence ACL");
        return EXIT_USAGE;
    }

    /* THE APPLICATION TAG IS CREATED ONCE, HERE, AND OUTLIVES EVERY LADDER
       ITERATION. It used to be created and released inside a loop in Python,
       which handed a released CFDataRef to the next iteration's dictionary — the
       use-after-free #1547 fixed. Making the tag the one object main owns is how
       that class of bug is structured out rather than re-reviewed. */
    CFDataRef tag = CFDataCreate(NULL, (const UInt8 *)tagtext, (CFIndex)strlen(tagtext));
    if (!tag) {
        emit_usage_error("could not build the application tag");
        return EXIT_USAGE;
    }

    int rc;
    if (strcmp(verb, "create") == 0) rc = cmd_create(tag);
    else if (strcmp(verb, "public") == 0) rc = cmd_public_or_exists(tag, 0);
    else if (strcmp(verb, "exists") == 0) rc = cmd_public_or_exists(tag, 1);
    else if (strcmp(verb, "sign") == 0) rc = cmd_sign(tag, tagtext, reason);
    else if (strcmp(verb, "window-ensure") == 0) rc = cmd_window_ensure(tag, tagtext);
    else if (strcmp(verb, "doctor") == 0) rc = cmd_doctor(tag, tagtext);
    else if (strcmp(verb, "selftest") == 0) rc = cmd_selftest(tag);
    else if (strcmp(verb, "purge") == 0) rc = cmd_purge(tag, tagtext);
    else {
        emit_usage_error("unknown verb");
        usage();
        rc = EXIT_USAGE;
    }
    CFRelease(tag);
    return rc;
}
