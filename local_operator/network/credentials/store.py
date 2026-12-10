"""``MeshAwareAuthStore``: ``AuthStore`` with brokering as the LAST rung.

WHY A WRAPPER AND NOT A NEW CASCADE (design §0, property 2). Everything that
already resolves credentials on this device keeps working untouched: the local
tiers run first and in their existing order, and the mesh is consulted only when
they produced NOTHING. A device with no borrowable placement never gets this class
at all (:func:`build_auth_store`), so the 0-peer topology runs the plain
``AuthStore`` byte for byte.

THE SURFACE IS ABOUT TWENTY METHODS, NOT THREE. The design's §3.6a listed the
three protocols the failover driver consumes, but the real call sites are wider
(build plan §0 finding 5): ``model/configure.py`` alone reaches ``list_credentials``,
``is_blocked_for_model``, ``get_credential``, ``block_credential``,
``session_credential_id``, ``release_session_credential``, ``pin_session_credential``,
``list_oauth_accesses``, ``ensure_oauth_fresh``, ``deprioritize_credential`` and
``clear_blocks_for_model``, many of them keyed by ``credential_id`` — and MCP calls
``upsert_credential``/``delete_credential`` on the same object
(``session_factory.wire_mcp_into_session``). A wrapper that covered three would
have raised ``AttributeError`` on the first real turn.

THE SYNTHETIC ID IS HOW THAT SURFACE WORKS. A borrowed credential has no row here,
so it needs an id: ``types.synthetic_credential_id`` returns a NEGATIVE integer,
which SQLite's ``INTEGER PRIMARY KEY`` (assigned from 1 upward) can never produce.
Every method that takes a ``credential_id`` checks
:func:`types.is_synthetic_credential_id` and answers for the borrow — never by
writing to the local database, because the row it would write is the OWNER's, on
another machine, and this device has no authority over it.

THE ONE THING THIS CLASS MUST NOT DO is spend the owner's refresh token. It has
none: ``get_api_key`` and ``get_oauth_access`` ask the broker for a bearer, and the
borrower's own refresh path (``ensure_oauth_fresh``, ``_ensure_oauth_fresh``) is
UNREACHABLE for a brokered credential because there is no row to refresh. That is
why a brokered failure is reported to the owner rather than repaired here, and why
``rotate_sibling`` never reaches ``disable_credential`` from this side.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import time
import weakref
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Protocol, cast

from local_operator.network.credentials.client import MeshCredentialClient, key_for
from local_operator.network.credentials.types import (
    BrokerError,
    Grant,
    is_device_bound_provider,
    is_mcp_key,
    is_synthetic_credential_id,
    synthetic_credential_id,
)

logger = logging.getLogger(__name__)

#: The row's ``policy`` value meaning "broker to this owner even though local
#: would answer" (``session.credential_binding.POLICY_OWNER``). Spelled as a
#: literal on purpose: this module must not import the session package at module
#: scope (the same duck-typed-seam rule the serve sink states), and the value is
#: WIRE FORMAT — compared against bytes a mixed fleet wrote — so treating it as a
#: refactorable name here would be the wrong kind of coupling.
_OWNER_POLICY = "owner"


class CredentialSource(Protocol):
    """The broker seam this store consumes, stated as a Protocol.

    WHY A PROTOCOL AND NOT THE CLASS. Two reasons, and both are the repo's own
    pattern (``mcp.auth.StructuralAuthStore`` is the precedent): the store must be
    testable WITHOUT a wire — a fake that satisfies this names exactly what the
    broker rung uses and nothing more, so a test cannot pass by accident — and MCP
    reads the same seam through ``mesh_client`` (``mcp/manager.py``), which should
    depend on the shape it uses rather than on the whole client.
    """

    #: This device's id, as the placement document spells it.
    self_device: str
    #: The in-memory grants. Never persisted; see ``client.GrantCache``.
    grants: Any
    placement: Any

    def should_borrow(self, key: str) -> bool: ...

    def owner_of(self, key: str) -> str: ...
    def owner_label(self, key: str) -> str: ...
    def owner_last_seen_s(self, device: str) -> float | None: ...

    async def grant_async(
        self,
        key: str,
        *,
        session_id: str = "",
        model_id: str = "",
        force_refresh: bool = False,
        provider: str = "",
    ) -> Any: ...

    def report_sync(
        self,
        key: str,
        *,
        kind: str,
        session_id: str = "",
        model_id: str = "",
        retry_after_ms: int = 0,
        block_scope: str = "",
        credential_id: int = 0,
    ) -> BrokerError | None: ...

    def close(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class _LentRow:
    """The owner row behind one borrow, in the OWNER's id space. Never persisted."""

    owner_device: str
    credential_id: int
    account_created_at: int
    access_token: str
    org_id: str | None = None


#: The stand-in ``org_id`` a restarted borrower gives the row behind a
#: ``codex:responses`` receipt that this process did not borrow (``_anchor``).
#: Resolvers test only its presence (``OpenAICompatClient._codex_responses_mode``);
#: it is never sent, and the owner's real org id is never persisted here.
_RECEIPT_ORG = "receipt:codex"


def build_auth_store(config_dir: Path | None = None, *, db_path: str | Path | None = None) -> Any:
    """The session's local-first resolver, hot-capable when placement arrives.

    Construction cannot decide whether a session will ever borrow: owner login,
    reconnect and placement convergence may all happen after it starts. The
    facade delegates unchanged to the local store until borrowing is eligible;
    discovery reads local placement only, never dials or constructs a network.

    ``db_path`` PASSES THROUGH to the local ``AuthStore`` and its default keeps
    every pre-existing caller byte-identical (``None`` = the store's own
    ``default_db_path()``). It exists because ``config_dir`` does NOT set the
    DATABASE path — that kwarg feeds the env-override tier only — so a caller whose
    ``config_dir`` is not the ambient one (the Radient resolvers, whose
    ``config_dir`` can be an explicit root, and the tests driving them) must keep
    spelling its own ``<config_dir>/auth.db``; swapping such a caller to this
    function without the passthrough silently changes which database is read. The
    explicit-root cell in ``tests/unit/network/test_credentials_placement.py``
    pins it.
    """
    from local_operator.providers.auth_store import AuthStore

    # Already-bridged sessions must survive a later owner login/placement; a
    # truly zero-peer device retains the actual plain class and no broker. The
    # existing relay bootstrap seam recognizes an active remote member without
    # minting identity, dialing, or weakening bearer authorization.
    client = MeshCredentialClient.for_this_device(config_dir, include_bridged=True)
    local = AuthStore(db_path=db_path, config_dir=config_dir)
    if client is None:
        return local
    return MeshAwareAuthStore(local, mesh=client, config_dir=config_dir)


if TYPE_CHECKING:
    from local_operator.providers.failover import (
        PinnedBindingReader,
        PinnedCredentialResolution,
    )


@dataclasses.dataclass
class _OwnerRefusalRead:
    provider: str
    session_id: str
    binding_reader: PinnedBindingReader | None
    resolution: PinnedCredentialResolution


#: The refusal codes :meth:`MeshAwareAuthStore.borrowed_refresh_refusal` may restate:
#: the held refusal's own two (``client._note_refresh_outcome``).
_REFRESH_REFUSAL_CODES: frozenset[str] = frozenset({"refresh_failed", "grant_invalid"})


class MeshAwareAuthStore:
    """An ``AuthStore`` with one added rung, consulted last."""

    def __init__(
        self,
        local: Any,
        *,
        mesh: CredentialSource | None,
        config_dir: Path | None = None,
        discover_mesh: bool = False,
    ) -> None:
        self._local = local
        self._mesh_delegate = mesh
        self._discover_mesh = discover_mesh
        self.config_dir = config_dir
        #: One IN-FLIGHT future per ``(key, session_id, force_refresh)``, so provider
        #: calls that overlap share ONE borrow (design §3.5). It is not a cache: a
        #: finished borrow is not reused and sequential calls each dial, by design
        #: (``_borrow`` says why).
        self._grants: dict[tuple[str, str, bool], asyncio.Future[Any]] = {}
        #: The synthetic id of the credential last borrowed for ``(provider,
        #: session_id)``, so a later failure can be attributed to the BORROW rather
        #: than to a local row with a coincidentally similar id.
        self._brokered: dict[tuple[str, str], int] = {}
        #: The broker's last refusal per key, so a turn that ends with no bearer can
        #: say WHY in the broker's own sentence (see :meth:`no_credential_reason`).
        self._refusals: dict[str, BrokerError] = {}
        self._owner_refusal_read: ContextVar[_OwnerRefusalRead | None] = ContextVar(
            "owner_refusal_read", default=None
        )
        #: Optional sink notified after each successful serve, installed by the
        #: session factory for the durable credential binding (see
        #: :meth:`set_serve_sink`). ``None`` — every other construction site —
        #: keeps the store byte-identical: no sink, no added work on any path.
        self._serve_sink: Callable[..., None] | None = None
        #: Optional reader the resolution consult sites call, installed by the
        #: session factory (see :meth:`set_binding_reader`). ``None`` — every
        #: other construction site — reads as "no row", the pre-slice behaviour.
        self._binding_reader: Callable[[str], Any] | None = None
        #: The OWNER row last lent per ``(key, session_id)``: ``_LentRow``. The
        #: borrowed access carries only a synthetic id, so this names the
        #: owner's real row for the session's latest borrow. Memory only, like
        #: the grants it describes — so nothing that must survive a restart (the
        #: anchor) may depend on it, and a request's own outcome is attributed
        #: through ``_lent_access`` below, never through this latest pointer.
        self._lent: dict[tuple[str, str], _LentRow] = {}
        # Completion can race another resolve in the SAME conversation. Bind the
        # owner's immutable identity to the actual access object, not the latest
        # session pointer, and release it when that in-flight access is released.
        self._lent_access: weakref.WeakKeyDictionary[Any, _LentRow] = weakref.WeakKeyDictionary()
        #: Owner rows this device saw fail SERVER-SIDE (5xx/529), per ``(key,
        #: owner_device)``, ``{row id: until_ms}``. The borrower's half of
        #: ``AuthStore.deprioritize_credential``: process-wide and expiring after
        #: the same ``DEPRIORITIZE_TTL_MS``, sent as ``demote_credential_ids`` so
        #: the owner's selector sorts them last for this device's lends only.
        self._lend_demotions: dict[tuple[str, str], dict[int, int]] = {}
        self._receipts: Any = None
        # THE NODE'S PRE-POST FENCE IS INSTALLED HERE, at construction, and not only
        # when a ``refresh_take`` succeeds: a device restarted while it holds a
        # delegation must fence its very first refresh, and the document on disk is
        # the only thing that knows. `_install_refresh_fence` is a no-op when this
        # device holds no delegation, which is every install and every 0-peer run —
        # the store's refresh path then costs one attribute read and is unchanged.
        self._install_refresh_fence()
        self._install_lend_fence()

    def _install_lend_fence(self) -> None:
        """Install the OWNER's claim fence for logins lent for renewal (§B.3 R3).

        Always, and cheaply: the store consults it only for a row whose delegation
        record is ``lent``, and a lent row with no fence is refused (fail closed),
        so a session constructed BEFORE its owner's relay lent the login is still
        covered. Silent on failure, like the node fence.
        """
        try:
            installer = getattr(self._local, "set_lend_fence", None)
            if installer is None:  # pragma: no cover — a store build without the seam
                return
            from local_operator.network.credentials.renewal import OwnerLendFence

            installer(OwnerLendFence(self.config_dir))
        except Exception:  # noqa: BLE001 — a construct-time fence must not fail a session
            return

    def _install_refresh_fence(self) -> bool:
        """Point the local auth store's fence at this client's, if this device has a
        live delegation. Deliberately silent: no fence is a normal state, and a
        failure to install one must not stop a session from being constructed."""
        try:
            client = self._mesh
            fence = getattr(client, "refresh_fence", None)
            if fence is None:
                return False
            installer = getattr(self._local, "set_refresh_fence", None)
            if installer is None:  # pragma: no cover — a store build without the seam
                return False
            network_id = str(getattr(client, "network_id", "") or "")
            recipient = str(getattr(client, "self_device", "") or "")
            root = self.config_dir
            if not network_id or not recipient:
                return False
            from local_operator.network.credentials import refresh as refresh_mod

            # R1-2: the DOCUMENT is not the question, the ROWS are. A deleted
            # document beside a row that still holds delegated material is exactly
            # §3.5's "cannot tell", and asking only about the file left the store's
            # refresh path un-fenced — the reproduced BLOCKER. `delegated_row_ids`
            # answers `None` for "this store cannot say", which fences.
            try:
                document = refresh_mod.load(network_id, root, recipient=recipient)
            except refresh_mod.RefreshUnknown:
                document = {"state": "unknown"}
            if document is None:
                query = getattr(self._local, "delegated_credential_ids", None)
                if query is None:  # pragma: no cover — a store build without the seam
                    return False
                try:
                    rows = query()
                except Exception:  # noqa: BLE001 — cannot tell: fence
                    rows = None
                if rows == []:
                    return False
            installer(fence, watch=client)
            return True
        except Exception:  # noqa: BLE001 — a construct-time fence must not fail a session
            return False

    @property
    def _mesh(self) -> CredentialSource | None:
        # A missing document is not a permanent negative cache. Discovery must
        # remain hot even for a session created before the device was bridged.
        if self._mesh_delegate is None and self._discover_mesh:

            self._mesh_delegate = MeshCredentialClient.for_this_device(self.config_dir)
        return self._mesh_delegate

    # -- the serve sink (the durable credential binding's feed) --------------

    def set_serve_sink(self, sink: Callable[..., None] | None) -> None:
        """Install the sink notified after each successful serve, or clear it.

        THE BORROW FEED for the durable binding row
        (``session/credential_binding.py``): called with the OWNER-side
        ``credential_id`` from the grant ref — in hand only here, the store is
        the one place a borrow's real row id exists — and, from the local
        branch, with this device's sticky row id read AFTER the resolve (the
        walk pins the session to whatever row it lands on, so the read returns
        the one that just served).

        Optional and set AFTER construction, deliberately: ``build_auth_store``
        is also the exec-preflight and Radient construction site, whose callers
        have no session transcript; with no sink they pay nothing and stay
        byte-identical.
        """
        self._serve_sink = sink

    # -- the binding reader (the consult sites, the build's slice B) ---------

    def set_binding_reader(self, reader: Callable[[str], Any] | None) -> None:
        """Install the reader the resolution consult sites call, or clear it.

        THE CONSULT SEAM (memo Q3.1). After the local tiers miss — and, when the
        newest row for a provider carries ``policy: owner`` and names another
        device, when they did NOT miss — resolution reads the session's newest
        ``mesh_credential_binding.v1`` row for the provider through this
        callable. Installed beside the serve sink and for the same reason it is
        optional and set after construction: ``build_auth_store`` is also the
        exec-preflight and Radient construction site, whose callers have no
        session transcript; with no reader every resolve is byte-identical to
        the pre-slice store.

        The contract is "the newest row for this provider, or ``None``". This
        level caches nothing: the transcript the reader walks is the one thing
        that already knows (a moved session's row arrives with it), and the
        session's own recorder is the one writer. A raising reader is
        debug-logged and read as "no row" — a bookkeeping read must never fail
        a resolve.
        """
        self._binding_reader = reader

    def _binding_for(self, provider: str) -> Any | None:
        """The newest binding row for ``provider``, or ``None``. Never raises."""
        reader = self._binding_reader
        if reader is None:
            return None
        try:
            return reader(provider)
        except Exception:  # noqa: BLE001 — a bookkeeping read must not fail a resolve
            logger.debug("credential binding read failed", exc_info=True)
            return None

    def _owner_policy_skips_local(self, binding: Any | None) -> bool:
        """Whether the row says ``owner`` and so brokers although local would answer.

        THE ONE DELIBERATE CARVE-OUT OF "LOCAL-FIRST IS NOT NEGOTIABLE" (design
        §2.4, memo D2): a row carrying ``policy: owner`` records a choice made
        once — "run this session on my account" — and the choice is honoured
        afterwards, so this resolve skips the local answer and dials the broker
        instead. The switch it implies is the point of the row; what changes is
        that the choice is recorded rather than re-decided per call. The
        carve-out is limited to a row that names ANOTHER device: an owner that
        is this device IS this device's own account, and there is nothing to
        broker to.

        No builder in this slice can WRITE ``owner`` (D2: the writer carries an
        existing row's policy forward and defaults to ``local-first``), so this
        branch is reachable only from a future or mixed build's row — live now
        so such a row is honoured rather than silently downgraded.
        """
        if binding is None:
            return False
        if str(getattr(binding, "policy", "")) != _OWNER_POLICY:
            return False
        owner = str(getattr(binding, "owner_device", "") or "")
        if not owner or owner == self._self_device():
            return False
        # A LIVE DELEGATION IS THE LOCAL ANSWER for THAT owner binding (§3.9):
        # while this device is authorised to refresh the owner's login, brokering
        # to an owner whose laptop is closed is exactly the outage the delegation
        # exists to prevent — and the delegated row is already the better answer.
        # Scoped to this one binding on purpose: any other key still brokers, so
        # this cannot quietly turn a moved session into a local one.
        return not self._delegated_for(owner)

    def _delegated_for(self, owner: str) -> bool:
        """Whether this device holds a live delegation for ANY key of ``owner``.

        Deliberately not per-key: the placement binding names a provider and an
        owner, and the delegation document names one key — the binding's provider
        IS that key's provider in every construction site that writes one. Asking
        per key here would need the binding's key, which a ``policy: owner`` row
        does not carry; asking per owner is the narrower true statement and it is
        only ever consulted for a row that already names this owner.
        """
        from local_operator.network.credentials import refresh as refresh_mod

        network_id = str(getattr(self._mesh, "network_id", "") or "") if self._mesh else ""
        if not network_id:
            return False
        try:
            document = refresh_mod.load(network_id, self.config_dir, recipient=self._self_device())
        except refresh_mod.RefreshUnknown:
            # Unprovable evidence is not permission, but it is also not a reason to
            # broker: the fence will refuse the POST either way, and brokering to an
            # offline owner is the worse failure. So this reads as "not delegated"
            # and the moved session brokers — today's behaviour, fail-safe.
            return False
        if document is None or document.get("state") != "active":
            return False
        try:
            grant = refresh_mod.active(
                network_id,
                self.config_dir,
                recipient=self._self_device(),
                key="",
                require_key=False,
            )
        except refresh_mod.RefreshUnknown:
            return False
        return grant is not None and grant.owner_device == owner

    def _self_device(self) -> str:
        """This device's id as the placement document spells it (``""`` if unknown)."""
        return str(getattr(self._mesh, "self_device", "") or "")

    def _note_borrow_serve(self, provider: str, grant: Grant, session_id: str | None) -> None:
        """Report a borrow's serve to the sink, from the ref itself (no added work).

        ``session_id`` is the resolve's own parameter and rides the report for
        the reason :meth:`_note_local_serve` spells out: the sink belongs to ONE
        session while the store is shared by its in-process children.

        Guarded: a bookkeeping sink must never fail a serve.
        """
        sink = self._serve_sink
        if sink is None:
            return
        ref = grant.credential_ref
        try:
            sink(
                provider=provider,
                session_id=session_id or "",
                owner_device=ref.owner_device,
                owner_device_name=ref.owner_device_name,
                credential_id=ref.credential_id,
                identity=grant.identity,
            )
        except Exception:  # noqa: BLE001 — a bookkeeping sink must not fail a serve
            logger.debug("credential serve sink failed", exc_info=True)

    def _note_local_serve(self, provider: str, session_id: str | None) -> None:
        """Report a local serve, off the sticky read that names the serving row.

        ``session_id`` is the resolve's own parameter: the sticky was written
        by the same resolve, so a resolve without one has no row to name and
        reports nothing.

        THE REPORT NAMES ITS SESSION because the sink does not belong to the
        store. A subagent's stream is ``SessionStreamFn.fork(child_id)``, which
        reuses the parent's store, while ``attach_credential_binding`` fills
        this one slot with the PARENT's ``recorder.observe_serve``. Without the
        id every child resolve wrote the child's sticky into the parent's
        binding, and the parent's next resolve wrote its own back: a live
        parent that never left its account journaled 3,876 alternating rows and
        an account-change notice per flip. The recorder drops a report for any
        other session; routing children to recorders of their own is a
        separate decision, not this seam's.
        """
        sink = self._serve_sink
        if sink is None:
            return
        credential_id = self._local.session_credential_id(provider, session_id)
        if credential_id is None:
            return
        try:
            sink(
                provider=provider,
                session_id=session_id or "",
                owner_device="",
                credential_id=credential_id,
            )
        except Exception:  # noqa: BLE001 — a bookkeeping sink must not fail a serve
            logger.debug("credential serve sink failed", exc_info=True)

    # -- the two resolution entry points the providers use ------------------

    async def get_api_key(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        model_id: str = "",
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
    ) -> str | None:
        """Local first, the session's binding, then the broker. ``None`` as before.

        The binding is consulted AFTER the local tiers (design §2.4) with one
        carve-out: a row carrying ``policy: owner`` and naming another device
        skips the local answer and brokers even so — and on failure returns
        ``None`` rather than falling back to local, because the recorded choice
        is being honoured, not re-litigated (see
        :meth:`_owner_policy_skips_local`).
        """
        key = await self._local.get_api_key(
            provider,
            session_id,
            force_refresh=force_refresh,
            read_only=read_only,
            model_id=model_id,
            exclude_keys=exclude_keys,
            exclude_credential_ids=exclude_credential_ids,
        )
        binding = self._binding_for(provider)
        if key and not self._owner_policy_skips_local(binding):
            # LOCAL-FIRST IS NOT NEGOTIABLE, and it is also what keeps a device that
            # has its own login from quietly spending someone else's account. The
            # carve-out above is the one recorded exception (design §2.4): the row
            # says this session was bound to another device's account by choice.
            self._note_local_serve(provider, session_id)
            return key
        # Local produced nothing, or the row's policy skipped it: broker. When
        # the row names a remote owner, THAT owner is who this session resolves
        # to — the row is not re-picked per call; the borrow rung dials the
        # owner the placement document names, which is the same device on every
        # path except a placement ceremony, where the new owner's serve re-binds
        # the row rather than this resolve guessing. With no row this is the
        # unchanged relay/placement ask (design §2.4 steps 4-5).
        grant = await self._borrow(
            key_for(provider=provider),
            provider=provider,
            session_id=session_id or "",
            model_id=model_id,
            force_refresh=force_refresh,
        )
        if not isinstance(grant, Grant):
            return None
        self._note_borrow_serve(provider, grant, session_id)
        return grant.access_token

    def permits_local_oauth(self, provider: str) -> bool:
        """Recheck owner policy after an advisory caller's asynchronous fences."""
        return not self._owner_policy_skips_local(self._binding_for(provider))

    async def get_oauth_access(
        self,
        provider: str,
        session_id: str | None = None,
        *,
        force_refresh: bool = False,
        read_only: bool = False,
        model_id: str = "",
        exclude_keys: Collection[str] | None = None,
        exclude_credential_ids: Collection[int] | None = None,
        local_oauth_only: bool = False,
    ) -> Any:
        """Local access, the session's binding, else a borrowed ``OAuthAccess``.

        The consult mirrors :meth:`get_api_key` exactly — local tiers first, the
        ``policy: owner`` carve-out, then the borrow rung whose target is the
        owner of record — because a provider reaches this entry point for its
        OAuth flows and the two must not disagree about which account serves.
        """
        if local_oauth_only:
            # A read-only normal resolve can still borrow and change which
            # account pays. Automatic hints must never enter that branch.
            if not self.permits_local_oauth(provider):
                return None
            access = await self._local.get_oauth_access(
                provider, session_id, read_only=True, model_id=model_id, local_oauth_only=True
            )
            return access if self.permits_local_oauth(provider) else None
        access = await self._local.get_oauth_access(
            provider,
            session_id,
            force_refresh=force_refresh,
            read_only=read_only,
            model_id=model_id,
            exclude_keys=exclude_keys,
            exclude_credential_ids=exclude_credential_ids,
        )
        binding = self._binding_for(provider)
        if access is not None and not self._owner_policy_skips_local(binding):
            self._note_local_serve(provider, session_id)
            return access
        grant = await self._borrow(
            key_for(provider=provider),
            provider=provider,
            session_id=session_id or "",
            model_id=model_id,
            force_refresh=force_refresh,
        )
        if not isinstance(grant, Grant):
            return None
        self._note_borrow_serve(provider, grant, session_id)
        return self._access_from_grant(grant)

    # -- the broker rung ----------------------------------------------------

    async def _borrow(
        self,
        key: str,
        *,
        provider: str,
        session_id: str,
        model_id: str,
        force_refresh: bool,
    ) -> Grant | BrokerError | None:
        """One borrow, shared with the provider calls that overlap it.

        THE FUTURE IS THE COALESCER: the first caller creates it, and callers that
        arrive while it is still pending await the same one. The event loop is this
        session's own, so the future belongs to it. A finished borrow is not reused
        here: sequential provider calls each reach the CLIENT, which decides whether
        to dial. Keeping this future past its borrow would be a second, unfenced
        cache that none of the client's checks govern.

        WHEN THE CLIENT DIALS. The CLIENT caches the grant a dial returns (expiry
        capped at ``now + grant_ttl_s``). ``MeshCredentialClient.request_grant_sync``
        serves the ``github`` key from that cache on its own rule, MCP bearers read
        it in ``mcp_bearer``, and since 2026-11-07 a *covered* provider key is reused
        by ``_serve_cached`` while the owner's announced lifecycle generation for it
        is unchanged since before the fetching dial, for at most ``grant_ttl_s/2``
        (operator-approved C5 window). A grant TTL alone is not an upstream
        credential generation (0385927ab9), so a provider key with no stored
        lifecycle observation for its owner still dials the owner on every resolve.
        ``MeshCredentialClient._held_or`` serves a still-live cached grant marked
        ``held_offline`` when the owner is unreachable, until the owner-stated offline
        hold (``offline_hold_s``, capped on this device's clocks) ends.

        ``test_native_hot_access.test_live_grant_and_old_login_refusal_do_not_short_circuit_owner``
        pins the uncovered dial-per-call and ``test_borrower_grant_reuse`` the
        covered reuse and its fences. Both drive the client directly and never reach
        this method. Design §3.5's as-built notes have the detail.
        """
        from local_operator.network.credentials.effective import (
            effective_access,
            note_resolution,
        )

        mesh = self._mesh
        if mesh is None:
            self._note_owner_refusal(key, session_id, None)
            return None
        if key == provider:
            if not effective_access(provider, root=self.config_dir, mesh=mesh).eligible:
                self._note_owner_refusal(key, session_id, None)
                return None
        elif not mesh.should_borrow(key):
            return None
        pair = (key, session_id)
        # An explicit repair must not join an ordinary resolve already in flight.
        # The owner uses the same force discriminator for its refresh lease.
        slot_pair = (key, session_id, force_refresh)
        existing = self._grants.get(slot_pair)
        if existing is not None and not existing.done():
            result = await asyncio.shield(existing)
            # This resolve sees the outcome, not another caller's pre-dial
            # scope. Coalescing stays unchanged and cannot confer probe proof.
            self._note_owner_refusal(key, session_id, result)
            return result
        loop = asyncio.get_running_loop()
        slot: asyncio.Future[Any] = loop.create_future()
        self._grants[slot_pair] = slot
        witness: Callable[[], bool] | None = None
        try:
            # The two selection inputs a local turn's selector reads from its own
            # store, sent for the owner's selector (``owner.grant`` step 2e). Only
            # passed when present, so a ``CredentialSource`` written before them
            # (and an older owner) sees exactly the call it always saw.
            selection: dict[str, Any] = {}
            anchor = self._anchor(key, session_id, model_id)
            if anchor is not None:
                selection["affinity"] = anchor
            demoted = self._demoted(key)
            if demoted:
                selection["demote_credential_ids"] = demoted
            read = self._owner_refusal_read.get()
            capture = (
                mesh.observe_borrow_refusal(key, session_id, read.binding_reader)
                if isinstance(mesh, MeshCredentialClient)
                and read is not None
                and (read.provider, read.session_id) == (key, session_id)
                and read.binding_reader is not None
                else contextlib.nullcontext()
            )
            with capture as observation:
                grant = await mesh.grant_async(
                    key,
                    session_id=session_id,
                    model_id=model_id,
                    force_refresh=force_refresh,
                    provider=provider,
                    **selection,
                )
            if observation is not None:
                witness = observation.witness
        except BaseException as exc:
            slot.set_exception(exc)
            raise
        if isinstance(grant, Grant):
            self._brokered[pair] = self._credential_id(key, grant)
            ref = grant.credential_ref
            if ref.credential_id > 0:
                self._lent[pair] = _LentRow(
                    owner_device=ref.owner_device,
                    credential_id=ref.credential_id,
                    account_created_at=ref.account_created_at,
                    access_token=grant.access_token,
                    org_id=grant.identity.get("org_id"),
                )
            else:
                self._lent.pop(pair, None)
            self._refusals.pop(key, None)
        elif isinstance(grant, BrokerError):
            self._refusals[key] = grant
        if key == provider and isinstance(grant, (Grant, BrokerError)):
            note_resolution(self.config_dir, provider, grant)
        slot.set_result(grant)
        self._note_owner_refusal(key, session_id, grant, witness=witness)
        return grant

    def _credential_id(self, key: str, grant: Grant) -> int:
        return synthetic_credential_id(key, grant.credential_ref.owner_device)

    def _access_from_grant(self, grant: Grant) -> Any:
        """A borrowed bearer shaped as the ``OAuthAccess`` wire clients consume.

        ``raw`` is deliberately ``None``. That field exists so a USAGE fetch can read
        the provider's own token out of the row, and a broker grant has no row here:
        handing a usage fetcher a borrowed bearer would spend the owner's quota from
        this device a second time, for a number the owner already reports on its own
        panel. So the borrowed credential has a bearer and no raw row, which is
        exactly the truth.
        """
        from local_operator.providers.auth_store import OAuthAccess

        credential_kind = "api_key" if grant.credential_ref.kind == "api_key" else "oauth"
        access = OAuthAccess(
            access_token=grant.access_token,
            credential_id=self._credential_id(
                key_for(provider=grant.credential_ref.provider), grant
            ),
            account_id=grant.identity.get("account_id"),
            email=grant.identity.get("email"),
            org_id=grant.identity.get("org_id"),
            kind=credential_kind,
            raw=None,
            # The OWNER's ref, never one derived from the synthetic id above.
            account_ref=grant.credential_ref.account_ref or None,
        )
        ref = grant.credential_ref
        self._lent_access[access] = _LentRow(
            ref.owner_device,
            ref.credential_id,
            ref.account_created_at,
            grant.access_token,
            grant.identity.get("org_id"),
        )
        return access

    def _synthetic_for_provider(self, provider: str) -> int | None:
        if self._mesh is None:
            return None
        key = key_for(provider=provider)
        owner = self._mesh.owner_of(key)
        if not owner or not self._mesh.should_borrow(key):
            return None
        return synthetic_credential_id(key, owner)

    def _brokered_pair(self, credential_id: int) -> tuple[str, str] | None:
        """The ``(key, session_id)`` a synthetic id belongs to, if any."""
        for pair, value in self._brokered.items():
            if value == credential_id:
                return pair
        return None

    def borrowed_refresh_refusal(self, provider: str) -> str | None:
        """The owner-could-not-refresh sentence for a turn whose rotation ran out.

        ``failover``'s rotation loop ends a turn on the provider's own error when
        the re-resolve after a 401 comes back empty, so the turn that FIRST hears
        the owner's answer showed ``authentication failed (HTTP 401)`` and only the
        next one showed the remedy (#3616 QA Q2). The driver asks this, duck-typed,
        at exactly that point. Said only while BOTH hold: this process's last
        answer for the key was a refusal (a served sibling pops it), and the client
        has a live refresh hold for the key — so it can never restate a stale
        refusal, or one unrelated to the 401 the turn just saw.
        """
        key = key_for(provider=provider)
        refusal = self._refusals.get(key)
        hold_for = getattr(self._mesh, "refresh_hold", None)
        if refusal is None or not refusal.message or not callable(hold_for):
            return None
        # ONLY A REFUSAL ABOUT A REFRESH (#3616 review m2). A live hold for one login
        # does not make every refusal this key gets about it: an owner-offline or a
        # withdrawn share after a sibling's 401 must keep its own sentence and its
        # own retryable class, never be re-labelled as the owner's refresh failure.
        if refusal.code not in _REFRESH_REFUSAL_CODES:
            return None
        try:
            held = hold_for(key)
        except Exception:  # noqa: BLE001 — diagnosis must never mask the real failure
            return None
        return refusal.message if isinstance(held, BrokerError) else None

    def owner_wait_hint(self, provider: str) -> "_OwnerWait | None":
        """A waiter for the turn's driver when ``provider``'s owner is AWAY, else ``None``.

        PR-D (Root 0): READ BY THE FAILOVER DRIVER, after a resolve came back empty, to
        decide whether its loop-back sweep may wait for the owner instead of firing at
        once. All of these must hold, and each one is why it is safe:

        * T1: this process's last answer for the key was SILENCE
          (``owner_offline``/``owner_unreachable``, the client's holdable set). Any
          owner ANSWER fails fast, exactly as today.
        * T2: a provider key, and not MCP, GitHub or device-bound. Those families have
          their own refresh and mint paths, the same exclusions ``_held_or`` makes.
        * T3: this process held a lease from THIS owner and it has ended. A process the
          owner never leased (or one restarted since: receipts are memory-only) may be
          looking at a set-up problem, and failing fast with the remedy is honest there.
        * T4: no non-transport refusal is on record for the key (``_held_or``'s fence).
        * T5: still a holder and still an active member.

        The waiter holds no bearer and no grant, and nothing it does dials.
        """
        from local_operator.network import credentials as credentials_pkg
        from local_operator.network.credentials.client import _HOLDABLE_REFUSALS
        from local_operator.network.credentials.effective import effective_access
        from local_operator.network.credentials.github import is_github_key

        key = key_for(provider=provider)
        refusal = self._refusals.get(key)
        mesh = self._mesh
        if refusal is None or refusal.code not in _HOLDABLE_REFUSALS or mesh is None:
            return None
        if key != provider or is_mcp_key(key) or is_device_bound_provider(key):
            return None
        if is_github_key(key):
            return None
        # Duck-typed like the rest of this seam: a source without the reads cannot
        # be waited on, so it keeps today's fail-fast.
        seen_at = getattr(mesh, "owner_seen_at", None)
        if not callable(seen_at) or not callable(getattr(mesh, "self_membership_active", None)):
            return None
        owner = refusal.owner_device or mesh.owner_of(key)
        try:
            if not _still_borrowing(mesh, key, owner):
                return None
            access = effective_access(provider, root=self.config_dir, mesh=mesh)
            now = time.time()
            if (
                access.state != "owner_unavailable"
                or access.owner != owner
                or access.last_grant_expires_at is None
                or access.last_grant_expires_at > now
            ):
                return None
            seen = seen_at(owner)
            baseline = float(seen) if isinstance(seen, (int, float)) else None
        except Exception:  # noqa: BLE001 — a hint that cannot be proven is no hint
            return None
        return _OwnerWait(
            mesh=mesh,
            key=key,
            owner=owner,
            owner_label=refusal.owner_device_name or mesh.owner_label(key),
            baseline_seen_at=baseline,
            heard_at=now,
            bound_s=credentials_pkg.owner_wait_s(self.config_dir),
            poll_s=credentials_pkg.OWNER_WAIT_POLL_S,
        )

    @contextlib.contextmanager
    def capture_owner_refusal(
        self, provider: str, session_id: str, binding_reader: PinnedBindingReader | None
    ) -> Iterator[PinnedCredentialResolution]:
        """An empty result here is evidence about THIS resolve, not a sibling."""
        from local_operator.providers.failover import PinnedCredentialResolution

        resolution = PinnedCredentialResolution()
        token = self._owner_refusal_read.set(
            _OwnerRefusalRead(provider, session_id, binding_reader, resolution)
        )
        try:
            yield resolution
        finally:
            self._owner_refusal_read.reset(token)

    def _note_owner_refusal(
        self,
        key: str,
        session_id: str,
        result: Grant | BrokerError | None,
        *,
        witness: Callable[[], bool] | None = None,
    ) -> None:
        read = self._owner_refusal_read.get()
        if read is None or (read.provider, read.session_id) != (key, session_id):
            return
        from local_operator.network.credentials.client import _HOLDABLE_REFUSALS
        from local_operator.network.credentials.github import is_github_key
        from local_operator.providers.failover import BorrowedOwnerUnavailable

        resolution = read.resolution
        previous, resolution.owner_unavailable = resolution.owner_unavailable, None
        resolution.reason = None
        resolution.limit_ms = None
        if not isinstance(result, BrokerError) or result.key != key:
            return
        resolution.reason = result.message or None
        if result.code == "quota_blocked":
            resolution.limit_ms = max(0, int(result.retry_after_ms or 0))
        owner = result.owner_device
        if (
            result.code not in _HOLDABLE_REFUSALS
            or not owner
            or is_mcp_key(key)
            or is_github_key(key)
            or is_device_bound_provider(key)
        ):
            return
        # An OAuth miss may be followed by an API-key lookup after the first
        # removed a lapsed slot. Only the same owner/key's transport refusal
        # preserves the lapse; only this actual dial can supply a witness.
        lapse = result.held_lapse or (
            previous.held_lapse if previous is not None and previous.owner == owner else ""
        )
        resolution.owner_unavailable = BorrowedOwnerUnavailable(owner, lapse, witness)

    def current_credential_ids(
        self, provider: str, *, include_disabled: bool = False
    ) -> frozenset[int] | None:
        # Synthetic borrowed descriptors are not part of the local inventory.
        read = getattr(self._local, "current_credential_ids", None)
        if not callable(read):
            return None
        # Optional on a duck-typed local store; this is AuthStore's return contract.
        read_ids = cast("Callable[..., frozenset[int] | None]", read)
        return read_ids(provider, include_disabled=include_disabled)

    def no_credential_reason(self, provider: str) -> str | None:
        """The broker's sentence for why ``provider`` has no bearer, or ``None``.

        READ BY THE FAILOVER DRIVER when a resolve came back empty (QA round 1, Q6).
        The synthetic row :meth:`list_credentials` adds for a borrowable key makes the
        driver's generic diagnosis say "rate limited, a token refresh failed…", which
        is false for an owner that is simply offline — and the broker had already
        written the true sentence ("…owns it and was last seen 4 min ago. Reconnect
        that device, or run 'lop login …' here"). Only a refusal from THIS process's
        last borrow is returned, and a later grant clears it, so a stale "offline"
        can never outlive the owner coming back.
        """
        refusal = self._refusals.get(key_for(provider=provider))
        if refusal is None or not refusal.message:
            return None
        return refusal.message

    def no_credential_limit(self, provider: str) -> int | None:
        """The owner's reset in ms when the last borrow was refused for QUOTA, else ``None``.

        READ BY THE FAILOVER DRIVER beside :meth:`no_credential_reason`, so a borrowed
        login's rate limit classifies exactly like a local account's: ``kind="quota"``
        carrying the owner's stated reset, rather than the ``unknown`` the driver used
        for every broker sentence (the 2026-11-12 ``lop-remote-node-2`` incident, where
        the turn's error was labelled ``unknown:``). Only ``quota_blocked`` qualifies:
        it is the owner saying its logins are resting (or this device's own cooldowns
        excluded every one). ``rate_limited`` is the BROKER's request backpressure, not
        the provider's quota, and keeps the generic class. ``0`` means quota with no
        stated reset. Same freshness rule as the sentence: only this process's last
        answer for the key, cleared by a later grant.
        """
        refusal = self._refusals.get(key_for(provider=provider))
        if refusal is None or refusal.code != "quota_blocked":
            return None
        return max(0, int(refusal.retry_after_ms or 0))

    def device_label(self) -> str:
        """This device's mesh name, for the failover driver's "no fallback on <device>".

        The turn runs here, so the chain it walks is this device's config; naming the
        device tells an operator reading a remote session on another machine WHICH
        config is missing the chain. ``""`` when unknown (the driver says "this
        device").
        """
        label_for = getattr(self._mesh, "_self_label", None)
        try:
            label = label_for() if callable(label_for) else ""
        except Exception:  # noqa: BLE001 — a label is decoration
            return ""
        return label if isinstance(label, str) else ""

    # -- the failure-accounting rung ---------------------------------------

    def rotate_sibling(
        self,
        provider: str,
        session_id: str | None,
        error: BaseException,
        api_key: str | None = None,
        block_ms: int = 60_000,
        *,
        model_id: str = "",
    ) -> bool:
        """Account for a failure WHERE THE ROW LIVES — which is the owner, for a borrow.

        ``AuthStore.rotate_sibling`` soft-deletes an invalidated credential
        (``disable_credential(cause="invalidated-token")``). Running it here against
        a borrowed credential would write that verdict into THIS device's database
        for a row it does not have — and, worse, the design's original sketch had the
        owner run it on a peer's word, which would let one bad 401 on one peer log
        the operator out of every device (finding 8, cut line unsafe item 2).

        So: a local failure delegates unchanged, and a brokered one becomes a
        REPORT. The owner decides, and this device never touches the owner's row.
        The owner also BOUNDS what a report can do (``owner.py``'s report arm): a
        quota report writes at most a short, family-scoped block, never an
        account-wide one.
        ``False`` means "no sibling of this type here", which lets the failover
        driver move on to another provider — the honest answer, because there is no
        local sibling to rotate to.
        """
        pair = self._brokered_pair_for(provider, session_id, api_key)
        if pair is None:
            return bool(
                self._local.rotate_sibling(
                    provider, session_id, error, api_key, block_ms, model_id=model_id
                )
            )
        self._note_lent_failure(pair, error, api_key)
        lent = self._lent_row_for(pair, api_key)
        outcome = self._report_failure(
            pair[0],
            error=error,
            session_id=session_id or "",
            model_id=model_id,
            # THE FAILING BEARER'S ROW, not the grant cache's (#3616 M1): the
            # driver's forced re-borrow before the rotation drops the cache, and a
            # report without the row id makes a hold that cannot hide only that
            # login from the next ask.
            credential_id=lent.credential_id if lent is not None else 0,
        )
        # THE HEALING RE-ASK, AND WHY IT BELONGS ON THIS LINE. A failed borrowed
        # bearer is the one moment this device knows the owner's answer may have
        # moved: the token died under us, or the owner re-signed-in after the last
        # refusal was recorded here. ``forget_refusal`` drops only THIS device's own
        # observation of that refusal — never a grant, never an authorisation — so
        # the failure surfaces stop reporting a state the operator may have just
        # fixed, and a ``quota_blocked`` short-circuit cannot swallow the turn's own
        # re-resolve (which the failover driver performs after a rotation). The dial
        # itself is answered from the owner's CURRENT login and grants, so nothing is
        # assumed: an owner that still has nothing, or a device still not permitted
        # to ask, refuses again, and that refusal's own sentence is what the session
        # then reports (``no_credential_reason``).
        forget = getattr(self._mesh, "forget_refusal", None)
        if callable(forget):
            try:
                forget(pair[0])
            except Exception:  # noqa: BLE001 — a cache repair must not fail the turn
                pass
        self._refusals.pop(pair[0], None)
        if outcome is not None:
            # THE OWNER COULD NOT REFRESH THAT LOGIN, and said so (operator ask,
            # 2026-11-08). Recorded AFTER the pop above, which is about a stale
            # refusal from an earlier borrow, not this answer. The driver's
            # re-resolve that follows asks the owner with that login hidden
            # (``client._refresh_hold_selection``): a sibling login serves and its
            # grant clears this, or the owner has nothing else and the held
            # sentence comes back as the refusal. The failover loop then ends the
            # turn on :meth:`borrowed_refresh_refusal`, not the provider's bare 401.
            self._refusals[pair[0]] = outcome
        # Still ``False``: there is no LOCAL sibling. The driver's rotation leg
        # re-resolves regardless, and the demotion noted above is what moves that
        # re-ask to another of the owner's rows on a server-side fault.
        return False

    # -- lend selection parity: receipts, anchors, demotions -----------------
    #
    # A local session keeps its warm account through a success RECEIPT, and a
    # 5xx moves it to a sibling through a DEMOTION; both live in the store that
    # owns the rows. For a borrowed row that store is the owner's, which must
    # never be written on a peer's word (F3). So the borrower keeps both for its
    # own sessions, keyed by the OWNER's real row id, and sends them with each
    # ask; the owner's selector applies them to that one resolve.

    def _receipt_store(self) -> Any:
        """The ``AccountAffinityStore`` this device's sessions already write.

        THE LOCAL STORE'S OWN INSTANCE when it has one: receipts are one JSON file
        per session holding every provider's lease, and two in-memory writers of the
        same file would each save their own view and erase the other's. A borrower
        with no local ``AuthStore`` (tests' stand-ins) roots one beside its config.
        """
        factory = getattr(self._local, "_account_affinity_store", None)
        if callable(factory):
            return factory()
        if self._receipts is None and self.config_dir is not None:
            from local_operator.providers.account_affinity import AccountAffinityStore

            self._receipts = AccountAffinityStore(Path(self.config_dir) / "auth.db")
        return self._receipts

    @staticmethod
    def _receipt_key(key: str, owner_device: str) -> str:
        # ``<key>@<owner>``, never the bare provider: an owner row id must not be
        # readable as one of this device's own rows, and a placement move to another
        # owner must not carry an anchor into a different id space.
        return f"{key}@{owner_device}"

    def _lent_for(self, provider: str, session_id: str | None, access: Any) -> _LentRow | None:
        """The owner row behind a borrowed ``access``, or ``None``.

        Bound to the immutable ACCESS: a later borrow for the same session may
        already have replaced its latest-row pointer while this request runs.
        """
        if access is None or not is_synthetic_credential_id(int(access.credential_id or 0)):
            return None
        return self._lent_access.get(access)

    def _anchor(self, key: str, session_id: str, model_id: str) -> tuple[int, int] | None:
        """This session's warm owner row, from its own receipt, for the next ask.

        The receipt is read exactly as ``AuthStore._affinity_credential_id`` reads a
        local one — same store, same lifetime/model/prefix check through ``get``,
        same endpoint rule — inside the failover driver's ``selection_context``.
        Outside one (no compatibility signature) there is no anchor, as locally.
        """
        from local_operator.providers.account_affinity import (
            current_selection_endpoint,
            current_selection_signature,
            receipt_endpoint_matches,
        )
        from local_operator.providers.auth_store import OAuthAccess

        mesh = self._mesh
        signature = current_selection_signature()
        if mesh is None or not session_id or signature is None:
            return None
        receipts = self._receipt_store()
        if receipts is None:
            return None
        receipt = receipts.get(
            session_id, self._receipt_key(key, mesh.owner_of(key)), model_id, signature
        )
        if receipt is None:
            return None
        # The endpoint rule needs the row's credential metadata, and the only
        # field a resolver reads from an OAuth lend is ``org_id`` (Codex mode is
        # credential-derived). ``_lent`` holds it for THIS process's borrows
        # only, so after a restart it is rebuilt from what was persisted: the
        # receipt names the immutable owner row (id + ``created_at``), and
        # ``org_id`` is that row's identity key, never rewritten by a refresh —
        # an org change re-creates the row — so a ``codex:responses`` receipt
        # can only have been recorded on an org-carrying row. The CURRENT
        # client still judges the endpoint, and the owner still refuses a
        # re-created, excluded, blocked or depleted row on its side.
        lent = self._lent.get((key, session_id))
        if (
            lent is not None
            and lent.credential_id == receipt.account_id
            and lent.account_created_at == receipt.account_created_at
        ):
            org_id = lent.org_id
        else:
            org_id = _RECEIPT_ORG if receipt.endpoint_mode == "codex:responses" else None
        identity = OAuthAccess(
            access_token="",
            credential_id=receipt.account_id,
            kind="oauth",
            org_id=org_id,
        )
        if not receipt_endpoint_matches(receipt, identity, current_selection_endpoint()):
            return None
        return (receipt.account_id, receipt.account_created_at)

    def _demoted(self, key: str) -> list[int]:
        """Owner rows still demoted for ``key``'s current owner; expired marks dropped."""
        mesh = self._mesh
        if mesh is None:
            return []
        marks = self._lend_demotions.get((key, mesh.owner_of(key)))
        if not marks:
            return []
        now = int(time.time() * 1000)
        for row_id in [row_id for row_id, until in marks.items() if until <= now]:
            marks.pop(row_id, None)
        return sorted(marks)

    def _note_lent_failure(
        self, pair: tuple[str, str], error: BaseException, api_key: str | None
    ) -> None:
        """The borrower's half of ``AuthStore.rotate_sibling`` for an owner row.

        Own failure ends the session's lease on that row (local: the receipt is
        invalidated), and a server-side fault demotes the row for
        ``DEPRIORITIZE_TTL_MS`` without blocking it — the provider failed, not the
        account. A usage limit is rested by ``report_sync``'s cooldown instead.
        """
        lent = self._lent_row_for(pair, api_key)
        if lent is None:
            return
        self._apply_lent_failure(pair, lent, error)

    def _lent_row_for(self, pair: tuple[str, str], api_key: str | None) -> _LentRow | None:
        """The owner row the FAILING bearer was lent from, or ``None``."""
        lent = self._lent.get(pair)
        if api_key and (lent is None or lent.access_token != api_key):
            # The FAILING bearer names the row; the session's record may already
            # describe a newer borrow (a late 529 for A after this session
            # resolved B). The failed request's access is still held by the
            # failover driver, so ``_lent_access`` maps that bearer to the row it
            # was actually lent from — no latest-session pointer involved, so
            # overlapping requests cannot attribute each other's failure. Its
            # synthetic id pins the match to this key's owner. No match means
            # nothing to attribute.
            lent = next(
                (
                    row
                    for access, row in list(self._lent_access.items())
                    if row.access_token == api_key
                    and access.credential_id == synthetic_credential_id(pair[0], row.owner_device)
                ),
                None,
            ) or next(
                (
                    row
                    for (key, _sid), row in self._lent.items()
                    if key == pair[0] and row.access_token == api_key
                ),
                None,
            )
        return lent

    def _apply_lent_failure(
        self, pair: tuple[str, str], lent: _LentRow, error: BaseException
    ) -> None:
        from local_operator.providers.auth_store import DEPRIORITIZE_TTL_MS
        from local_operator.providers.failover import is_server_side_failure

        try:
            receipts = self._receipt_store()
            if receipts is not None and pair[1]:
                receipts.invalidate(
                    pair[1],
                    self._receipt_key(pair[0], lent.owner_device),
                    account_id=lent.credential_id,
                )
        except Exception:  # noqa: BLE001 — bookkeeping must not mask the provider error
            logger.debug("could not invalidate a borrowed row's receipt", exc_info=True)
        if is_server_side_failure(error):
            marks = self._lend_demotions.setdefault((pair[0], lent.owner_device), {})
            marks[lent.credential_id] = int(time.time() * 1000) + DEPRIORITIZE_TTL_MS

    def record_account_success(
        self,
        provider: str,
        session_id: str | None,
        access: Any,
        request: Any,
        hint: Any,
        sent_at_ms: int,
        sent_monotonic: float,
    ) -> None:
        """A success receipt, for a local row as before or for the OWNER's lent row.

        A borrowed access carries a synthetic id and no ``account_created_at``, so
        the local store refuses it and no remote session could ever anchor. The
        receipt is written with the owner's real row id and creation stamp, in the
        same store and with the same validation a local receipt gets, under the
        ``<key>@<owner>`` provider key.
        """
        lent = self._lent_for(provider, session_id, access)
        if lent is None:
            local = getattr(self._local, "record_account_success", None)
            if callable(local):
                local(provider, session_id, access, request, hint, sent_at_ms, sent_monotonic)
            return
        receipts = self._receipt_store()
        if not session_id or receipts is None or lent.account_created_at <= 0:
            # An owner that predates ``account_created_at`` lends rows this device
            # cannot identify immutably, so it anchors nothing: today's lend.
            return
        receipts.record(
            session_id,
            self._receipt_key(key_for(provider=provider), lent.owner_device),
            lent.credential_id,
            lent.account_created_at,
            request.model.model_id,
            hint,
            sent_at_ms=sent_at_ms,
            sent_monotonic=sent_monotonic,
        )
        # It served: whatever fault demoted it has passed (``_clear_demotion``'s
        # rule for a local row).
        self._lend_demotions.get((key_for(provider=provider), lent.owner_device), {}).pop(
            lent.credential_id, None
        )

    def record_account_failure(
        self, provider: str, session_id: str | None, access: Any, sent_at_ms: int
    ) -> None:
        lent = self._lent_for(provider, session_id, access)
        if lent is None:
            local = getattr(self._local, "record_account_failure", None)
            if callable(local):
                local(provider, session_id, access, sent_at_ms)
            return
        receipts = self._receipt_store()
        if session_id and receipts is not None:
            receipts.invalidate(
                session_id,
                self._receipt_key(key_for(provider=provider), lent.owner_device),
                account_id=lent.credential_id,
                sent_at_ms=sent_at_ms,
            )

    def block_credential(
        self,
        credential_id: int,
        provider: str,
        block_scope: str = "",
        block_ms: int = 0,
    ) -> None:
        """A synthetic id is reported, never blocked locally.

        ``AuthStore.block_credential`` writes an ``auth_credential_blocks`` row keyed
        by ``credential_id``. For a borrowed credential the row that verdict belongs
        to is on the OWNER, so a local write would either create a block against an id
        that does not exist — or, if ids ever collided, against an unrelated local
        login. The owner's own ``block_credential`` is reached through the report
        instead (``owner.py``'s quota arm).

        ``block_scope`` TRAVELS WITH THE REPORT. ``configure._write_quota_block``
        writes ``model:fable`` for a Fable-only cap, and dropping it here made the
        owner receive an unscoped report — which the first version turned into an
        ACCOUNT-WIDE block (review round 1, F3). An unscoped report is now written
        nowhere on the owner, so losing the scope would lose the verdict; carrying
        it keeps the family block the borrower actually observed.
        """
        if is_synthetic_credential_id(credential_id):
            pair = self._brokered_pair(credential_id)
            if pair is not None and self._mesh is not None:
                self._mesh.report_sync(
                    pair[0],
                    kind="quota",
                    session_id=pair[1],
                    retry_after_ms=int(block_ms or 0),
                    block_scope=block_scope,
                )
            return
        kwargs: dict[str, Any] = {}
        if block_ms:
            kwargs["block_ms"] = block_ms
        self._local.block_credential(credential_id, provider, block_scope=block_scope, **kwargs)

    def _brokered_pair_for(
        self, provider: str, session_id: str | None, api_key: str | None
    ) -> tuple[str, str] | None:
        """Which brokered credential a failure belongs to, or ``None`` for a local one.

        Three ways in, and each exists for a real caller: the recorded synthetic id
        for this ``(provider, session)`; a bearer this device is holding a grant for;
        and the provider naming a remote owner with no local row at all. The last one
        matters because a 401 can arrive before any grant was recorded — the provider
        answered the owner's bearer, and this device has no local credential to blame.
        """
        key = key_for(provider=provider)
        if self._mesh is None:
            return None
        recorded = self._brokered.get((key, session_id or ""))
        if recorded is not None and is_synthetic_credential_id(recorded):
            return (key, session_id or "")
        if api_key:
            found = self._mesh.grants.find_by_token(key, api_key)
            if found is not None:
                return found
        if self._local_has_rows(provider):
            return None
        if self._mesh.should_borrow(key):
            return (key, session_id or "")
        return None

    def _local_has_rows(self, provider: str) -> bool:
        try:
            return bool(self._local.list_credentials(provider))
        except Exception:  # noqa: BLE001 — an unreadable store is not "has rows"
            return True

    def _report_failure(
        self,
        key: str,
        *,
        error: BaseException,
        session_id: str,
        model_id: str,
        credential_id: int = 0,
    ) -> BrokerError | None:
        """Classify the provider's own error and report it, using the driver's helpers.

        The classification is the failover driver's, not this module's: the same
        ``is_invalidated_credential_error`` / ``retry_after_ms_from_error`` the local
        rotation uses, so a 401 is a 401 on both sides. Inventing a second classifier
        here would let the two disagree about what an error means.
        """
        if self._mesh is None:
            return None
        from local_operator.providers.failover import retry_after_ms_from_error

        kind = report_kind_for(error)
        # THE DROP COMES AFTER THE REPORT (review round 1, Q1). ``report_sync`` reads
        # the failing bearer's row id FROM THE GRANT CACHE and only then drops it; a
        # drop first erased that evidence, the id left the frame as ``0``, and the
        # owner fell back to its first-row pick — measured on a two-row owner, a
        # report about the LENT row refreshed the never-lent one instead. The drop
        # still runs unconditionally: ``report_sync`` drops before dialling, and this
        # explicit one also covers its early return when this device is no longer a
        # holder — so the failed bearer is never served again either way.
        fields: dict[str, Any] = {}
        if credential_id:
            # Only when known, so a client (or stand-in) predating the field sees
            # exactly the call it always saw.
            fields["credential_id"] = credential_id
        outcome = self._mesh.report_sync(
            key,
            kind=kind,
            session_id=session_id,
            model_id=model_id,
            retry_after_ms=int(retry_after_ms_from_error(error) or 0),
            **fields,
        )
        self._mesh.grants.drop(key, session_id)
        # Only the client's refusal type is believed: an older or stand-in client
        # returns ``None`` and keeps the pre-existing silent report.
        return outcome if isinstance(outcome, BrokerError) else None

    # -- the read-through surface keyed by credential_id --------------------

    def get_credential(self, credential_id: int) -> Any:
        """A synthetic descriptor for a brokered id, the real row otherwise.

        The descriptor is what ``configure.py`` needs in order to name the
        credential it resolved: an id, a provider and a type. It carries NO ``data``
        — the payload is the owner's, and a borrower that materialised it here would
        be holding the row it was refused.
        """
        if not is_synthetic_credential_id(credential_id):
            return self._local.get_credential(credential_id)
        pair = self._brokered_pair(credential_id)
        if pair is None:
            return None
        from local_operator.providers.auth_store import StoredCredential

        key = pair[0]
        provider = mcp_provider_label(key) if is_mcp_key(key) else key
        return StoredCredential(
            id=credential_id,
            provider=provider,
            credential_type="oauth",
            data={},
            disabled_cause=None,
            identity_key=None,
        )

    def is_blocked(self, credential_id: int, provider: str) -> bool:
        if is_synthetic_credential_id(credential_id):
            return False
        return bool(self._local.is_blocked(credential_id, provider))

    def is_blocked_for_model(self, credential_id: int, provider: str, model_id: str) -> bool:
        """A borrow is never blocked here: the owner's own row carries the verdict.

        Answering ``True`` from a stale local cache would take a working credential
        out of THIS device's cascade for a block the owner may already have cleared;
        the owner refuses per request anyway, and its refusal is authoritative.
        """
        if is_synthetic_credential_id(credential_id):
            return False
        return bool(self._local.is_blocked_for_model(credential_id, provider, model_id))

    def clear_blocks_for_model(self, credential_id: int, provider: str, model_id: str) -> None:
        if is_synthetic_credential_id(credential_id):
            return
        self._local.clear_blocks_for_model(credential_id, provider, model_id)

    def deprioritize_credential(self, provider: str, credential_id: int) -> None:
        if is_synthetic_credential_id(credential_id):
            return
        self._local.deprioritize_credential(provider, credential_id)

    def session_credential_id(self, provider: str, session_id: str | None) -> int | None:
        local = self._local.session_credential_id(provider, session_id)
        if local is not None:
            return local
        recorded = self._brokered.get((key_for(provider=provider), session_id or ""))
        if recorded is not None:
            return recorded
        return self._synthetic_for_provider(provider)

    def pin_session_credential(
        self, provider: str, session_id: str | None, credential_id: int
    ) -> None:
        """Pin a brokered credential for the life of THIS PROCESS only.

        ``AuthStore.pin_session_credential`` writes an IN-MEMORY sticky pointer, so a
        synthetic id can live there harmlessly — and it must, because the session path
        uses sticky resolution to keep a turn on the account it is already
        transacting with. There is nothing durable to write and nothing to un-write: the
        mapping is (provider, session) → synthetic id, and the synthetic id is
        recomputed from the placement on the next turn.
        """
        if is_synthetic_credential_id(credential_id):
            pair = self._brokered_pair(credential_id)
            if pair is not None:
                self._brokered[(key_for(provider=provider), session_id or "")] = credential_id
            return
        self._local.pin_session_credential(provider, session_id, credential_id)

    def release_session_credential(self, provider: str, session_id: str | None) -> None:
        self._local.release_session_credential(provider, session_id)
        self._brokered.pop((key_for(provider=provider), session_id or ""), None)

    def list_credentials(
        self, provider: str | None = None, include_disabled: bool = False
    ) -> list[Any]:
        """Local rows, PLUS a descriptor for each key this device may borrow.

        The synthetic rows are what make the "why is there no bearer" surface able to
        answer at all: without them a borrowed provider looks like a provider the
        device has never heard of, which is the state this slice exists to remove.
        They carry ``identity_key=None`` and no ``data`` (see ``get_credential``).
        """
        rows = list(self._local.list_credentials(provider, include_disabled))
        if self._mesh is None or self._mesh.placement is None:
            return rows
        from local_operator.providers.auth_store import StoredCredential

        for key in self._mesh.placement.borrowable_keys(self._mesh.self_device):
            entry = self._mesh.placement.entry(key)
            if entry is None:
                continue
            label = mcp_provider_label(key) if is_mcp_key(key) else key
            if provider is not None and label != provider:
                continue
            rows.append(
                StoredCredential(
                    id=synthetic_credential_id(key, entry.owner_device),
                    provider=label,
                    credential_type="oauth",
                    data={},
                    disabled_cause=None,
                    identity_key=None,
                )
            )
        return rows

    async def list_oauth_accesses(self, provider: str) -> list[Any]:
        """LOCAL accesses only, deliberately.

        A borrowed bearer is not a local access: ``list_oauth_accesses`` feeds the
        usage panel, and a usage fetch is a request the OWNER already makes and
        reports. Listing the borrow here would make this device spend the owner's
        quota a second time to learn a number the owner publishes, and it would
        report a token with no local row behind it as though one existed.
        """
        return list(await self._local.list_oauth_accesses(provider))

    async def ensure_oauth_fresh(self, credential_id: int) -> dict[str, Any] | None:
        """Never refreshes a borrow, because a borrow has no refresh token.

        ``None`` is the same answer the local store gives for a row it does not have,
        and it is the truthful one: this device cannot make a borrowed bearer
        fresher. The owner is asked again on the next borrow instead, and its own
        grant TTL bounds how stale this device's copy can be.
        """
        if is_synthetic_credential_id(credential_id):
            return None
        return await self._local.ensure_oauth_fresh(credential_id)

    async def ensure_oauth_fresh_or_raise(self, credential_id: int) -> dict[str, Any] | None:
        if is_synthetic_credential_id(credential_id):
            return None
        return await self._local.ensure_oauth_fresh_or_raise(credential_id)

    def grant_is_dead(self, credential_id: int) -> bool:
        if is_synthetic_credential_id(credential_id):
            return False
        return bool(self._local.grant_is_dead(credential_id))

    def send_unconfirmed(self, credential_id: int, refresh_token: str | None = None) -> bool:
        if is_synthetic_credential_id(credential_id):
            return False
        return bool(self._local.send_unconfirmed(credential_id, refresh_token))

    def delete_credentials_for_provider(
        self, provider: str, disabled_cause: str = "logged-out"
    ) -> int:
        """Local rows only, and that is the point.

        ``/logout`` on this device must not be able to delete the OWNER's row. A
        shared credential is un-shared by its owner (``credential revoke``), and a
        borrower's logout drops its cached bearer without touching the login it was
        borrowing.

        THE SIGNATURE IS ``AuthStore``'s, keyword included: both callers
        (``ProviderController.logout`` and ``auth_cli``) pass ``disabled_cause``, and
        the first version's narrower signature raised ``TypeError`` there (review
        round 1, F5).
        """
        self._drop_borrowed(provider)
        return int(
            self._local.delete_credentials_for_provider(provider, disabled_cause=disabled_cause)
        )

    def _drop_borrowed(self, provider: str) -> None:
        """Drop this device's cached borrows for ``provider``.

        ``self._brokered`` is keyed by ``(key, session_id)`` PAIRS, not by key: the
        first version of this loop iterated the dict and called ``startswith`` on what
        it got, which is a ``tuple`` — an ``AttributeError`` on a cold path nobody
        exercises until a logout, which is the kind of defect a type checker finds and
        a happy-path test does not. So the key is taken from the pair.
        """
        if self._mesh is None:
            return
        wanted = key_for(provider=provider)
        keys = {wanted}
        keys.update(pair[0] for pair in self._brokered if pair[0] == wanted)
        for key in keys:
            self._mesh.grants.drop(key)
        for pair in [p for p in self._brokered if p[0] == wanted]:
            self._brokered.pop(pair, None)

    # -- pass-through -------------------------------------------------------

    @property
    def mesh_client(self) -> CredentialSource | None:
        """The broker client when this device borrows, else ``None``.

        The seam MCP reads (``mcp/manager.py``'s ``_build_oauth_auth``): the presence
        of this client IS the statement that the device may broker, so a manager that
        finds it ``None`` takes exactly the path it took before this slice existed.
        Public rather than a private reach-through because it is the one thing that
        decides which of the two MCP auth shapes is built.
        """
        return self._mesh

    @property
    def db_path(self) -> Path:
        return self._local.db_path

    @property
    def local(self) -> Any:
        """The wrapped store, for a caller that must know which side answered."""
        return self._local

    def close(self) -> None:
        self._mesh_close()
        self._local.close()

    def _mesh_close(self) -> None:
        # Closing a never-borrowing session must not construct a new client.
        if self._mesh_delegate is not None:
            self._mesh_delegate.close()

    def __getattr__(self, name: str) -> Any:
        """Everything else goes to the local store.

        DOCUMENTED RATHER THAN IMPLICIT, because it is load-bearing: it is what makes
        the wrapper a structural superset of ``AuthStore`` for code written before or
        after this slice, so a method added to the store cannot make the mesh-aware
        path raise ``AttributeError`` on the first turn that needs it. The methods
        with brokered behaviour are all defined ABOVE, so a call only reaches here
        when the answer is genuinely the local one.
        """
        local = self.__dict__.get("_local")
        if local is None:  # pragma: no cover - during unpickling/copy, never in a turn
            raise AttributeError(name)
        return getattr(local, name)


def report_kind_for(error: BaseException) -> str:
    """What a borrower tells the owner a provider said. The FAILOVER DRIVER's classes.

    The same predicates ``AuthStore.rotate_sibling`` branches on, in the same order,
    so the owner hears what its own rotation would have concluded. The first version
    sent ``quota`` for EVERY non-invalidation error, so a provider 529 overload
    arrived as quota exhaustion and blocked the owner's login for a fault no
    credential caused (review round 1, F3).

    * ``invalid`` — an explicit revocation (``invalid_grant``, ``token_revoked``);
    * ``unavailable`` — the provider failed (5xx/529, timeout): never a block;
    * ``quota`` — a usage limit (429 / an exhausted-quota body);
    * ``unauthorized`` — any other auth refusal: the owner may refresh, once;
    * ``failed`` — anything else: audited on the owner and changes nothing.
    """
    from local_operator.providers.failover import (
        classify_provider_error,
        is_invalidated_credential_error,
        is_server_side_failure,
        is_usage_limit_error,
    )

    if is_invalidated_credential_error(error):
        return "invalid"
    if is_server_side_failure(error):
        return "unavailable"
    if is_usage_limit_error(error):
        return "quota"
    if classify_provider_error(error) == "auth":
        return "unauthorized"
    return "failed"


def mcp_provider_label(key: str) -> str:
    """The provider string a synthetic ``mcp:<url>`` credential reports.

    ``mcp-oauth`` is the provider the real MCP rows use
    (``mcp/auth.py MCP_OAUTH_PROVIDER``), so a borrowed MCP credential reports the
    same provider as a local one and the session path's provider matching keeps
    working.
    """
    return "mcp-oauth"


def _still_borrowing(mesh: Any, key: str, owner: str) -> bool:
    """T4 + T5 of :meth:`MeshAwareAuthStore.owner_wait_hint`, re-read on every poll."""
    if not mesh.should_borrow(key) or not mesh.self_membership_active():
        return False
    return not mesh.state.held_policy_refusal(key, owner)


@dataclasses.dataclass
class _OwnerWait:
    """One turn's wait for an absent owner (PR-D). Keyless: no bearer, no grant.

    :meth:`poll` is file reads only (the member table, placement, observations),
    run off the event loop by the driver. It never dials, never touches the grant
    cache, and never moves a lease; the driver's single loop-back sweep is the only
    ask that follows it.
    """

    mesh: Any
    key: str
    owner: str
    owner_label: str
    baseline_seen_at: float | None
    heard_at: float
    bound_s: float
    poll_s: float

    def poll(self) -> str:
        """``returned``, ``ineligible`` (sweep now: the real answer is waiting) or ``waiting``."""
        try:
            if not _still_borrowing(self.mesh, self.key, self.owner):
                return "ineligible"
            seen = self.mesh.owner_seen_at(self.owner)
        except Exception:  # noqa: BLE001 — an unreadable proof ends the wait, never extends it
            return "ineligible"
        # STRICTLY AFTER THE SILENCE WAS HEARD, not merely after the stamp read then:
        # the relay also force-writes the LAST frame time when a link closes, and a
        # throttled stamp can lag that by up to ``LAST_SEEN_PERSIST_S``, so a close
        # landing after the refusal could otherwise read as a return. A frame newer
        # than the moment the owner was found silent is the owner speaking again.
        floor = max(self.baseline_seen_at or 0.0, self.heard_at)
        return "returned" if seen is not None and seen > floor else "waiting"

    def expired_reason(self, waited_s: float) -> str:
        """The owner-offline sentence, saying how long this turn waited."""
        from local_operator.network.credentials.messages import (
            render_owner_wait_expired,
        )

        last_seen: float | None = None
        with contextlib.suppress(Exception):
            last_seen = self.mesh.owner_last_seen_s(self.owner)
        return render_owner_wait_expired(
            self.key, self.owner_label, waited_s, last_seen, f"lop login {self.key}"
        )
