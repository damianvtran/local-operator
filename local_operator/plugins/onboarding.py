"""First-party enable/connect orchestration shared by interactive hosts.

The host proves authority and supplies a private local browser handoff. This
service never accepts install sources, client settings or raw OAuth scopes from
an agent, and its receipts contain no account identities or OAuth material.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from local_operator.config_writer import nonblocking_file_claim
from local_operator.plugins.accounts import PluginAccountError, list_accounts
from local_operator.plugins.builtins import BUILTIN_PLUGIN_IDS
from local_operator.plugins.catalog import get_curated_plugin
from local_operator.plugins.oauth import (
    GoogleBrokerDisabledError,
    connect_new_plugin_account,
)
from local_operator.plugins.store import PluginStore, PluginStoreError
from local_operator.providers.oauth.callback_server import (
    ConfigurationError,
    LoginCallbacks,
    LoginCancelledError,
    LoginDeniedError,
    LoginTimeoutError,
)

if TYPE_CHECKING:
    from local_operator.harness.types import AbortSignal

logger = logging.getLogger(__name__)

DEFAULT_MAIL_BUNDLES = {"google-workspace": "gmail_read_draft", "microsoft-365": "mail_read_draft"}
OPTIONAL_BUNDLES = {
    "google-workspace": ("gmail_send", "calendar_readonly", "calendar", "drive"),
    "microsoft-365": ("mail_send", "calendar", "onedrive", "sharepoint"),
}
_MISSING_CONFIG = {
    "google-workspace": (
        "Google OAuth needs working broker discovery or an operator-configured Google OAuth "
        "client. See guide://plugins."
    ),
    "microsoft-365": (
        "Microsoft OAuth could not start. Check local loopback and any custom Entra client "
        "settings. See guide://plugins."
    ),
}
_MOUNT_CONFLICTS = {
    "shadowed": "A same-name MCP server takes precedence. Nothing was replaced. See guide://mcp.",
    "suppressed": "This session's MCP policy disables the native tools. See guide://mcp.",
    "unavailable": (
        "This session cannot mount native MCP tools. "
        "Try in a local desktop/TUI session with MCP enabled."
    ),
    "starting": "MCP tools are still starting. Ask to run setup again when the session is ready.",
}
LOCAL_BROWSER_REQUIRED = (
    "No sign-in is waiting. Open a local Local Operator desktop or TUI session on the machine "
    "with your browser and ask to connect again. Do not paste a sign-in link, callback or "
    "code into chat."
)


class _BrowserNotOpened(RuntimeError):
    """The host could not launch a browser; don't park the loopback listener."""


def _bundle_satisfied(plugin_id: str, bundle: str, granted_bundles: Sequence[str]) -> bool:
    if bundle in granted_bundles:
        return True
    # Full Google Calendar access strictly includes read-only Calendar access.
    return (
        plugin_id == "google-workspace"
        and bundle == "calendar_readonly"
        and "calendar" in granted_bundles
    )


def _reply(plugin_id: str, state: str, message: str, **facts: Any) -> dict[str, Any]:
    return {"plugin": plugin_id, "state": state, "message": message, **facts}


def _mount_facts(plugin_id: str, mount: str) -> dict[str, str]:
    facts = {"mount": mount}
    if mount == "mounted":
        facts["mcp_resource"] = f"mcp://{plugin_id}"
    return facts


def list_native_plugins(
    config_root: Path, inspect_mcp: Callable[[str, bool], str]
) -> list[dict[str, Any]]:
    """Two curated records, no user plugin manifests or credential payloads."""
    state = PluginStore(config_root).load_state(strict=True)
    rows: list[dict[str, Any]] = []
    for plugin_id in BUILTIN_PLUGIN_IDS:
        entry = get_curated_plugin(plugin_id)
        if entry is None or entry.kind != "builtin":
            continue
        accounts = list_accounts(plugin_id, config_root=config_root)
        connected = sum(account.status == "connected" for account in accounts)
        ready = any(
            account.status == "connected" and DEFAULT_MAIL_BUNDLES[plugin_id] in account.bundles
            for account in accounts
        )
        flag = state.builtins.get(plugin_id)
        enabled = flag.enabled if flag is not None else bool(accounts)
        rows.append(
            {
                "plugin": plugin_id,
                "name": entry.name,
                "enabled": enabled,
                "state": "available" if not enabled else "connected" if ready else "needs_oauth",
                "connected_accounts": connected,
                "default_bundle": DEFAULT_MAIL_BUNDLES[plugin_id],
                "optional_bundles": list(OPTIONAL_BUNDLES[plugin_id]),
                **_mount_facts(plugin_id, inspect_mcp(plugin_id, False)),
            }
        )
    return rows


async def setup_native_plugin(
    plugin_id: str,
    *,
    operation: Literal["install", "connect"],
    config_root: Path,
    inspect_mcp: Callable[[str, bool], str],
    open_browser: Callable[[str], Awaitable[bool]] | None = None,
    add_account: bool = False,
    optional_bundles: Sequence[str] = (),
    signal: AbortSignal | None = None,
    on_browser_opened: Callable[[], Awaitable[None]] | None = None,
    validate_current_owner: Callable[[], bool] | None = None,
    confirm_disclosure: Callable[[Sequence[str]], Awaitable[str | None]] | None = None,
) -> dict[str, Any]:
    """Enable just the requested built-in and, when asked, add one OAuth account.

    ``open_browser`` must only range over the host's own browser/loopback. Hosts
    without that route must pass None, not a handler that prints OAuth data to
    a transcript. Successful account callbacks stay entirely in the shared flow.
    """
    if plugin_id not in BUILTIN_PLUGIN_IDS or operation not in {"install", "connect"}:
        return {
            "state": "invalid_request",
            "message": "Only the two curated native plugins are supported.",
        }
    if (operation != "connect" and (add_account or optional_bundles)) or any(
        bundle not in OPTIONAL_BUNDLES[plugin_id] for bundle in optional_bundles
    ):
        return _reply(
            plugin_id,
            "invalid_request",
            "Choose only supported optional bundles for this provider's connect operation.",
        )
    if signal is not None and signal.aborted:
        return _reply(plugin_id, "cancelled", "Setup was cancelled before it began.")

    try:
        mount = inspect_mcp(plugin_id, False)
        if mount in _MOUNT_CONFLICTS:
            return _reply(plugin_id, mount, _MOUNT_CONFLICTS[mount], mount=mount)
        # Cross-process, not asyncio.Lock: two session runtimes can share a
        # profile. Never hold the config write lock while the user is signing in.
        with nonblocking_file_claim(config_root / ".plugin-onboarding.lock") as claimed:
            if not claimed:
                return _reply(
                    plugin_id,
                    "in_progress",
                    "Another session is setting up a plugin. Finish or cancel that setup first.",
                )
            return await _setup_claimed(
                plugin_id,
                operation,
                config_root,
                inspect_mcp,
                open_browser,
                add_account,
                optional_bundles,
                signal,
                on_browser_opened,
                validate_current_owner,
                confirm_disclosure,
            )
    except PluginStoreError:
        return _reply(
            plugin_id,
            "failed",
            "Could not safely read or update the plugin settings. See guide://plugins before "
            "retrying.",
        )
    except Exception as exc:  # noqa: BLE001 — never emit OAuth/config exception text
        logger.debug("Native plugin setup failed (%s)", type(exc).__name__)
        return _reply(
            plugin_id,
            "failed",
            "Could not finish plugin setup. Check status with plugins op=list before retrying.",
        )


async def _setup_claimed(
    plugin_id: str,
    operation: Literal["install", "connect"],
    root: Path,
    inspect_mcp: Callable[[str, bool], str],
    open_browser: Callable[[str], Awaitable[bool]] | None,
    add_account: bool,
    optional_bundles: Sequence[str],
    signal: AbortSignal | None,
    on_browser_opened: Callable[[], Awaitable[None]] | None,
    validate_current_owner: Callable[[], bool] | None,
    confirm_disclosure: Callable[[Sequence[str]], Awaitable[str | None]] | None = None,
) -> dict[str, Any]:
    store = PluginStore(root)
    baseline = store.load_state(strict=True).builtins.get(plugin_id)
    accounts = list_accounts(plugin_id, config_root=root)
    minimum = DEFAULT_MAIL_BUNDLES[plugin_id]
    requested = [minimum, *dict.fromkeys(optional_bundles)]
    usable = [a for a in accounts if a.status == "connected" and minimum in a.bundles]

    def result(
        state: str,
        message: str,
        *,
        changed: bool = False,
        activation: str | None = None,
        mount: str | None = None,
        **facts: Any,
    ) -> dict[str, Any]:
        if mount is None:
            mount = inspect_mcp(plugin_id, False)
        flag = store.load_state(strict=True).builtins.get(plugin_id)
        enabled = (
            flag.enabled if flag is not None else bool(list_accounts(plugin_id, config_root=root))
        )
        if activation is not None:
            # Use both observations. A completed OAuth grant is not proof
            # that Settings still allows this session to publish native tools.
            if activation == "disabled" or mount == "disabled" or not enabled:
                if not enabled and mount != "disabled":
                    # Settings changed after the last inspection; give the
                    # registry the new veto too, not just the outgoing receipt.
                    inspect_mcp(plugin_id, False)
                prefix = "" if state == "installed" else f"{message} "
                message = (
                    f"{prefix}The plugin is disabled in Settings; no native tools were mounted."
                )
                state = mount = "disabled"
            else:
                conflict = mount if mount in _MOUNT_CONFLICTS else activation
                if conflict in _MOUNT_CONFLICTS:
                    state = mount = conflict
                    message = f"{message} {_MOUNT_CONFLICTS[conflict]}"
        if mount == "disabled":
            enabled = False
        return _reply(
            plugin_id,
            state,
            message,
            enabled=enabled,
            installed_now=changed and enabled,
            **_mount_facts(plugin_id, mount),
            **facts,
        )

    def finish(state: str, message: str, **facts: Any) -> dict[str, Any]:
        prefix = "" if state == "installed" else f"{message} "
        mount = inspect_mcp(plugin_id, False)
        if mount in _MOUNT_CONFLICTS:
            return result(mount, f"{prefix}{_MOUNT_CONFLICTS[mount]}", mount=mount, **facts)
        enabled, changed = store.enable_builtin_for_setup(plugin_id, baseline=baseline)
        activation = inspect_mcp(plugin_id, True) if enabled else "disabled"
        return result(state, message, changed=changed, activation=activation, **facts)

    if operation == "install":
        return finish(
            "installed",
            "Built-in plugin enabled.",
            account_state="connected" if usable else "needs_oauth",
        )
    if usable and not add_account:
        # Report the default's actual permissions; do not silently repair it,
        # upgrade a grant, or switch the operator's default account.
        default = accounts[0]
        missing = [
            bundle
            for bundle in requested
            if not _bundle_satisfied(plugin_id, bundle, default.bundles)
        ]
        if default.status != "connected" or minimum in missing:
            return finish(
                "needs_oauth",
                "The default account lacks usable mail access. Select a different connected "
                "account that has mail access. No grant was changed.",
                account_state=default.status,
                missing_bundles=missing,
            )
        message = "A connected account already exists; no sign-in was started."
        if missing:
            message += (
                " Use a different account with that access, or explicitly ask to connect "
                "another account and name the missing access. This tool cannot upgrade a grant."
            )
        return finish("connected", message, account_state=default.status, missing_bundles=missing)

    if open_browser is None:
        return result("unavailable_browser", LOCAL_BROWSER_REQUIRED)

    # Prominent pre-consent disclosure gate before starting a new Google
    # Workspace OAuth browser sign-in. Runs only when sign-in will actually
    # launch (never on install, already-connected short-circuit, or absent
    # browser). Returning a non-empty refusal message fails closed.
    if plugin_id == "google-workspace" and confirm_disclosure is not None:
        refusal = await confirm_disclosure(requested)
        if refusal is not None:
            return result("denied", refusal)
        if (signal is not None and signal.aborted) or (
            validate_current_owner is not None and not validate_current_owner()
        ):
            return result("cancelled", "Sign-in was cancelled. No new account was connected.")

    callback_launch_url: str | None = None

    def remember_launch(*, launch_url: str | None, **_: Any) -> None:
        nonlocal callback_launch_url
        callback_launch_url = launch_url

    # The browser opens the local redirect, not an authorization URL carrying
    # state/challenge in the launcher's argv or any intermediate tool event.
    async def launch(_auth_url: str, **_: Any) -> None:
        assert open_browser is not None
        if (signal is not None and signal.aborted) or (
            validate_current_owner is not None and not validate_current_owner()
        ):
            raise LoginCancelledError()
        if callback_launch_url is None or not await open_browser(callback_launch_url):
            raise _BrowserNotOpened()
        if on_browser_opened is not None:
            await on_browser_opened()

    try:
        addition = await connect_new_plugin_account(
            plugin_id,
            bundles=requested,
            required_bundle=minimum,
            callbacks=LoginCallbacks(on_flow_details=remember_launch, on_auth_url=launch),
            # This browser path fails fast if no launcher is available; don't
            # fall back to the base flow's best-effort synchronous opener.
            open_browser=lambda _url: None,
            validate_current_owner=validate_current_owner,
            config_root=root,
            signal=signal,
        )
    except _BrowserNotOpened:
        return result("unavailable_browser", LOCAL_BROWSER_REQUIRED)
    except GoogleBrokerDisabledError:
        return result(
            "unavailable_config",
            "Gmail sign-in isn’t available in this installation. No browser was opened. "
            "See guide://plugins for administrator setup options.",
            reason="broker_disabled",
        )
    except ConfigurationError:
        if callback_launch_url is not None:
            return result("failed", "The provider sign-in could not complete. See guide://plugins.")
        return result("unavailable_config", _MISSING_CONFIG[plugin_id])
    except LoginDeniedError:
        return result(
            "declined", "The provider declined authorization. No new account was connected."
        )
    except LoginCancelledError:
        return result("cancelled", "Sign-in was cancelled. No new account was connected.")
    except PluginAccountError as exc:
        if exc.code != "insufficient_mail_grant":
            raise
        return result(
            "needs_oauth",
            "The provider did not grant the mail access needed to connect. No account was "
            "saved. Ask to connect again and allow the required mail access.",
            missing_bundles=[minimum],
        )
    except LoginTimeoutError:
        return result(
            "failed",
            "No browser callback arrived before sign-in expired. Retry from the local desktop "
            "or TUI; never paste the callback into chat.",
        )
    except Exception as exc:  # noqa: BLE001 — provider errors may carry secrets
        logger.debug("Native plugin OAuth failed (%s)", type(exc).__name__)
        return result(
            "failed",
            "The provider sign-in did not finish. No connected account was confirmed; see "
            "guide://plugins before retrying.",
        )

    account = addition.summary
    missing = [
        bundle for bundle in requested if not _bundle_satisfied(plugin_id, bundle, account.bundles)
    ]
    facts: dict[str, Any] = {
        "existing_account": not addition.added,
        "account_state": "disabled" if addition.disabled else account.status,
        "missing_bundles": missing,
    }
    if account.status != "connected" or minimum in missing:
        return result(
            "needs_oauth",
            "The selected account does not have usable mail access. Its existing grant was "
            "not replaced. To connect a different account, ask for another account and choose "
            "a different sign-in in the browser.",
            **facts,
        )
    message = (
        "Provider sign-in finished."
        if addition.added
        else "Selected account already exists; its grant was not replaced."
    )
    if missing:
        message += (
            " Use a different account with that access, or explicitly ask to connect "
            "another account and name the missing access. This tool cannot upgrade a grant."
        )
    return finish("connected", message, **facts)
