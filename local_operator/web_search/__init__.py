"""Load-balanced web search for Local Operator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# Keep package import pydantic-free so ``local_operator.cli.build_cli_parser``
# can import ``local_operator.web_search.cli.add_search_subparser`` without
# compiling web-search Pydantic models on every CLI invocation.
from local_operator.web_defaults import WEB_SEARCH_PROVIDER_IDS as PROVIDER_IDS

if TYPE_CHECKING:
    from local_operator.web_search.models import SearchProviderId as SearchProviderId

__all__ = ["PROVIDER_IDS", "SearchProviderId"]


def __getattr__(name: str) -> Any:
    if name == "SearchProviderId":
        from local_operator.web_search.models import SearchProviderId

        globals()[name] = SearchProviderId
        return SearchProviderId
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
