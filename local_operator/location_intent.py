"""Deterministic location-relevance predicate (pure stdlib, zero imports).

ONE definition shared by two independent readers:

- ``memory_capture._session_tail`` boosts its memory-suggestion probe for a
  location-dependent question (a saved location fact is the missing input);
- ``session_factory._places_recommendation`` appends the inline
  ``guide://places`` rule so the model checks saved location before asking the
  user for a city or pricing without one.

The tail runs this on EVERY model call, and ``memory_capture`` is imported on
cold paths that must not pull in httpx, an ``AuthStore`` or the places broker —
so this module imports NOTHING but ``re``.

Conservative by design: this is a recommendation trigger, not a hard rule. A
false positive costs one advisory line on a session that holds ``places``;
false negatives are the quiet default. Local prices/tax/labour/availability
vary by location, so a cost question about a local service IS location-dependent
even without "near me" — that is the whole BMW "how expensive is the repair"
case this exists for.
"""

from __future__ import annotations

import re

#: Explicit spatial intent: the user is asking about somewhere, distance,
#: travel or what is around them. Each arm is a phrase, not a bare noun, so
#: developer prose ("local", "route", "distance") stays quiet.
_SPATIAL = re.compile(
    r"(?i)(?:"
    # near / around / close to the speaker
    r"\bnear(?:by)?\s+(?:me|here|us)\b"
    r"|\bnearby\b"
    r"|\baround\s+(?:me|here|us)\b"
    r"|\b(?:close|next|right)\s+(?:to|by)\s+(?:me|us|here)\b"
    r"|\b(?:closest|nearest)\b"
    # distance / travel questions, guarding progress idioms ("how far along is PR 123")
    r"|\bhow\s+far\b(?!\s+(?:along|into|through|behind|ahead|off|out|past|in)\b)"
    r"|\bdistance\s+(?:from|to)\b"
    r"|\b(?:driving|walking|travel|commute|straight[- ]line)\s+distance\b"
    # directions / routing / travel time
    r"|\bdirections?\s+(?:to|from)\b"
    r"|\b(?:get|give|show|need|want|find|ask\s+for)\s+(?:me\s+)?(?:the\s+)?directions\b"
    r"|\broute\s+(?:to|from|between|via|home|there|here)\b"
    r"|\b(?:get|find|plan|show|plot|give\s+me)\s+(?:a\s+|the\s+|me\s+)?route\b"
    r"|\b(?:drive|driving|walk|walking|transit|bike|biking|cycling|travel|commute)"
    r"\s+(?:time|distance|there|from|to)\b"
    r"|\b(?:how\s+(?:do|can|should|would)\s+(?:i|we)\s+(?:get|drive|walk|reach)\s+(?:to|from))\b"
    r"|\btravel\s+time\b"
    r"|\beta\b"
    # local discovery
    r"|\bwhere\s+(?:can|could|should|would|do)\s+(?:i|we)\s+"
    r"(?:find|get|buy|eat|grab|go|stay|park|book|rent|shop)\b"
    r"|\bwhere\s+to\s+(?:find|eat|stay|park|shop)\b"
    r"|\b(?:in|around|near|to|of)\s+my\s+"
    r"(?:area|city|neighbou?rhood|town|region|zip|postal\s+code|county|province|state)\b"
    r"|\bmy\s+(?:area|city|neighbou?rhood|town|region|zip|postal\s+code)\b"
    # "local" only as a local-business adjective/domain, never "local tests"
    r"|\blocal\s+(?:business(?:es)?|services?|shops?|stores?|restaurants?|cafes?|cafés?"
    r"|dealers?|mechanics?|prices?|costs?|rates?|market|listings?|options?|places?"
    r"|area|neighbou?rhood|tax(?:es)?|lawyers?|dentists?|doctors?|clinics?|gyms?"
    r"|schools?|rentals?|guides?|attractions?|events?)\b"
    # the user's own location named explicitly ("based on my location")
    r"|\b(?:my|our)\s+location\b"
    r"(?!\s+(?:parser|field|schema|service|code|module|class|function|test|api|"
    r"endpoint|table|store|handler)\b)"
    r")"
)

#: Money/price wording. Paired with :data:`_LOCAL_SERVICE` below: a price alone
#: is a code/billing question ("what is the cost of a GPU token"), a local
#: service alone is a how-to ("fix this unit test"); only the pair is the
#: location-dependent local-price question.
_PRICE = re.compile(
    r"(?i)\b(?:prices?|priced|pricing|costs?|costly|expensive|inexpensive|"
    r"cheap|cheaper|cheapest|quotes?|estimates?|fees?|rates?|charges?|"
    r"how\s+much(?:\s+(?:is|are|does|do|would|will|for))?)\b"
)

#: Local services, trades and markets whose prices/availability vary by place.
_LOCAL_SERVICE = re.compile(
    r"(?i)\b(?:repairs?|repairing|fix(?:es|ing)?|maintenance|mechanics?|garages?|"
    r"dealers?(?:hip)?|shops?|stores?|restaurants?|cafes?|cafés?|salons?|"
    r"hairdressers?|barbers?|dentists?|doctors?|clinics?|hospitals?|plumbers?|"
    r"electricians?|contractors?|cleaners?|hotels?|motels?|parking|rent(?:al|als)?|"
    r"gyms?|lawyers?|attorneys?|tutors?|tutoring|delivery|grocer(?:y|ies)|"
    r"supermarkets?|pharmac(?:y|ies)|taxi(?:s)?|movers?|insurance|labou?r|"
    r"tires?|tyres?|oil\s+changes?|exhaust|veterinarians?|childcare|daycare|"
    r"storage|tuition|utilities|fares?)\b"
)


def looks_location_relevant(query: str) -> bool:
    """Whether ``query`` may need the user's location to answer well.

    True for explicit spatial intent ("near me", "how far is…", "directions
    to…", "in my area", "local restaurants") and for a local cost/availability
    question — a price word plus a local service or market term ("how expensive
    is the repair", "cost to fix an exhaust leak", "cheaper plumber").

    Deliberately quiet on technical look-alikes: "how far along is PR 123"
    (progress), "fix this unit test" (no price), "what is the cost of a GPU
    token" (no local service), "what's the weather".
    """
    text = query[:2048]
    if _SPATIAL.search(text) is not None:
        return True
    return _PRICE.search(text) is not None and _LOCAL_SERVICE.search(text) is not None
