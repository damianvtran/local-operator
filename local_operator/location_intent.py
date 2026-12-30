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

#: A word that, right after a place-ish phrase, names the CODE meaning of it
#: ("this location field", "my location parser") and must not fire the trigger.
_TECH_OBJECT = (
    r"(?!\s+(?:parser|field|schema|service|code|module|class|function|test|api|"
    r"endpoint|table|store|handler|variable|column|attribute|property|prop|props|"
    r"object|param|parameter|type|enum|value|record|row|network)\b)"
)

#: Destinations that mean a REQUEST ROUTE, not a travel route: "our users route
#: to the api gateway" is developer prose, "route to the airport" is a trip.
_ROUTE_TECH_DESTINATION = (
    r"(?!\s+(?:the\s+|a\s+|an\s+)?(?:api|gateway|server|endpoint|handler|service|"
    r"database|db|queue|worker|proxy|backend|frontend|app|module|controller|"
    r"component|node|cluster|pod|container|bucket|cdn|domain|url|host|port|"
    r"socket|topic|channel|stream|table|index|cache|redis|mongo|router|"
    r"middleware|path|route|test|tests|file|files)\b)"
)

#: "local <noun>" as a local-business/area phrase, never a technical compound
#: ("local area network", "local price parser", "local tests").
_LOCAL_TECH_OBJECT = (
    r"(?!\s+(?:parser|field|schema|column|table|service|api|endpoint|formatter|"
    r"format|display|component|bug|test|tests|validation|code|module|variable|"
    r"function|class|lib|library|package|network|config|configs|flag|flags|"
    r"state|storage|cache|database|db|server|host|path|paths|file|files|port|"
    r"ports|route|routes|environment|env|build)\b)"
)

#: Explicit spatial intent: the user is asking about somewhere, distance,
#: travel or what is around them. Each arm is a phrase, not a bare noun, so
#: developer prose ("route to the api gateway", "local area network", "eta
#: function", "nearest neighbour") stays quiet.
_SPATIAL_ARMS: tuple[str, ...] = (
    # near / around / close to the speaker or to this place
    r"\bnear(?:by)?\s+(?:me|here|us)\b",
    r"\bnearby\b",
    r"\baround\s+(?:me|here|us)\b",
    r"\b(?:close|next|right)\s+(?:to|by)\s+(?:me|us|here)\b",
    r"\b(?:near|nearby|around|close\s+to|next\s+to)\s+(?:this|my|our)\s+"
    r"(?:current\s+)?location\b",
    # closest / nearest, excluding the algorithm ("nearest neighbour search")
    r"\b(?:closest|nearest)\b"
    r"(?!\s+(?:neighbou?r|node|match|index|point|vector|centroid|sample|item|"
    r"element|entry|row|key|value|path|fit|search|algorithm)\b)",
    # distance / travel questions, guarding progress idioms ("how far along is PR 123")
    r"\bhow\s+far\b(?!\s+(?:along|into|through|behind|ahead|off|out|past|in)\b)",
    r"\bdistance\s+(?:from|to)\b",
    r"\b(?:driving|walking|travel|commute|straight[- ]line)\s+distance\b",
    # directions / routing / travel time
    r"\bdirections?\s+(?:to|from)\b",
    r"\b(?:get|give|show|need|want|find|ask\s+for)\s+(?:me\s+)?(?:the\s+)?directions\b",
    r"\broute\s+(?:from|between|home|there|here)\b",
    r"\broute\s+to\b" + _ROUTE_TECH_DESTINATION,
    r"\b(?:get|find|plan|show|plot|give\s+me)\s+(?:a\s+|the\s+|me\s+)?route\b",
    r"\b(?:drive|driving|walk|walking|transit|bike|biking|cycling|travel|commute)"
    r"\s+(?:time|distance|there|from|to)\b",
    r"\bhow\s+(?:do|can|should|would)\s+(?:i|we)\s+(?:get|drive|walk|reach)\s+(?:to|from)\b",
    r"\bhow\s+to\s+get\s+from\b",
    r"\bfrom\s+(?:here|there|home|work)\s+to\s+(?:here|there|home|work)\b",
    r"\btravel\s+time\b",
    # "eta" only as a travel ETA (end of phrase, or a trip cue follows) —
    # never the maths/statistics term ("eta function", "eta squared")
    r"\beta\b(?=\s*(?:$|[?.!,;]|to\b|for\s+(?:the\s+|a\s+|my\s+)?(?:drive|trip|"
    r"ride|flight|route|journey|travel|delivery|arrival|destination|airport|"
    r"station|office|home)|home\b|back\b|there\b|here\b|now\b|currently\b|"
    r"on\s+the\s+way\b))",
    # local discovery
    r"\bwhere\s+(?:can|could|should|would|do)\s+(?:i|we)\s+"
    r"(?:find|get|buy|eat|grab|go|stay|park|book|rent|shop)\b",
    r"\bwhere\s+to\s+(?:find|eat|stay|park|shop)\b",
    r"\b(?:in|around|near|to|of)\s+my\s+"
    r"(?:area|city|neighbou?rhood|town|region|zip|postal\s+code|county|province|state)\b",
    r"\bmy\s+(?:area|city|neighbou?rhood|town|region|zip|postal\s+code)\b",
    # "local" only as a local-business adjective/domain, never "local tests"
    r"\blocal\s+(?:business(?:es)?|services?|shops?|stores?|restaurants?|cafes?|cafés?"
    r"|dealers?|mechanics?|prices?|costs?|rates?|market|listings?|options?|places?"
    r"|area|neighbou?rhood|tax(?:es)?|lawyers?|dentists?|doctors?|clinics?|gyms?"
    r"|schools?|rentals?|guides?|attractions?|events?)\b" + _LOCAL_TECH_OBJECT,
    # the user's own / current place named explicitly ("based on my location",
    # "what is my current location", "near this location")
    r"\b(?:my|our|this|current)\s+(?:current\s+)?location\b" + _TECH_OBJECT,
    r"\bwhere\s+am\s+i\b",
)

_SPATIAL = re.compile(r"(?i)(?:" + "|".join(_SPATIAL_ARMS) + r")")

#: Money/price wording. Paired with :data:`_LOCAL_SERVICE` below: a price alone
#: is a code/billing question ("what is the cost of a GPU token"), a local
#: service alone is a how-to ("fix this unit test"); only the pair is the
#: location-dependent local-price question. A price word directly naming a
#: technical artefact ("price parser", "cost function", "rate limit") is code.
_PRICE_TECH_OBJECT = (
    r"(?!\s+(?:parser|field|schema|column|table|formula|function|tag|index|flag|"
    r"limit|variable|prop|property|model|api|endpoint|component|config|code)\b)"
)
_PRICE_ARMS: tuple[str, ...] = (
    r"\bprices?\b" + _PRICE_TECH_OBJECT,
    r"\bpriced\b",
    r"\bpricing\b" + _PRICE_TECH_OBJECT,
    r"\bcosts?\b" + _PRICE_TECH_OBJECT,
    r"\bcostly\b",
    r"\bexpensive\b",
    r"\binexpensive\b",
    r"\bcheap\b",
    r"\bcheaper\b",
    r"\bcheapest\b",
    r"\bquotes?\b",
    r"\bestimates?\b",
    r"\bfees?\b",
    r"\brates?\b" + _PRICE_TECH_OBJECT,
    r"\bcharges?\b",
    r"\bhow\s+much(?:\s+(?:is|are|does|do|would|will|for))?\b",
)
_PRICE = re.compile(r"(?i)(?:" + "|".join(_PRICE_ARMS) + r")")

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

#: Content signals that mark a memory as an actual saved PLACE / coarse-area
#: fact. The suggestion probes admit a global memory on one rare word ("home
#: …"), so ``memory_capture._session_tail`` keeps only candidates whose own
#: text names a place-like fact — "Home network: 192.168.1.1 gateway" and
#: "Home office insurance policy" must never lead the suggestion block, while
#: "Damian lives at 30 Nelson St, Toronto…" and "Home city: Toronto" do.
#: Bare "home" alone is deliberately NOT a signal.
_LOCATION_MEMORY_SIGNAL = re.compile(
    r"(?i)\b(?:lives|living|lived|resides?|residing|based|located|location|address|"
    r"city|cities|town|towns|province|state|country|countries|region|regions|"
    r"neighbou?rhood|postal|zip(?:\s*code)?|hometown|home\s+town)\b"
)


def looks_location_relevant(query: str) -> bool:
    """Whether ``query`` may need the user's location to answer well.

    True for explicit spatial intent ("near me", "how far is…", "directions
    to…", "from here to there", "around this location", "current location",
    "in my area", "local restaurants") and for a local cost/availability
    question — a price word plus a local service or market term ("how expensive
    is the repair", "cost to fix an exhaust leak", "cheaper plumber").

    Deliberately quiet on technical look-alikes: "how far along is PR 123"
    (progress), "fix this unit test" (no price), "what is the cost of a GPU
    token" (no local service), "what's the weather", "our users route to the
    api gateway", "configure the local area network", "compute the eta
    function", "nearest neighbour search in the index".
    """
    text = query[:2048]
    if _SPATIAL.search(text) is not None:
        return True
    return _PRICE.search(text) is not None and _LOCAL_SERVICE.search(text) is not None


def looks_like_location_memory(text: str) -> bool:
    """Whether a memory's own title/preview reads as a saved place/area fact.

    Used to filter the location suggestion probes in
    ``memory_capture._session_tail``: single-rare-word admission can hand back
    an unrelated global memory that merely shares a probe word ("Home network:
    …", "Home office insurance policy …"). Bare "home" is not a signal; a
    place-like phrase (lives / based / located / location / address / city /
    town / province / state / country / region / neighbourhood / postal / zip)
    is.
    """
    return _LOCATION_MEMORY_SIGNAL.search(text[:2048]) is not None
