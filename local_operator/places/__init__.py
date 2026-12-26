"""Google Maps Platform ``places`` tool, consent receipts, and location broker.

Coordinates are RAM-only: never persisted to config, receipts, transcripts,
logs, model-facing text, or ToolResult.details. Persistence holds redacted
consent metadata and opaque ``place_id`` handles only.
"""

from local_operator.places.availability import places_radient_available
from local_operator.places.params import PlacesParams

__all__ = ["PlacesParams", "places_radient_available"]
