"""The fixed Connect with Gemini plan catalogue, not the metered model listing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class UltraModel:
    name: str
    thinking_levels: tuple[str, ...]
    default_thinking: str


# Google Connect with Gemini — Models and inference. Gemini 4 uses `xhigh`
# only on Hydrogen/Neon; the Flash-Lite minima are called `minimal` on the wire.
_GEMINI_4 = ("low", "medium", "high", "xhigh")
_FLASH_LITE = ("minimal", "low", "medium", "high")
DEFAULT_MODEL = "gemini-4-hydrogen"
CONTEXT_WINDOW = 1_048_576
MAX_OUTPUT_TOKENS = 65_536
# Curated names use a concise "Ultra ..." prefix so every row stays distinct
# from google/* ("Gemini ...") and google-vertex/* ("Vertex Gemini ...") in
# both full and compact forms, while remaining narrower than bare_id + _ID_MARGIN
# (so compact labels never clamp back onto bare ids already claimed by Vertex).
MODELS = {
    DEFAULT_MODEL: UltraModel("Ultra 4 Hydrogen", _GEMINI_4, "high"),
    "gemini-4-neon": UltraModel("Ultra 4 Neon", _GEMINI_4, "high"),
    "gemini-4-carbon": UltraModel("Ultra 4 Carbon", ("low", "medium", "high"), "medium"),
    "gemini-3.5-flash-lite": UltraModel("Ultra 3.5 Flash-Lite", _FLASH_LITE, "low"),
    "gemini-flash-lite-latest": UltraModel("Ultra Flash-Lite (Latest)", _FLASH_LITE, "low"),
}
