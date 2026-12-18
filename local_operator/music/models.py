"""Strict neutral music controls; unsupported provider operations fail upstream.

Durations are explicit milliseconds because Radient's fixed quote is distinct
from the decoded playback duration. Owned references use opaque request IDs,
never arbitrary URLs that could turn a paid generation into a server-side fetch.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _lyrics(text: str | None) -> None:
    if text is not None:
        lines = text.split("\n")
        if len(lines) > 30 or any(len(line) > 200 for line in lines):
            raise ValueError("each section allows 30 lines of up to 200 characters")


class MusicSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$")
    reference_id: str | None = Field(default=None, pattern=r"^mref_[A-Za-z0-9_-]+$")

    @model_validator(mode="after")
    def owned(self) -> MusicSource:
        if bool(self.request_id) == bool(self.reference_id):
            raise ValueError("provide exactly one request_id or reference_id")
        return self


class MusicRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def ordered(self) -> MusicRange:
        if self.end_ms - self.start_ms < 50:
            raise ValueError("a source slice must span at least 50 ms")
        return self


class MusicSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["generate", "keep"]
    duration_ms: int | None = Field(default=None, ge=3000, le=120000, strict=True)
    lyrics: str | None = None
    styles: list[str] | None = Field(default=None, max_length=50)
    negative_styles: list[str] | None = Field(default=None, max_length=50)
    condition_strength: Literal["low", "medium", "high", "xhigh"] | None = None
    context_adherence: Literal["low", "medium", "high"] | None = None
    source: MusicSource | None = None
    range: MusicRange | None = None

    @model_validator(mode="after")
    def representable(self) -> MusicSection:
        if self.kind == "keep":
            if self.source is None or self.range is None:
                raise ValueError("keep requires an owned source and range")
            if any(
                value is not None
                for value in (
                    self.duration_ms,
                    self.lyrics,
                    self.styles,
                    self.negative_styles,
                    self.condition_strength,
                    self.context_adherence,
                )
            ):
                raise ValueError("keep accepts only source and range")
        else:
            _lyrics(self.lyrics)
            if self.duration_ms is None:
                raise ValueError("generate requires duration_ms")
            if (self.source is None) != (self.range is None):
                raise ValueError("conditioning requires both source and range")
            if self.condition_strength and not self.source:
                raise ValueError("condition_strength requires a source and range")
            if self.range and self.range.end_ms - self.range.start_ms > 30000:
                raise ValueError("a conditioning slice cannot exceed 30000 ms")
        return self


class GenerateMusicParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str | None = None
    duration_ms: int = Field(ge=3000, le=300000, strict=True)
    instrumental: bool | None = Field(default=None, strict=True)
    lyrics: str | None = None
    styles: list[str] | None = Field(default=None, max_length=50)
    negative_styles: list[str] | None = Field(default=None, max_length=50)
    sections: list[MusicSection] | None = Field(default=None, min_length=1, max_length=30)
    title: str | None = None
    variations: int = Field(default=1, ge=1, le=2, strict=True)
    model: Literal["radient/music"] = "radient/music"

    @model_validator(mode="after")
    def intent(self) -> GenerateMusicParams:
        if self.sections:
            if any(
                value is not None
                for value in (self.prompt, self.lyrics, self.styles, self.negative_styles)
            ):
                raise ValueError("sections cannot be combined with prompt, lyrics or global styles")
            duration = sum(
                section.duration_ms
                or (section.range.end_ms - section.range.start_ms if section.range else 0)
                for section in self.sections
            )
            if duration != self.duration_ms:
                raise ValueError("section durations must sum to duration_ms")
        elif not (self.prompt or "").strip() and not (self.lyrics or "").strip():
            raise ValueError("prompt or exact lyrics is required")
        elif self.lyrics is not None or self.styles or self.negative_styles:
            # Radient lowers these inputs to a single generated chunk. The prompt
            # occupies a positive style slot; prompt-only duration limits differ.
            _lyrics(self.lyrics)
            if self.duration_ms > 120000:
                raise ValueError("lyrics or style lists over 120000 ms require sections")
            if self.prompt and len(self.styles or []) >= 50:
                raise ValueError("at most 50 styles including the prompt")
        if self.instrumental is not None and (
            self.lyrics is not None or self.sections or self.styles or self.negative_styles
        ):
            raise ValueError("instrumental is only supported in prompt-only mode")
        return self

    def body(self) -> dict[str, object]:
        return {"operation": "compose", "format": "mp3", **self.model_dump(exclude_none=True)}


class MusicStatusParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str | None = None
    action: Literal["status", "cancel", "models"] = "status"

    @model_validator(mode="after")
    def job_required(self) -> MusicStatusParams:
        if self.action != "models" and not self.job_id:
            raise ValueError("job_id is required for status or cancel")
        return self
