"""Device-local background receipts shared by the setting tool and history replay."""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

BackgroundTarget = Literal["sidebar", "newChat", "chat", "both"]


class BackgroundProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    attachment: str = Field(pattern=r"^[0-9a-f]{32}$")
    target: BackgroundTarget
    opacity: int = Field(ge=0, le=100)


class VisibilityProposal(BaseModel):
    # Never resolve relative changes here: only the reviewing device knows its
    # current theme and each target's effective visibility at preview time.
    model_config = ConfigDict(extra="forbid", strict=True)

    mode: Literal["visibility"]
    target: BackgroundTarget
    opacity: int | None = Field(default=None, ge=0, le=100)
    delta: int | None = Field(default=None, ge=-100, le=100)
    reset: bool | None = None

    @model_validator(mode="after")
    def one_adjustment(self) -> Self:
        # Explicit nulls and false are not adjustments, even alongside a valid one.
        if len(self.model_fields_set) != 3 or (
            self.opacity is None and self.delta is None and self.reset is not True
        ):
            raise ValueError("Specify exactly one of opacity, delta, or reset: true.")
        return self


def parse_background_proposal(value: object) -> BackgroundProposal | VisibilityProposal:
    if isinstance(value, Mapping) and value.get("mode") == "visibility":
        return VisibilityProposal.model_validate(value)
    return BackgroundProposal.model_validate(value)
