"""Gemini response contracts. Validate before dispatching any phone command."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Coordinate = Annotated[int, Field(ge=0, le=1000)]
Summary = Annotated[str, Field(min_length=1, max_length=500)]
PACKAGE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z][a-zA-Z0-9_]*)*")


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    action: Literal[
        "packages", "launch", "tap", "swipe", "type", "enter",
        "back", "home", "wait", "done", "fail",
    ]
    observation: Summary
    expected: Summary
    sensitive: bool
    x: Coordinate | None = None
    y: Coordinate | None = None
    end_x: Coordinate | None = None
    end_y: Coordinate | None = None
    package: str | None = None
    text: str | None = Field(default=None, max_length=200)
    answer: Summary | None = None

    @model_validator(mode="after")
    def validate_args(self):
        required = {
            "launch": {"package"}, "tap": {"x", "y"},
            "swipe": {"x", "y", "end_x", "end_y"},
            "type": {"text"}, "packages": {"text"},
            "done": {"answer"}, "fail": {"answer"},
        }.get(self.action, set())
        provided = set(self.arguments())
        if provided != required:
            raise ValueError(f"Wrong arguments for {self.action}")
        if self.package is not None and not PACKAGE.fullmatch(self.package):
            raise ValueError("Invalid package name")
        if self.action == "type" and (
            not self.text or not self.text.isascii() or not self.text.isprintable()
            or "%s" in self.text
        ):
            raise ValueError("Use printable ASCII without literal %s")
        if self.answer is not None and not self.answer.strip():
            raise ValueError("Missing result")
        return self

    def arguments(self) -> dict:
        return self.model_dump(
            exclude={"action", "observation", "expected", "sensitive"}, exclude_none=True
        )


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    complete: bool
    evidence: Summary
