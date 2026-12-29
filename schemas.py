# Defines data structures, validates AI-generated responses using Pydantic and handles screen-related checks.

import io
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from PIL import Image, ImageChops, ImageStat
from pydantic import BaseModel, ConfigDict, Field, model_validator

PLAY_STORE = "com.android.vending"
SEARCH_LABELS = {"search", "search apps & games", "search apps and games"}
TAB_LABELS = {"apps", "games", "books"}
Coordinate = Annotated[int, Field(ge=0, le=1000)]
Summary = Annotated[str, Field(min_length=1, max_length=500)]
PACKAGE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z][a-zA-Z0-9_]*)*")


REQUIRED_ARGS = {
    "launch": {"package"},
    "tap": {"x", "y"},
    "swipe": {"x", "y", "end_x", "end_y"},
    "type": {"text"},
    "packages": {"text"},
    "store_search": {"text"},
    "done": {"answer"},
    "fail": {"answer"},
}


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    action: Literal[
        "packages", "launch", "tap", "swipe", "type", "enter",
        "back", "home", "wait", "done", "fail", "store_search",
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

    def arguments(self) -> dict:
        return self.model_dump(
            exclude={"action", "observation", "expected", "sensitive"}, exclude_none=True
        )

    @model_validator(mode="after")
    def validate_args(self):
        if self.arguments().keys() != REQUIRED_ARGS.get(self.action, set()):
            raise ValueError(f"Wrong arguments for {self.action}")
        if self.package is not None and not PACKAGE.fullmatch(self.package):
            raise ValueError("Invalid package name")
        if self.action == "store_search" and (not self.text.strip() or not self.text.isprintable()):
            raise ValueError("Missing or invalid Play Store query")
        if self.action == "type" and (
            not self.text or not self.text.isascii() or not self.text.isprintable()
            or "%s" in self.text
        ):
            raise ValueError("Use printable ASCII without literal %s")
        if self.answer is not None and not self.answer.strip():
            raise ValueError("Missing result")
        return self


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    complete: bool
    evidence: Summary


@dataclass
class Result:
    success: bool
    actions: int
    message: str


@dataclass
class Screen:
    size: tuple[int, int]
    png: bytes
    nodes: list[dict]

    def is_private(self) -> bool:
        """Check the entire hierarchy, including nodes outside the model's limit."""
        return any(
            "password" in node["flags"] or (
                node["package"] == "com.android.systemui"
                and node["id"].startswith(("keyguard", "lockscreen"))
            )
            for node in self.nodes
        )

    def model_nodes(self) -> list[dict]:
        """Send normalized centers without raw pixel bounds or empty metadata."""
        return [{k: v for k, v in node.items() if k != "bounds" and v}
                for node in self.nodes[:100]]

    def pixel(self, x: int, y: int) -> tuple[int, int]:
        """Map the full normalized frame to valid original screenshot pixels."""
        width, height = self.size
        return round(x * (width - 1) / 1000), round(y * (height - 1) / 1000)

    def target(self, decision: Decision) -> dict | None:
        if decision.action not in {"tap", "swipe"}:
            return None
        x, y = self.pixel(decision.x, decision.y)
        hits = []
        for node in self.nodes:
            if "bounds" not in node:
                if node["center"] == [decision.x, decision.y]:
                    return node
                continue
            left, top, right, bottom = node["bounds"]
            if left <= x < right and top <= y < bottom:
                hits.append(node)
        # Prefer the innermost interactive control. Never snap to a nearby button.
        controls = [n for n in hits if "clickable" in n["flags"]]
        return min(controls or hits, key=area, default=None)

    def in_store(self) -> bool:
        return any(n["package"] == PLAY_STORE for n in self.nodes)

    def focused_field(self) -> dict | None:
        return next((n for n in self.nodes if n["package"] == PLAY_STORE and "focused" in n["flags"]
                     and "editable" in n["flags"]), None)

    def matching_result(self, name: str | None) -> dict | None:
        """Only use a unique, enabled result matching the entire app title."""
        if not name:
            return None
        title = name.casefold()
        matches = [n for n in self.nodes if n["package"] == PLAY_STORE
                   and n.get("result_header", {}).get("title", "").casefold() == title
                   and "disabled" not in n["flags"]]
        return matches[0] if len(matches) == 1 else None

    def store_controls(self) -> list[dict]:
        return [n for n in self.nodes if n["package"] == PLAY_STORE and "clickable" in n["flags"]]

    def search_control(self, task: str) -> dict | None:
        """Find an unambiguous search box or a Search tab next to other tabs."""
        if not re.search(r"\b(install|download|search)\b", task, re.I) or self.focused_field():
            return None
        controls = [n for n in self.store_controls() if "disabled" not in n["flags"]]
        if any(n.get("listing") for n in controls):
            return None
        tab_rows = {n["center"][1] for n in controls if n["label"].casefold() in TAB_LABELS}
        candidates = []
        for node in controls:
            label = node["label"].casefold()
            if label not in SEARCH_LABELS or node.get("install") or "selected" in node["flags"]:
                continue
            if label != "search" or node["center"][1] in tab_rows:
                candidates.append(node)
        return candidates[0] if len(candidates) == 1 else None

    def changed(self, other: "Screen", decision: Decision) -> bool:
        """Use a local visual check only when fresh UI data confirms the same control."""
        if self.size != other.size:
            return True
        target = self.target(decision)
        local = False
        if decision.action == "tap" and self.in_store():
            if not target or target != other.target(decision):
                return True
            local = bool(target["label"] and "clickable" in target["flags"]
                         and "disabled" not in target["flags"] and "bounds" in target)
        elif decision.action in {"type", "enter"} and self.in_store():
            field = self.focused_field()
            if field is None or field != other.focused_field():
                return True
            target, local = field, True
        # Identical images still require the UI checks above (e.g. keyboard focus).
        if self.png == other.png:
            return False
        with Image.open(io.BytesIO(self.png)) as a, Image.open(io.BytesIO(other.png)) as b:
            if a.size != b.size:
                return True
            if local:
                # Bounds are device pixels. The transmitted PNG may be smaller.
                left, top, right, bottom = target["bounds"]
                sx, sy = a.width / self.size[0], a.height / self.size[1]
                box = (int(left * sx), int(top * sy), round(right * sx), round(bottom * sy))
                if box[2] <= box[0] or box[3] <= box[1]:
                    return True
                diff = ImageChops.difference(a.crop(box), b.crop(box)).convert("L")
                return ImageStat.Stat(diff).mean[0] > 4
            diff = ImageChops.difference(a, b).convert("L")
            if ImageStat.Stat(diff).mean[0] > 6:
                return True
            if decision.action in {"tap", "swipe"}:
                x = round(decision.x * (a.width - 1) / 1000)
                y = round(decision.y * (a.height - 1) / 1000)
                patch = diff.crop((x - 24, y - 24, x + 25, y + 25))
                return ImageStat.Stat(patch).mean[0] > 4
        return False


def area(node: dict) -> int:
    left, top, right, bottom = node["bounds"]
    return (right - left) * (bottom - top)
