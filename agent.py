"""Observe, decide, act and verify with bounded retries and human oversight."""

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Callable

import httpx
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

import prompts
from schemas import Decision, Verdict
from tools import PLAY_STORE, Android, Screen

log = logging.getLogger(__name__)
CALCULATOR = "com.android.calculator2"
KNOWN_APPS = {CALCULATOR, "com.android.settings", "com.android.chrome", PLAY_STORE}


class ModelError(RuntimeError):
    pass


class Gemini:
    def __init__(self, client: genai.Client, model: str):
        self.client = client
        self.model = model

    def ask(self, task: str, screen: Screen, history: list, remaining: int,
            apps: list[str], candidate: str | None = None) -> Decision | Verdict:
        for node in screen.nodes:
            if "password" in node["flags"] or (
                node["package"] == "com.android.systemui"
                and node["id"].startswith(("keyguard", "lockscreen"))
            ):
                raise ModelError("Lock screen or password field detected. Screen withheld.")
        schema = Verdict if candidate is not None else Decision
        context = {
            "task": task, "actions_remaining": remaining,
            "known_installed_apps": apps, "recent_attempts": history[-12:],
            
            "visible_nodes": [{k: v for k, v in node.items() if k != "bounds"}
                              for node in screen.nodes[:100]],
        }
        if candidate is not None:
            context["proposed_answer"] = candidate
        elif control := store_search_control(task, screen):
            context["store_search_control"] = {
                "label": control["label"], "center": control["center"],
            }
        json_schema = schema.model_json_schema()
        for field in json_schema["properties"].values():
            field.pop("default", None)
        config = types.GenerateContentConfig(
            system_instruction=prompts.VERIFY if candidate is not None else prompts.PLAN,
            response_mime_type="application/json",
            response_json_schema=json_schema,
        )
        image = types.Part.from_bytes(data=screen.png, mime_type="image/png")
        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model=self.model, config=config, contents=[json.dumps(context), image]
                )
                return schema.model_validate_json(response.text or "")
            except ValidationError:
                # Never feed raw exception text (which may contain screen data) back.
                context["correction"] = (
                    "Return valid JSON with only arguments required by this action, "
                    "integer coordinates in 0..1000 and concise nonempty summaries."
                )
                reason = "Gemini returned an empty or invalid decision."
            except errors.APIError as exc:
                reason = f"Gemini API error {exc.code}. Check key, model and quota."
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise ModelError(reason) from None
            except (httpx.TransportError, TimeoutError, ConnectionError):
                reason = "Gemini connection failed or timed out."
            if attempt < 2:
                log.warning("%s Retrying.", reason)
                time.sleep(2 ** attempt)
        raise ModelError(reason)


def needs_approval(step: Decision, screen: Screen) -> bool:
    """Only narrowly recognized low-risk actions run unattended."""
    if step.sensitive:
        return True
    if step.action in {"packages", "wait", "home"}:
        return False
    if step.action == "launch":
        return step.package not in KNOWN_APPS
    if step.action == "tap":
        node = screen.target(step)
        if (node and node["package"] == CALCULATOR and "clickable" in node["flags"]
                and node["center"] == [step.x, step.y] and "disabled" not in node["flags"]):
            return not re.fullmatch(r"digit_[0-9]|op_(add|sub|div|mul|pct)|dec_point|eq", node["id"])
    return True


def store_search_control(task: str, screen: Screen) -> dict | None:
    """Find a unique enabled Search tab or empty search box on this screen."""
    if not re.search(r"\b(install|download|search)\b", task, re.I):
        return None
    if not screen.in_store() or screen.focused_field():
        return None
    controls = [n for n in screen.nodes if n["package"] == PLAY_STORE
                and "clickable" in n["flags"] and "disabled" not in n["flags"]]
    if any(n.get("listing") for n in controls):
        return None
    tabs = [n for n in controls if n["label"].casefold() in {"apps", "games", "books"}]
    candidates = []
    for node in controls:
        label = node["label"].casefold()
        if label == "search":
            # Distinguish the navigation tab from search icons in a results page.
            if not any(tab["center"][1] == node["center"][1] for tab in tabs):
                continue
        elif label not in {"search apps & games", "search apps and games"}:
            continue
        if not node.get("install") and "selected" not in node["flags"]:
            candidates.append(node)
    if len(candidates) != 1:
        return None
    return candidates[0]


def search_proposal(task: str, screen: Screen) -> Decision | None:
    """A blocked tap may be replaced only by a separately approved Search proposal."""
    control = store_search_control(task, screen)
    if not control:
        return None
    x, y = control["center"]
    proposal = Decision(action="tap", x=x, y=y, sensitive=True,
                        observation="A labeled Play Store search control is visible.",
                        expected="Open Play Store search to find the requested app.")
    # Never select a nested or overlapping control by accident.
    if screen.target(proposal) != control or store_blocker(task, proposal, screen):
        return None
    return proposal


def store_blocker(task: str, step: Decision, screen: Screen) -> str | None:
    """Reject ambiguous Play Store proposals before requesting approval."""
    if not screen.nodes and step.action in {"tap", "type", "enter"} and re.search(
        r"\b(install|download|play store)\b", task, re.I
    ):
        return "UI hierarchy unavailable. Wait for accessible controls before interacting."
    if not screen.in_store():
        return None
    if step.action in {"type", "enter"} and not screen.focused_field():
        return "No focused search field. Select the labeled search box first."
    if step.action != "tap":
        return None
    target = screen.target(step)
    if (not target or target["package"] != PLAY_STORE or "disabled" in target["flags"]
            or "clickable" not in target["flags"] or not target["label"]):
        return "Unidentified Play Store control. Use the labeled Search tab or search field."
    if target.get("install") or target["label"].casefold() == "install":
        listing = target.get("listing")
        if not listing or not listing.get("publisher") or not listing.get("title"):
            return "Install has no confirmed app header. Search by name and open the app details."
        title = re.escape(listing["title"])
        if not re.search(rf"(?<!\w){title}(?!\w)", task, re.I):
            return "The listing title is missing from the task. Find the requested app by name."
        if not re.search(r"\b(install|download)\b", task, re.I):
            return "Installation was not requested."
    elif re.search(r"\b(install|download)\b", task, re.I):
        search = store_search_control(task, screen)
        if search and target != search:
            return "Use the visible Play Store Search control to find the requested app."
        # On the home feed the visible Search tab is more reliable than recommendations.
        controls = {n["label"].casefold() for n in screen.nodes
                    if n["package"] == PLAY_STORE and "clickable" in n["flags"]}
        on_feed = "search" in controls and bool(controls.intersection({"apps", "games", "books"}))
        if on_feed and target["label"].casefold() not in {
            "search", "search apps & games", "search apps and games"
        }:
            return "Use Play Store Search for the requested app. Skip rotating recommendations."
    return None


@dataclass
class Result:
    success: bool
    actions: int
    message: str


class Agent:
    def __init__(self, phone: Android, model: Gemini, approve: Callable, max_actions: int):
        self.phone = phone
        self.model = model
        self.approve = approve
        self.max_actions = max_actions

    def run(self, task: str) -> Result:
        self.phone.connect()
        apps = sorted(KNOWN_APPS.intersection(self.phone.packages()))
        history = []
        actions = 0
        skipped = 0
        # Bound replanning as well, including stale screens and rejected answers.
        for _ in range(self.max_actions + 5):
            screen = self.phone.observe()
            remaining = self.max_actions - actions
            log.info("Observed %dx%d, %d UI nodes. %d actions left.",
                     *screen.size, len(screen.nodes), remaining)
            step = self.model.ask(task, screen, history, remaining, apps)
            if step.action == "fail":
                return Result(False, actions, step.answer)
            if step.action == "done":
                log.info("Checking the result against a fresh screen.")
                verdict = self.model.ask(task, self.phone.observe(), history, remaining,
                                         apps, candidate=step.answer)
                if verdict.complete and verdict.evidence.strip():
                    return Result(True, actions, f"{step.answer}\nEvidence: {verdict.evidence}")
                if not remaining:
                    return Result(False, actions, f"Unverified result. {verdict.evidence}")
                history.append({"rejected_answer": step.answer, "missing": verdict.evidence})
                continue
            if not remaining:
                return Result(False, actions, "Action limit reached without confirmation.")

            reason = store_blocker(task, step, screen)
            if reason and step.action == "tap":
                replacement = search_proposal(task, screen)
                if replacement:
                    log.info("Blocked tap. %s Proposing the visible Search control.", reason)
                    history.append({"skipped": "tap", "args": step.arguments(), "reason": reason})
                    step = replacement
                    reason = None
            if not reason:
                if needs_approval(step, screen) and not self.approve(step, screen):
                    return Result(False, actions, "Approval declined. No further actions taken.")
                if step.action not in {"packages", "wait"}:
                    check_ui = screen.in_store() and step.action in {"tap", "type", "enter"}
                    fresh = self.phone.observe() if check_ui else self.phone.screenshot()
                    if screen.changed(fresh, step):
                        reason = "Screen or target changed. Recheck the control before retrying."
            if reason:
                log.warning("Skipped %s. %s", step.action, reason)
                history.append({"skipped": step.action, "args": step.arguments(), "reason": reason})
                skipped += 1
                if skipped >= 3:
                    return Result(False, actions, f"Stopped after three skipped actions. {reason}")
                continue
            skipped = 0
            actions += 1
            log.info("Action %d/%d: %s", actions, self.max_actions, step.action)
            outcome = self.phone.act(step, screen)
            history.append({"action": step.action, "args": step.arguments(),
                            "expected": step.expected, "outcome": outcome})
            if step.action not in {"packages", "wait"}:
                time.sleep(0.8)
            # The next decision sees a new screen, even after the last allowed action.
        return Result(False, actions, "Replanning limit reached without verified completion.")
