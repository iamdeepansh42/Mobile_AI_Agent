# Controls the complete agent loop, including decision-making, safety checks, approvals, execution and result verification.

import logging
import re
import time
from dataclasses import dataclass
from typing import Callable

from calculator import (CALCULATOR, calculator_key, calculator_state, is_keypad_tap,
                        local_step, protect_input, requested_expression)
from prompts import Gemini, ModelError, requested_app
from schemas import PLAY_STORE, SEARCH_LABELS, TAB_LABELS, Decision, Result, Screen
from tools import Android

log = logging.getLogger(__name__)
KNOWN_APPS = {CALCULATOR, "com.android.settings", "com.android.chrome", PLAY_STORE}


def needs_approval(step: Decision, screen: Screen) -> bool:
    """Only narrowly recognized low-risk actions run unattended."""
    if step.sensitive:
        return True
    if step.action in {"packages", "wait", "home"}:
        return False
    if step.action == "launch":
        return step.package not in KNOWN_APPS
    return not is_keypad_tap(screen, step)


def _propose_tap(task: str, screen: Screen, control: dict | None, expected: str) -> Decision | None:
    if not control:
        return None
    x, y = control["center"]
    proposal = Decision(action="tap", x=x, y=y, sensitive=True,
                        observation="A matching Play Store control is visible.", expected=expected)
    if screen.target(proposal) == control and not store_blocker(task, proposal, screen):
        return proposal
    return None


def search_proposal(task: str, screen: Screen) -> Decision | None:
    """A blocked tap may be replaced only by a separately approved Search proposal."""
    return _propose_tap(task, screen, screen.search_control(task), "Open Play Store search.")


def _check_query(step: Decision, field: dict | None, name: str | None) -> str | None:
    if not field:
        return "No focused search field. Select the labeled search box first."
    if not name:
        return None
    current = field["label"].strip().casefold()
    if step.action == "enter":
        if current != name.casefold():
            return "Search field contains a different query. Search by exact app name."
    elif step.text.casefold() != name.casefold() or (current and current not in SEARCH_LABELS):
        return "Typing would append to an existing query or use the wrong app name."
    return None


def store_blocker(task: str, step: Decision, screen: Screen) -> str | None:
    """Reject ambiguous Play Store proposals before requesting approval."""
    if step.action not in {"tap", "type", "enter", "store_search"}:
        return None
    name = requested_app(task)
    if step.action == "store_search":
        if not name or step.text.casefold() != name.casefold():
            return "Play Store query must match the exact app requested."
        if not screen.in_store() and "play store" not in task.casefold():
            return "Open Play Store before searching."
        if screen.matching_result(name):
            return "The exact app result is already visible. Open its detail page."
        return None
    if not screen.nodes and re.search(r"\b(install|download|play store)\b", task, re.I):
        return "UI hierarchy unavailable. Wait for accessible controls before interacting."
    if not screen.in_store():
        return None
    target = screen.target(step)
    header = screen.matching_result(name)
    if header and target != header and not any(n.get("listing") for n in screen.nodes):
        return "Open the matching result by its title before considering installation."
    if step.action in {"type", "enter"}:
        return _check_query(step, screen.focused_field(), name)
    if (not target or target["package"] != PLAY_STORE or "disabled" in target["flags"]
            or "clickable" not in target["flags"] or not target["label"]):
        return "Unidentified Play Store control. Use the labeled Search tab or search field."
    label = target["label"].casefold()
    if label.startswith("install on "):
        return "Do not install on another device."
    if name and target.get("result_header"):
        return None if header == target else "No unique search result with the requested title."
    if name and (label.startswith(("search for ", "refine search to ")) or screen.focused_field()):
        return "Use the exact Play Store query instead of tapping suggestions through the keyboard."
    if target.get("install") or label == "install":
        listing = target.get("listing") or {}
        if not listing.get("publisher") or not listing.get("title"):
            return "Install has no confirmed app header. Search by name and open the app details."
        if not name or listing["title"].casefold() != name.casefold():
            return "The listing must match the entire requested app name, including variants."
    elif re.search(r"\b(install|download)\b", task, re.I):
        search = screen.search_control(task)
        if search and target != search:
            return "Use the visible Play Store Search control to find the requested app."
        # On the home feed the visible Search tab is more reliable than recommendations.
        controls = {n["label"].casefold() for n in screen.store_controls()}
        on_feed = "search" in controls and bool(controls & TAB_LABELS)
        if on_feed and label not in SEARCH_LABELS:
            return "Use Play Store Search for the requested app. Skip rotating recommendations."
    return None


def store_recovery(task: str, screen: Screen, history: list) -> Decision | None:
    """Offer a fresh, supervised action instead of replaying a rejected input."""
    name = requested_app(task)
    if header := screen.matching_result(name):
        return _propose_tap(task, screen, header, f"Open the {name} detail page to check its publisher.")
    if control := search_proposal(task, screen):
        return control
    if any(n["label"].casefold() == "search" for n in screen.nodes) and not screen.focused_field():
        return None  # Let the planner disambiguate the visible navigation controls.
    if name and not any(h.get("action") == "store_search" for h in history):
        return Decision(action="store_search", text=name, sensitive=True,
                        observation="The current query or result could not be confirmed.",
                        expected=f"Search Google Play directly for {name}. No installation.")
    return None


def prepare_step(task: str, step: Decision, screen: Screen, history: list,
                 state: dict | None) -> tuple[Decision, str | None]:
    """Resolve app-specific proposals before asking for approval."""
    step, reason = protect_input(step, screen, state, history)
    if reason:
        return step, reason
    reason = store_blocker(task, step, screen)
    if step.action == "store_search" and any(h.get("action") == "store_search" for h in history):
        reason = "Search already submitted. Inspect results or wait for them to load."
    if not reason or not screen.in_store():
        return step, reason

    replacement = store_recovery(task, screen, history)
    if not replacement:
        return step, reason
    log.info("Blocked %s. %s Proposing %s.", step.action, reason, replacement.action)
    history.append({"skipped": step.action, "args": step.arguments(), "reason": reason})
    # The proposed tap was already checked against the hierarchy in _propose_tap.
    return replacement, None


@dataclass
class Agent:
    phone: Android
    model: Gemini | None
    approve: Callable[[Decision, Screen], bool]
    max_actions: int

    def recheck(self, task: str, step: Decision, screen: Screen, state: dict | None,
                key: str | None) -> str | None:
        """Make sure the approved target is still valid immediately before input."""
        if step.action in {"packages", "wait", "store_search"}:
            return None
        needs_ui = key or (screen.in_store() and step.action in {"tap", "type", "enter"})
        fresh = self.phone.observe() if needs_ui else self.phone.screenshot()
        if key and (calculator_state(task, fresh) != state or fresh.target(step) != screen.target(step)):
            return "Calculator input or keypad changed. Read the new display."
        if screen.changed(fresh, step):
            return "Screen or target changed. Recheck the control before retrying."
        return None

    def run(self, task: str) -> Result:
        self.phone.connect()
        apps = sorted(KNOWN_APPS.intersection(self.phone.packages()))
        expression = requested_expression(task)
        history = []
        actions = 0
        skipped = 0
        # Bound replanning as well, including stale screens and rejected answers.
        for _ in range(self.max_actions + 5):
            screen = self.phone.observe()
            remaining = self.max_actions - actions
            log.info("Observed %dx%d, %d UI nodes. %d actions left.",
                     *screen.size, len(screen.nodes), remaining)
            if screen.is_private():
                raise ModelError("Lock screen or password field detected. Screen withheld.")
            state = calculator_state(task, screen)
            step = local_step(expression, screen, state, history, apps) if expression else None
            if step and step.action == "done":
                # This observation was captured after Equals. Both UI and arithmetic agree.
                return Result(True, actions, f"{step.answer}\nEvidence: {step.observation}")
            if step is None:
                if self.model is None:
                    raise ModelError("Local verification unavailable. Set GEMINI_API_KEY to use Gemini.")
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

            step, reason = prepare_step(task, step, screen, history, state)
            key = calculator_key(screen, step)
            if not reason:
                if needs_approval(step, screen) and not self.approve(step, screen):
                    return Result(False, actions, "Approval declined. No further actions taken.")
                reason = self.recheck(task, step, screen, state, key)
            if reason:
                log.warning("Skipped %s. %s", step.action, reason)
                history.append({"skipped": step.action, "args": step.arguments(), "reason": reason})
                skipped += 1
                if skipped >= 3:
                    return Result(False, actions, f"Stopped after three skipped actions. {reason}")
                continue
            skipped = 0
            actions += 1
            log.info("Action %d/%d: %s", actions, self.max_actions,
                     f"tap Calculator {key}" if key else step.action)
            outcome = self.phone.act(step, screen)
            entry = {"action": step.action, "args": step.arguments(),
                     "expected": step.expected, "outcome": outcome}
            if key:
                entry.update(calculator_key=key, display_before=state)
            history.append(entry)
            if step.action not in {"packages", "wait"}:
                time.sleep(0.8)
        return Result(False, actions, "Replanning limit reached without verified completion.")
