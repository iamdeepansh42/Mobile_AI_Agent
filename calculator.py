# Performs basic calculator tasks using local Python logic, protects existing input and verifies mathematical results without requiring Gemini.

import logging
import re
from fractions import Fraction

from schemas import Decision, Screen

log = logging.getLogger(__name__)
CALCULATOR = "com.android.calculator2"
SYMBOLS = str.maketrans({"×": "*", "÷": "/", "−": "-", "x": "*"})
KEYS = {"+": "op_add", "-": "op_sub", "*": "op_mul", "/": "op_div", ".": "dec_point"}
KEYPAD = re.compile(r"digit_[0-9]|op_(add|sub|div|mul|pct)|dec_point|eq")
NUMBER = r"[0-9]+(?:\.[0-9]+)?"


def requested_expression(task: str) -> str | None:
    """Accept one arithmetic expression, including chains of basic operations."""
    text = task.casefold().strip().rstrip(".?!").strip()
    for word, symbol in (("multiplied by", "*"), ("times", "*"), ("divided by", "/"),
                         ("plus", "+"), ("minus", "-")):
        text = text.replace(word, symbol)
    match = re.fullmatch(
        r"(?:open (?:the )?calculator(?: app)?(?:,)?(?: and)?\s+)?"
        r"(?:(?:calculate|compute|what is)\s+)?"
        rf"({NUMBER}(?:\s*[+*/×÷−x-]\s*{NUMBER})+)", text
    )
    if match:
        return "".join(match[1].split()).translate(SYMBOLS)
    return None


def button_center(screen: Screen, key: str) -> list[int] | None:
    buttons = [n for n in screen.nodes if n["package"] == CALCULATOR and n["id"] == key
               and "clickable" in n["flags"] and "disabled" not in n["flags"]]
    return buttons[0]["center"] if len(buttons) == 1 else None


def calculator_state(task: str, screen: Screen) -> dict | None:
    """Derive the next key from the displayed prefix. Never assume a tap succeeded."""
    nodes = [n for n in screen.nodes if n["package"] == CALCULATOR]
    formulas = [n["label"] for n in nodes if n["id"] == "formula"]
    if len(formulas) != 1:
        return None
    state = {"formula": formulas[0],
             "result": next((n["label"] for n in nodes if n["id"] == "result"), "")}
    expression = requested_expression(task)
    formula = "".join(formulas[0].split()).replace(",", "").translate(SYMBOLS)
    if not expression or not expression.startswith(formula):
        return state

    suffix = expression[len(formula):]
    key = "eq" if not suffix else KEYS.get(suffix[0], "digit_" + suffix[0])
    state.update(expression=expression, next_key=key)
    if center := button_center(screen, key):
        state["center"] = center
    return state


def is_keypad_tap(screen: Screen, step: Decision) -> bool:
    """Only exact taps on enabled arithmetic keys can run without approval."""
    node = screen.target(step) if step.action == "tap" else None
    return bool(node and node["package"] == CALCULATOR and KEYPAD.fullmatch(node["id"])
                and node["center"] == [step.x, step.y] and "clickable" in node["flags"]
                and "disabled" not in node["flags"])


def calculator_key(screen: Screen, step: Decision) -> str | None:
    if step.action == "tap":
        target = screen.target(step)
        if target and target["package"] == CALCULATOR:
            return target["id"]
    return None


def calculate(expression: str) -> Fraction:
    """Finish each product or quotient before adding it to the running total."""
    parts = re.split(r"([+*/-])", expression)
    total = Fraction(0)
    term = Fraction(parts[0])
    for symbol, value in zip(parts[1::2], parts[2::2], strict=True):
        number = Fraction(value)
        if symbol == "*":
            term *= number
        elif symbol == "/":
            term /= number
        else:
            total += term
            term = number if symbol == "+" else -number
    return total + term


def verified_answer(expression: str, state: dict) -> str | None:
    """Compare the phone's displayed number with exact arithmetic, without eval."""
    formula = "".join(state["formula"].split()).replace(",", "").translate(SYMBOLS)
    # Some versions replace the formula after Equals. Others keep it above the result.
    displayed = state["result"] if formula == expression else state["formula"]
    number = displayed.strip().translate(SYMBOLS)
    if not re.fullmatch(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", number):
        return None
    try:
        return displayed if Fraction(number.replace(",", "")) == calculate(expression) else None
    except (ValueError, ZeroDivisionError):
        return None


def local_step(expression: str, screen: Screen, state: dict | None,
               history: list, apps: list[str]) -> Decision | None:
    """Use the visible formula and live controls for one basic calculation step."""
    if not state:
        if not history and CALCULATOR in apps and screen.nodes:
            return Decision(action="launch", package=CALCULATOR, sensitive=False,
                            observation="Calculator is installed.", expected="Open Calculator.")
        return None

    last = history[-1] if history else {}
    previous = last.get("display_before") or {}
    if last.get("calculator_key") == "eq":
        if previous.get("expression") != expression or previous.get("next_key") != "eq":
            return None
        answer = verified_answer(expression, state)
        if answer is None:
            return None
        return Decision(action="done", answer=answer, sensitive=False,
                        observation=f"Calculator displays {answer} after {expression} =",
                        expected="Result matches the requested expression.")

    key = state.get("next_key")
    if key:
        center = state.get("center")
    elif not any("calculator_key" in entry for entry in history):
        # Never erase a user's previous calculation without approval.
        key = "op_clr"
        center = button_center(screen, key)
    else:
        return None
    if not center or previous.get("formula") == state["formula"]:
        return None
    step = Decision(action="tap", x=center[0], y=center[1], sensitive=key == "op_clr",
                    observation="Read the current Calculator display.",
                    expected="Clear existing input." if key == "op_clr" else f"Press {key}.")
    return step if calculator_key(screen, step) == key else None


def protect_input(step: Decision, screen: Screen, state: dict | None,
                  history: list) -> tuple[Decision, str | None]:
    """Keep matching input and prevent repeated resets in the same task."""
    key = calculator_key(screen, step)
    if not key or (key not in {"op_clr", "del"} and not KEYPAD.fullmatch(key)):
        return step, None
    last = next((h for h in reversed(history) if "calculator_key" in h), {})
    previous_display = last.get("display_before") or {}
    if last.get("calculator_key") == "eq" and previous_display.get("expression"):
        return step, "Equals was already tapped. Check the visible result before doing anything else."
    if state and "next_key" in state:
        if key == state["next_key"]:
            return step, None
        if "center" not in state:
            return step, "Preserve the formula. The next Calculator key is missing or ambiguous."
        x, y = state["center"]
        replacement = Decision(action="tap", x=x, y=y, sensitive=step.sensitive,
                               observation="Calculator input matches the requested expression.",
                               expected=f"Continue the calculation using {state['next_key']}.")
        if calculator_key(screen, replacement) != state["next_key"]:
            return step, "The next Calculator key is obscured. Preserve the current formula."
        log.info("Preserving Calculator input. Replacing %s with %s.", key, state["next_key"])
        return replacement, None
    if key == "op_clr" and any(h.get("calculator_key") == "op_clr" for h in history):
        return step, "Already cleared once. Continue from the visible formula or report the blocker."
    return step, None
