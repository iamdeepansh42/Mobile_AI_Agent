# Entry point of the project that takes user input, loads configurations, initializes Gemini and starts the agent.

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from agent import KNOWN_APPS, Agent
from calculator import requested_expression
from prompts import Gemini, ModelError
from schemas import Decision, Result, Screen
from tools import Android, DeviceError

DEFAULT_ADB = r"C:\Users\DELL\Downloads\platform-tools-latest-windows\platform-tools\adb.exe"


def approve(step: Decision, screen: Screen) -> bool:
    """Escape text supplied by the model or phone before showing it in the terminal."""
    print("\nCheck the phone before approving this action.")
    if step.action in {"tap", "swipe"}:
        target = screen.target(step) or {}
        path = str(screen.pixel(step.x, step.y))
        if step.action == "swipe":
            path += f" to {screen.pixel(step.end_x, step.end_y)}"
        print(f"{step.action.upper()} at {path}")
        details = {k: target[k] for k in ("package", "label", "id") if target.get(k)}
        print("Target", json.dumps(details) if details else "Unknown")
        if target.get("install"):
            print("INSTALL - verify title and publisher", json.dumps(target.get("listing")))
        elif target.get("result_header"):
            print("Listing", json.dumps(target["result_header"]))
    else:
        args = step.arguments()
        print(step.action.upper(), json.dumps(args) if args else "")
    print("Expected", json.dumps(step.expected))
    reply = input("Type yes to proceed, anything else to stop: ")
    return reply.strip().lower() == "yes"


def report(result: Result) -> int:
    status = "SUCCESS" if result.success else "FAILED"
    safe = "".join(c for c in result.message if c.isprintable() or c == "\n")
    print(f"{status} ({result.actions} actions) {safe}")
    if result.success:
        print("Task has completed successfully.")
    return 0 if result.success else 1


def main() -> int:
    load_dotenv(Path(__file__).with_name(".env"), encoding="utf-8-sig")
    parser = argparse.ArgumentParser(description="Run one Android task with Gemini.")
    parser.add_argument("task", nargs="?", help="A single quoted task. Omit to enter interactively.")
    parser.add_argument("--check", action="store_true", help="Check ADB locally without Gemini.")
    parser.add_argument("--max-actions", type=int, default=os.getenv("MAX_ACTIONS", "20"))
    args = parser.parse_args()
    if not 1 <= args.max_actions <= 100:
        parser.error("--max-actions must be between 1 and 100")
    phone = Android(os.getenv("ADB_PATH") or DEFAULT_ADB, os.getenv("ADB_SERIAL", "").strip())
    if args.check:
        phone.connect()
        apps = phone.packages()
        screen = phone.observe()
        print(f"ADB connected. Screenshot {screen.size[0]} x {screen.size[1]}. "
              f"UI nodes: {len(screen.nodes)}. Installed packages: {len(apps)}.")
        print("Recognized apps:", ", ".join(sorted(KNOWN_APPS.intersection(apps))) or "none")
        print("Local check only. No data sent to Gemini.")
        return 0

    print("When used, Gemini receives the task, screenshots, UI text and recent actions.")
    print("Unlock the phone, hide private content and supervise the run. Ctrl+C stops it.")
    task = (args.task if args.task is not None else input("Task: ")).strip()
    if not task:
        parser.error("Provide a nonempty task.")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if requested_expression(task):
        print("Calculator will use local controls and result verification when available.")
        if not key:
            return report(Agent(phone, None, approve, args.max_actions).run(task))
    if not key:
        raise ModelError("Set GEMINI_API_KEY in .env before running a task. Try --check locally.")
    model = os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"
    timeout = os.getenv("GEMINI_TIMEOUT_SECONDS", "20").strip()
    if not timeout.isdecimal() or not 5 <= int(timeout) <= 120:
        parser.error("GEMINI_TIMEOUT_SECONDS must be between 5 and 120")
    options = types.HttpOptions(timeout=int(timeout) * 1000, retry_options=types.HttpRetryOptions(attempts=1))
    with genai.Client(api_key=key, http_options=options) as client:
        agent = Agent(phone, Gemini(client, model), approve, args.max_actions)
        return report(agent.run(task))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("agent", "calculator", "prompts", "tools"):
        logging.getLogger(name).setLevel(logging.INFO)
    sys.stdout.reconfigure(errors="backslashreplace")
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit("Stopped by operator.")
    except (DeviceError, ModelError) as exc:
        sys.exit(f"FAILED: {exc}")
    except Exception as exc:
        sys.exit(f"FAILED: Unexpected {type(exc).__name__}. Check configuration and dependencies.")
