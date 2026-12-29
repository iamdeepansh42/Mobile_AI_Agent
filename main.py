"""Windows terminal entry point."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from agent import KNOWN_APPS, Agent, Gemini, ModelError
from schemas import Decision
from tools import Android, DeviceError, Screen

DEFAULT_ADB = r"C:\Users\DELL\Downloads\platform-tools-latest-windows\platform-tools\adb.exe"


def approve(step: Decision, screen: Screen) -> bool:
    
    details = {"action": step.action, **step.arguments(), "expected": step.expected}
    if step.action in {"tap", "swipe"}:
        details["start_pixel"] = screen.pixel(step.x, step.y)
        details["target"] = screen.target(step)
        if step.action == "tap" and (details["target"] or {}).get("install"):
            print("INSTALL requested. Verify the app name and publisher on the phone.")
    if step.action == "swipe":
        details["end_pixel"] = screen.pixel(step.end_x, step.end_y)
    print("\nCheck the phone before approving this one action.")
    print(json.dumps(details, indent=2, ensure_ascii=True))
    reply = input("Type yes to proceed, anything else to stop: ")
    return reply.strip().lower() == "yes"

#Loading the configuration, taking user input, and setting up the Android device.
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

    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ModelError("Set GEMINI_API_KEY in .env before running a task. Try --check locally.")
    model = os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"
    print("Gemini receives the task, screenshots, UI text, package matches and recent actions.")
    print("Unlock the phone, hide private content and supervise the run. Ctrl+C stops it.")
    task = (args.task if args.task is not None else input("Task: ")).strip()
    if not task:
        parser.error("Provide a nonempty task.")
    options = types.HttpOptions(timeout=45_000, retry_options=types.HttpRetryOptions(attempts=1))
    with genai.Client(api_key=key, http_options=options) as client:
        result = Agent(phone, Gemini(client, model), approve, args.max_actions).run(task)
    status = "SUCCESS" if result.success else "FAILED"
    safe = "".join(c for c in result.message if c.isprintable() or c == "\n")
    print(f"{status} ({result.actions} actions) {safe}")
    return 0 if result.success else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("agent", "tools"):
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
