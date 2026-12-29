# Connects Python to the Android device through ADB and performs actions like tapping, swiping, typing and opening apps.
import io
import logging
import re
import shlex
import subprocess
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import quote

from PIL import Image

from schemas import PACKAGE, PLAY_STORE, Decision, Screen

log = logging.getLogger(__name__)
LAUNCHER = ("-a", "android.intent.action.MAIN", "-c", "android.intent.category.LAUNCHER")
START = ("shell", "am", "start", "--user", "current", "-W")


class DeviceError(RuntimeError):
    pass


def ui_text(element: ET.Element) -> str:
    if element.get("password") == "true":
        return "[hidden]"
    return (element.get("text") or element.get("content-desc", "")).strip()


def control_labels(element: ET.Element) -> Iterator[str]:
    """Compose often puts a control's text on a zero-size child (e.g. Search)."""
    if text := ui_text(element):
        yield text
    for child in element:
        if child.get("clickable") != "true":
            yield from control_labels(child)


def store_listing(group: ET.Element) -> dict | None:
    """Recognize a detail header within the Install button's own UI group."""
    if not len(group) or group.get("clickable") == "true":
        return None
    header = [n for n in group[0].iter("node") if n.get("class") == "android.widget.TextView"
              and ui_text(n) and n.get("bounds") != "[0,0][0,0]"]
    if (len(header) >= 2 and header[0].get("clickable") != "true"
            and header[1].get("clickable") == "true"):
        return {"title": ui_text(header[0])[:120], "publisher": ui_text(header[1])[:120]}
    return None


def parse_ui(xml: bytes, size: tuple[int, int]) -> list[dict]:
    """Strip uiautomator's status lines and keep useful visible controls."""
    start, end = xml.find(b"<hierarchy"), xml.rfind(b"</hierarchy>")
    if start < 0 or end < start:
        raise DeviceError("UI hierarchy unavailable")
    root = ET.fromstring(xml[start:end + len(b"</hierarchy>")])
    parents = {child: parent for parent in root.iter() for child in parent
               if child.get("package") == PLAY_STORE}
    width, height = size
    nodes = []
    for element in root.iter("node"):
        attrs = element.attrib
        bounds = re.fullmatch(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", attrs.get("bounds", ""))
        if not bounds:
            continue
        left, top, right, bottom = map(int, bounds.groups())
        if not (left < right <= width and top < bottom <= height):
            continue
        label = ui_text(element)
        resource = attrs.get("resource-id", "").split("/")[-1]
        flags = [k for k in ("clickable", "focused", "scrollable", "password", "selected")
                 if attrs.get(k) == "true"]
        if attrs.get("class") == "android.widget.EditText":
            flags.append("editable")
        extra = {}
        parent = parents.get(element)
        if parent is not None and "clickable" in flags:
            labels = dict.fromkeys(control_labels(element))
            label = " | ".join(labels)
            if any(text.casefold() == "install" for text in labels):
                extra = {"install": True, "listing": store_listing(parent)}
        elif parent is not None and "\n" in label and not flags and not len(element):
            # Keep the result's hit area separate from its Install button.
            lines = [line.strip() for line in label.splitlines() if line.strip()]
            if (len(lines) == 2 and parent.get("package") == PLAY_STORE
                    and parent.get("clickable") == "true" and parent.get("enabled") != "false"):
                extra["result_header"] = {"title": lines[0][:120], "publisher": lines[1][:120]}
                flags.extend(["clickable", "via_parent"])
        if attrs.get("checkable") == "true":
            flags.append("checked" if attrs.get("checked") == "true" else "unchecked")
        if attrs.get("enabled") == "false":
            flags.append("disabled")
        if not (label or resource or flags):
            continue
        nodes.append({
            "package": attrs.get("package", ""),
            "id": resource, "label": label[:120], "flags": flags,
            "bounds": [left, top, right, bottom], **extra,
            "center": [round((left + right) * 500 / width),
                       round((top + bottom) * 500 / height)],
        })
    return nodes


@dataclass
class Android:
    adb: str
    serial: str = ""

    def _run(self, *args: str, write: bool = False, timeout: int = 15,
             marker: bytes = b"") -> bytes:
        # A lost reply after an input command does not mean it failed. Never replay it.
        attempts = 1 if write else 3
        for attempt in range(attempts):
            try:
                proc = subprocess.run(
                    [self.adb, *args], capture_output=True, timeout=timeout, check=False
                )
                # exec-out sometimes exits successfully with a truncated USB stream.
                if proc.returncode == 0 and marker in proc.stdout:
                    return proc.stdout
                if b"unauthorized" in proc.stderr:
                    raise DeviceError("Unlock the phone and accept USB debugging.")
            except subprocess.TimeoutExpired:
                pass
            except OSError as exc:
                raise DeviceError("Cannot run ADB. Check ADB_PATH in .env.") from exc
            if attempt + 1 < attempts:
                log.warning("ADB read failed. Retrying in %ds.", 2 ** attempt)
                time.sleep(2 ** attempt)
        if write:
            raise DeviceError("ADB action outcome is uncertain. Check the phone before retrying.")
        raise DeviceError("ADB read failed. Check USB, authorization and the device serial.")

    def connect(self) -> None:
        if not self.serial:
            self.serial = self._find_device()
        if self._device("get-state").strip() != b"device":
            raise DeviceError("Device is offline or unauthorized.")

    def _find_device(self) -> str:
        for delay in (0, 1, 2, 4):
            time.sleep(delay)
            devices = re.findall(rb"^(\S+)\t", self._run("devices"), re.MULTILINE)
            if len(devices) > 1:
                raise DeviceError("Multiple devices found. Set ADB_SERIAL in .env.")
            if devices:
                return devices[0].decode()
        raise DeviceError("No Android device found. Check USB debugging and cable.")

    def _device(self, *args: str, **kwargs) -> bytes:
        if not self.serial:
            raise DeviceError("Connect to a device first.")
        return self._run("-s", self.serial, *args, **kwargs)

    def packages(self) -> list[str]:
        user = self._device("shell", "am", "get-current-user").decode().strip()
        if not user.isdecimal():
            raise DeviceError("Could not identify the current Android user.")
        data = self._device("shell", "pm", "list", "packages", "--user", user)
        names = re.findall(r"^package:(\S+)", data.decode(errors="replace"), re.MULTILINE)
        if not names:
            raise DeviceError("Could not list installed packages.")
        return sorted(names)

    def launch(self, package: str) -> str:
        if not PACKAGE.fullmatch(package):
            raise DeviceError("Invalid Android package.")
        data = self._device("shell", "cmd", "package", "resolve-activity", "--brief",
                            "--user", "current", *LAUNCHER, "-p", package)
        component = next((line.strip() for line in data.decode(errors="replace").splitlines()
                          if line.startswith(package + "/")), "")
        if not re.fullmatch(r"[\w.]+/[\w.$]+", component):
            return "No launcher found for this package. Try package discovery."
        result = self._device(*START, *LAUNCHER, "-n", shlex.quote(component), write=True)
        if b"Status: ok" not in result:
            return "Launch was not confirmed. Inspect the screen."
        return "Launch reported OK. Check foreground app."

    def screenshot(self) -> Screen:
        raw = self._device("exec-out", "screencap", "-p", marker=b"IEND")
        try:
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                original = image.size
                image.thumbnail((1560, 1560))
                buf = io.BytesIO()
                image.convert("RGB").save(buf, format="PNG", compress_level=2)
                return Screen(original, buf.getvalue(), [])
        except (OSError, ValueError) as exc:
            raise DeviceError("Invalid screenshot. Check the display and USB connection.") from exc

    def observe(self) -> Screen:
        # Dump first so the final visual check happens just before input.
        try:
            xml = self._device("exec-out", "uiautomator", "dump", "/dev/tty",
                               timeout=10, marker=b"</hierarchy>")
        except DeviceError:
            log.warning("UI dump unavailable. Using screenshot only.")
            return self.screenshot()
        screen = self.screenshot()
        try:
            screen.nodes = parse_ui(xml, screen.size)
        except (DeviceError, ET.ParseError):
            log.warning("Invalid UI dump. Using screenshot only.")
        return screen

    def act(self, step: Decision, screen: Screen) -> str:
        if step.action == "store_search":
            # Search only. This intent never installs an app.
            uri = "market://search?q=" + quote(step.text, safe="") + "&c=apps"
            result = self._device(*START, "-a", "android.intent.action.VIEW", "-d", shlex.quote(uri),
                                  "-p", PLAY_STORE, write=True)
            if b"Status: ok" not in result:
                return "Store search was not confirmed. Inspect the current screen."
            return "Search submitted to Google Play. Check the exact title in the results."
        if step.action == "packages":
            query = step.text.lower()
            matches = [p for p in self.packages() if query in p.lower()]
            return f"{len(matches)} matches. First 40: {matches[:40]}"
        if step.action == "launch":
            return self.launch(step.package)
        if step.action == "wait":
            time.sleep(1.5)
            return "Waited for screen to settle."
        self._device("shell", "input", *self._input_args(step, screen), write=True)
        return "Input dispatched. Verify effect on next screen."

    @staticmethod
    def _input_args(step: Decision, screen: Screen) -> list[str]:
        if step.action in {"tap", "swipe"}:
            coords = screen.pixel(step.x, step.y)
            if step.action == "swipe":
                coords += (*screen.pixel(step.end_x, step.end_y), 400)
            return [step.action, *map(str, coords)]
        if step.action == "type":
            # adb shell joins its arguments. Quote for the Android shell too.
            return ["text", shlex.quote(step.text.replace(" ", "%s"))]
        if step.action in {"back", "home", "enter"}:
            return ["keyevent", "KEYCODE_" + step.action.upper()]
        raise DeviceError("Unsupported input command.")
