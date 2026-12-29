"""Small, bounded ADB tools. No model-generated shell commands."""

import io
import logging
import re
import shlex
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageStat

from schemas import PACKAGE, Decision

log = logging.getLogger(__name__)
LAUNCHER = ("-a", "android.intent.action.MAIN", "-c", "android.intent.category.LAUNCHER")
PLAY_STORE = "com.android.vending"


class DeviceError(RuntimeError):
    pass


@dataclass
class Screen:
    size: tuple[int, int]
    png: bytes
    nodes: list[dict]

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

    def changed(self, other: "Screen", decision: Decision) -> bool:
        """Use a local visual check only when fresh UI data confirms the same control."""
        if self.size != other.size:
            return True
        target = self.target(decision)
        local = False
        if decision.action == "tap" and self.in_store():
            if not target:
                return True
            if target != other.target(decision):
                return True
            local = bool(target["label"] and "clickable" in target["flags"]
                         and "disabled" not in target["flags"] and "bounds" in target)
        elif decision.action in {"type", "enter"} and self.in_store():
            field = self.focused_field()
            if field is None or field != other.focused_field():
                return True
            target, local = field, True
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


def ui_text(element: ET.Element) -> str:
    if element.get("password") == "true":
        return "[hidden]"
    return (element.get("text") or element.get("content-desc", "")).strip()


def control_labels(element: ET.Element) -> list[str]:
    """Compose often puts a control's text on a zero-size child (e.g. Search)."""
    text = ui_text(element)
    labels = [text] if text else []
    for child in element:
        if child.get("clickable") != "true":
            labels.extend(control_labels(child))
    return list(dict.fromkeys(labels))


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
    parents = {child: parent for parent in root.iter() for child in parent}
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
        if attrs.get("package") == PLAY_STORE and "clickable" in flags:
            labels = control_labels(element)
            label = " | ".join(labels)
            if any(text.casefold() == "install" for text in labels):
                extra["install"] = True
                extra["listing"] = store_listing(parents[element])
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


class Android:
    def __init__(self, adb: str, serial: str = ""):
        self.adb = adb
        self.serial = serial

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
            for attempt in range(4):
                lines = self._run("devices").decode(errors="replace").splitlines()
                devices = [line.split() for line in lines if "\t" in line]
                if len(devices) > 1:
                    raise DeviceError("Multiple devices found. Set ADB_SERIAL in .env.")
                if devices:
                    self.serial = devices[0][0]
                    break
                if attempt < 3:
                    time.sleep(2 ** attempt)
            if not self.serial:
                raise DeviceError("No Android device found. Check USB debugging and cable.")
        if self._device("get-state").strip() != b"device":
            raise DeviceError("Device is offline or unauthorized.")

    def _device(self, *args: str, **kwargs) -> bytes:
        if not self.serial:
            raise DeviceError("Connect to a device first.")
        return self._run("-s", self.serial, *args, **kwargs)

    def packages(self) -> list[str]:
        user = self._device("shell", "am", "get-current-user").decode().strip()
        if not user.isdecimal():
            raise DeviceError("Could not identify the current Android user.")
        data = self._device("shell", "pm", "list", "packages", "--user", user)
        names = [line.removeprefix("package:").strip()
                 for line in data.decode(errors="replace").splitlines()
                 if line.startswith("package:")]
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
        result = self._device("shell", "am", "start", "--user", "current", "-W",
                              *LAUNCHER, "-n", shlex.quote(component), write=True)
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
        xml = None
        try:
            xml = self._device("exec-out", "uiautomator", "dump", "/dev/tty",
                               timeout=10, marker=b"</hierarchy>")
        except DeviceError:
            log.warning("UI dump unavailable. Using screenshot only.")
        screen = self.screenshot()
        try:
            if xml:
                screen.nodes = parse_ui(xml, screen.size)
        except (DeviceError, ET.ParseError):
            log.warning("Invalid UI dump. Using screenshot only.")
        return screen

    def act(self, step: Decision, screen: Screen) -> str:
        if step.action == "packages":
            matches = [p for p in self.packages() if step.text.lower() in p.lower()]
            return f"{len(matches)} matches. First 40: {matches[:40]}"
        if step.action == "launch":
            return self.launch(step.package)
        if step.action == "wait":
            time.sleep(1.5)
            return "Waited for screen to settle."
        if step.action in {"tap", "swipe"}:
            coords = screen.pixel(step.x, step.y)
            if step.action == "swipe":
                coords += (*screen.pixel(step.end_x, step.end_y), 400)
            args = [step.action, *map(str, coords)]
        elif step.action == "type":
            # adb shell joins its arguments. Quote for the Android shell too.
            args = ["text", shlex.quote(step.text.replace(" ", "%s"))]
        elif step.action in {"back", "home", "enter"}:
            args = ["keyevent", "KEYCODE_" + step.action.upper()]
        else:
            raise DeviceError("Unsupported input command.")
        self._device("shell", "input", *args, write=True)
        return "Input dispatched. Verify effect on next screen."
