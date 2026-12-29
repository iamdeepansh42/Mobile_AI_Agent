"""Offline tests. No real API key, network connection or Android device needed."""

import io
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

import httpx
from google import genai
from google.genai import types
from PIL import Image
from pydantic import ValidationError

from agent import (Agent, CALCULATOR, Gemini, ModelError, needs_approval,
                   search_proposal, store_blocker)
from main import approve
from schemas import Decision, Verdict
from tools import PLAY_STORE, Android, DeviceError, Screen, parse_ui


def decision(action, **kwargs):
    return Decision(action=action, observation="App visible", expected="Display changes",
                    sensitive=False, **kwargs)


def frame(color="white"):
    buf = io.BytesIO()
    Image.new("RGB", (720, 1560), color).save(buf, format="PNG")
    return Screen((1080, 2340), buf.getvalue(), [])


def store_frame(content, banner=False):
    screen = frame()
    if banner:
        with Image.open(io.BytesIO(screen.png)) as image:
            image.paste("black", (0, 0, image.width, 550))
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            screen.png = buf.getvalue()
    xml = f"<hierarchy>{content}</hierarchy>".replace("<node ", f'<node package="{PLAY_STORE}" ')
    screen.nodes = parse_ui(xml.encode(), screen.size)
    return screen


SEARCH = '''<node clickable="true" bounds="[432,2030][648,2137]">
    <node bounds="[0,0][0,0]" text="Search"/>
</node>'''
INSTALL = '''<node clickable="true" bounds="[37,1627][1044,1771]">
    <node bounds="[415,1669][535,1729]" text="Install"/>
</node>'''
GAMES = '<node clickable="true" text="Games" bounds="[0,2030][216,2137]"/>'
FEED = SEARCH + GAMES + INSTALL + '''
    <node clickable="true" text="Recommended" bounds="[300,700][900,900]"/>'''
SEARCH_BOX = '<node clickable="true" text="Search apps &amp; games" bounds="[36,97][852,241]"/>'
DETAIL = '''<node bounds="[0,1111][1080,2137]">
    <node bounds="[36,1147][1044,1363]">
        <node class="android.widget.TextView" bounds="[324,1147][661,1243]" text="Instagram"/>
        <node class="android.widget.TextView" bounds="[324,1201][523,1303]"
              clickable="true" text="Publisher"/>
    </node>''' + INSTALL + "</node>"


class PlayStoreTests(unittest.TestCase):
    def test_search_uses_current_bounds_and_rejects_ambiguous_controls(self):
        moved = SEARCH.replace("432", "216").replace("648", "432")
        task = "Install Instagram"
        step = search_proposal(task, store_frame(moved + GAMES))
        self.assertEqual((step.x, step.y), (300, 890))
        for content in (GAMES, moved + SEARCH + GAMES,
                        SEARCH.replace('clickable=', 'enabled="false" clickable=') + GAMES,
                        SEARCH + GAMES + DETAIL,
                        SEARCH + GAMES + '<node clickable="true" text="Ad" bounds="[480,2040][600,2110]"/>'):
            self.assertIsNone(search_proposal(task, store_frame(content)))
        self.assertIsNone(search_proposal("Read reviews", store_frame(FEED)))

    def test_planner_receives_exact_control_even_past_node_limit(self):
        feed = store_frame(FEED)
        feed.nodes = [feed.nodes[-1]] * 105 + feed.nodes
        client = Mock()
        call = client.models.generate_content
        call.return_value.text = decision("tap", x=500, y=890).model_dump_json()
        Gemini(client, "test").ask("Install Instagram", feed, [], 20, [])
        context = json.loads(call.call_args.kwargs["contents"][0])
        self.assertEqual(context["store_search_control"], {"label": "Search", "center": [500, 890]})

    def test_off_center_search_survives_banner_change(self):
        screen = store_frame(SEARCH)
        tap = decision("tap", x=510, y=889)
        self.assertEqual(screen.target(tap)["label"], "Search")
        self.assertIsNone(store_blocker("Install Instagram", tap, screen))
        self.assertFalse(screen.changed(store_frame(SEARCH, banner=True), tap))
        self.assertTrue(screen.changed(store_frame(SEARCH.replace("Search", "Games")), tap))
        self.assertTrue(screen.changed(store_frame(SEARCH.replace("2030", "2035")), tap))
        self.assertTrue(screen.changed(frame("black"), tap))
        dark = frame("black")
        dark.nodes = screen.nodes
        self.assertTrue(screen.changed(dark, tap))

    def test_missing_target_and_promotional_install_rejected(self):
        task = "Install Instagram"
        screen = store_frame(SEARCH + INSTALL)
        self.assertTrue(store_blocker(task, decision("tap", x=792, y=669), screen))
        self.assertTrue(store_blocker(task, decision("tap", x=440, y=725), screen))
        self.assertTrue(store_blocker(task, decision("tap", x=440, y=725), frame()))

    def test_feed_recommendation_redirects_to_search(self):
        feed = store_frame(SEARCH + '''
            <node clickable="true" text="Games" bounds="[0,2030][216,2137]"/>
            <node clickable="true" text="Recommended" bounds="[300,700][900,900]"/>''')
        tap = decision("tap", x=480, y=350)
        self.assertIn("Search", store_blocker("Install Instagram", tap, feed))
        self.assertIsNone(store_blocker("Install Instagram", decision("tap", x=500, y=890), feed))

    def test_non_store_preserves_whole_screen_check(self):
        old, new = store_frame(SEARCH), store_frame(SEARCH, banner=True)
        for s in (old, new):
            s.nodes[0]["package"] = "org.example"
        self.assertTrue(old.changed(new, decision("tap", x=500, y=890)))

    def test_install_bound_to_listing_and_publisher(self):
        screen = store_frame(DETAIL)
        tap = decision("tap", x=440, y=725)
        self.assertTrue(needs_approval(tap, screen))
        self.assertIsNone(store_blocker("Install Instagram", tap, screen))
        self.assertTrue(store_blocker("Install another app", tap, screen))
        self.assertTrue(store_blocker("Read Instagram reviews", tap, screen))
        self.assertTrue(screen.changed(store_frame(DETAIL.replace("Publisher", "Other")), tap))
        self.assertTrue(screen.changed(store_frame(DETAIL.replace("Instagram", "Other")), tap))
        self.assertFalse(screen.changed(store_frame(DETAIL, banner=True), tap))

    def test_typing_requires_same_focused_field(self):
        xml = '''<node class="android.widget.EditText" focused="true"
                       bounds="[0,900][900,1000]" text="Search"/>'''
        screen = store_frame(xml)
        step = decision("type", text="Instagram")
        self.assertIsNone(store_blocker("Install Instagram", step, screen))
        self.assertFalse(screen.changed(store_frame(xml, banner=True), step))
        self.assertTrue(screen.changed(store_frame(SEARCH), step))
        self.assertTrue(store_blocker("Install Instagram", step, store_frame(SEARCH)))


class ToolTests(unittest.TestCase):
    @patch("builtins.print")
    def test_approval_accepts_only_yes_in_any_case(self, _print):
        screen = frame()
        tap = decision("tap", x=383, y=764)
        for reply in ("yes", "YES", "Yes", " yEs ", "", "no", "y", "yes please", "python main.py"):
            with self.subTest(reply=reply), patch("builtins.input", return_value=reply):
                self.assertEqual(approve(tap, screen), reply in ("yes", "YES", "Yes", " yEs "))

    def test_scaling_and_orientation(self):
        screen = frame()
        self.assertEqual(screen.pixel(0, 0), (0, 0))
        self.assertEqual(screen.pixel(500, 500), (540, 1170))
        self.assertEqual(screen.pixel(1000, 1000), (1079, 2339))
        screen.size = (2340, 1080)
        self.assertEqual(screen.pixel(1000, 1000), (2339, 1079))

    def test_ui_center_and_password(self):
        xml = b'''noise<hierarchy><node text="secret" password="true"
        bounds="[100,200][300,400]"/></hierarchy>status'''
        nodes = parse_ui(xml, (400, 600))
        self.assertEqual(nodes[0]["center"], [500, 500])
        self.assertNotIn("secret", str(nodes))

    def test_reject_unsafe_or_malformed_arguments(self):
        for name, args in [
            ("tap", {"x": 1}), ("tap", {"x": 1200, "y": 1}),
            ("swipe", {"x": 0, "y": 0}), ("type", {"text": "hi\n"}),
            ("launch", {"package": "a; echo injected"}), ("shell", {}),
            ("home", {"text": "extra"}), ("done", {}),
        ]:
            with self.subTest(action=name), self.assertRaises(ValidationError):
                decision(name, **args)

    def test_input_commands(self):
        phone = Android("adb", "device")
        phone._device = Mock()
        screen = frame()
        phone.act(decision("type", text="hello & more"), screen)
        phone._device.assert_called_with("shell", "input", "text", "'hello%s&%smore'", write=True)
        phone.act(decision("swipe", x=0, y=1000, end_x=500, end_y=0), screen)
        phone._device.assert_called_with("shell", "input", "swipe", "0", "2339", "540", "0",
                                         "400", write=True)
        for key in ("back", "home", "enter"):
            phone.act(decision(key), screen)
            phone._device.assert_called_with("shell", "input", "keyevent",
                                             "KEYCODE_" + key.upper(), write=True)

    @patch("tools.subprocess.run", side_effect=subprocess.TimeoutExpired("adb", 1))
    def test_no_replay_on_timeout(self, run):
        with self.assertRaises(DeviceError):
            Android("adb", "device").act(decision("home"), frame())
        self.assertEqual(run.call_count, 1)

    @patch("tools.time.sleep")
    @patch("tools.subprocess.run")
    def test_partial_read_retries_on_same_device(self, run, sleep):
        run.side_effect = [
            subprocess.CompletedProcess([], 0, b"fragment", b""),
            subprocess.CompletedProcess([], 0, b"valid IEND", b""),
        ]
        self.assertEqual(Android("adb", "phone")._device("exec-out", marker=b"IEND"), b"valid IEND")
        for call in run.call_args_list:
            self.assertEqual(call.args[0][:3], ["adb", "-s", "phone"])

    def test_approval_policy(self):
        screen = frame()
        tap = decision("tap", x=500, y=500)
        self.assertTrue(needs_approval(tap, screen))
        screen.nodes = [{"package": CALCULATOR, "id": "digit_4", "flags": ["clickable"],
                         "center": [500, 500]}]
        self.assertFalse(needs_approval(tap, screen))
        tap.sensitive = True
        self.assertTrue(needs_approval(tap, screen))
        for action in (decision("enter"), decision("type", text="hello"),
                       decision("launch", package="org.example.app")):
            self.assertTrue(needs_approval(action, screen))


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.phone = Mock()
        self.phone.packages.return_value = [CALCULATOR]
        self.phone.observe.return_value = self.phone.screenshot.return_value = frame()
        self.phone.act.return_value = "Input dispatched"
        self.model = Mock()
        self.approve = Mock(return_value=False)
        self.agent = Agent(self.phone, self.model, self.approve, 1)

    def test_denial_stops_before_action(self):
        self.model.ask.return_value = decision("tap", x=30, y=40)
        result = self.agent.run("Delete")
        self.assertFalse(result.success)
        self.approve.assert_called_once()
        self.phone.act.assert_not_called()

    @patch("agent.time.sleep")
    def test_replan_to_search_without_approving_promo(self, sleep):
        feed = store_frame(SEARCH + INSTALL)
        self.phone.observe.side_effect = [feed, feed, store_frame(SEARCH, banner=True), feed]
        promo = decision("tap", x=440, y=725)
        search = decision("tap", x=500, y=890)
        self.model.ask.side_effect = [promo, search, decision("fail", answer="End of simulation")]
        self.approve.return_value = True
        self.agent.run("Install Instagram")
        self.approve.assert_called_once_with(search, feed)
        self.phone.act.assert_called_once_with(search, feed)

    @patch("agent.time.sleep")
    def test_blocked_feed_taps_recover_using_live_controls(self, sleep):
        feed = store_frame(FEED)
        search_page = store_frame(SEARCH_BOX + INSTALL)
        focused = store_frame('''<node class="android.widget.EditText" focused="true"
                              bounds="[36,97][852,241]" text="Search"/>''')
        self.phone.observe.side_effect = [
            feed, store_frame(FEED, banner=True), search_page, search_page, focused, focused, focused
        ]
        self.model.ask.side_effect = [
            decision("tap", x=440, y=725), decision("tap", x=440, y=725),
            decision("type", text="Instagram"), decision("fail", answer="End of simulation"),
        ]
        self.agent.max_actions = 3
        self.approve.return_value = True
        self.agent.run("Open Google Play Store, search for Instagram and install Instagram")
        self.assertEqual(self.approve.call_args_list, self.phone.act.call_args_list)
        steps = [call.args[0] for call in self.phone.act.call_args_list]
        self.assertEqual([step.action for step in steps], ["tap", "tap", "type"])
        self.assertEqual(feed.target(steps[0])["label"], "Search")
        self.assertEqual(search_page.target(steps[1])["label"], "Search apps & games")

    def test_search_replacement_requires_own_approval(self):
        feed = store_frame(FEED)
        self.phone.observe.return_value = feed
        self.model.ask.return_value = decision("tap", x=480, y=350)
        result = self.agent.run("Install Instagram")
        self.assertIn("Approval declined", result.message)
        self.assertEqual(feed.target(self.approve.call_args.args[0])["label"], "Search")
        self.phone.act.assert_not_called()

    def test_moved_search_after_approval_is_not_tapped(self):
        moved = FEED.replace("432", "216").replace("648", "432")
        self.phone.observe.side_effect = [store_frame(FEED), store_frame(moved), store_frame(moved)]
        self.model.ask.side_effect = [decision("tap", x=480, y=350),
                                      decision("fail", answer="End of simulation")]
        self.approve.return_value = True
        self.agent.run("Install Instagram")
        self.approve.assert_called_once()
        self.phone.act.assert_not_called()

    def test_approved_install_cannot_move_to_other_publisher(self):
        screen = store_frame(DETAIL)
        changed = store_frame(DETAIL.replace("Publisher", "Other"))
        self.phone.observe.side_effect = [screen, changed, changed]
        self.model.ask.side_effect = [decision("tap", x=440, y=725),
                                      decision("fail", answer="Uncertain listing")]
        self.approve.return_value = True
        result = self.agent.run("Install Instagram")
        self.assertFalse(result.success)
        self.approve.assert_called_once()
        self.phone.act.assert_not_called()

    def test_password_screen_withheld_before_request(self):
        client = Mock()
        screen = frame()
        screen.nodes = [{"flags": ["password"]}]
        with self.assertRaises(ModelError):
            Gemini(client, "test").ask("Open app", screen, [], 1, [])
        client.models.generate_content.assert_not_called()

    def test_multiple_devices_require_selection(self):
        phone = Android("adb")
        phone._run = Mock(return_value=b"List of devices attached\none\tdevice\ntwo\tdevice\n")
        with self.assertRaisesRegex(DeviceError, "ADB_SERIAL"):
            phone.connect()

    def test_stale_screen_discards_approval(self):
        self.approve.return_value = True
        self.phone.screenshot.return_value = frame("black")
        self.model.ask.side_effect = [decision("enter"), decision("fail", answer="Screen changed")]
        self.assertFalse(self.agent.run("Search").success)
        self.phone.act.assert_not_called()

    @patch("agent.time.sleep")
    def test_budget_allows_verification_but_no_extra_action(self, sleep):
        self.model.ask.return_value = decision("home")
        result = self.agent.run("Show home")
        self.assertFalse(result.success)
        self.assertEqual(self.phone.observe.call_count, 2)
        self.phone.act.assert_called_once()

    def test_rejected_completion_replans(self):
        self.model.ask.side_effect = [
            decision("done", answer="1000"), Verdict(complete=False, evidence="App missing"),
            decision("fail", answer="Locked"),
        ]
        self.assertFalse(self.agent.run("Calculate").success)
        self.assertEqual(self.model.ask.call_count, 3)

    @patch("agent.time.sleep")
    def test_real_sdk_with_fake_http_responses(self, sleep):
        # Exercise SDK request serialization, image, schema, history and verification.
        responses = iter(["{}", decision("launch", package=CALCULATOR).model_dump_json(),
                          decision("done", answer="Calculator is open").model_dump_json(),
                          Verdict(complete=True, evidence="Keypad visible").model_dump_json()])
        requests = []

        def reply(request):
            requests.append(json.loads(request.content))
            content = {"role": "model", "parts": [{"text": next(responses)}]}
            return httpx.Response(200, json={"candidates": [{"content": content}]})

        options = types.HttpOptions(client_args={"transport": httpx.MockTransport(reply)})
        with genai.Client(api_key="offline-test", http_options=options) as client:
            self.agent.model = Gemini(client, "gemini-3.1-flash-lite")
            result = self.agent.run("Open Calculator")
        self.assertTrue(result.success)
        self.assertEqual(result.actions, 1)
        self.assertEqual(self.phone.observe.call_count, 3)
        parts = requests[2]["contents"][0]["parts"]
        image = parts[1]["inlineData"]
        self.assertEqual(image.get("mimeType") or image.get("mime_type"), "image/png")
        self.assertTrue(image["data"])
        self.assertEqual(json.loads(parts[0]["text"])["recent_attempts"][0]["action"], "launch")
        self.assertIn("complete", requests[-1]["generationConfig"]["responseJsonSchema"]["properties"])


if __name__ == "__main__":
    unittest.main()
