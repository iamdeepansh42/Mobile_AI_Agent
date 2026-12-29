# Tests agent functionality, safety, validation and error handling using simulated devices and mocked API responses.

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

from agent import (Agent, CALCULATOR, Gemini, ModelError, Result, needs_approval,
                   requested_app, search_proposal, store_blocker, store_recovery)
from calculator import (calculator_key, calculator_state, protect_input,
                        requested_expression, verified_answer)
from prompts import screen_part
from main import approve, report
from schemas import Decision, Verdict
from tools import PLAY_STORE, Android, DeviceError, Screen, parse_ui


def decision(action, **kwargs):
    return Decision(action=action, observation="App visible", expected="Display changes",
                    sensitive=False, **kwargs)


def frame(color="white"):
    buf = io.BytesIO()
    Image.new("RGB", (720, 1560), color).save(buf, format="PNG")
    return Screen((1080, 2340), buf.getvalue(), [])


def calculator_frame(formula):
    screen = frame()
    keys = ["op_clr", "digit_2", "digit_5", "op_mul", "digit_4", "digit_0", "eq", "op_add"]
    screen.nodes = [
        {"id": key, "label": key, "center": [100 * i, 500],
         "flags": ["clickable"], "package": CALCULATOR}
        for i, key in enumerate(keys, 1)
    ]
    screen.nodes.append({"package": CALCULATOR, "id": "formula", "label": formula,
                         "center": [500, 120], "flags": []})
    return screen


class CalculatorTests(unittest.TestCase):
    @patch("agent.time.sleep")
    def test_mixed_operators_resume_without_clear_or_gemini(self, sleep):
        phone, model, approve = Mock(), Mock(), Mock()
        phone.packages.return_value = [CALCULATOR]
        steps = ("2", "25", "25+", "25+2", "25+25", "25+25×", "25+25×2")
        frames = [calculator_frame(formula) for formula in steps]
        phone.observe.side_effect = [s for s in frames for _ in range(2)] + [calculator_frame("75")]
        result = Agent(phone, model, approve, 7).run("Open Calculator and calculate 25 + 25 x 2")
        self.assertTrue(result.success)
        self.assertIn("75", result.message)
        keys = [calculator_key(s, d) for d, s in (call.args for call in phone.act.call_args_list)]
        self.assertEqual(keys, ["digit_5", "op_add", "digit_2", "digit_5", "op_mul", "digit_2", "eq"])
        model.ask.assert_not_called()
        approve.assert_not_called()

    @patch("agent.time.sleep")
    def test_local_addition_does_not_call_gemini(self, sleep):
        phone, model, approve = Mock(), Mock(), Mock()
        phone.packages.return_value = [CALCULATOR]
        frames = [calculator_frame(value) for value in ("", "2", "25", "25+", "25+2", "25+25")]
        phone.observe.side_effect = [s for s in frames for _ in range(2)] + [calculator_frame("50")]
        result = Agent(phone, model, approve, 6).run("Open Calculator and calculate 25 + 25")
        self.assertTrue(result.success)
        self.assertIn("50", result.message)
        self.assertEqual(result.actions, 6)
        keys = [calculator_key(s, d) for d, s in (call.args for call in phone.act.call_args_list)]
        self.assertEqual(keys, ["digit_2", "digit_5", "op_add", "digit_2", "digit_5", "eq"])
        model.ask.assert_not_called()
        approve.assert_not_called()

    def test_local_clear_still_requires_approval(self):
        phone, approve = Mock(), Mock(return_value=False)
        phone.packages.return_value = [CALCULATOR]
        phone.observe.return_value = calculator_frame("50")
        result = Agent(phone, None, approve, 6).run("25+25")
        self.assertFalse(result.success)
        self.assertEqual(calculator_key(phone.observe.return_value, approve.call_args.args[0]), "op_clr")
        phone.act.assert_not_called()

    @patch("agent.time.sleep")
    def test_offline_launch_and_verification_require_a_fresh_correct_result(self, sleep):
        for value in ("50", "51"):
            with self.subTest(value=value):
                phone = Mock()
                phone.packages.return_value = [CALCULATOR]
                home = frame()
                home.nodes = [{"package": "launcher", "flags": []}]
                ready = calculator_frame("25+25")
                phone.observe.side_effect = [home, ready, ready, calculator_frame(value)]
                phone.screenshot.return_value = home
                agent = Agent(phone, None, Mock(return_value=False), 2)
                if value == "50":
                    self.assertTrue(agent.run("25 + 25").success)
                else:
                    with self.assertRaises(ModelError):
                        agent.run("25 + 25")
                launch, equals = phone.act.call_args_list
                self.assertEqual(launch.args[0].package, CALCULATOR)
                self.assertEqual(calculator_key(ready, equals.args[0]), "eq")

    def test_only_exact_visible_answers_are_verified_locally(self):
        for expr, display, result, expected in [
            ("25+25", "51", "", None), ("25+25", "5,0", "", None),
            ("25+25", "25+25", "", None), ("25+25", "25+25", "50", "50"),
            ("25*40", "1,000", "", "1,000"), ("2-5", "−3", "", "−3"),
            ("0.1+0.2", "0.3", "", "0.3"), ("1/0", "0", "", None),
            ("1/3", "0.33", "", None), ("2/4", "0.5", "", "0.5"),
            ("25+25*2", "100", "", None), ("25+25*2", "25 + 25 × 2", "75", "75"),
            ("40/5*2", "16", "", "16"), ("12-3-4", "5", "", "5"),
            ("1-3*4+2", "−9", "", "−9"), ("1+2/0", "3", "", None),
            ("0.1+0.2*3", "0.7", "", "0.7"),
        ]:
            with self.subTest(expr=expr, display=display):
                state = {"formula": display, "result": result}
                self.assertEqual(verified_answer(expr, state), expected)

    def test_recognizes_single_expression_only(self):
        for task, expression in [
            ("Open Calculator and calculate 25 × 40.", "25*40"),
            ("Compute 125 multiplied by 8", "125*8"),
            ("What is 22.5 divided by 3?", "22.5/3"),
            ("Calculate 12 − 9", "12-9"),
            ("Calculate 4 + 4 + 4", "4+4+4"),
            ("Open Calculator and calculate 25 + 25 x 2", "25+25*2"),
            ("Calculate 12 divided by 3 plus 2 times 5", "12/3+2*5"),
            ("Calculate 25 + 25 x", None), ("Calculate 25 + 2 5", None),
            ("Calculate 2 ** 3", None),
            ("Search for 25 x 40 tiles", None),
        ]:
            self.assertEqual(requested_expression(task), expression)

    @patch("agent.local_step", return_value=None)
    @patch("agent.time.sleep")
    def test_repeated_clear_preserves_progress_until_verified(self, sleep, local):
        phone, model, approve = Mock(), Mock(), Mock(return_value=True)
        phone.packages.return_value = [CALCULATOR]
        phone.act.return_value = "dispatched"
        frames = [calculator_frame(value) for value in
                  ("77", "", "2", "25", "25×", "25×4", "25×40", "1,000")]
        phone.observe.side_effect = [s for s in frames for _ in range(2)]
        clear = decision("tap", x=100, y=500)
        model.ask.side_effect = [clear] * 7 + [
            decision("done", answer="1,000"), Verdict(complete=True, evidence="Displayed 1,000")]
        result = Agent(phone, model, approve, 7).run("Open Calculator and calculate 25 × 40.")
        self.assertTrue(result.success)
        approve.assert_called_once_with(clear, frames[0])
        keys = [calculator_key(s, d) for d, s in (call.args for call in phone.act.call_args_list)]
        self.assertEqual(keys, ["op_clr", "digit_2", "digit_5", "op_mul", "digit_4", "digit_0", "eq"])
        history = model.ask.call_args.args[2]
        self.assertEqual([h["calculator_key"] for h in history], keys)
        self.assertEqual(history[2]["display_before"]["formula"], "2")
        self.assertEqual(model.ask.call_args.kwargs["candidate"], "1,000")

    def test_missing_key_and_duplicate_clear_do_not_erase_input(self):
        clear = decision("tap", x=100, y=500)
        screen = calculator_frame("2")
        screen.nodes = [n for n in screen.nodes if n["id"] != "digit_5"]
        state = calculator_state("25 * 40", screen)
        self.assertTrue(protect_input(clear, screen, state, [])[1])
        self.assertTrue(protect_input(clear, screen, None, [{"calculator_key": "op_clr"}])[1])

    def test_changed_formula_cancels_replacement(self):
        phone, model, approve = Mock(), Mock(), Mock()
        phone.packages.return_value = [CALCULATOR]
        phone.observe.side_effect = [calculator_frame("2"), calculator_frame("25"), frame()]
        model.ask.return_value = decision("fail", answer="Stopped")
        result = Agent(phone, model, approve, 1).run("25 * 40")
        self.assertFalse(result.success)
        phone.act.assert_not_called()
        approve.assert_not_called()

    def test_replacement_preserves_sensitivity_and_uses_new_key_position(self):
        screen = calculator_frame("2")
        screen.nodes[2]["center"] = [855, 600]
        clear = decision("tap", x=100, y=500)
        clear.sensitive = True
        step, reason = protect_input(clear, screen, calculator_state("25 x 40", screen), [])
        self.assertIsNone(reason)
        self.assertEqual((step.x, step.y), (855, 600))
        self.assertTrue(needs_approval(step, screen))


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
LITE_TASK = "Open Google Play Store, search for Instagram Lite and install Instagram Lite."
LITE_RESULT = '''<node clickable="true" bounds="[0,256][1080,1906]">
    <node bounds="[240,304][660,429]" content-desc="Instagram Lite&#10;Instagram&#10;"/>
    <node clickable="true" bounds="[696,316][1044,460]">
        <node bounds="[744,358][864,418]" text="Install"/>
    </node>
</node>'''
DIRTY_QUERY = '''<node class="android.widget.EditText" text="f" focused="true"
    clickable="true" bounds="[168,97][912,241]"/>
    <node clickable="true" text="Search for 'f instagram lite'" bounds="[0,256][1080,424]"/>'''
DETAIL = '''<node bounds="[0,1111][1080,2137]">
    <node bounds="[36,1147][1044,1363]">
        <node class="android.widget.TextView" bounds="[324,1147][661,1243]" text="Instagram"/>
        <node class="android.widget.TextView" bounds="[324,1201][523,1303]"
              clickable="true" text="Publisher"/>
    </node>''' + INSTALL + "</node>"


class PlayStoreTests(unittest.TestCase):
    def test_exact_variant_for_query_and_install(self):
        self.assertEqual(requested_app(LITE_TASK), "Instagram Lite")
        self.assertEqual(requested_app("Search for Instagram Lite and install it."), "Instagram Lite")
        self.assertEqual(requested_app("Download and install YouTube Music"), "YouTube Music")
        main = store_frame(DETAIL)
        tap = decision("tap", x=440, y=725)
        self.assertTrue(store_blocker(LITE_TASK, tap, main))
        self.assertTrue(store_blocker(LITE_TASK, decision("store_search", text="Instagram"), main))
        lite = store_frame(DETAIL.replace("Instagram", "Instagram Lite"))
        self.assertIsNone(store_blocker(LITE_TASK, tap, lite))
        self.assertTrue(needs_approval(tap, lite))

    def test_dirty_query_guard_and_exact_search(self):
        screen = store_frame(DIRTY_QUERY)
        for step in [decision("tap", x=361, y=140), decision("enter"),
                     decision("type", text="Instagram Lite")]:
            self.assertTrue(store_blocker(LITE_TASK, step, screen))
        replacement = store_recovery(LITE_TASK, screen, [])
        self.assertEqual(replacement.action, "store_search")
        self.assertEqual(replacement.text, "Instagram Lite")
        self.assertTrue(needs_approval(replacement, screen))
        self.assertIsNone(store_recovery(LITE_TASK, screen, [{"action": "store_search"}]))

    def test_search_intent_is_encoded_and_bound_to_play(self):
        phone = Android("adb", "device")
        phone._device = Mock(return_value=b"Status: ok")
        phone.act(decision("store_search", text="A & B's + C"), frame())
        phone._device.assert_called_once_with(
            "shell", "am", "start", "--user", "current", "-W", "-a", "android.intent.action.VIEW",
            "-d", "'market://search?q=A%20%26%20B%27s%20%2B%20C&c=apps'", "-p", PLAY_STORE, write=True)

    def test_result_target_is_title_not_inline_button(self):
        screen = store_frame(LITE_RESULT + SEARCH + GAMES)
        step = store_recovery(LITE_TASK, screen, [])
        self.assertEqual(screen.target(step)["result_header"],
                         {"title": "Instagram Lite", "publisher": "Instagram"})
        self.assertIsNone(store_blocker(LITE_TASK, step, screen))
        self.assertTrue(needs_approval(step, screen))
        self.assertTrue(store_blocker(LITE_TASK, decision("tap", x=744, y=166), screen))
        self.assertTrue(store_blocker("Install Instagram", step, screen))
        self.assertTrue(screen.changed(store_frame(LITE_RESULT.replace("Instagram&#10;", "Other&#10;")), step))
        self.assertIsNone(store_recovery(LITE_TASK, store_frame(LITE_RESULT * 2 + SEARCH), []))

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
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_only_verified_success_prints_completion(self, out):
        self.assertEqual(report(Result(False, 1, "Stopped")), 1)
        self.assertNotIn("Task has completed successfully.", out.getvalue())
        self.assertEqual(report(Result(True, 2, "Verified")), 0)
        self.assertTrue(out.getvalue().strip().endswith("Task has completed successfully."))

    @patch("sys.stdout", new_callable=io.StringIO)
    def test_install_prompt_shows_title_publisher_and_device_coordinates(self, out):
        screen = store_frame(DETAIL)
        with patch("builtins.input", return_value="no"):
            self.assertFalse(approve(decision("tap", x=440, y=725), screen))
        for value in ("INSTALL", "Instagram", "Publisher", PLAY_STORE, str(screen.pixel(440, 725))):
            self.assertIn(value, out.getvalue())

    def test_identical_screens_skip_decoding_but_check_target(self):
        screen = store_frame(SEARCH)
        tap = decision("tap", x=500, y=890)
        other = store_frame(SEARCH)
        with patch("tools.Image.open") as decode:
            self.assertFalse(screen.changed(other, tap))
            other.nodes[0]["label"] = "Other"
            self.assertTrue(screen.changed(other, tap))
            decode.assert_not_called()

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
    @patch("prompts.time.sleep")
    def test_network_retries_are_bounded_and_preserve_error_type(self, sleep):
        client = Mock()
        generate = client.models.generate_content
        generate.side_effect = httpx.ReadTimeout("sensitive request data")
        with self.assertRaisesRegex(ModelError, "2 attempts.*ReadTimeout") as error:
            Gemini(client, "test").ask("task", frame(), [], 1, [])
        self.assertNotIn("sensitive", str(error.exception))
        self.assertEqual(generate.call_count, 2)
        sleep.assert_called_once_with(1)

    @patch("prompts.time.sleep")
    def test_transient_timeout_can_recover(self, sleep):
        client = Mock()
        generate = client.models.generate_content
        generate.side_effect = [httpx.ConnectTimeout("test"), Mock(text=decision("home").model_dump_json())]
        self.assertEqual(Gemini(client, "test").ask("task", frame(), [], 1, []).action, "home")
        self.assertEqual(generate.call_count, 2)

    def test_compact_upload_preserves_original_frame(self):
        buf = io.BytesIO()
        Image.effect_noise((720, 1560), 80).convert("RGB").save(buf, "PNG")
        original = buf.getvalue()
        first = screen_part(original).inline_data
        retry = screen_part(original, compact=True).inline_data
        self.assertLess(len(retry.data), len(first.data))
        self.assertLess(len(first.data), len(original))
        self.assertEqual(retry.mime_type, "image/jpeg")
        self.assertEqual(Image.open(io.BytesIO(retry.data)).height, 1024)
    @patch("agent.time.sleep")
    def test_instagram_lite_recovery_stops_at_install_approval(self, sleep):
        dirty = store_frame(DIRTY_QUERY)
        results = store_frame(LITE_RESULT + SEARCH + GAMES)
        detail = store_frame(DETAIL.replace("Instagram", "Instagram Lite"))
        self.phone.observe.side_effect = [dirty, results, results, detail]
        self.model.ask.side_effect = [decision("type", text="Instagram Lite"),
                                      decision("tap", x=744, y=166), decision("tap", x=440, y=725)]
        self.agent.max_actions = 6
        self.approve.side_effect = [True, True, False]
        result = self.agent.run(LITE_TASK)
        self.assertIn("Approval declined", result.message)
        self.assertEqual(result.actions, 2)
        search, open_title, install = [call.args[0] for call in self.approve.call_args_list]
        self.assertEqual((search.action, search.text), ("store_search", "Instagram Lite"))
        self.assertEqual(results.target(open_title)["result_header"]["title"], "Instagram Lite")
        self.assertTrue(detail.target(install)["install"])
        self.assertEqual(self.phone.act.call_args_list, self.approve.call_args_list[:2])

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
        # Sensitive fields beyond the model's 100-node limit still block the image.
        screen.nodes = [{"package": "example", "flags": []}] * 100 + [{"flags": ["password"]}]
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
