# Android terminal agent

Give the agent one task in English. It observes the connected phone, asks
Gemini for one structured decision, performs a validated ADB action and checks
the next screen. It uses live UI positions and screenshots. There are no
stored task sequences.

## Quick start on this Windows PC

Open PowerShell in `D:\Mobile_AI_Agent`. The workspace already has a Python
3.11 virtual environment and an ignored `.env` with a blank key.

1. Connect the Honor 8X over USB, unlock it and authorize USB debugging.
   Keep the display awake. Run the local diagnostic.

   ```powershell
   .\.venv\Scripts\python.exe main.py --check
   ```

   This reads package names, screen dimensions and UI nodes locally. It
   needs no API key and sends nothing to Gemini.

2. Get a [Gemini API key](https://aistudio.google.com/apikey). Open
   `.env` in a text editor and put the key after `GEMINI_API_KEY=`. Save the
   file. Keep the key out of source code, shell commands and chat. The file
   contains plaintext, so restrict access to your Windows account and keep it
   out of shared folders. Existing environment variables take precedence.

3. Hide private notifications and start with a non-sensitive task.

   ```powershell
   .\.venv\Scripts\python.exe main.py "Open Calculator and calculate 25 × 40."
   ```

   Omit the quoted argument to enter a task interactively. Supervise the
   phone. Type `yes` in any capitalization only when the displayed action and target are correct.
   Any other response stops the run. Ctrl+C also stops it. Completed actions
   remain in effect.

Other examples to run individually

```powershell
.\.venv\Scripts\python.exe main.py "Open Settings and check Bluetooth status."
.\.venv\Scripts\python.exe main.py --max-actions 15 "Open Chrome and search for Python tutorials."
```

The terminal reports success with the answer and supporting evidence, or
failure with a reason. A zero exit code means the model verified the result.
Review important results on the phone yourself.

## Fresh installation

For a new copy, install Python 3.11 and Android platform-tools, then run
these commands from the project folder. Activation is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
.\.venv\Scripts\python.exe main.py --check
```

| Setting | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Required for live tasks only. |
| `GEMINI_MODEL` | Defaults to [gemini-3.1-flash-lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite). Use a model available to your key with image input and structured JSON output. |
| `ADB_PATH` | Defaults to the provided `C:\Users\DELL\Downloads\platform-tools-latest-windows\platform-tools\adb.exe`. |
| `ADB_SERIAL` | Leave blank for a single device. Set a serial when multiple devices are attached. Each run stays on one serial. |
| `MAX_ACTIONS` | Defaults to 20, allowed range 1–100. The command-line option overrides it. Waiting and package searches count. |

## How the loop works

- **Observe.** `tools.py` streams PNG data from `screencap` and extracts a
  compact hierarchy from UI Automator. It keeps the original dimensions and
  resizes the image proportionally to at most 1560 pixels on its longest side.
  The model and UI nodes use 0–1000 coordinates. A tap maps to
  `round(x * (width - 1) / 1000)` and the analogous height calculation.
  The agent rechecks the screen before input. For Play Store taps it checks
  the control under the proposed point using Android bounds, labels, state
  and a fresh crop of that control. Typing and Enter require the same focused
  field. This allows unrelated banner changes while rejecting moved controls.
  Other actions retain the full-screen visual check.
- **Decide.** `agent.py` sends the task, current image, up to 100 UI nodes,
  known installed example apps and the last 12 attempts to Gemini.
  `prompts.py` defines the planning and verification instructions.
  `schemas.py` validates the response with Pydantic before execution.
- **Act.** The available tools are package search, launch, tap, swipe, type,
  Enter, Back, Home and wait. The launcher activity is resolved at runtime.
  Model output cannot specify an arbitrary shell command.
- **Verify.** The next observation checks the previous expected effect.
  A proposed completion triggers a separate Gemini request with a fresh
  screenshot. A rejected answer goes back into history for replanning.
  Verification can run after the last allowed action. A second limit of
  `MAX_ACTIONS + 5` planning rounds bounds repeated stale or rejected results.

## Supervision and privacy

Live tasks send screen images, visible text, package matches and action
history (including typed input) to Google. API usage can incur charges. The
agent keeps screenshots and XML in memory. It logs action names and progress
to the terminal. Approval prompts and final answers can contain private text.

Only waits, package queries, Home, launching Calculator, Chrome, Settings or Play Store, and
recognized Calculator keypad operations can run automatically. Any model
sensitivity flag requires approval. Other inputs, including typing, Enter,
swiping, Back, unknown taps and clearing the Calculator, require approval
each time. Inspect the phone before agreeing. Screen matching and AI
verification can make mistakes.

### Installing from Google Play

Run `python main.py "Open Google Play Store, search for Instagram and install Instagram"`
from the activated virtual environment. Use the exact listing title in your
request. Check the title and publisher on the phone before approving Install.
The agent reads those labels from the English Play Store detail layout tested
on the Honor 8X. It cannot authenticate the publisher. Inline promotional
buttons and unrecognized layouts can be rejected. If the planner selects an
unsafe or unrelated tap, the agent can propose a unique, enabled Search tab
or search box from the current UI instead. Review that separate proposal.
The agent rechecks the control after approval. If no safe replacement exists,
the planner gets the reason for the skip. Three consecutive skips stop the run.

The agent withholds screens when the UI dump reports a password field or
recognized lock screen. UI dumps can be incomplete or unavailable. A screenshot
can expose information even if UI text was hidden. Avoid credentials, private
messages, banking, payments and other sensitive workflows.

## Troubleshooting and tests

- **Missing or offline device.** Check the cable, USB port, debugging prompt
  and serial with the command below. Reconnect and run `--check` again.

  ```powershell
  & 'C:\Users\DELL\Downloads\platform-tools-latest-windows\platform-tools\adb.exe' devices -l
  ```

- **Disconnects.** ADB reads retry up to three attempts, with a 15-second
  timeout per attempt (10 seconds for UI dumps). Failed UI extraction falls
  back to the screenshot. Uncertain writes stop the run to avoid duplicate
  input. Inspect the current screen before starting again.
- **Model errors.** Check the key, quota, network and model access. Gemini
  requests have a 45-second timeout and up to three attempts for transient
  errors or invalid JSON. An action can take several seconds.
- **Text entry.** ADB typing accepts up to 200 printable ASCII characters per
  action, excluding literal `%s`. Some keyboards or apps ignore input.
  Protected screens and inaccessible controls can prevent completion.
- **Tests.** Run the offline suite below. It uses simulated devices and a
  mocked HTTP transport for the real Gemini SDK. Retry warnings in these
  tests are expected. A live end-to-end task requires a configured key.

  ```powershell
  .\.venv\Scripts\python.exe -m unittest -v
  ```
