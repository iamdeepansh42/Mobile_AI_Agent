# Mobile AI Agent

An AI-powered Android automation agent that controls a physical Android device using natural-language instructions. It uses Gemini to understand tasks and analyze screenshots, and ADB to interact with the device.

The agent makes decisions based on the current screen rather than predefined task sequences. Tested on an Honor 8X using Windows.

## Key Features

- Natural-language Android automation
- Multimodal reasoning using screenshots and UI hierarchy
- Dynamic app launching, tapping, swiping and typing
- Structured response validation using Pydantic
- Human approval for sensitive or unrecognized actions
- Retry mechanisms, action limits and final result verification

## Tech Stack

| Technology | Purpose |
| --- | --- |
| Python 3.11 | Core application |
| Google Gemini API | Multimodal reasoning and decision-making |
| Android Debug Bridge (ADB) | Device interaction |
| UI Automator | UI hierarchy extraction |
| Pydantic | Structured output validation |
| Pillow | Screenshot processing |
| python-dotenv | Environment configuration |
| unittest | Offline testing |

## Agent Workflow

```mermaid
flowchart TD
    A[User task] --> B[Observe screenshot and UI hierarchy]
    B --> C[Local Calculator logic or Gemini selects next action]
    C --> D[Validate response and safety checks]
    D --> E{Approval required?}
    E -->|Yes| F[Request human approval]
    F -->|Approved| G[Recheck screen and execute ADB action]
    F -->|Declined| H[Stop]
    E -->|No| G
    G --> B
    C -->|Proposed completion| I[Verify using fresh screen]
    I -->|Verified| J[Return result]
    I -->|Rejected| B
```

When Gemini is needed, the agent sends a screenshot, up to 100 UI nodes and the last 12 attempts. Large screenshots are compressed for upload. Coordinates are normalized to 0–1000 and converted to actual device pixels before execution. Screenshots stay in memory.

## Project Structure

```text
Mobile_AI_Agent/
├── main.py           # CLI and human approval
├── agent.py          # Agent loop, approval rules and Play Store safeguards
├── calculator.py     # Checks Calculator progress against the visible formula
├── tools.py          # ADB commands, screenshots and Android UI parsing
├── schemas.py        # Screen model, target checks and validated decisions
├── prompts.py        # Gemini requests, prompts, response handling and retries
├── test_agent.py     # Offline unit tests
├── requirements.txt  # Python dependencies
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Prerequisites

- Python 3.11
- [Android Platform Tools](https://developer.android.com/tools/releases/platform-tools)
- Android device with USB debugging enabled
- [Gemini API key](https://aistudio.google.com/apikey)

### 2. Clone and install dependencies

Run the following in Windows PowerShell:

```powershell
git clone https://github.com/iamdeepansh42/Mobile_AI_Agent.git
cd Mobile_AI_Agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project directory with the following settings. Replace the API key and ADB path with your own values.

```dotenv
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.1-flash-lite
ADB_PATH=C:/path/to/platform-tools/adb.exe
ADB_SERIAL=
MAX_ACTIONS=20
GEMINI_TIMEOUT_SECONDS=20
```

`ADB_SERIAL` is optional for a single connected device. Use a Gemini model available to your API key that supports image input and structured output. Keep `.env` private and never commit it to GitHub.

### 4. Check device connectivity

Connect and unlock your Android device, then authorize USB debugging.

```powershell
.\.venv\Scripts\python.exe main.py --check
```

This checks ADB connectivity, installed packages and screen information locally without calling Gemini.

## Usage

```powershell
.\.venv\Scripts\python.exe main.py "Open Calculator and calculate 25 * 40"
.\.venv\Scripts\python.exe main.py "Open Calculator and calculate 25 + 25 x 2"
```

For expressions with multiple numbers, the agent can launch Calculator, resume
from matching input and locate each key locally. It handles addition, subtraction,
multiplication (`x`, `×`, `*`) and division (`÷`, `/`) with standard precedence.
For example, `25 + 25 x 2` gives `75`. After Equals, it compares the displayed
number with exact arithmetic in Python. Parentheses and powers require Gemini.
Clearing old input still needs approval. This works without a key when the phone
exposes the expected Calculator controls and a readable, exact answer.

If a control or result is ambiguous (for example, a rounded division), the agent
can ask Gemini when a key is configured. Without a key it stops if it cannot
verify the result locally. Other tasks still need Gemini.

### Gemini timeouts

The optional `GEMINI_TIMEOUT_SECONDS` setting accepts 5–120 seconds per request
and defaults to 20. A connection failure or timeout on the first attempt triggers
one retry with a smaller image if possible. Invalid JSON and temporary API errors
allow up to three total attempts. The terminal reports the failure type without
logging credentials. Model retries never replay a phone action.

Other examples (run individually):

```powershell
.\.venv\Scripts\python.exe main.py "Open Settings and check Bluetooth status"
.\.venv\Scripts\python.exe main.py --max-actions 15 "Open Chrome and search for Python tutorials"
```

The default action limit is 20, configurable from 1 to 100. The agent reports success with supporting evidence or failure with a reason. Type `yes` when an approval prompt appears only after checking the proposed action. Any other response or Ctrl+C stops the run.

## Safety and Limitations

- Requests to Gemini include screenshots, visible UI text and recent action history. API charges may apply.
- Sensitive and unrecognized actions require approval. The agent checks for changed screens before executing inputs.
- Detected password fields and recognized lock screens are withheld, but detection is not guaranteed.
- Avoid banking, payments, credentials and private content. Review important results and app installation targets yourself.
- UI layouts, device compatibility and model accuracy may affect execution. Testing on other devices is not confirmed.

### Play Store searches

For a request such as `Open Google Play Store, search for Instagram Lite and install Instagram Lite.`
the agent can propose `store_search` with the complete app name. Approving it sends
that query to Google Play and opens the results. Existing search text stays out
of the query. The agent can select the matching two-line app title and publisher
to open the details page. It rejects inline Install buttons without confirmed
listing details. Review the exact app variant and publisher on the phone before
approving a separate Install action. The checks rely on the English Play Store UI.

## Testing

Run the offline test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

The tests use simulated devices and mocked HTTP transport to check agent behavior, validation, retries and safety rules. Live phone tests require ADB. Live Gemini tests also require an API key.
