<h2 align="center">Transform your voice into text and AI prompts</h2>
<p align="center">
    <img src="screenshots/app.png" alt="AppLogo" />
</p>

---

<p align="center">
<a href="https://github.com/bjspi/WhisperTyper/actions/workflows/ci.yml">
    <img alt="CI" src="https://img.shields.io/github/actions/workflow/status/bjspi/WhisperTyper/ci.yml?branch=main&style=flat-square&label=CI&logo=github" />
</a>
<a href="https://github.com/bjspi/WhisperTyper/releases/latest">
    <img alt="Latest Release" src="https://img.shields.io/github/v/release/bjspi/WhisperTyper?style=flat-square&color=blue" />
</a>
<img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
<a href="LICENSE">
    <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green?style=flat-square" />
</a>
<a href="https://github.com/astral-sh/ruff">
    <img alt="Linted with Ruff" src="https://img.shields.io/badge/lint-ruff-261230?style=flat-square" />
</a>
<img alt="Checked with mypy" src="https://img.shields.io/badge/types-mypy-2A6DB2?style=flat-square" />
<img alt="macOS" src="https://img.shields.io/badge/-macOS-black?style=flat-square&logo=apple&logoColor=white" />
<img alt="Windows" src="https://img.shields.io/badge/-Windows-0078D4?style=flat-square&logo=windows&logoColor=white" />
<img alt="Linux" src="https://img.shields.io/badge/-Linux-FCC624?style=flat-square&logo=linux&logoColor=black" />
</p>

<p align="center">
  <a href="#--ai-based-voice-transcriber--live-prompter"><b>Introduction</b></a>
  &nbsp;·&nbsp;
  <a href="#-key-features"><b>Features</b></a>
  &nbsp;·&nbsp;
  <a href="#-screenshots"><b>Screenshots</b></a>
  &nbsp;·&nbsp;
  <a href="#%EF%B8%8F-download--installation"><b>Installation</b></a>
  &nbsp;·&nbsp;
  <a href="#%EF%B8%8F-installation-on-macos"><b>macOS</b></a>
  &nbsp;·&nbsp;
  <a href="#%EF%B8%8F-updating"><b>Updating</b></a>
  &nbsp;·&nbsp;
  <a href="#-architecture--development"><b>Development</b></a>
  &nbsp;·&nbsp;
  <a href="#--contributing"><b>Contributing</b></a>
</p>

---

# 📖  AI-based Voice Transcriber & Live Prompter
A powerful, cross-platform voice-to-text application that integrates seamlessly into your workflow. 
Use your voice to type, rephrase text, or even prompt AI models on-the-fly, all controlled by a simple hotkey and running discreetly in your system tray.

This tool is designed for developers, writers, and anyone who wants to leverage the power of AI to type faster and smarter.

- 🎤 **Voice Typing**: Transcribe your voice into any application with a single hotkey.
- 🚀 **Live Voice Prompting**: Turn your voice into AI commands on the fly (_e.g. say: "`this is a prompt; write birthday wishes for my friend`" and the AI will type it out for you_)
- ✍️ **Preset-based Rephrasing**: Go beyond transcription with custom presets for text-transformation (_select text in any editable field and use your hotkey to rephrase it_)
- 🔧 **Custom APIs**: Supports OpenAI, Groq, and many more...
- 🤫 **Systray Icon**: Runs quietly in the background without cluttering the taskbar
- ⌨️ **Clipboard Safe**: Doesn't hijack your clipboard

## 📱 Screenshots

<table>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/settings-transcription.jpg" target="_blank">
        <img src="screenshots/app/settings-transcription.jpg" alt="Transcription settings: microphone, provider, model, temperature, key, prompt and quality fallback" />
      </a>
      <br />
      <sub><b>🎤 Transcription</b> — Microphone, provider (OpenAI, Groq, or any compatible endpoint), model &amp; temperature, the API key in use with a one-click connection test, the transcription prompt and an optional second pass for doubtful results.</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/settings-rephrase-liveprompt.jpg" target="_blank">
        <img src="screenshots/app/settings-rephrase-liveprompt.jpg" alt="Prompts page with the voice command selected: system prompt and trigger words" />
      </a>
      <br />
      <sub><b>🚀 LivePrompt</b> — The ✨ voice command turns your speech into a live AI command: start a recording with <i>“prompt, …”</i> and the AI's answer is typed right where your cursor is. Trigger words, scan depth and the system prompt are yours to change.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/settings-transformations.jpg" target="_blank">
        <img src="screenshots/app/settings-transformations.jpg" alt="Prompts settings: custom rephrasing prompts" />
      </a>
      <br />
      <sub><b>✍️ Prompts</b> — Up to 10 custom one-click prompts (translate, summarize, polish an e-mail, …). Select text in any application, press the rephrase hotkey, and pick the prompt from a popup menu. One prompt can be applied automatically to every transcription.</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/settings-recording.jpg" target="_blank">
        <img src="screenshots/app/settings-recording.jpg" alt="Hotkeys and recording settings: hotkeys, push-to-talk, input language, gain, pre-warmed microphone" />
      </a>
      <br />
      <sub><b>⌨️ Hotkeys &amp; recording</b> — Both hotkeys with optional push-to-talk, input language, volume gain with automatic normalization, a pre-warmed microphone for an instant start, and a guard against accidental taps.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/settings-general.jpg" target="_blank">
        <img src="screenshots/app/settings-general.jpg" alt="General settings: UI language, theme, design, proxy and clipboard options" />
      </a>
      <br />
      <sub><b>🔧 General</b> — UI language (EN/DE/ES/FR), light/dark/system theme, proxy support, IPv4/IPv6 connection choice, and the clipboard-safe mode that restores your clipboard after every paste.</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/settings-advanced.jpg" target="_blank">
        <img src="screenshots/app/settings-advanced.jpg" alt="Advanced settings: text insertion, logging and FFmpeg" />
      </a>
      <br />
      <sub><b>🧰 Advanced</b> — How text is inserted (direct input or copy/paste), what is logged and for how long, and FFmpeg (auto-detected) for video files and long recordings.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/tray-menu.jpg" target="_blank">
        <img src="screenshots/app/tray-menu.jpg" alt="System tray menu with all quick actions" width="70%" />
      </a>
      <br />
      <sub><b>🤫 System Tray</b> — The whole app lives in a tray icon: copy one of the last ten transcriptions, get the original back when a prompt changed it, re-transcribe the last recording, transcribe audio/video files, and update to the newest release — every entry has a one-letter shortcut that works right after opening the menu, even for entries in submenus.</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="screenshots/app/liveprompt-help.jpg" target="_blank">
        <img src="screenshots/app/liveprompt-help.jpg" alt="Built-in help tooltip explaining the LivePrompting feature" />
      </a>
      <br />
      <sub><b>💡 Built-in help</b> — Every non-obvious option explains itself: hover the <b>?</b> markers to learn how features like LivePrompting work, without leaving the app.</sub>
    </td>
  </tr>
</table>

## 💖 Key Features

-   **Global Voice Typing**: Transcribe your voice into any application with a single hotkey.
-   **Recording-Time Prompts**: The palette appears for every recording; once a rephrasing provider is set up it also offers your prompts. A new installation starts with the ✨ voice command and an English translation. Mark prompts for a compact, non-activating palette during recording, choose `None` or a prompt before stopping, and have the result rephrased before it is inserted. A prompt marked **Apply automatically** is preselected and applies to every transcription unless you pick `None` (a LivePrompt trigger word takes precedence). The palette can sit by the Windows system tray / macOS menu bar or near the pointer; in system-area mode, a small recording indicator continues to follow the pointer.
    -   **Take controls**: The palette shows the elapsed time and buttons to **pause/resume**, **start over** and **discard** the recording. Paused audio is left out; the stop hotkey sends the take straight from the pause, without resuming first.
    -   **Spoken language** can be switched in one click during a take. Enable the switch and choose up to five languages in Recording settings. A pick applies when you send the take and becomes the default for future recordings.
    -   **Rephrasing off**: Choosing `Off` as the rephrasing provider hides the Prompts page, the rephrase hotkey and the palette's prompts. A new installation starts this way until you switch it on.
    -   **Microphone help (Windows)**: While the system default microphone has never been heard, a take that stays silent also listens on your other microphones. When one of them clearly hears you, the recording starts over on it and it becomes your selected input device.
    -   **Movable**: A palette opened near the pointer can be dragged anywhere by its card (the four-way arrow in the corner marks it); buttons and chips keep their clicks.
    -   **Number keys (Windows)**: While the mouse is over the palette, the number keys pick its entries in the order shown — `1` is `None`, `2` the first prompt and so on. The focus stays in your target app, and the keys type normally again as soon as the mouse leaves the palette. Can be switched off on the Prompts tab.
-   **AI-Powered**: Supports OpenAI (Whisper, GPT models), Groq and any other Whisper-API with identical API-design for fast and accurate transcription and rephrasing.
-   **Local Transcription (optional, Windows/Linux)**: Whisper large-v3-turbo on your own PC — NVIDIA GPUs via CUDA (faster-whisper / CTranslate2), Intel Arc / Iris Xe / Core Ultra GPUs and NPUs via OpenVINO, or the CPU. Pick **Local** as the transcription provider: no URL, model or key to set up, and nothing leaves your computer. Off by default; turning it on the first time offers to install the packages (about 300 MB, 2 GB with the NVIDIA CUDA libraries) into the running Python environment. The settings page shows the engine status and offers device and model choice, model download and deletion, preload or on-demand loading with idle unload, a self-test, a benchmark and the engine log. Optionally it also serves an **OpenAI-compatible endpoint** for other programs (`http://127.0.0.1:9017/v1/audio/transcriptions`, with `/health`). A watchdog restarts the engine after crashes, hangs or standby. See [local transcription](docs/LOCAL_TRANSCRIPTION.md).
-   **Central API Keys**: Named provider profiles, independent selections for transcription and rephrasing, and optional Groq transcription-key rotation. See [API key settings](docs/API_KEYS.md).
-   **LivePrompting**: A revolutionary feature! Use trigger words to turn your speech directly into a prompt for an AI, which then types out the result.
    -   *Example*: Speak `"prompt, write a short poem about rain"` and the AI will type the poem for you (based on the voice command's system prompt)
    -   The **✨ voice command** is the first entry of the Prompts tab: it holds the system prompt, trigger words, scan depth and the options to strip the trigger word and to add selected text as context. It can be moved and switched off, but not removed. Pick it in the recording palette to carry out a dictation without a trigger word, or in the rephrase window to carry out selected text.
-   **Context-Aware Rephrasing**: Automatically use text you've highlighted on your screen as context for your voice prompts.
-   **Transcribe Audio & Video Files**: Pick existing audio files (MP3, M4A, WAV, FLAC, OGG, WebM, and voice messages such as WhatsApp `.opus` or Telegram `.oga`) or, with **FFmpeg** installed, video files (MP4, MOV, MKV, …) from the tray menu. With FFmpeg, videos and formats the APIs reject (`.opus`, `.oga`, `.aac`) are converted to a temporary 128 kbps MP3 first; without it, Ogg voice messages are uploaded as `.ogg`. Before it starts, a dialog asks for the spoken language (preset from the settings, or *Detect language*) for this transcription only. With FFmpeg, files too long for one upload even at the minimum bitrate are split into parts at pauses in the speech, transcribed one after another and joined; the dialog says so beforehand. Set the FFmpeg path (or leave it empty to auto-detect on your `PATH`) on the Transcription settings page.
-   **Microphone Choice**: Pick an input device or follow the system default. A device that is not connected right now (a headset at another desk, a closed laptop) quietly falls back to the system default and stays selected for when it is back.
-   **Resilient Uploads**: Optionally race a second request over a fresh connection when an upload or response stalls; the faster result wins and is processed once. Connections can be limited to IPv4 or IPv6 on the General tab, which helps on networks with a lossy IPv6 route. See [latency logging](docs/LATENCY_LOGGING.md).
-   **Command Line for Scripts and Tools**: `transcribe` files and `rephrase` text with your saved keys, prompts and corrections — coloured output for people, `--json` for programs. See *Command Line* below.
-   **Clipboard Safe**: Your clipboard is sacred. The app restores its previous content after pasting, so you never lose what you had copied. This is a major advantage over other tools that hijack your clipboard.
-   **Discreet Operation**: Runs quietly in the system tray without cluttering your taskbar (e.g., using `pythonw.exe` on Windows).
-   **Self-Updating**: When run from a cloned repo, a background watcher flags new releases in the tray menu (*Update to 0.x.y*) — one click updates and restarts the app.
-   **Full Customization**:
    -   Customizable API endpoints, keys, models, and temperature settings for both transcription and rephrasing.
    -   Fine-tune transcription with custom prompts to improve accuracy for specific jargon or formatting.
    -   Adjustable microphone **volume gain** to boost input from quieter microphones, significantly increasing accuracy.
-   **Expert Mode**: A switch at the bottom of the settings sidebar shows every setting; off, only the ones most people need are shown, and hidden settings keep their values. A new installation starts with it off.
-   **Settings Search**: The field above the settings sidebar (or Ctrl+F, Cmd+F on macOS) finds every setting by its title or description; Enter or a click opens its page and lights the setting up, switching Expert Mode on if the setting is hidden with it.
-   **Multi-Language UI**: The application interface is available in English, German, Spanish, and French.
-   **Cross-Platform**: Works on Windows, macOS, and Linux.

## ⬇️ Download & Installation

**You need:** [Git](https://git-scm.com/downloads) and either [Python 3.10–3.13](https://www.python.org/downloads/) or [uv](https://docs.astral.sh/uv/getting-started/installation/), which downloads Python by itself. Python 3.14 is not supported yet: on Windows, PyAudio cannot be installed on it.

**Windows** (PowerShell):
```powershell
irm https://raw.githubusercontent.com/bjspi/WhisperTyper/main/install.ps1 | iex
```

**macOS and Linux:**
```bash
curl -fsSL https://raw.githubusercontent.com/bjspi/WhisperTyper/main/install.sh | bash
```

The script clones the repository into `WhisperTyper` in your home folder, creates a virtual
environment in `.venv`, installs the requirements into it, adds the `whispertyper` command and, on Windows and Linux, the
Start menu entry, and starts WhisperTyper; it does not touch your other Python projects. You can run
the script again at any time.

Prefer to read the script first, or to choose the folder? Clone it yourself and run it from there:
```bash
git clone https://github.com/bjspi/WhisperTyper.git
cd WhisperTyper
./install.sh                                              # macOS, Linux; --no-start only installs
powershell -ExecutionPolicy Bypass -File .\install.ps1    # Windows; -NoStart only installs
```

> **Python somewhere else, for example on a network share?** If the Windows script finds no suitable
> Python, it asks for the path. From a clone you can also pass it directly: `-Python <path to python.exe>`.
> The virtual environment keeps using that Python, so it has to stay available. With your own Python,
> packages are installed with its pip, which respects your `pip.ini`.

> **macOS and Linux need PortAudio** to compile PyAudio; the script tells you the command for your
> system if it is missing. On macOS an App Bundle is recommended for permissions reasons, see the
> [macOS instructions](docs/INSTALL_MACOS.md).

> **💡 Why a clone?** It unlocks the **built-in self-update**: WhisperTyper checks for new releases
> in the background, names the new version in the tray menu's *Update* entry, and updates itself
> with one click. Alternatively, grab the ready-to-run ZIP from the
> [latest release](https://github.com/bjspi/WhisperTyper/releases/latest), which contains the same
> install scripts — but you lose the self-update.

> **Optional — transcribe video files**: Install [FFmpeg](https://ffmpeg.org/download.html) to enable picking video files (MP4, MOV, MKV, …) for transcription. If it's on your `PATH` it is detected automatically; otherwise set its path on the Transcription settings page. On Windows: `winget install ffmpeg` (or `choco install ffmpeg`); on macOS: `brew install ffmpeg`; on Linux: `sudo apt install ffmpeg`.

> **Optional — AAC recordings**: `requirements.txt` includes [PyAV](https://pyav.basswood-io.com/) for the compact AAC (M4A) recording format. Without it (`pip uninstall av`) WhisperTyper records WAV only and hides the format setting. A PyInstaller build bundles AAC support only if PyAV is installed in the build environment (~70 MB).

<details>
<summary>Setting it up by hand</summary>

1.  Clone the repository:
    ```bash
    git clone https://github.com/bjspi/WhisperTyper.git
    cd WhisperTyper
    ```
2.  Create a virtual environment with Python 3.10–3.13 and install the packages:
    ```bash
    python -m venv .venv
    # Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    ```
3.  Run the application:
    ```bash
    python run.py
    ```
    **Tip (Windows):** start it with `pythonw` instead of `python` and no console (CMD)
    window appears at all — the app then lives purely in the system tray:
    ```bash
    pythonw run.py
    ```
    A new installation starts at every login; switch **Start with Windows** in the settings
    (*General*) to change that. For a double-clickable launcher, drop this
    one-liner into a `start_hidden.cmd` next to `run.py`:
    ```bat
    start "WhisperTyper" /B pythonw.exe "%~dp0run.py" %*
    ```

</details>

## ⬇️🍏 Installation on macOS

macOS needs a few extra steps for microphone and hotkey permissions (ideally via an App
Bundle). The full guide lives in **[docs/INSTALL_MACOS.md](docs/INSTALL_MACOS.md)**.

## ⌨️ Command Line

WhisperTyper puts a `whispertyper` command (with the app icon) into `~/.local/bin` and, on
Windows, that folder on your PATH — so it works in every new terminal, for a clone as well as a
`pip install`. Settings → General → *System integration* switches it (and the Start menu entry
with icon) on or off; both are on by default and kept up to date at every start. `python run.py`
works the same way. Without a command it starts the tray app — from a terminal it detaches, so
the terminal stays free (`whispertyper run --foreground` keeps it attached). `--help` lists the
commands, grouped:

| Group | Command | What it does |
|---|---|---|
| Speech | `transcribe FILE…` | Transcribe audio or video files — with your corrections, the automatic prompt and trigger words, like in the app |
| Speech | `rephrase [TEXT]` | Rewrite text (argument or stdin) with a saved prompt (`-p`) or an ad-hoc instruction (`-s`) |
| Speech | `prompts` | List the saved prompts with their numbers |
| Application | `run` | Start the tray app (`-r` restarts a running one) |
| Application | `info` | Version, folders, providers and models (keys masked) |

The speech commands use the keys, models and prompts saved in the settings; the tray app does
not need to run. In a terminal results appear in coloured panels; redirected (`> file`, a
pipe) you get the plain text, and `--json` prints one JSON document for scripts and other
tools. Progress and errors go to stderr, so they never end up in the result.

```bash
whispertyper transcribe memo.m4a                        # transcript in a panel
whispertyper transcribe memo.m4a -p "Nice mail" --json  # rephrased, as JSON
whispertyper transcribe talk.mp4 -l en --raw > talk.txt
echo "can u send it tmrw" | whispertyper rephrase -p 2
whispertyper prompts
```

Exit codes: `0` success, `1` a request failed (with several files: at least one), `2` wrong
usage. The local engine is reachable from the command line only while WhisperTyper runs with
its server for other programs switched on. The ZIP/PyInstaller build has no console and gets
no command (only the Start menu entry); use the command line from a clone or a `pip install`.
If an older `whispertyper` (e.g. a former `pip install -e .`) comes first on PATH, the log says
so — remove it with `pip uninstall whispertyper`.

## ↗️ Updating

**Running from a cloned repo (recommended):** WhisperTyper keeps itself up to date. A
background watcher periodically checks for new releases (version tags; commits in between
are not announced) and shows the new version on the tray menu's *Update* entry. One click
asks whether to update — the changes can be unfolded there — then installs the release
and offers an immediate restart. No manual steps needed.

You can of course also update manually at any time (this also brings in commits that are
not part of a release yet):
```bash
git pull origin main
```

If you downloaded the ZIP file instead, grab the [latest release](https://github.com/bjspi/WhisperTyper/releases/latest) and replace your old files with the new ones.

If you run WhisperTyper as an App Bundle on macOS, see
[docs/INSTALL_MACOS.md](docs/INSTALL_MACOS.md#updating-the-app-bundle) for rebuilding the
bundle after an update.

## 🏗 Architecture & Development

For timing measurements from the stop hotkey through transcription and text
delivery, see **[docs/LATENCY_LOGGING.md](docs/LATENCY_LOGGING.md)**.

The codebase is organized in strict layers — a pure, fully unit-tested core
(`app/core/`), self-contained worker services, thin platform adapters, and a Qt
composition root. The layering, threading model and design decisions are documented in
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

```bash
# Dev setup
pip install -e ".[dev]"

# The same checks CI runs on Linux/Windows/macOS:
ruff check app tests run.py                                # lint
mypy app run.py    # type-check
pytest -n auto                                             # 500+ headless tests, in parallel
```

Every push is verified by [GitHub Actions](https://github.com/bjspi/WhisperTyper/actions):
lint (ruff), type-checks (mypy) and the test suite across Python 3.10–3.13 on all three
platforms.

## 🤝  Contributing
Feel free to contribute to this project! Whether it's fixing bugs, adding features, or improving documentation, 
your contributions are welcome — see **[CONTRIBUTING.md](CONTRIBUTING.md)** for the dev setup and ground rules.

Please follow the standard GitHub workflow: fork the repository, make your changes, and submit a pull request.

## 📄 License

Released under the [MIT License](LICENSE).

Bundled third-party font: [Noto Color Emoji](https://github.com/googlefonts/noto-emoji) (COLRv1) by Google, licensed under the [SIL Open Font License 1.1](app/resources/fonts/NotoColorEmoji-OFL.txt). On Windows and Linux it provides colour emoji, including flags, in the app's UI; macOS uses its own Apple Color Emoji.

Bundled language flags: [flag-icons](https://github.com/lipis/flag-icons) by Panayiotis Lipiridis, licensed under the [MIT License](app/resources/flags/LICENSE.txt). They show the spoken languages in the recording palette and the settings.
