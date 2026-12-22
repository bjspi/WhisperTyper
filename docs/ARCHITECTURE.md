# WhisperTyper — Architecture

WhisperTyper is a PyQt6 tray application: a global hotkey records microphone audio, the
recording is transcribed by an OpenAI-compatible Whisper endpoint, and the result is typed
into whatever application has focus (or optionally routed through a chat-completion model
first — LivePrompt / rephrasing).

The prompt list (`post_rephrasing_entries`, edited on the Prompts tab) holds the user's
rephrasing templates and exactly one **instruction entry** (LivePrompt; the UI calls it
✨ "voice command": a prompt changes text, a voice command carries out what was said). The
instruction carries the transcript out as an order; its trigger words, scan depth, trigger
stripping and selection context are fields of that entry. `app/core/prompts.py` keeps the list
canonical (one instruction, its position, the template limit) and `app/core/rephrase_routing.py`
decides per transcription: explicit palette choice, then a trigger word of the active
instruction, then the automatically applied prompt.

This document describes the layering, the threading model, and the reasoning behind the
less obvious design decisions.

## Layering

The codebase is organized as strict layers — lower layers never import from higher ones:

```mermaid
flowchart TB
    subgraph entry ["Entry"]
        RUN["run.py<br/><i>thin shim</i>"]
        CLI["app/cli/<br/><i>whispertyper command: tray start,<br/>headless transcribe / rephrase</i>"]
        HOST["app/host.py<br/><i>Qt application, event loop</i>"]
        BOOT["app/bootstrap.py<br/><i>logging, crash-log redirect,<br/>single-instance lock, venv re-exec</i>"]
    end

    subgraph comp ["Composition root"]
        APP["app/application.py<br/><b>WhisperTyperApp</b><br/><i>builds components, wires signals, startup/quit</i>"]
    end

    subgraph controllers ["Controllers (app/controllers/) — one runtime responsibility each"]
        CTRL["recording · transcription · text_output · hotkeys · tray · local_engine<br/>post_rephrase · permissions · warmup · workers · file_actions · system_integration"]
    end

    subgraph ui ["UI (app/ui/)"]
        SET["settings/ — SettingsWindow + pages, bindings, texts"]
        UIW["theme · tooltip · cursor_placement · floating_buttons · connection_tester · api_keys<br/>replacements · transformations_tab · tray_menu · tray_icons · line_icons · macos_icons · durations"]
    end

    subgraph services ["Services (app/services/) — I/O, workers, external tools"]
        TW["transcription · transcription_requests · transcription_worker"]
        RW["rephrasing · rephrasing_worker"]
        NET["http_transport · http_warmup · net · netutil"]
        TOOLS["ffmpeg · gitutil · updater · macos_permissions · clipboard · key_simulation"]
    end

    subgraph platform ["Platform adapters"]
        AUD["app/audio/<br/><i>capture, devices, playback, recording store, AAC encoder</i>"]
        HK["app/hotkeys/<br/><i>Win32 RegisterHotKey thread, key tokens</i>"]
        OS["app/platform/<br/><i>macOS bindings, system queries, processes,<br/>command launchers, Start menu entry, autostart</i>"]
    end

    subgraph core ["Core (app/core/) — pure logic, no Qt, fully unit-tested"]
        CORE["hotkeys · liveprompt · rephrase_routing · models · api_keys · config_store<br/>dsp · textutil · redaction · replacements · i18n · prompts · timing · paths · env · win32 · icon_file · settings_search"]
    end

    CTX["app/context.py<br/><b>AppContext</b> · Notifier"]

    RUN --> CLI
    CLI --> HOST
    CLI --> services
    HOST --> BOOT
    HOST --> APP
    APP --> controllers
    APP --> SET
    APP --> CTX
    SET --> controllers
    controllers --> CTX
    controllers --> services
    controllers --> platform
    controllers --> UIW
    SET --> UIW
    services --> core
    ui --> core
    platform --> core
```

| Layer | Rules |
|---|---|
| `app/core/` | **Pure logic.** No Qt, no app state, no I/O side effects beyond what the function name says. Everything here is unit-testable headless — this is what the CI test suite covers. |
| `app/audio/`, `app/hotkeys/`, `app/platform/` | Platform adapters around PyAudio / Win32 / macOS frameworks and OS processes. |
| `app/services/` | Network, external tools (FFmpeg, git), clipboard and permission APIs. Each network round-trip is a plain function (`transcribe`, `rephrase_text`) wrapped by one `QObject` worker on its own `QThread`. Workers are **self-contained**: the caller snapshots all config values on the GUI thread and passes plain values in, so no worker ever reads shared mutable state from its own thread. |
| `app/context.py` | `AppContext` holds the shared configuration and its persistence, the translator, the thread-safe `Notifier` (status balloons), the recording store, the Groq rotation for transcriptions and connection tests, and a `files_changed` signal for menus. |
| `app/controllers/` | The runtime behaviour, one class per responsibility (recording lifecycle, transcription pipeline, text insertion, hotkey listeners, tray menu, …). Each controller receives its collaborators in its constructor. |
| `app/ui/` | Widgets, painters and the settings window. `app/ui/settings/` holds `SettingsWindow` and its pages; the declarative `bindings`/`texts` tables load, save and translate the form. |
| `app/cli/` | The `whispertyper` command (rich-click). Without a command it starts the tray app through `app/host.py`, the only place that imports Qt at startup. `transcribe`, `rephrase`, `prompts` and `info` run headless and synchronously (`headless.py`): they read the saved configuration without writing it and reuse the services and core routing the tray app uses, so a file transcribed on the command line gets the same request, corrections and rephrasing. Results go to stdout (panels in a terminal, plain text when redirected, JSON with `--json`); progress and errors go to stderr. |
| `app/application.py` | The composition root: builds the context, controllers and windows, connects their signals and owns startup/quit. |

### Composition and dependencies

Every application component is its own object and receives exactly the collaborators it
uses in its constructor (the `AppContext`, or just the pieces it needs, plus explicit
references to other controllers). The composition root decides the wiring, so a
component's constructor documents its dependencies and tests can build it in isolation.

| Component | Owns | Reports through |
|---|---|---|
| `RecordingController` | microphone, warm-mic and on-demand capture, macOS recorder, prompt palette, push-to-talk flag | `state_changed(bool)` (tray icon, cancel action), `input_language_changed(str)` (settings form) |
| `TranscriptionPipeline` | transcription/rephrasing requests, rephrase routing, replacements, batch, last result | direct calls into `TextOutput` |
| `TextOutput` | SendInput / clipboard paste, delayed clipboard restore, selection reading | completion callbacks |
| `HotkeyController` | pynput / Win32 listeners, bindings, "Set hotkey" capture | `action_triggered(action, detected_ns)` |
| `PostRephraseController` | floating prompt palette for selected text | direct calls |
| `TrayController` | tray icon, menu, level meter (macOS), git updater | — |
| `MacPermissions` | one-time permission dialogs, startup prompts | — |
| `SettingsWindow` | the form, theme, translations | `saved`, `hotkeys_changed`, `language_changed`, `appearance_changed`, `system_integration_changed` |
| `run_onboarding` (`app/ui/onboarding.py`, rules in `app/core/onboarding.py`) | first-start guide, run before the windows are built; a new installation only | — |
| `WarmupScheduler` / `WorkerThreads` | warm HTTP pool timer / QThread registry | — |

The settings window is one widget whose controls come from `main_window.ui`. Its pages
(`api_page`, `transcription_page`, `recording_page`, `general_page`, `theme_page`) are
slices of that single widget on top of `SettingsWindowBase`, which declares every control
so each page is type-checked on its own; they hold no state of their own.

The chrome (`modern_chrome`, `modern_rows`, `modern_prompts`) wraps the tabs of the .ui file
in a sidebar (the tab bar stays hidden), splits the long tabs into smaller pages and rebuilds
the cards as rows (title and description left, control right); rows follow their control's
visibility and enabled state, so the pages' logic and the bindings work unchanged.

There is no Save button. `Autosave` (`app/ui/settings/autosave.py`) watches the controls and
calls `SettingsWindow.save_settings`: 400 ms after a choice, for typed text once its field loses
the focus, and for whatever is still waiting when the window closes or the app quits. Only
`save_settings` writes the form to the config; it compares before and after, so an edit written
to the config elsewhere would look unchanged and never reach the disk. Values that cannot be
used (malformed rules, a clipboard shortcut as hotkey) keep their saved value; the footer names
the problem.

The settings search (`search`, matching in `app/core/settings_search.py`) is part of the
sidebar. Its index needs no upkeep: at each keystroke it collects
every page and the captioned `SettingRow`s on it (`SettingRow.search_texts`; status lines and
rows whose control is hidden are left out). Opening a match selects the page, unfolds its
section, switches expert mode on if the row is hidden with it, scrolls the row into view and
lights it up for a moment (the `searchHit` style state).

Expert mode (`expert_mode`, a switch in the sidebar) only decides what is on screen: rows
marked `expert=True` and the expert pages hide, and a card without a visible row hides with them.
Hidden settings keep their values and stay in effect. The tray menu follows it too: config file, log, marking a recording and the
local engine's maintenance entries are expert tools (`app/core/expert_mode.py`), and so is the *Transcription provider* submenu, offered with the expert switch `tray_transcription_providers`. It lists the providers of the settings' selector, those without key or URL greyed out (`transcription_provider_ready`; choosing Local turns the engine on), and switches through the settings form (`ApiPage.select_transcription_provider`), so the form never holds a stale provider; only `api_endpoint` and `model` are saved. The tray menu shows the everyday entries; the rest sits in the submenus *Last recording* and
*More*. An accelerator letter works as soon as the menu is open, also for an entry of a closed
submenu (`BadgeTrayMenu`), so letters must be unique across all menus. Tray menus accept only a deliberate left click (`BadgeTrayMenu._deliberate`): 0.4 s after the menu became visible, 1 s while the pointer has not moved; the menu opens upwards with Quit under the pointer, where a stray touchpad tap would land. Confidence figures (logprob) in the result balloon are an expert detail as well; otherwise a
doubtful result only says "please check". Expert mode is unrelated to the `expert` block of config.json, which has no GUI at all.

**Recording and delivery.** The GUI stops capture and collects the in-flight block.
A worker prepares the audio, applies the captured gain and publishes the completed WAV
under a unique name. The GUI submits a request with the settings from stop time. A
change to the transcription target, proxy, selected credential or active Groq key pool
during preparation stops the upload. The saved WAV remains available for retranscription.
Renaming a profile does not interrupt an upload. A selection belongs to one take.
Cancelling the take invalidates a late selection callback.
Each submission carries its delivery mode, language, selection, prompt, routing and
correction rules. Retries reuse this context. A changed rephrase endpoint, key or
proxy, or switching the feature off, cancels the planned chat request and delivers
the transcript. A new attempt replaces the diagnostics owner for that path.

The tray probes files on a worker. Duration reuse requires the same path, size,
modification time, FFmpeg executable and upload limits. A new picker invalidates
older callbacks. The pipeline processes accepted batches FIFO, carries a batch ID
on each request and ignores duplicate completions. A dictation stays independent.
The clipboard queue serializes selections, explicit copies and paste waits using
Qt timers. A failed dispatch keeps the text available for Copy last transcription.
The pipeline keeps the last ten delivered texts in memory (`TranscriptionPipeline.history`), each with the
transcript a prompt rewrote; the tray menu copies them again. Nothing of it is written to disk.
A failed transcription can be sent again, also after switching to another provider that is set up;
the switch goes through the settings form like the tray's and stays in effect.

Quit and restart stop new work, invalidate outstanding deliveries and poll the
worker registry. After one two-second grace period, a warning appears and is logged. The
event loop stays alive until outstanding operations finish. This includes HTTP
warmup and parallel uploads. Restart launches the replacement after draining.
A failed launch resumes listeners and warmup in the current instance.

The optional language switch in the recording palette saves the selected input language for
future takes and updates the settings form. When the take stops, the transcription request
uses the selected language.

## Threading model

| Thread | Runs | Talks to the GUI via |
|---|---|---|
| **Qt main thread** | All widgets, tray menu, slots, result delivery (paste/clipboard) | direct calls |
| pynput global listener | `HotkeyController` press/release handlers, Win32 in-hook suppression filter | `action_triggered` (queued) |
| pynput capture listener | "Set hotkey" capture callbacks | capture preview/finish signals (queued) |
| `WindowsHotkeyListener` | Win32 `RegisterHotKey` message loop | `action_triggered` (queued) |
| `QThread` workers | Audio preparation, file preflight, transcription and rephrasing | worker signals (`finished` / `empty` / `error`, queued) |
| Audio capture thread | `stream.read()` loop, pre-roll ring buffer, level meter | `Notifier` (queued) |
| SoundPlayer daemon threads | Short WAV effect playback (writes serialized by a lock) | — |

**Rules enforced across the codebase:**

1. **No Qt object is ever touched off the main thread.** Background threads communicate
   exclusively through signals of GUI-thread objects (`Notifier`, `HotkeyController`,
   `MacPermissions`, `RecordingController`, workers), which Qt queues onto the main thread.
2. **Workers receive value snapshots, never live references.** `TranscriptionWorker` and
   `RephrasingWorker` are constructed on the GUI thread with plain values copied out of
   the config, so a settings save can never race an in-flight request.
3. **Per-request context travels with the request.** The result handler uses a frozen
   delivery context. Recording retention skips sources with active readers. Temporary
   uploads are reference counted across parallel attempts.
4. **Shared collections are swapped, not mutated.** When hotkey listeners are rebuilt, the
   token/binding collections are replaced with fresh objects (an atomic reference swap)
   instead of being cleared under a reader.

## Data flow: one recording, end to end

```mermaid
sequenceDiagram
    participant OS as OS (global hotkey)
    participant L as Listener thread
    participant M as Qt main thread
    participant C as Capture thread
    participant W as Worker (QThread)
    participant API as Whisper / Chat API

    OS->>L: key press
    L->>M: action_triggered ("transcription")
    M->>C: RecordingController starts capture (pre-roll buffer already warm on Windows)
    C-->>C: read chunks, level meter, ring buffer
    OS->>L: key press (stop)
    L->>M: action_triggered
    M->>W: capture tail and stop-time settings
    W-->>M: WAV ready after resampling and gain
    M->>W: TranscriptionPipeline.start → TranscriptionWorker(config snapshot)
    W->>API: multipart upload (AAC/FFmpeg compression if needed)
    API-->>W: transcription text
    W->>M: finished(text) [queued]
    alt Rephrasing planned (palette, LivePrompt trigger, automatic prompt)
        M->>W: RephrasingWorker(config snapshot)
        W->>API: chat completion
        API-->>W: reply
        W->>M: finished(text) [queued]
    end
    M->>M: TextOutput.insert (SendInput or clipboard paste, restore original content afterwards)
```

## Design decisions worth knowing

**Qt theme changes.** Apply window styles to the settings window. Install the global
tooltip stylesheet once and update the palette roles through QToolTip. Reapplying
the application stylesheet while closed overlays await deletion caused a native
Qt crash during the theme-switch smoke test.

- **Clipboard-based insertion.** Typing results via synthetic keystrokes breaks on
  non-ASCII text and IMEs; pasting via the clipboard is reliable. The user's original
  clipboard (including images, rich MIME payloads, and native binary formats) is captured
  first and restored with a small delay after the paste, because simulated Ctrl/Cmd+V only
  queues input and some target applications consume the clipboard asynchronously.
- **Two hotkey backends on Windows.** Combos that the OS can own (`RegisterHotKey`) use
  the native path — it needs no low-level keyboard hook. Combos involving Caps Lock or
  plain character keys must be *suppressed* so they don't reach the focused app; those go
  through a pynput low-level hook with an in-hook suppression filter. The decision logic
  is pure (`app/core/hotkeys.py`) and unit-tested.
- **"Keep mic hot" pre-roll (Windows).** Opening an input stream costs time, which can
  clip the first syllable. A background reader keeps the stream open and maintains a
  ~0.75 s ring buffer that is prepended to each recording; an idle timeout releases the
  device when unused.
- **ffmpeg as an optional dependency.** Video containers get their audio extracted, and
  oversized files are re-encoded (mono 16 kHz MP3 — Whisper's internal format, so the
  compression is lossless for transcription quality) to fit the endpoint's upload limit.
  A file too long for one upload even at the minimum bitrate is split into parts cut at
  speech pauses (`silencedetect`); `transcribe` sends them one after another and joins the
  texts, so rephrasing, batches and retries see one transcript.
  Everything degrades gracefully when ffmpeg is absent.
- **Config self-healing.** `ConfigStore` migrates legacy keys, repairs mojibake from
  historic encoding bugs (via `ftfy`), resets hotkeys polluted by captured control
  characters, and normalizes hotkey strings — all covered by tests.
- **Self-update to release tags.** When run from a source checkout, a background
  `git ls-remote --tags` watcher checks newer `vX.Y.Z` tags in descending version order.
  It skips missing GitHub release ZIPs (HTTP 404) and offers the first published version
  in the tray. A failed network check leaves the last confirmed offer intact. Pending
  releases are checked again every five minutes, even while an older update is available.
  Updating fast-forwards to the tag confirmed in the dialog (`git merge --ff-only`). If that fails
  because the release history was rewritten (the checkout's files are exactly the published
  tag of its version, with no local changes), it resets to the new tag without asking; after any
  other failure a forced update stashes local changes and resets to the tag. Frozen (PyInstaller) builds never see this menu entry.
- **Missing packages.** `platform/installation.py` tells how WhisperTyper is installed
  (checkout, pipx, `uv tool`, `uvx`, other package, frozen) and installs into the running
  environment with its own pip, or with `uv pip install --python …` where uv left out pip. An
  update that changes `requirements.txt` installs it before the restart is offered; a start
  that misses a package offers the install in a checkout and then starts again, and names the
  tool's reinstall command for packaged installs (`ui/package_install.py`).
- **Local transcription in a child process.** `app/local_engine/launch.py` selects the commands for
  device detection, the OpenAI-compatible FastAPI server and benchmarks. Python installations
  use `python -m`. Frozen Windows apps use the adjacent `WhisperTyperEngine.exe`, which checks its
  own imports during device detection, even for an explicitly selected device. A watchdog thread
  (`supervisor.py`) manages the server. The app never imports OpenVINO, CTranslate2 or CUDA. A crashed
  or hung GPU cannot take the tray down, unloading frees the GPU memory for real, and the
  "Local" provider reuses the normal HTTP transcription path. Only Python installations offer to
  install missing packages. The feature is switched off on macOS. See
  [LOCAL_TRANSCRIPTION.md](LOCAL_TRANSCRIPTION.md).
- **One request builder for app and command line.** `app/services/transcription_requests.py`
  turns the configuration into a `TranscriptionRequest` (key rotation, hedging, quality
  fallback, ffmpeg). With Groq rotation enabled, workers share a fixed key pool and
  synchronized `Retry-After` deadlines. Each upload retries HTTP 429 with unused keys
  from that pool without advancing the primary rotation or repeating audio preparation.
  The transcription connection test uses the same rate limit handling in `services/net.py`.
  Tests with unsaved credential changes use a separate rotation in `ConnectionTester`.
  The tray pipeline and the CLI only differ in the target: the app starts
  its local engine on demand, the CLI reaches it only through the running app's server for
  other programs.
- **The terminal command on PATH.** `SystemIntegration` (on by default, applied at every
  start and on toggle, on a background thread) writes `whispertyper`/`whispertyperw` into
  `~/.local/bin` and puts that folder on the user's PATH (Windows registry), plus a Start menu
  entry. On Windows the launchers are pip's own launcher stubs (from the vendored `distlib`)
  with the app icon written into their resources (`platform/windows_launcher.py`,
  `core/icon_file.py`), followed by a `#!` line and a zipped `__main__.py` that runs this
  installation's `run.py`. A launcher is rewritten only when its bytes change, and launchers
  of another installation are never touched. Frozen builds get no command.
- **Start with Windows.** The settings switch calls
  `switch_start_at_login`, which writes the `WhisperTyper` value of the user's Run key
  (`platform/autostart.py`); the registry is its only state, read whenever the
  settings window opens. A new installation (`onboarding_done` still false) turns it on, in
  `install-integration` and at the first start; afterwards `SystemIntegration` only points an
  enabled entry at this installation at every start. Tests replace the registry access with a dict (`run_key` in `tests/conftest.py`).
- **Privacy in logs.** Transcripts and prompts are redacted in log output by default
  (`app/core/redaction.py`); only the first few characters survive.

## Testing strategy

The lightweight CI matrix runs the core and service tests without Qt or audio devices.
Keep pure cases collectable there. Put optional imports in the fixture that needs them
or keep an entire widget suite in a separate module, as for onboarding.

The full Windows job also runs the Qt and audio cases. Each pytest worker shares one
offscreen application (`qapp`). Controller tests can use `app_context` for independent
settings, a fake notifier and a temporary recording directory. Use `settings_window`
when a test needs the real form and settings file. Reopening in one test reads its
saved values. Teardown disposes the widgets before the next test builds a form.

Keep integration tests for boundaries such as clipboard ownership, audio capture,
worker signals and HTTP transport. Prefer observable output over lists of internal
callbacks. The separate `tests/runtime_smoke.py` script drives the composed application.
