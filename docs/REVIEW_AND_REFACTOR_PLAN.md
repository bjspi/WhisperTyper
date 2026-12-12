# WhisperTyper 0.20.5 review and implementation brief

## Implementation and local acceptance

The five phases are implemented locally against revision `dfe812c`. All nine reproduced defects
have fixes in the working tree. The original review and phased brief follow the results
for reference. Their line numbers, measurements and open issues describe the baseline.

| Phase | Finding | Resolution and regression evidence |
|---|---|---|
| 1 | P1.1 | A take owns its selection. Delivery and retry preserve routing and language. Completion checks current authorization before dispatch. Reverse-order results, revocation and retries run in `test_transcription_pipeline.py`. |
| 1 | P1.2 | Changing a custom origin invalidates the chosen key. Same-origin paths remain valid. Settings and key tests cover both decisions. |
| 1 | P1.3 | Worker and service logs exclude response bodies. Plain and structured UI errors have a final size limit. Pipeline tests check marker leakage and exported endpoint sanitization. |
| 2 | P1.4 | FIFO batches own their results. Late callbacks cannot deliver twice. Clipboard failures keep the text available for retry. Pipeline and clipboard tests exercise these branches. |
| 2 | P1.5 | CLI failures finish timing and preserve ordered per-file output. A simulated HTTP timeout followed by success exercises the service boundary in `test_cli.py`. |
| 3 | P2.1 | Backup selection leaves primary rotation unchanged. Key tests check alternating primaries with hedging on and off. |
| 3 | P2.2 | Each answer is checked against its own prompt even after a failed primary request. Transcription tests cover secondary echoes and valid fallbacks. |
| 3 | P2.3 | Configuration loading repairs invalid request values and supplies independent defaults. Tests retain unknown keys and exercise invalid numeric and language inputs. |
| 3 | P3.1 | LivePrompt uses the original match span for detection and removal. Tests cover repeated whitespace and scan depth. |

Phase 4 moves preparation and preflight to workers and serializes clipboard operations on
Qt timers. Unique recording names, atomic WAV publication, reader references and attempt
IDs protect the recording and its metadata. Quit and restart stop accepting work and allow
two seconds for all workers together. A slow worker triggers a visible warning. The event
loop continues waiting until the last reader releases its resources. A hung worker can
therefore delay exit. Recording, clipboard and restart tests cover the lifecycle.

### Phase 5 results on Windows, Python 3.12.1

- Cleanup reduced 778 collected cases to 713. The new regression cases brought the
  suite to **734 passing** with four workers (20.98 s). A separate serial coverage run
  also passed all 734 cases (83.43 s). The lightweight simulation passed 476 with 64
  skipped and the Qt clipboard module excluded. Ruff lint, formatting of edited Python
  files, mypy and Git whitespace checks passed.
- Test functions fell from 587 to 557. Pytest modules and shared helpers grew from
  9,383 to 9,593 lines after the new behavior tests and formatting. Application statement
  coverage went from 77.21% to 77.30%. The transcription service went from 94.00% to
  94.08% and its controller from 86.81% to 86.92%. The baseline had six sandbox-related
  failures, so small changes in coverage should be interpreted cautiously.
- The offscreen app smoke test reproduced two native crashes while reapplying the
  application stylesheet after closing overlays. Tooltips now use a static stylesheet
  with palette roles. Five consecutive fresh processes passed after that change.
  The standalone smoke run passed 161 checks. On Windows this script prints native
  traces and exits on a crash without waiting for a modal error dialog.
- Two additional runs with automatic worker selection exposed a fatal Qt callback
  during child process destruction. The settings test for switching providers now
  avoids launching real device detection. The form fixture shuts down its controller
  before deleting the window. Windows test processes report failures through pytest
  without leaving a modal error dialog open. Three consecutive full runs with automatic
  worker selection passed all 734 cases (13.52 s, 13.91 s and 15.60 s). Two used
  the exact Windows CI test command, `pytest -n auto`. These are local results.
- An unrelated key profile edit could stop a prepared recording. A regression test
  verifies that a rename preserves dispatch and revoking a rotating key prevents it.
  The saved WAV remains available from the tray if routing changes during preparation.
- Windows CI now installs NumPy, FastAPI, python-multipart and psutil for local-engine
  coverage. The hosted lightweight jobs passed on Linux (Python 3.10, 3.12 and 3.13),
  macOS and Windows (Python 3.12). Physical audio input, GPU inference, live speech
  providers and paste into native third-party applications remain unverified.

### Measured stop-to-text latency

All values are milliseconds. The first two columns measure the time between stopping a
recording and dispatching text. The last column is the worst gap between Qt timer events.

| Synthetic take | Median before → after | p95 before → after | Maximum gap before → after |
|---|---:|---:|---:|
| 5 s | 116.2 → 118.6 | 118.2 → 124.0 | 221.8 → 23.2 |
| 300 s | 281.6 → 177.6 | 289.3 → 180.9 | 215.0 → 37.0 |

The 300 s median improved by 37%. The 5 s median increased by 2.4 ms and its p95
increased by 5.7 ms. Both workloads kept the event loop responsive. Median retention
pruning time with 500 extra files fell from 7.69 to 1.15 ms.

Both revisions used the same controller harness, one warm-up and 20 measured runs per
length, nearest-rank p95 and a 20 ms Qt timer. Input was a repeated 48 kHz mono 16-bit
tone converted to 16 kHz WAV with normalization limited to 6 dB. The microphone, HTTP
reply, clipboard and keystrokes were simulated. Standard paste delays were active with
clipboard restoration off. These timings exclude inference and network variability.

---

## Original review of revision `dfe812c`

## What to preserve

The shared request builder keeps the CLI and tray aligned. The HTTP transport has useful
loopback tests for real connections, TLS, proxies and failure timing. The capture tests exercise
stalled reads and retention of the last block. Clipboard tests cover rich content, partial input
and intervening user copies. Keep those boundaries and the local engine's process isolation.

The main design weakness is ownership across callbacks. A transcription carries its language
and delivery mode but consults shared selection, routing and batch state at completion.
The pipeline also owns diagnostics, retries, clipboard delivery and progress UI. The service
mixes upload preparation, parallel attempts and quality decisions. Change these boundaries
where a failure below requires it. Leave the widget hierarchy, package layout and public
commands intact.

## Findings in priority order

All nine findings in the table were reproduced locally with temporary files, fake endpoint data or
controlled callbacks. No audio or credentials were submitted to an external provider.

| ID | Evidence and impact | Relevant code |
|---|---|---|
| P1.1 | Start instruction A with selection A. Capture B before A finishes. A's rephrase call receives **selection B**. A file request can inherit a later selection too. The reverse order can erase a recording's context. | `controllers/recording.py:536`, `controllers/tray.py:522,581`, `controllers/transcription.py:75,157–173,306` |
| P1.2 | Choose a custom profile for server A, then edit the URL to server B. The form still resolves A's key. Both origins classify as custom. A connection test or saved request can use that credential for B. Verified the retained selection without sending a request. | `ui/settings/api_page.py:200–206,232–262`, `core/api_keys.py:131–149` |
| P1.3 | A synthetic HTTP 400 response containing a unique marker in `error.message` wrote the marker verbatim to the log with redaction on. A 10,000-character structured message also survived the raw-body length limit. Worker and controller logging repeat the error. | `services/net.py:79–115`, `services/transcription_worker.py:65`, `services/rephrasing_worker.py:81`, `controllers/transcription.py:333,396` |
| P1.4 | Start [A1, A2], then [B1, B2]. Complete B1, B2, A1. A2 never starts. The clipboard receives the B result and then A1 alone. A stale batch ID falls through to single-file delivery. Progress also uses whichever batch is active. | `controllers/transcription.py:414–442,485–541`, `controllers/tray.py:581–587` |
| P1.5 | Invoke `transcribe bad.wav good.wav --raw --json` with a simulated HTTP read timeout on the first file. Only one request ran. Stdout was empty and `ReadTimeout` escaped. The existing test bypasses this boundary by raising an already translated `HeadlessError`. | `cli/headless.py:158–185`, `cli/main.py:146–157,293–304`, `tests/test_cli.py:130` |
| P2.1 | With rotation and hedging on, two Groq keys and four consecutive request builds, the primary keys were A, A, A, A. Each unused backup consumed the next slot. Parallel quality passes can also change the stride through the pool. | `services/transcription_requests.py:80–111`, `core/api_keys.py:249`, `docs/API_KEYS.md` |
| P2.2 | In always mode, make the first request fail and have the second return its own distinct prompt. The service returns that prompt as speech. The normal comparison rejects a plain echo, but the error branch bypasses it. Later checks compare against the first prompt. | `services/transcription.py:315–350,366–400`, `core/rephrase_routing.py:29` |
| P2.3 | Load a hand-edited JSON string `"24"` for `max_upload_mb`. Multiplication produces a 2,097,152-digit string before integer conversion fails. The tray builds this request before the worker's exception handler. Two loads with missing fields also share the same mutable prompt dictionary and language list. | `core/config_store.py:51–55,280–284`, `services/transcription_requests.py:59–64` |
| P3.1 | A multiword trigger with two intervening spaces is detected but remains in the instruction. Detection normalizes whitespace and removal searches the original string literally. | `core/liveprompt.py:21–52` |

Paths in the table are relative to `app/` except for tests and documentation.

### Additional risks from code inspection

- `controllers/workers.py:45–58` waits up to two seconds **per thread** and ignores the
  timeout result. A synchronous HTTP call can outlive that wait. `application.py:198–269`
  takes different cleanup paths on restart and quit. Closing transports with workers still
  using them risks late errors or a running QThread at teardown. No native crash was reproduced.
- `controllers/transcription.py:433–442,475–482,520–535` calls `copykitten.copy` directly
  for file results, copy-last and batches. A busy clipboard can raise out of a Qt callback.
  Insert mode announces success before it knows the result. Check the returned dispatch
  status and keep failed results available to copy.
- `audio/store.py:31–34` gives two takes in the same second the same name. The default
  minimum duration makes this unlikely, but it can be disabled. Retention pruning can also
  remove an older file still needed for a delayed upload. Request metadata is indexed only
  by path, so a late retry can update another attempt's diagnostic record.
- `controllers/transcription.py:193–225` includes the full endpoint in explicitly saved
  bad-recording details. Strip user info and query parameters from exported endpoints.
  The selected audio, prompt and transcript are intentionally part of this user-requested export.
- `cli/headless.py:168–185` creates an operation timing without finishing it. A verbose
  CLI run misses the completion summary. The registry uses weak references.

## Performance evidence

| Path | Local result | Decision |
|---|---|---|
| Capture stop, peak check, resampling, gain and WAV write | Median **3.5 / 38.1 / 189.4 ms** for **5 / 60 / 300 s** of synthetic 48 kHz mono PCM, five runs per length | Keep the short path simple. Move long preparation off the GUI thread if the responsiveness check below confirms the pause. |
| Standard clipboard paste | Two configured sleeps of 100 ms each by default. Selection capture adds 100 ms and optional Select All adds 80 ms. Fast paste defaults to 5 ms on supported systems. | These are programmed waits. Preserve the target application's time to consume a paste while letting Qt process events. |
| File picker preflight | `controllers/tray.py:594–610` waits for every future on the GUI thread. `services/ffmpeg.py:107–117,300–315` allows 60 s per duration probe. The upload path can probe again. | Move preflight completion to a queued signal. Reuse a valid duration for unchanged input and limits. |
| Retention | `audio/store.py:42–77` lists and sorts all recordings. Pruning reads modification times again. `_remember_request` checks each tracked file on each take. | Measure with a populated directory before changing retention. Reuse a single directory snapshot if it matters. |

The DSP measurement used repeated signed 16-bit samples, 16 kHz output and normalization
with a 6 dB cap. It excludes device reads, joining captured blocks, pruning, network and
inference. It measures local processing cost, not the user's end-to-end dictation latency.

## Test cleanup and remaining gaps

| Measure | Before | After |
|---|---:|---:|
| Collected cases | 778 | 713 |
| Test functions | 587 | 541 |
| Lines in pytest modules and shared helpers | 9,383 | 9,072 |
| Application statement coverage | 77.21% | 77.05% |
| Transcription controller coverage | 86.81% | 87.91% |
| Transcription service coverage | 94.00% | 94.00% |
| Four settings modules, serial without coverage | 41 cases in 55.86 s | 33 cases in 17.25 s |

The settings comparison used the API, layout, search and close modules with their respective
`tests/conftest.py` files in fresh pytest processes on the same host. It is a single comparison.
The original full coverage run had 772 passes and six Git or Qt subprocess failures under
sandbox restrictions. The cleaned suite passed all 713 cases outside that sandbox in 80.41 s
with coverage and 16.24 s with four workers without coverage. The full timings are not directly
comparable. Coverage is for `app` in the main Python process. The small loss includes incidental
FFmpeg discovery, tooltip rendering and waveform updates. No coverage exclusions were added.
Ruff lint and mypy passed. Ruff formatting passed for the changed Python files. The repository
still has 158 other files that differ from Ruff's formatting. The run emitted deprecation
warnings from rich-click for Click APIs scheduled for removal in Click 9.

- Centralized Qt lifetime, window teardown, isolated controller settings and disposable Git
  fixtures. Removed repeated platform setup, the duplicate worker signal class, and checks
  that merely counted catalog items or pinned cosmetic placement and prompt wording.
- Kept one end-to-end recording path with a fake microphone and a local HTTP server.
  Its assertions follow capture, upload, optional rephrasing and delivery. The cancellation
  case now checks that transcription never starts. The clipping check verifies both signed
  saturation values, replacing an upper bound every 16-bit buffer already satisfied.
- The batch test drives real signals and observes the clipboard and insertion. Avoid an
  assertion that explicitly blesses stale results overwriting the clipboard.
- Pure onboarding and search tests now run without Qt. A local dependency simulation
  verified the split. Native platform behavior, actual microphones, GPU inference and
  external services remain unverified. The Windows job lacks some optional local-engine
  dependencies. Run the existing health and speech cases with NumPy, FastAPI and psutil
  in one CI job before adding more supervisor mocks.
- Keep one test per independently failing behavior. Additional cases should change the
  expected decision, error recovery or platform behavior. Timing and transport tests
  should own detailed milestones. Keep visual polish in the manual smoke pass.

## One-shot implementation brief

Implement the following phases in order in one working tree. Start each defect with a
failing regression using the existing fixtures, then implement the smallest fix, run that
phase's tests and proceed. Preserve existing configuration and CLI compatibility, translation
keys and the GUI thread rules. Keep production changes separate from mechanical formatting.
The choices below are proposed behavior for the implementation.

### 1. Isolate selection and credentials, constrain diagnostics

1. Move selection ownership to the active recording. Pass it explicitly to the pipeline
   at stop, defaulting to empty for file and tray retranscription requests. Carry it through
   retry and bind it to the result handler. Clear the recording's copy on cancel or failure.
   Use one frozen delivery context for output mode, batch ID, language, selection, sent
   prompt and prompt choice. Replace positional lambda argument lists with named handlers.
   Freeze rephrase destination and routing at submission. If rephrasing is disabled or
   authorization changes before dispatch, deliver the transcript without sending context.
2. In the API form compare normalized scheme, host and effective port to the origin for
   which the user chose the custom key. Clear the choice on an origin change and require
   explicit reselection or keyless mode before a test or dispatch. Preserve a same-origin
   path edit. Tray switching must read the saved custom endpoint and its compatible choice.
3. Keep bounded user-facing errors separate from log fields. Log stage, operation ID,
   status and exception class. Exclude raw bodies, prompts, arbitrary exception messages
   and credential-bearing URLs from logs, including fallback and retry paths. Apply one
   final bound to structured and plain diagnostics. Sanitize endpoint metadata on export.

**Accept** when reverse completion, concurrent file transcription and retry never exchange
selections. A custom origin change cannot reuse the old key. A synthetic marker in either
kind of error cannot be found in captured worker, service or controller logs.
Run `pytest tests/test_transcription_pipeline.py tests/test_api_settings_window.py tests/test_api_keys.py tests/test_diagnostic_logging.py tests/test_bad_recordings.py`.

### 2. Make delivery and failure handling deterministic

1. Give the active batch a single owner and queue a second selection FIFO. Keep paths,
   language, index and results together. Emit progress only for the matching ID.
   Ignore callbacks for completed IDs. Only a genuinely unbatched request may use the
   single-file delivery path. Finish each batch once before starting the next.
2. Use a single copy operation for files, batches and copy-last. On failure retain the
   result, end progress, show a localized warning and allow an explicit retry. Show the
   insert success indicator only after a successful dispatch. Never replay partial input.
3. At the service boundary translate expected transport, malformed response, file and
   FFmpeg errors into domain failures. In the CLI convert those to per-file errors, finish
   timing on every exit and preserve ordered JSON, stderr diagnostics and exit code 1
   for partial failure. Replace the CLI test's session stub with a fake HTTP response.

**Accept** when A and B each process all their files once, a late A signal cannot overwrite
B, a dictation during A still inserts, and a locked clipboard cannot escape a Qt slot.
Timeout followed by success must produce two ordered JSON records and one error on stderr.
Run `pytest tests/test_transcription_pipeline.py tests/test_clipboard.py tests/test_cli.py tests/test_transcription_worker.py tests/test_ffmpeg.py`.

### 3. Fix request decisions and configuration edges

1. Advance Groq rotation once per logical request including manual retries. Select backup
   keys by offset without advancing the next primary. Preserve disabled rotation and
   duplicate-key filtering. Verify A/B/A/B primaries with hedging both enabled and disabled.
2. Validate every secondary answer against its own prompt with the shared transcript
   normalizer, including quoted echoes and first-attempt failure. Preserve a usable first
   answer, otherwise report no speech or the original failure. Keep the temporary upload
   until the last reader releases it. Use the same match span for LivePrompt detection
   and stripping, including repeated whitespace and scan-depth boundaries.
3. Validate finite numeric upload settings and language types before arithmetic or request
   construction. Respect the ranges already exposed by settings. Use fresh mutable defaults
   on every load. Preserve unknown keys and read-only CLI behavior.

**Accept** when a distinct second prompt can never be delivered as a fallback, repeated
whitespace leaves only the instruction, and malformed settings cannot crash the stop handler.
Run `pytest tests/test_api_keys.py tests/test_transcription_hedging.py tests/test_transcription_diagnostics.py tests/test_liveprompt.py tests/test_config_store.py`.

### 4. Protect files, shutdown and GUI responsiveness

1. Give each take a unique path and each attempt a separate ID. Hold the source until
   all upload readers finish. Prune only released files and discard stale diagnostics.
2. Share a shutdown sequence between quit and restart. Stop accepting work, cancel
   pending batches, suppress late delivery, and drain running requests asynchronously.
   Track background attempts too. Use one overall deadline and check for live workers.
   Keep the owner alive until threads finish and release transports after the last user.
   Preserve recovery if launching the replacement instance fails.
3. Move file preflight off the GUI thread. Test with a blocked fake probe while a Qt timer
   continues ticking. Canceling the picker must prevent stale dialogs. Measure 5 s and
   300 s takes with a 20 ms Qt heartbeat. If preparation stalls the event loop, process
   immutable PCM on a worker and return the path via a queued signal. Preserve the first
   and final blocks and the chosen language, gain and prompt.
4. Replace blocking clipboard pauses with a serialized Qt timer sequence. Preserve configured
   delays, user copies, restoration of rich formats and the partial SendInput guard.
   Compare median and p95 of `stop_to_text_commit_ms` and maximum heartbeat gap over
   20 equivalent local runs before and after. Keep timing thresholds out of ordinary pytest.

**Accept** when two same-second takes remain distinct, shutdown during a blocked request
causes no late paste or running-thread destruction, and preflight leaves the UI responsive.
Run `pytest tests/test_recording_store.py tests/test_audio_capture.py tests/test_recording_pipeline.py tests/test_clipboard.py tests/test_restart.py tests/test_timing.py`.

### 5. Verify the complete change

Run `ruff check app tests scripts run.py`, Ruff format checks on edited Python files,
`mypy app run.py` and `python -m pytest -n 4 --durations=10`. Verify the lightweight
matrix and the full Windows CI job. Update `ARCHITECTURE.md`, `API_KEYS.md` and
`LATENCY_LOGGING.md` with the final behavior. Report each finding as fixed, deferred
with evidence, or still reproducible. Include the measured latency comparison and
explicitly list untested platforms and devices.
