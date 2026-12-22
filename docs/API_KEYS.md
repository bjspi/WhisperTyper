# API key profiles

The **API Keys** settings tab sits between Prompts and General. Add a row
for each key, give it a name, choose OpenAI, Groq or Custom, and paste its key.
Key cells and profile dropdowns show the first 10 and last 4 characters, with the
middle masked. Keys of 14 characters or fewer stay fully masked. The password
input beneath each preview allows editing without revealing the full key.
Keys are stored in the local `config.json` without encryption.

## Provider, model and key

The Transcription and Rephrasing API sections have the same controls:
**Provider** (OpenAI, Groq or Custom) and **Model** in the first row, **Temperature**
and **Test connection** in the last row, and a status line in between.

- **OpenAI and Groq** use their official API URL; the URL field stays hidden. The
  key is chosen automatically: the provider's first profile with a valid key, in
  API Keys table order. Empty keys and keys with line breaks are skipped.
- The status line shows the key in use (`✓ Key: name (masked key)`). Without a
  usable key it warns `No API key stored for …` and offers **Add API key…**, which
  opens the API Keys tab; the section is then marked incomplete.
- With more than one usable key, **Choose another key** reveals the **Key profile**
  dropdown. Its first entry, **Automatic**, is the first matching key; any other
  entry is an explicit choice that is saved and used until the provider changes,
  which returns to the automatic choice. A saved choice that is no longer usable
  (deleted, emptied, or for another provider) falls back to the automatic one.
- **Custom** shows the **API URL** field and the **Key profile** dropdown with
  Custom profiles. Choose a matching profile explicitly or select **No key needed**.
  Editing the server scheme, hostname or effective port clears a credential selection.
  A path edit on the same origin preserves the choice. A tray switch uses the saved
  custom address. The URL is stored separately
  (`transcription_custom_url`, `rephrasing_custom_url`), so switching to OpenAI or
  Groq and back restores it. Entering an official URL in the field switches the
  provider accordingly.

Connection tests use the form as shown, also while a field is still being typed in; normal
requests use the saved settings (the form saves itself, a text field once it is left). Rephrasing settings apply to all entries of the Prompts tab,
including the ✨ voice command (LivePrompt).

Both model dropdowns show suggestions only for the endpoint's provider and are
directly editable: select a suggestion using the arrow or type your own model
name in the same field. Saved and custom model names are preserved. When changing
providers, an incompatible built-in model switches to the first suggestion for
the new provider. Custom endpoints have no provider model suggestions.
Model names are displayed without provider suffixes. Legacy saved names with
suffixes still resolve to the same models.

OpenAI transcription suggestions are `gpt-transcribe`, `gpt-4o-transcribe`,
`gpt-4o-mini-transcribe`, `gpt-4o-mini-transcribe-2025-12-15`,
`gpt-4o-transcribe-diarize` and `whisper-1`. The first is the documented recommended
file-transcription model. OpenAI rephrasing defaults to **`gpt-6-luna`** for new
settings and explicit provider changes. Existing models are never migrated;
choose another model yourself in the dropdown.
Groq chat suggestions are fixed constants: `openai/gpt-oss-120b`,
`openai/gpt-oss-20b`, `llama-3.3-70b-versatile` and `llama-3.1-8b-instant`.

The suggestions are a curated local list, verified on 2026-10-09, rather than an
account-specific list fetched using your key. Account access and future provider
changes can affect availability; enter another supported name when needed.
Sources: [OpenAI models](https://developers.openai.com/api/docs/models),
[OpenAI file transcription](https://developers.openai.com/api/docs/guides/speech-to-text),
[Groq models](https://console.groq.com/docs/models), and
[Groq speech to text](https://console.groq.com/docs/speech-to-text).

GPT-5.6 and GPT-6 chat models use their default reasoning/temperature settings;
the temperature control is disabled and the request omits that parameter.
`gpt-transcribe` uses `languages[]` for the selected language, preserves the
transcription prompt, and omits temperature. `gpt-4o-transcribe-diarize` omits
prompt and temperature, requests plain transcript JSON and uses server-side
`chunking_strategy=auto` for longer recordings; the UI disables unsupported
controls. The application still uploads the recording as one direct request.
Other transcription models keep their existing `language` and temperature
parameters. See the
[OpenAI GPT-6 parameter guidance](https://developers.openai.com/api/docs/guides/latest-model#gpt-6-astra-update-api-and-model-parameters).

Renaming a profile keeps its selections. Removing an explicitly chosen profile
returns that section to the automatic choice. Empty keys are allowed while
entering profiles, but cannot make requests. A profile without a name takes the
name of its provider. Removing a stored key asks first.

Existing inline transcription and rephrasing keys are migrated on startup into
named profiles with stable IDs. Identical keys for the same provider share one
profile. Keys for different providers stay separate. The former inline credential
fields are removed from the saved config.

## Optional Groq rotation

Enable **Rotate Groq keys for transcription** in the API Keys tab. The
first request uses the transcription key in use (automatic or chosen); subsequent
requests cycle through all distinct, nonempty Groq keys in table order. Duplicate
key values and invalid header values are skipped. Rotation is disabled by default
and only applies to a Groq transcription endpoint. OpenAI and Custom endpoints use
their key in use.

Microphone and file transcriptions, manual retries and transcription connection
tests take the next key when their worker is constructed. Hedges and parallel
quality requests choose keys by offset from that primary without moving the
next primary slot. For two keys, four logical
requests therefore use A, B, A, B even if all backups stay idle. In-flight workers
keep their own credential snapshots.
Changing the key in use or the key pool restarts the cycle at that key.

The transcription connection test uses the form as shown, including edits not saved yet
to the rotation switch, key selection and profiles. When the effective keys match
the saved settings, tests and recordings share the same rotation and rate limit
deadlines. Testing different keys uses a separate rotation until the settings are
saved. The CLI has its own rotation per session. Rephrasing and its connection
test always use their own selected key.

When Groq returns HTTP 429, WhisperTyper automatically resends the same audio
with the next available key. Each upload or quality pass tries each remaining
key at most once, skipping any key already used by a parallel hedge. For split
files, only the affected part is retried. Other errors stop the retry sequence.
When no keys remain, the usual error and manual retry options apply. A connection
test reports a successful switch or shows the rate limit with the provider's
details if it runs out of keys.

Groq can apply a shared limit to an entire organization. Another key only helps
if it has quota available. When Groq sends a numeric `Retry-After` header,
WhisperTyper skips that key for the specified number of seconds while other
keys are available. If all keys are cooling down, a new request tries just
its primary key. These deadlines live in memory and reset with the rotation.

The INFO record `transcription_credential` links each operation's `op` ID to the
chosen `profile_id`, provider and rotation flag. The profile ID is also stored
with its row in `config.json`. Key values and profile names are never included in
this log record. Automatic switches during transcription log `transcription_key_retry`
with the operation ID and status code.
