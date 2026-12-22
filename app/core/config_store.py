"""Configuration persistence: load (with migrations) and save the JSON config.

Single responsibility: own the on-disk config format and the one-time migrations that keep
older config files working. No Qt, no app state — the caller passes in a hotkey normalizer
(so this module stays independent of the hotkey mixin) and receives a plain dict back.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.audio.aac_encoder import AAC_BITRATES
from app.core.api_keys import migrate_api_keys, pin_custom_key_choices
from app.core.constants import (
    CONFIG_SCHEMA_VERSION,
    DEFAULT_CONFIG,
    LANGUAGES,
    WINDOW_MIN_HEIGHT,
)
from app.core.expert_settings import EXPERT_KEY, expert_defaults, normalize_expert
from app.core.hotkeys import is_clipboard_shortcut
from app.core.prompts import (
    INSTRUCTION,
    default_instruction_entry,
    first_start_transformations,
    transformation_entry,
    update_default_instruction_caption,
    updated_default_transcription_prompt,
)
from app.core.textutil import demojibake

# A hotkey normalizer, e.g. HotkeyMixin.normalize_hotkey_string.
HotkeyNormalizer = Callable[[str], str]

#: Top-level LivePrompt keys of older configs and the instruction-entry fields they fill.
_LEGACY_LIVEPROMPT_FIELDS = {
    "liveprompt_enabled": "trigger_enabled",
    "liveprompt_trigger_words": "trigger_words",
    "liveprompt_trigger_word_scan_depth": "scan_depth",
    "liveprompt_strip_trigger": "strip_trigger",
    "liveprompt_system_prompt": "text",
    "rephrase_use_selection_context": "use_selection_context",
}

#: Keys the migrations index or compute with; a hand-edited value of another type counts as missing.
#: Replacing the config file is retried this often, this far apart, while another process holds it.
_REPLACE_ATTEMPTS = 10
_REPLACE_RETRY_S = 0.1

_EXPECTED_TYPES: Dict[str, Any] = {
    "input_language": str,
    "language": str,
    "transcription_second_pass_prompt": str,
    "model": str,
    "prompt": str,
    "transcription_prompts": dict,
    "hotkey": str,
    "post_rephrase_hotkey": str,
    "ui_language": str,
    "api_endpoint": str,
    "rephrasing_api_url": str,
    "post_rephrasing_entries": list,
    "config_schema_version": int,
    "window_width": (int, float),
    "window_height": (int, float),
}


_REQUEST_RANGES = {
    "max_upload_mb": (1 / 1048576, (2**63 - 1) / 1048576),
    "min_audio_bitrate_kbps": (1, 2**31 - 1),
    "transcription_hedging_wait_s": (0.2, 30),
    "transcription_second_pass_logprob": (-5, 0),
    "recording_aac_bitrate_kbps": (min(AAC_BITRATES), max(AAC_BITRATES)),
    "min_recording_seconds": (0, 10),
    "transcription_temperature": (0, 1),
    "rephrasing_temperature": (0, 1),
    "gain_db": (-sys.float_info.max, sys.float_info.max),
}


def request_number(key: str, value: Any) -> float:
    """Reject booleans, non-finite numbers and unsafe conversions before arithmetic."""
    low, high = _REQUEST_RANGES[key]
    if type(value) in (int, float) and low <= value <= high and math.isfinite(value):
        if key != "recording_aac_bitrate_kbps" or value in AAC_BITRATES:
            return float(value)
    return float(DEFAULT_CONFIG[key])


def _first_start_config() -> Dict[str, Any]:
    """What only a new installation begins with; every other value comes from the defaults."""
    return {
        "post_rephrasing_entries": first_start_transformations(DEFAULT_CONFIG["ui_language"]),
        "rephrasing_enabled": False,
        "onboarding_done": False,
        "expert_mode": False,
    }


class ConfigStore:
    """Reads/writes the JSON config file and applies backward-compatible migrations."""

    def __init__(self, config_file: str, normalize_hotkey: HotkeyNormalizer) -> None:
        """
        Args:
            config_file: Absolute path to the JSON config file.
            normalize_hotkey: Callable that canonicalizes a hotkey string (kept external so
                this module does not depend on the hotkey mixin).
        """
        self.config_file = config_file
        self._normalize_hotkey = normalize_hotkey
        #: The file could not be read nor set aside: it is never overwritten in this session.
        self._keep_unreadable_file = False
        #: Why the last ``save`` failed ("" after a successful one).
        self.last_error = ""
        #: Problems the last ``load`` repaired; logged once file logging runs.
        self.load_warnings: List[str] = []

    def load(self, read_only: bool = False) -> Tuple[Dict[str, Any], bool]:
        """Load the config, applying migrations and filling in defaults.

        An unusable file is set aside and replaced by the defaults; ``read_only`` (the CLI)
        leaves it in place and raises ``ValueError`` instead.

        Returns:
            (config, changed): the resolved config dict and whether anything was migrated or
            defaulted (in which case the caller should persist it back via ``save``).
        """
        loaded_config: Any = {}
        self.load_warnings = []
        try:
            # Match save()'s utf-8 encoding so non-ASCII prompts (e.g. German umlauts) load
            # correctly on platforms whose default encoding is not utf-8.
            with open(self.config_file, "r", encoding="utf-8") as f:
                loaded_config = json.load(f)
        except FileNotFoundError:
            loaded_config = _first_start_config()
        except (OSError, ValueError) as e:  # unreadable, invalid JSON or not UTF-8
            self._reject_unusable_file(str(e), read_only)
            loaded_config = {}
        if not isinstance(loaded_config, dict):
            self._reject_unusable_file("top-level JSON value is not an object", read_only)
            loaded_config = {}

        changed = self._migrate(loaded_config)
        return loaded_config, changed

    def _reject_unusable_file(self, reason: str, read_only: bool) -> None:
        """Raise for a read-only load; otherwise set the file aside so the defaults can take over."""
        if read_only:
            raise ValueError(f"{self.config_file} is unusable: {reason}")
        self._set_aside_corrupt_file(reason)

    def _set_aside_corrupt_file(self, reason: str) -> None:
        """Keep an unusable config file under a dated name, so the defaults saved next never erase it."""
        backup = f"{self.config_file}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            os.replace(self.config_file, backup)
        except OSError as e:
            logging.error(f"Config file {self.config_file} is unusable ({reason}) and could not be set aside: {e}")
            # It may be the only copy of the user's keys and prompts: never write defaults over it.
            self._keep_unreadable_file = True
            return
        logging.warning(f"Config file is unusable ({reason}); kept as {backup}, using defaults.")

    def read_existing(self) -> Optional[Dict[str, Any]]:
        """The stored settings as they are ({} without a file), or None when the file is unreadable.

        Unlike ``load`` this neither migrates nor sets an unreadable file aside.
        """
        try:
            with open(self.config_file, "r", encoding="utf-8") as f:
                stored = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            return None
        return stored if isinstance(stored, dict) else None

    def save(self, config: Dict[str, Any]) -> bool:
        """Write the current configuration to the JSON file; False (and ``last_error``) when it failed.

        The JSON goes to a sibling ``.tmp`` file first and replaces the config in one step, so a
        crash while writing leaves the previous file intact. A virus scanner, indexer or backup
        tool may hold the file for a moment, so the replace is retried briefly.
        """
        self.last_error = ""
        if self._keep_unreadable_file:
            self.last_error = f"{self.config_file} is unreadable and could not be set aside"
            logging.error(f"Configuration not saved: {self.last_error}.")
            return False
        tmp_file = self.config_file + ".tmp"
        try:
            directory = os.path.dirname(self.config_file)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(tmp_file, "w", encoding="utf-8") as f:
                # ensure_ascii=False keeps the file human-readable UTF-8 (ü, é, …) and,
                # paired with the utf-8 read above, avoids the classic mojibake round-trip.
                json.dump(config, f, indent=4, ensure_ascii=False)
            self._replace_with_retry(tmp_file)
            logging.info(f"Configuration saved to {self.config_file}")
            return True
        except Exception as e:
            self.last_error = str(e)
            logging.error(f"Failed to save configuration: {e}")
            try:
                os.remove(tmp_file)
            except OSError:
                pass
            return False

    def _replace_with_retry(self, tmp_file: str) -> None:
        """``os.replace`` onto the config file, retried while another process briefly locks it."""
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                os.replace(tmp_file, self.config_file)
                return
            except PermissionError:
                if attempt == _REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(_REPLACE_RETRY_S)

    def _migrate(self, cfg: Dict[str, Any]) -> bool:
        """Apply all in-place migrations/defaults to ``cfg``; return True if it changed."""
        changed = False

        # A hand-edited value of the wrong type (e.g. "window_height": "abc") is treated as missing.
        for key, expected in _EXPECTED_TYPES.items():
            if key not in cfg:
                continue
            if not isinstance(cfg[key], expected) or key in ("window_height", "window_width") and not (0 < cfg[key] < 2**31):
                logging.warning("Config value %s has an unexpected type (%s); using the default.", key, type(cfg[key]).__name__)
                del cfg[key]
                changed = True

        for name in _REQUEST_RANGES:
            if name in cfg:
                value = cfg[name]
                if type(value) not in (int, float) or request_number(name, value) != value:
                    cfg[name] = DEFAULT_CONFIG[name]
                    changed = True

        # Migrate old 'language' key to 'input_language'
        if "language" in cfg and "input_language" not in cfg:
            cfg["input_language"] = cfg.pop("language")
            changed = True

        # Fast paste applies to Windows and macOS; keep a choice saved under its former name.
        if "windows_fast_paste" in cfg:
            cfg.setdefault("fast_paste", cfg["windows_fast_paste"])
            del cfg["windows_fast_paste"]
            changed = True

        # Automatic rephrasing is a per-prompt "apply automatically" flag; drop the global switch.
        # The design switch is gone too: there is only one design now.
        for removed_key in ("generic_rephrase_enabled", "generic_rephrase_prompt", "modern_design"):
            if removed_key in cfg:
                del cfg[removed_key]
                changed = True

        # An unedited earlier default transcription prompt becomes the current default.
        updated_prompt = updated_default_transcription_prompt(cfg.get("prompt", ""))
        if updated_prompt is not None:
            cfg["prompt"] = updated_prompt
            changed = True

        if update_default_instruction_caption(cfg.get("post_rephrasing_entries"), cfg.get("ui_language", "en")):
            changed = True

        # Check if input_language is a display name and convert to code
        if "input_language" in cfg:
            lang_value = cfg["input_language"]
            # If it's a name (e.g., "German", length > 2), convert it to code
            if isinstance(lang_value, str) and len(lang_value) > 2 and lang_value in LANGUAGES:
                cfg["input_language"] = LANGUAGES[lang_value]
                changed = True

        # Self-heal mojibake: UTF-8 text once mis-decoded as latin-1 ("fÃ¼hrt" -> "führt").
        # Repairs text fields (incl. rephrase entries) on load, regardless of disk state.
        for cfg_key, cfg_value in list(cfg.items()):
            repaired = demojibake(cfg_value)
            if repaired != cfg_value:
                cfg[cfg_key] = repaired
                changed = True
        for entry in cfg.get("post_rephrasing_entries", []):
            if isinstance(entry, dict):
                for sub_key in ("caption", "text"):
                    repaired = demojibake(entry.get(sub_key, ""))
                    if repaired != entry.get(sub_key, ""):
                        entry[sub_key] = repaired
                        changed = True
                # Transformation templates predate the per-entry recording-palette flag.
                # Existing templates must stay opt-in so an upgrade never changes normal
                # voice-typing behaviour without the user's explicit choice.
                show_during_recording = entry.get("show_during_recording", False)
                if not isinstance(show_during_recording, bool):
                    show_during_recording = False
                if entry.get("show_during_recording") is not show_during_recording:
                    entry["show_during_recording"] = show_during_recording
                    changed = True

        # Schema migration: configs from before the redesign (no/older schema version) get their
        # window height bumped to at least the minimum that fits the new UI, once.
        schema_version = cfg.get("config_schema_version", 0)
        if not isinstance(schema_version, int):
            schema_version = 0
        if schema_version < CONFIG_SCHEMA_VERSION:
            current_h = int(cfg.get("window_height", DEFAULT_CONFIG["window_height"]) or 0)
            cfg["window_height"] = max(current_h, WINDOW_MIN_HEIGHT)
            cfg["config_schema_version"] = CONFIG_SCHEMA_VERSION
            changed = True

        # Expert block (config.json only): fill in missing keys, repair hand-edited nonsense.
        if EXPERT_KEY in cfg:
            expert, expert_warnings = normalize_expert(cfg[EXPERT_KEY])
            self.load_warnings.extend(expert_warnings)
        else:
            expert = expert_defaults()
        if cfg.get(EXPERT_KEY) != expert:
            cfg[EXPERT_KEY] = expert
            changed = True

        # Ensure all default keys exist in the loaded config
        for key, default_value in DEFAULT_CONFIG.items():
            if key not in cfg:
                cfg[key] = deepcopy(default_value)
                changed = True

        changed = migrate_api_keys(cfg) or changed
        if schema_version < 4:
            # Schema 4: custom endpoints send only their chosen key (no automatic first custom key).
            changed = pin_custom_key_choices(cfg) or changed
        changed = self._migrate_instruction_entry(cfg) or changed

        # Self-heal hotkeys polluted by a captured control char. If "Set hotkey" was active while
        # the key's own global action fired, its simulated Ctrl+C (\x03) got captured too, saving
        # garbage like "<ctrl>+\x03+<f9>+c" (shown as "<ctrl>++<f9>+c") that no longer binds.
        # Only the bad tokens are dropped; the default steps in when nothing usable remains.
        for hk_key in ("hotkey", "post_rephrase_hotkey"):
            hk_val = cfg.get(hk_key, "")
            if isinstance(hk_val, str) and any(ord(ch) < 32 for ch in hk_val):
                kept = "+".join(part for part in hk_val.split("+") if not any(ord(ch) < 32 for ch in part))
                cfg[hk_key] = kept if self._normalize_hotkey(kept) else DEFAULT_CONFIG.get(hk_key, "")
                changed = True

        for hk_key in ("hotkey", "post_rephrase_hotkey"):
            hk_val = cfg.get(hk_key, "")
            normalized = self._normalize_hotkey(hk_val) if isinstance(hk_val, str) else ""
            if hk_val and normalized and normalized != hk_val:
                cfg[hk_key] = normalized
                changed = True
            # A hand-edited Select all/Copy/Paste hotkey would break the clipboard system-wide.
            if isinstance(cfg.get(hk_key), str) and is_clipboard_shortcut(cfg[hk_key]):
                logging.warning("Hotkey %s collides with a clipboard shortcut; using the default.", hk_key)
                cfg[hk_key] = DEFAULT_CONFIG[hk_key]
                changed = True

        return changed

    @staticmethod
    def _migrate_instruction_entry(cfg: Dict[str, Any]) -> bool:
        """Keep LivePrompt as the instruction entry of the prompt list (added once, at the top).

        Its settings come from the top-level LivePrompt keys of older configs, which are then
        dropped; a fresh config gets the defaults in the UI language.
        """
        changed = False
        entries = cfg.get("post_rephrasing_entries")
        if not isinstance(entries, list):
            entries = []
            changed = True
        if not any(isinstance(entry, dict) and entry.get("kind") == INSTRUCTION for entry in entries):
            instruction = default_instruction_entry(str(cfg.get("ui_language", DEFAULT_CONFIG["ui_language"])))
            for legacy_key, field in _LEGACY_LIVEPROMPT_FIELDS.items():
                if legacy_key in cfg:
                    instruction[field] = cfg[legacy_key]
            entries = [transformation_entry(instruction), *entries]
            changed = True
        cfg["post_rephrasing_entries"] = entries
        for legacy_key in _LEGACY_LIVEPROMPT_FIELDS:
            if legacy_key in cfg:
                del cfg[legacy_key]
                changed = True
        return changed
