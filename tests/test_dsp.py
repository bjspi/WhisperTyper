"""Tests for the PCM helpers in app/core/dsp.py."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from app.core import dsp


def make_tone(samplerate: int = 16000, duration_s: float = 0.1, amplitude: int = 1000, frequency: float = 440.0) -> bytes:
    frames = bytearray()
    for i in range(int(samplerate * duration_s)):
        sample = int(amplitude * math.sin(2 * math.pi * frequency * i / samplerate))
        frames += struct.pack("<h", sample)
    return bytes(frames)


def test_peak_is_absolute_and_silence_is_zero():
    assert dsp.peak(b"\x00" * 320) == 0

    pcm = struct.pack("<3h", 100, -2000, 500)
    assert dsp.peak(pcm) == 2000


def test_duration_uses_sample_rate_and_handles_zero():
    pcm = b"\x00" * (16000 * 2)
    assert dsp.duration_seconds(pcm, 16000) == 1.0

    assert dsp.duration_seconds(b"\x00\x00", 0) == 0.0


def test_gain_saturates_both_polarities_instead_of_wrapping():
    boosted = dsp.apply_gain(struct.pack("<2h", 30000, -30000), 20.0)
    assert struct.unpack("<2h", boosted) == (32767, -32768)


class TestWriteWav:
    def test_roundtrip(self, tmp_path: Path):
        pcm = make_tone()
        path = str(tmp_path / "out.wav")
        dsp.write_wav(path, pcm, 16000)
        with wave.open(path, "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            assert wf.readframes(wf.getnframes()) == pcm


class TestPrepareForUpload:
    def test_resamples_to_target_rate_and_applies_gain(self):
        pcm = make_tone(samplerate=44100, duration_s=0.5, amplitude=1000)
        out, rate = dsp.prepare_for_upload(pcm, 44100, 16000, 6.0)
        assert rate == 16000
        assert abs(dsp.duration_seconds(out, rate) - 0.5) < 0.01
        assert dsp.peak(out) > 1800

    def test_keeps_source_rate_when_resampling_fails(self, monkeypatch):
        monkeypatch.setattr(dsp, "resample", lambda *_args: (_ for _ in ()).throw(ValueError("unsupported")))
        pcm = make_tone(samplerate=44100)
        assert dsp.prepare_for_upload(pcm, 44100, 16000, 0.0) == (pcm, 44100)


class TestNormalizingGain:
    def test_lifts_quiet_recording_to_target_peak(self):
        pcm = struct.pack("<2h", 3277, -100)  # peak -20 dBFS
        assert math.isclose(dsp.normalizing_gain_db(pcm, 30.0), 19.0, abs_tol=0.05)

    def test_capped_at_limit(self):
        pcm = struct.pack("<2h", 33, -10)  # peak -60 dBFS
        assert dsp.normalizing_gain_db(pcm, 15.0) == 15.0

    def test_loud_recording_is_never_attenuated(self):
        assert dsp.normalizing_gain_db(struct.pack("<h", 32767), 15.0) == 0.0

    def test_silence_gets_no_gain(self):
        assert dsp.normalizing_gain_db(b"\x00" * 320, 15.0) == 0.0

    def test_normalized_upload_does_not_clip(self):
        pcm = make_tone(amplitude=10000)
        out, _rate = dsp.prepare_for_upload(pcm, 16000, 16000, 20.0, normalize=True)
        assert 0.85 * 32767 < dsp.peak(out) < 32767


class TestBlockDbfs:
    def test_full_scale_square_is_about_zero(self):
        pcm = struct.pack("<4h", 32767, -32767, 32767, -32767)
        assert dsp.block_dbfs(pcm)[0] > -0.1

    def test_silence_is_floor_and_parts_split(self):
        assert dsp.block_dbfs(b"\x00" * 400, 2) == [-96.0, -96.0]


def test_long_resampling_preserves_samples_across_block_boundaries():
    import audioop

    pcm = make_tone(48000, 5.17)
    for rate in (48000, 44100):
        expected, _ = audioop.ratecv(pcm, 2, 1, rate, 16000, None)
        assert dsp.resample(pcm, rate, 16000) == expected
