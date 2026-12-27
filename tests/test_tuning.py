"""Reading how far a slice is out of tune."""

import numpy as np
import pytest

from helpers import hz, plucks, sine
from pitch_splitter import tuning
from pitch_splitter.tuning import estimate_offset_cents


def test_no_reading_for_extreme_notes():
    audio = sine(440.0, sr=44100, duration_s=0.5)
    assert estimate_offset_cents(audio, 44100, 0) is None
    assert estimate_offset_cents(audio, 44100, 128) is None
    # Too close to what the sample rate can hold, or above it
    for too_high in (106, 108):
        assert estimate_offset_cents(sine(3700, sr=8000), 8000, too_high) is None


@pytest.mark.parametrize("sr, midi", [
    (8000, 90), (8000, 105), (44100, 108), (44100, 69), (44100, 28), (96000, 60)])
@pytest.mark.parametrize("cents", [-45, 20])
def test_reads_low_and_high_notes(sr, midi, cents):
    audio = plucks([(0, hz(midi + cents / 100))], sr=sr, duration_s=0.6,
                   partials=1 if midi > 88 else 6)
    assert estimate_offset_cents(audio, sr, midi) == pytest.approx(cents, abs=2)


@pytest.mark.parametrize("chord", [(52, 55, 64, 67), (45, 52, 57, 64), (49, 54, 63, 66)])
def test_other_notes_do_not_steer_the_reading(chord):
    """A C that's 25 cents sharp, in a chord that's in tune."""
    others = [(0, hz(pitch), 0.15) for pitch in chord]
    audio = plucks([(0, hz(60.25), 0.3), *others], duration_s=0.8, partials=6)
    assert estimate_offset_cents(audio, 44100, 60) == pytest.approx(25, abs=4)


@pytest.mark.parametrize("depth, expected", [(10, 15), (40, None)])
def test_strong_vibrato_is_left_alone(depth, expected):
    t = np.arange(44100) / 44100
    cents = 15 + depth * np.sin(2 * np.pi * 5.5 * t)
    phase = 2 * np.pi * np.cumsum(440 * 2 ** (cents / 1200)) / 44100
    audio = sum(np.sin(k * phase) / k for k in range(1, 7)).astype(np.float32)[:, np.newaxis]
    offset = estimate_offset_cents(audio, 44100, 69)
    assert offset == (expected and pytest.approx(expected, abs=5))


def test_no_reading_without_a_clear_note():
    noise = np.random.default_rng(0).standard_normal((44100, 2)).astype(np.float32)
    for audio in (noise, np.zeros_like(noise), noise[:200], noise[:0], sine(hz(63))):
        assert estimate_offset_cents(audio, 44100, 60) is None


@pytest.mark.parametrize("pooled, followed, expected", [
    (12.0, 20.0, 16.0), (12.0, 22.0, 17.0), (12.0, 22.1, None), (-6.0, 6.0, None),
    (None, 5.0, None), (5.0, None, None), (49.0, 53.0, None)])
def test_readings_must_agree(monkeypatch, pooled, followed, expected):
    monkeypatch.setattr(tuning, "pooled_reading", lambda *_found: pooled)
    monkeypatch.setattr(tuning, "followed_reading", lambda *_found: followed)
    assert estimate_offset_cents(sine(440.0), 44100, 69) == expected
