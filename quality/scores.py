"""How good are the slices of a recording? Runs the same steps as pipeline.process()."""

import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from pitch_splitter import detection
from pitch_splitter.export import group_by_pitch, key_zones
from pitch_splitter.listening import Listener
from pitch_splitter.pipeline import choose_notes, cut_takes
from pitch_splitter.processing import process_take
from pitch_splitter.settings import Settings

START_SLACK_S = 0.05  # how far off a detected note may start and still be the right one
LATE_S = 0.03         # a slice that starts later than this misses some of the attack


def quiet(*_args) -> None:
    pass


def make_slices(events: list, listener: Listener, audio: np.ndarray, sr: int, s: Settings):
    """Returns (the notes that pass the filters, the takes, their finished audio in mono)."""
    choice = choose_notes(events, listener, s, quiet, quiet)
    takes, _others = cut_takes(choice, audio, sr, s, quiet)
    return choice.notes, takes, [process_take(t, sr, s, quiet).mean(axis=1) for t in takes]


def score(audio: np.ndarray, sr: int, s: Settings, truth: list | None = None) -> dict:
    """Score the slices of a recording (frames, channels). `truth` is its pieces.Notes, if
    they're known. Without them, only what needs no right answers is scored."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "recording.wav")
        sf.write(path, audio, sr, subtype="FLOAT")
        events = detection.detect_notes(path, s)
    listener = Listener(audio, sr)
    notes, takes, _sounds = make_slices(events, listener, audio, sr, s)
    seconds = [(t.end_frame - t.start_frame) / sr for t in takes]
    scores = {"slices": len(takes), "length": float(np.median(seconds)) if takes else 0.0}
    if truth is not None:
        scores |= score_notes(notes, truth) | score_slices(takes, truth, sr)

    half = len(audio) // 2
    early = [event for event in events if event[1] * sr < half]
    _notes, takes, sounds = make_slices(early, listener, audio, sr, s)
    replayed = replay([n for n in notes if n[0] * sr >= half], takes, sounds, sr, len(audio), s)
    scores["replay"] = likeness(audio[half:].mean(axis=1), replayed[half:], sr)
    return scores


def score_notes(notes: list[tuple], truth: list) -> dict:
    """Compare detected notes with the real ones, one to one."""
    from mir_eval.transcription import match_notes

    def table(rows) -> tuple[np.ndarray, np.ndarray]:
        rows = np.array([row[:3] for row in rows], float).reshape(-1, 3)
        return rows[:, :2], librosa.midi_to_hz(rows[:, 2])

    pairs = match_notes(*table((n.start, n.end, n.midi) for n in truth), *table(notes),
                        onset_tolerance=START_SLACK_S, offset_ratio=None)
    return {"missed": len(truth) - len(pairs), "false": len(notes) - len(pairs)}


def score_slices(takes: list, truth: list, sr: int) -> dict:
    """Compare each slice with the real note that it should hold."""
    ghosts, cents, late, clean = 0, [], [], []
    for t in takes:
        def shared(note, t=t) -> float:
            return min(note.end, t.end_frame / sr) - max(note.start, t.start_frame / sr)

        note = max((n for n in truth if n.midi == t.pitch - t.shift), key=shared, default=None)
        if note is None or shared(note) <= 0:
            ghosts += 1
            continue
        own = note.between(t.start_frame, t.end_frame)
        rest = t.audio.mean(axis=1) - own
        clean.append(10 * np.log10((np.sum(own ** 2) + 1e-12) / (np.sum(rest ** 2) + 1e-12)))
        late.append(t.start_frame / sr - note.start > LATE_S)
        cents.append(abs(detuning(own, sr, note.midi) + t.processing.get("pitch_shift_cents", 0)))
    return {
        "ghosts": ghosts,
        "cents": float(np.mean(cents)) if cents else 0.0,
        "late": 100 * float(np.mean(late)) if late else 0.0,
        "clean": float(np.median(clean)) if clean else 0.0,
    }


def detuning(sound: np.ndarray, sr: int, midi: int) -> float:
    """How far a note that sounds alone is from its pitch, in cents, by its first overtones."""
    size = 1 << 18
    spectrum = np.abs(np.fft.rfft(sound * np.hanning(len(sound)), size))
    found, weights = [], []
    for number in range(1, 5):
        center = number * librosa.midi_to_hz(midi) * size / sr
        low, high = int(center * 2 ** (-60 / 1200)), int(center * 2 ** (60 / 1200)) + 1
        if high >= len(spectrum):
            break
        peak = low + int(np.argmax(spectrum[low:high + 1]))
        left, top, right = spectrum[peak - 1:peak + 2]
        between = 0.5 * (left - right) / (left - 2 * top + right - 1e-12)
        found.append(1200 * np.log2((peak + between) / center))
        weights.append(top)
    return float(np.average(found, weights=weights)) if sum(weights) > 0 else 0.0


def replay(notes: list[tuple], takes: list, sounds: list[np.ndarray], sr: int, length: int,
           s: Settings) -> np.ndarray:
    """Play these notes with an instrument made of the slices, mapped as in the .sfz."""
    out = np.zeros(length, np.float32)
    sound_of = {id(t): sound for t, sound in zip(takes, sounds)}
    groups = group_by_pitch(takes, s.export_mode)
    root_of = {key: root for root, (low, high) in key_zones(list(groups), s.zone_mode).items()
               for key in range(low, high + 1)}
    played = dict.fromkeys(groups, 0)
    for start, end, pitch, loudness, *_rest in sorted(notes, key=lambda note: note[:3]):
        if (root := root_of.get(pitch)) is None:
            continue
        sound = sound_of[id(groups[root][played[root] % len(groups[root])])]
        played[root] += 1
        step = 2 ** ((pitch - root) / 12)
        first, release = int(start * sr), int(s.ampeg_release_s * sr)
        frames = min(int(len(sound) / step), int((end - start) * sr) + release, length - first)
        if frames < 2:
            continue
        y = np.interp(np.arange(frames) * step, np.arange(len(sound)), sound) * loudness
        fade = min(frames, release)
        y[frames - fade:] *= np.linspace(1, 0, fade)
        out[first:first + frames] += y
    return out


def likeness(original: np.ndarray, replayed: np.ndarray, sr: int) -> float:
    """How much two recordings sound the same notes with the same overtones at the same time:
    the mean correlation of their spectra, where the original isn't silent. 1 is a perfect match."""
    def picture(x: np.ndarray) -> np.ndarray:
        bands = np.abs(librosa.cqt(x, sr=sr, hop_length=1024, fmin=librosa.midi_to_hz(24)))
        return np.log1p(100 * bands / max(1e-9, np.percentile(bands, 99.5)))

    a, b = picture(original), picture(replayed)
    level = a.max(axis=0)
    heard = level > 0.1 * level.max()
    a, b = (x[:, heard] - x[:, heard].mean(axis=0) for x in (a, b))
    size = np.sqrt(np.sum(a ** 2, axis=0) * np.sum(b ** 2, axis=0))
    return float(np.mean(np.sum(a * b, axis=0) / np.maximum(size, 1e-6))) if heard.any() else 0.0
