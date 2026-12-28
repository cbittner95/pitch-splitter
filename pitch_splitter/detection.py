"""Finding notes with basic-pitch."""

import copy
import functools
import hashlib
import itertools
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .settings import Settings

# Quiet TensorFlow's startup chatter (set before basic-pitch imports it).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

DETECTOR_FRAME_S = 256 / 22050   # basic-pitch's time step (about 12 ms)
DETECTOR_WINDOW = 36164          # how many samples (at 22050 Hz) it analyses at a time
DETECTOR_USUAL_FRAMES = 11       # notes no longer than this are dropped, or fewer if asked for...
DETECTOR_MIN_FRAMES = 2          # ... but below this it reports mostly noise
SWELL_CONFIDENCE = 0.5           # needed for notes without a clear start; most others are false
MAX_CACHED_DETECTIONS = 100
_DETECTIONS: dict[tuple, list] = {}  # recent results, so a run after a preview is quick
MAX_CACHED_WINDOWS = 400         # about 10 minutes, which take 120 MB
_ANSWERS: dict[str, list] = {}   # what the network said about each window of recent files


@functools.lru_cache(maxsize=1)
def _detector_model():
    """basic-pitch's model, loaded only once (that takes longer than analysing a
    short clip), or its path for versions that can't be given a loaded model."""
    from basic_pitch import ICASSP_2022_MODEL_PATH
    try:
        from basic_pitch.inference import Model
    except ImportError:
        return ICASSP_2022_MODEL_PATH
    return Model(ICASSP_2022_MODEL_PATH)


@functools.lru_cache(maxsize=32)
def _digest(path: Path, _size: int, _modified_ns: int) -> str:
    """Tells a file's contents from others'. Remembered until the file changes."""
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _with_silence(audio_path: Path, folder: str) -> Path:
    """A mono copy of a recording, with silence after it.

    basic-pitch 0.4.0 makes 86.6 time steps per second, but counts on 86 and leaves out as
    many at the end as that seems too much: 0.4 s per minute. This way, that's silence."""
    copy = Path(folder, f"{audio_path.stem}.wav")
    with sf.SoundFile(str(audio_path)) as source, sf.SoundFile(
            str(copy), "w", source.samplerate, 1, subtype="FLOAT") as target:
        for block in source.blocks(1 << 18, dtype="float32", always_2d=True):
            target.write(block.mean(axis=1))
        seconds = 0.5 + 0.01 * source.frames / source.samplerate
        target.write(np.zeros(int(seconds * source.samplerate), np.float32))
    return copy


def _to_notes(answer: dict, s: Settings, min_frames: int) -> list[tuple]:
    """Turn the network's answer into notes: (start_s, end_s, midi_pitch, amplitude, bends).

    basic-pitch first follows each note from its start. Its "melodia trick" then makes notes
    of all sound that's left over. Most of those are false or repeat a note, but notes that
    swell slowly have no clear start, so the ones that it's surer of are kept."""
    from basic_pitch import note_creation

    # A note starts where the network says so, or where its sound quickly gets stronger.
    starts = note_creation.get_infered_onsets(answer["onset"], answer["note"])
    # basic-pitch overlooks a start that's equally strong in two time steps. The strongest one
    # of a recording often is, because the two kinds of start are scaled to the same maximum.
    # So make the first step a tiny bit stronger.
    tied = (starts[1:-1] > starts[:-2]) & (starts[1:-1] == starts[2:])
    starts[1:-1][tied] = np.nextafter(starts[1:-1][tied], np.inf)

    def notes(melodia_trick: bool) -> list[tuple]:
        return note_creation.model_output_to_notes(
            {**answer, "onset": starts}, onset_thresh=s.onset_threshold,
            frame_thresh=s.frame_threshold, infer_onsets=False, min_note_len=min_frames,
            melodia_trick=melodia_trick)[1]

    started = {(start, pitch) for start, _end, pitch, *_rest in notes(False)}
    return [note for note in notes(True)
            if (note[0], note[2]) in started or note[3] >= SWELL_CONFIDENCE]


def detect_notes(audio_path: Path, s: Settings, progress=lambda _fraction: None) -> list:
    """Run basic-pitch and return its note events.

    Each event is (start_s, end_s, midi_pitch, amplitude, pitch_bends, onset), where
    onset is how sure basic-pitch is that a note starts there (0-1, None if unknown).
    `progress` is called with the fraction done as the detector moves along.

    Results are remembered, and so is what the network said about the latest files: the
    thresholds only matter after that, so trying others on them is quick.
    """
    min_frames = DETECTOR_USUAL_FRAMES
    if s.min_duration_s < DETECTOR_USUAL_FRAMES * DETECTOR_FRAME_S:
        # One frame less than asked for, because note times are rounded to frames;
        # process() then applies the exact minimum.
        min_frames = max(DETECTOR_MIN_FRAMES, int(s.min_duration_s / DETECTOR_FRAME_S) - 1)

    about = os.stat(audio_path)
    digest = _digest(audio_path, about.st_size, about.st_mtime_ns)
    key = (digest, s.onset_threshold, s.frame_threshold, min_frames)
    if key not in _DETECTIONS:
        from basic_pitch.inference import run_inference  # imported late because it's slow

        model = _detector_model()
        duration = sf.info(str(audio_path)).duration
        if hasattr(model, "predict"):
            # basic-pitch has no progress callback, but it calls model.predict once per
            # window (of about 1.6 s). Count those on a copy that shares the weights.
            windows = math.ceil(duration * 22050 / DETECTOR_WINDOW)
            started = itertools.count()
            plain_predict = model.predict
            answers = _ANSWERS.pop(digest, [])
            while _ANSWERS and sum(map(len, _ANSWERS.values())) + windows > MAX_CACHED_WINDOWS:
                del _ANSWERS[next(iter(_ANSWERS))]  # the file that was used the longest ago
            _ANSWERS[digest] = answers

            def counted_predict(window):
                number = next(started)
                progress(min(1.0, number / max(1, windows)))
                if number < len(answers):
                    return answers[number]
                answer = plain_predict(window)
                if number < MAX_CACHED_WINDOWS:
                    answers.append(answer)
                return answer

            model = copy.copy(model)
            model.predict = counted_predict
        with tempfile.TemporaryDirectory() as folder:
            answer = run_inference(str(_with_silence(audio_path, folder)), model)
        while len(_DETECTIONS) >= MAX_CACHED_DETECTIONS:
            del _DETECTIONS[next(iter(_DETECTIONS))]
        onsets = answer["onset"]  # per time step, for the 88 piano keys
        _DETECTIONS[key] = [
            (start, min(end, duration), pitch, *rest[:2], onset_near(onsets, start, int(pitch)))
            for start, end, pitch, *rest in _to_notes(answer, s, min_frames)
            if start < duration]
    return _DETECTIONS[key]


def onset_near(onsets: np.ndarray | None, start: float, pitch: int) -> float | None:
    """How sure basic-pitch is that `pitch` starts at about `start` (seconds)."""
    key = pitch - 21
    if onsets is None or not 0 <= key < onsets.shape[1]:
        return None
    step = int(round(start * 22050 / DETECTOR_WINDOW * 142))  # it takes 142 steps per window
    nearby = onsets[max(0, step - 3):step + 4, key]
    return float(nearby.max()) if nearby.size else None
