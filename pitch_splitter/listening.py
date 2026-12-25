"""What a listener hears of the notes that basic-pitch finds.

basic-pitch reports every pitch that it finds traces of, so one low piano note can
come out as three: itself and its overtones an octave and more above. It also splits
held notes, and is often late. A listener does none of that."""

import functools
import math
from bisect import bisect_left

import numpy as np

from .config import ONSET_THRESHOLD

# These numbers were tuned on music made for that from instrument samples, where it's known
# what was played, and how loud.
PARTIALS = 16               # how many partials to measure (the fundamental is the first)
LOUD_PARTIALS = 8           # the ones that a note's loudness is judged by
LISTEN_S = 0.35             # how much of a note's beginning they are measured in
PITCH_HZ = 440 * 2 ** ((np.arange(128) - 69) / 12)

AUDIBLE_MARGIN = 0.05       # confidence that a note needs above the minimum, at least
OVERTONE_DOUBT = 0.005      # extra for each dB (up to 20) that overtones of others explain
SOFT_START_DOUBT = 0.015    # extra for each dB (up to 10) that it lacks to starting 4 dB louder

ATTACK_MARGIN = 0.2         # onset strength that a new note needs above the threshold,
ATTACK_PER_DB = 0.02        # where each dB that the pitch gets louder counts this much
SPLIT_GAP_MS = 25           # detections of one pitch this close may be one split note
STRUM_GAP_MS = 80           # notes of a chord start at most this long after one another
CHORD_OVERLAP_S = 0.03      # and sound together for longer than this
LATE_NOTE_S = 0.25          # how late basic-pitch may find another note of a chord


@functools.lru_cache(maxsize=64)
def hann(size: int) -> np.ndarray:
    return np.hanning(size)


def fft_size(samples: float) -> int:
    """The power of two from `samples` on, which transforms fastest."""
    return 2 ** math.ceil(math.log2(samples))


def ear_gain_db(hz: np.ndarray) -> np.ndarray:
    """How sensitive the ear is at a frequency: the threshold in quiet (Terhardt), inverted."""
    khz = np.maximum(hz, 20) / 1000
    return np.clip(3.4 - 3.64 * khz ** -0.8 + 6.5 * np.exp(-0.6 * (khz - 3.3) ** 2)
                   - 0.001 * khz ** 4, -40, 8)


@functools.lru_cache(maxsize=None)
def shared_partials(pitch: int, other: int) -> tuple[np.ndarray, np.ndarray]:
    """Which partials (from 0) of two pitches coincide, as (those of pitch, those of other)."""
    place = PITCH_HZ[pitch] / PITCH_HZ[other] * np.arange(1, PARTIALS + 1)
    nearest = np.maximum(np.round(place), 1)
    shared = (nearest <= PARTIALS) & (np.abs(place / nearest - 1) < 0.02)  # about 35 cents
    return np.flatnonzero(shared), nearest[shared].astype(int) - 1


def explained_by(power: dict[int, np.ndarray], pitch: int, other: int) -> np.ndarray:
    """How much of the power of each of pitch's partials belongs to the note `other`.

    `power` holds the power of each pitch's partials. Where two coincide, the other note's
    part is taken to be as much as its nearest partials that don't coincide have."""
    mine, theirs = shared_partials(pitch, other)
    explained = np.zeros(PARTIALS)
    if other > pitch and np.count_nonzero(theirs < 4) == 4:
        # An octave above, for example: none of the other's partials is its own, so
        # nothing tells the two apart. Count only the rest for the lower note.
        explained[mine] = np.inf
        return explained
    alone = np.setdiff1d(np.flatnonzero(power[other]), theirs)
    for i, k in zip(mine, theirs):
        neighbors = (*alone[alone < k][-1:], *alone[alone > k][:1])
        explained[i] = max((power[other][n] for n in neighbors if abs(n - k) <= 2), default=0)
    return explained


class Listener:
    """Judges detected notes by the recording itself, roughly the way an ear does.

    `onsets` holds how sure basic-pitch is that a note starts, by (pitch, start). What it
    has measured it remembers, so trying other settings on the same recording is quick."""

    def __init__(self, audio: np.ndarray, sr: int, onset_threshold: float = ONSET_THRESHOLD,
                 onsets: dict[tuple[int, float], float] | None = None):
        self.audio, self.sr = audio, sr
        self.onset_threshold, self.onsets = onset_threshold, onsets or {}
        self.hz = PITCH_HZ[:, np.newaxis] * np.arange(1, PARTIALS + 1)
        self.gain = 10 ** (ear_gain_db(self.hz) / 10) * (self.hz < 0.475 * sr)
        self.rises: dict[tuple[int, float], float] = {}
        self.heard: dict[tuple[float, float], dict[int, np.ndarray]] = {}
        self.attacks: dict[float, float] = {}

    def sound(self, first: int, count: int) -> np.ndarray:
        """`count` samples from `first` on, in mono, and silent beyond the recording's ends."""
        sound = np.zeros(count)
        part = self.audio[max(0, first):max(0, first + count)].mean(axis=1)
        sound[max(0, -first):][:part.size] = part
        return sound

    def near(self, power: np.ndarray, hz: np.ndarray) -> np.ndarray:
        """The most power within 50 cents of each frequency, for one or more spectra."""
        top = power.shape[-1] - 1
        low, high = (hz * 2 ** (cents / 1200) * 2 * top / self.sr for cents in (-50, 50))
        edges = np.stack([np.round(low), np.round(high) + 1], axis=-1).clip(0, top)
        return np.maximum.reduceat(power, edges.astype(int).ravel(), axis=-1)[..., ::2]

    def partials(self, start: float, end: float, pitches) -> dict[int, np.ndarray]:
        """The power of the partials of each of these pitches as a note begins."""
        heard = self.heard.setdefault((start, end), {})
        new = [pitch for pitch in pitches if pitch not in heard]
        if new:
            first = int(round((start + 0.01) * self.sr))
            last = int(round(min(end, start + LISTEN_S) * self.sr))
            window = hann(max(8, last - first))
            spectrum = np.fft.rfft(self.sound(first, window.size) * window,
                                   fft_size(2 * LISTEN_S * self.sr))
            power = np.abs(spectrum * 2 / window.sum()) ** 2
            # Only peaks count, not the slopes of a loud neighbor.
            inner = power[1:-1]
            power[1:-1] = np.where((inner >= power[:-2]) & (inner >= power[2:]), inner, 0)
            heard.update((pitch, self.near(power, self.hz[pitch])) for pitch in new)
        return {pitch: heard[pitch] for pitch in pitches}

    def loudness(self, power: dict[int, np.ndarray], pitch: int) -> tuple[float, float]:
        """How loud a note's partials are to the ear: (the part of them that the other
        pitches in `power` don't explain, all of it)."""
        explained = sum(explained_by(power, pitch, other) for other in power if other != pitch)
        own = np.maximum(power[pitch] - explained, 0)
        # Ten times the power sounds about twice as loud.
        own, whole = ((self.gain[pitch] * part)[:LOUD_PARTIALS] ** 0.3
                      for part in (own, power[pitch]))
        return float(own.sum()), float(whole.sum())

    def rise_db(self, pitch: int, start: float) -> float:
        """How much louder a pitch gets within 80 ms, somewhere around `start`."""
        if (pitch, start) not in self.rises:
            size = max(8, round(self.sr * max(0.046, 5 / PITCH_HZ[pitch])))
            centers = np.round((start + np.arange(-70, 71, 10) / 1000) * self.sr).astype(int)
            sound = self.sound(int(centers[0]) - size // 2, int(centers[-1] - centers[0]) + size)
            frames = np.lib.stride_tricks.sliding_window_view(sound, size)[centers - centers[0]]
            power = np.abs(np.fft.rfft(frames * hann(size), fft_size(size)) / size) ** 2
            partials = self.near(power, self.hz[pitch, :LOUD_PARTIALS])
            loud = ((self.gain[pitch, :LOUD_PARTIALS] * partials + 1e-15) ** 0.3).sum(axis=1)
            self.rises[pitch, start] = 10 / 0.3 * math.log10((loud[8:] / loud[:-8]).max())
        return self.rises[pitch, start]

    def starts(self, pitch: int, start: float) -> bool:
        """Whether a note really starts here, rather than going on from before."""
        onset = self.onsets.get((pitch, start), self.onset_threshold)
        return (onset + ATTACK_PER_DB * min(20, self.rise_db(pitch, start))
                >= self.onset_threshold + ATTACK_MARGIN)

    def attacks_near(self, starts: list[float]) -> dict[float, float]:
        """Where the attack near each detected note start begins: see find_attacks()."""
        new = [start for start in starts if start not in self.attacks]
        self.attacks.update(zip(new, find_attacks(self.audio, self.sr, new)))
        return {start: self.attacks[start] for start in starts}


def merge_close_same_pitch(
    events: list[tuple[float, float, int, float, float | None]],
    merge_gap_ms: float,
    belongs=lambda _pitch, _start: True,
) -> list[tuple[float, float, int, float, float | None]]:
    """Merge overlapping or closely spaced detections of the same MIDI pitch, if
    belongs(pitch, start) says the later one is part of the same note."""
    gap_s = merge_gap_ms / 1000.0
    by_pitch: dict[int, list[tuple[float, float, int, float, float | None]]] = {}
    for ev in events:
        by_pitch.setdefault(ev[2], []).append(ev)

    merged: list[tuple[float, float, int, float, float | None]] = []
    for group in by_pitch.values():
        group.sort(key=lambda e: (e[0], e[1]))
        cur_s, cur_e, pitch, cur_c, cur_b = group[0]
        for s, e, _p, c, b in group[1:]:
            if s <= cur_e + gap_s and belongs(pitch, s):
                cur_e = max(cur_e, e)
                cur_c = max(cur_c, c)
                if b is not None:
                    cur_b = b if cur_b is None else max(cur_b, b)
            else:
                merged.append((cur_s, cur_e, pitch, cur_c, cur_b))
                cur_s, cur_e, cur_c, cur_b = s, e, c, b
        merged.append((cur_s, cur_e, pitch, cur_c, cur_b))
    merged.sort(key=lambda e: (e[0], e[2]))
    return merged


def join_split_notes(events: list[tuple], listener: Listener) -> list[tuple]:
    """Make detections of a pitch that follow on from each other one note, unless it's
    played again where they meet. (basic-pitch often splits a held note, mostly when
    another note joins in.)"""
    return merge_close_same_pitch(
        events, SPLIT_GAP_MS, lambda pitch, start: not listener.starts(pitch, start))


def leave_out_overtones(events: list[tuple], listener: Listener,
                        min_confidence: float) -> list[tuple]:
    """Keep the notes that a listener would hear as notes of their own.

    Goes from the surest note to the least sure. basic-pitch must be the surer of a note,
    the more of its sound could just as well be overtones of the notes kept so far, and
    the less the sound swells where the note is supposed to start."""
    needed = min_confidence + AUDIBLE_MARGIN
    by_start = sorted(range(len(events)), key=lambda i: events[i][0])
    starts = [events[i][0] for i in by_start]
    longest = max((end - start for start, end, *_ in events), default=0.0) + 1e-6
    kept: set[int] = set()
    for i in sorted(range(len(events)), key=lambda i: -events[i][3]):
        start, end, pitch, confidence, *_ = events[i]
        doubt = 0.0
        if needed <= confidence < needed + 20 * OVERTONE_DOUBT + 10 * SOFT_START_DOUBT:
            first, last = start + 0.01, min(end, start + LISTEN_S)
            nearby = by_start[bisect_left(starts, start - longest):bisect_left(starts, last)]
            others = {events[j][2] for j in nearby if j in kept and
                      min(last, events[j][1]) - max(first, events[j][0]) > 0.3 * (last - first)}
            own, whole = listener.loudness(
                listener.partials(start, end, others | {pitch}), pitch)
            share_db = 10 / 0.3 * math.log10(max(own, 1e-9) / max(whole, 1e-9))
            soft_db = 4 - listener.rise_db(pitch, start)
            doubt = (OVERTONE_DOUBT * min(20, -share_db)
                     + SOFT_START_DOUBT * min(10, max(0, soft_db)))
        if confidence - doubt >= needed:
            kept.add(i)
    return [event for i, event in enumerate(events) if i in kept]


def strongest_of_chords(notes: list[tuple], listener: Listener) -> list[tuple]:
    """Leave each chord only the note that is heard most strongly, from the chord's start on.

    A chord is notes that sound together and start together, or strummed. basic-pitch finds
    some of them late, so notes that turn up shortly after a chord without anything starting
    there belong to it too. A note played while a chord still sounds is a note of its own."""
    strums: list[list[tuple]] = []
    for note in sorted(notes, key=lambda n: (n[0], n[2])):
        if (strums and note[0] - strums[-1][-1][0] <= STRUM_GAP_MS / 1000
                and note[0] + CHORD_OVERLAP_S < strums[-1][0][1]):
            strums[-1].append(note)
        else:
            strums.append([note])
    chords: list[list[tuple]] = []
    struck = -math.inf  # when the last note of the latest chord started
    for strum in strums:
        start = strum[0][0]
        if (start - struck <= LATE_NOTE_S
                and any(note[1] > start + CHORD_OVERLAP_S for note in chords[-1])
                and not any(listener.starts(note[2], note[0]) for note in strum)):
            chords[-1] += strum
        else:
            chords.append(strum)
            struck = strum[-1][0]

    strongest = []
    for chord in chords:
        start, pitches = chord[0][0], {note[2] for note in chord}
        note = chord[0]
        if len(pitches) > 1:
            power = listener.partials(start, max(note[1] for note in chord), pitches)
            own = {pitch: listener.loudness(power, pitch)[0] for pitch in pitches}
            note = max(chord, key=lambda note: own[note[2]])
        strongest.append((start, *note[1:]))
    return strongest


SNAP_BEFORE_MS, SNAP_AFTER_MS = 60, 35  # where to look for the attack around a detected start
SNAP_TRIM_S = 0.25                      # how much of a slice's end may go to avoid the next attack


def find_attacks(audio: np.ndarray, sr: int, starts: list[float]) -> list[float]:
    """Where the attack near each detected note start begins (both in seconds).

    basic-pitch works in 12 ms steps and is often 10-30 ms late, which cuts into a
    note's attack. This looks for the moment around each start when the most
    energy appears, over 16 frequency bands and in 1 ms steps, and then goes back to
    where that rise begins. If nothing stands out (slow swells, dense mixes), it
    moves the start 15 ms earlier, about as much as such starts are late.
    """
    hop, win, lag = max(1, round(sr / 1000)), max(8, round(sr * 0.006)), 12
    window = np.hanning(win)
    edges = np.searchsorted(np.fft.rfftfreq(win, 1 / sr),
                            np.geomspace(150, min(16000, 0.475 * sr), 17))
    edges[0] = 1
    before = win + hop * (SNAP_BEFORE_MS + lag)
    attacks = []
    for start in starts:
        begin = min(int(round(start * sr)), audio.shape[0]) - before
        nearby = np.zeros(before + hop * SNAP_AFTER_MS)  # silent beyond the recording's ends
        part = audio[max(0, begin):begin + nearby.size].mean(axis=1)
        nearby[max(0, -begin):][:part.size] = part
        frames = np.lib.stride_tricks.sliding_window_view(nearby, win)[::hop]
        # Differencing brings out the highs, where attacks show best.
        frames = np.diff(frames, axis=1, prepend=frames[:, :1]) * window
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        bands = np.sqrt(np.add.reduceat(power, np.unique(edges[:-1]), axis=1))
        level = np.log1p(300 * bands / max(float(bands.max()), 1e-12))
        rise = np.maximum(level[lag:] - level[:-lag], 0).sum(axis=1)
        usual = float(np.median(rise))
        rise = np.maximum(rise - usual, 0)
        first = peak = int(rise.argmax())
        if rise[peak] > max(5, 4 * usual):  # real attacks reach about 5-50
            while first > max(0, peak - 25) and rise[first - 1] > 0.1 * rise[peak]:
                first -= 1
            attack = (begin + win + hop * (lag + first)) / sr - 0.001  # just before it's heard
        else:
            attack = start - 0.015
        attacks.append(max(0.0, attack))
    return attacks
