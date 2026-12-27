"""Made-up pieces of music whose notes are all known, to measure pitch-splitter with.

They're played with the small soundfont that comes with pretty_midi, which basic-pitch
installs. Each note is rendered on its own, so its true sound within the mix is known too.
"""

import math
import os
import struct
from dataclasses import dataclass, field

import numpy as np
import pretty_midi
from scipy.signal import fftconvolve, resample_poly

SR = 44100
SF2 = os.path.join(os.path.dirname(pretty_midi.__file__), "TimGM6mb.sf2")

# The numbers that the SF2 format gives to a zone's settings
ATTACK, HOLD, DECAY, SUSTAIN, RELEASE = 34, 35, 36, 37, 38
KEY_RANGE, VELOCITY_RANGE, SEMITONES, CENTS, SAMPLE, LOOPS = 43, 44, 51, 52, 53, 54
CENTS_PER_KEY, ROOT_KEY = 56, 58
ALL_KEYS = 0x7F00


class SoundFont:
    """Just enough of the SF2 format: instruments, their zones, samples and volume envelopes."""

    def __init__(self, path=SF2):
        with open(path, "rb") as file:
            data = file.read()
        chunks = {}

        def walk(o, end):
            while o < end - 8:
                cid, n = data[o:o + 4], struct.unpack("<I", data[o + 4:o + 8])[0]
                if cid == b"LIST":
                    walk(o + 12, o + 8 + n)
                else:
                    chunks[cid] = data[o + 8:o + 8 + n]
                o += 8 + n + (n & 1)

        walk(12, len(data))
        self.pcm = np.frombuffer(chunks[b"smpl"], "<i2").astype(np.float32) / 32768
        self.samples = list(struct.iter_unpack("<20sIIIIIBbHH", chunks[b"shdr"]))
        bags = list(struct.iter_unpack("<HH", chunks[b"ibag"]))
        gens = list(struct.iter_unpack("<HH", chunks[b"igen"]))
        insts = list(struct.iter_unpack("<20sH", chunks[b"inst"]))
        self.instruments = {}
        for (name, bag), (_n, next_bag) in zip(insts, insts[1:]):
            zones, default = [], {}
            for b in range(bag, next_bag):
                zone = {}
                for op, amount in gens[bags[b][0]:bags[b + 1][0]]:
                    signed = op not in (KEY_RANGE, VELOCITY_RANGE) and amount > 32767
                    zone[op] = amount - 65536 if signed else amount
                if SAMPLE in zone:
                    zones.append({**default, **zone})
                elif b == bag:
                    default = zone
            self.instruments[name.split(b"\0")[0].decode("latin1").strip()] = zones

    def play(self, instrument: str, midi: int, seconds: float, cents: float = 0.0) -> np.ndarray:
        """One dry note at SR, mono: held for `seconds`, then its release."""
        def distance(zone: dict) -> tuple[int, int]:
            low, high = zone.get(KEY_RANGE, ALL_KEYS) & 255, zone.get(KEY_RANGE, ALL_KEYS) >> 8
            return (0, 0) if low <= midi <= high else (1, abs(low - midi))

        zone = min(self.instruments[instrument], key=distance)
        _name, start, end, loop_a, loop_b, rate, key, correction, *_ = self.samples[zone[SAMPLE]]
        root = zone.get(ROOT_KEY, key)
        root = key if root < 0 else root
        cents += zone.get(SEMITONES, 0) * 100 + zone.get(CENTS, 0) + correction
        cents += (midi - root) * zone.get(CENTS_PER_KEY, 100)
        step = 2 ** (cents / 1200) * rate / SR
        attack, hold, decay, release = (2 ** (zone.get(number, -12000) / 1200)
                                        for number in (ATTACK, HOLD, DECAY, RELEASE))
        release = float(np.clip(release, 0.03, 0.6))
        sustain_db = min(100.0, zone.get(SUSTAIN, 0) / 10)
        n = int((seconds + release) * SR)
        position = np.arange(n) * step
        body, loop = loop_a - start, loop_b - loop_a
        if zone.get(LOOPS, 0) & 1 and loop > 8:
            position = np.where(position < loop_b - start, position,
                                body + (position - body) % loop)
        sample = self.pcm[start:end]
        position = np.minimum(position, len(sample) - 2)
        i = position.astype(int)
        frac = (position - i).astype(np.float32)
        y = sample[i] * (1 - frac) + sample[i + 1] * frac
        # volume envelope (dB-linear decay and release, as in the SF2 standard)
        t = np.arange(n) / SR
        db = -np.clip((t - attack - hold) / max(decay, 1e-3), 0, 1) * 100
        db = np.maximum(db, -sustain_db)
        env = np.minimum(1.0, t / max(attack, 1e-3)) * 10 ** (db / 20)
        after = np.clip((t - seconds) / release, 0, 1)
        env = env * 10 ** (-after * 80 / 20)
        env[-64:] *= np.linspace(1, 0, 64)
        return (y * env).astype(np.float32)


@dataclass
class Note:
    start: float
    end: float
    midi: int
    velocity: float
    instrument: str
    cents: float = 0.0
    sound: np.ndarray = field(default=None, repr=False)  # as it is in the mix, from its start on

    def between(self, first: int, last: int) -> np.ndarray:
        """Its sound between two frames of the mix."""
        at = int(self.start * SR)
        out = np.zeros(last - first, np.float32)
        a, b = max(first, at), min(last, at + len(self.sound))
        if b > a:
            out[a - first:b - first] = self.sound[a - at:b - at]
        return out


def room(seed, seconds=0.9, wet=0.18):
    """A small synthetic room: a direct sound, then decaying noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    tail = np.convolve(tail, np.ones(4) / 4, "same")
    tail[:int(0.008 * SR)] = 0
    tail *= wet / math.sqrt(np.sum(tail ** 2))
    tail[0] = 1.0
    return tail.astype(np.float32)


def render(sf, notes, seconds, wet=0.18, seed=0, drums=None, noise_db=-66):
    """Mix the notes; keep each one's true sound (with its own reverb) in note.sound."""
    n = int(seconds * SR)
    ir = room(seed, wet=wet) if wet else np.ones(1, np.float32)
    mix = np.zeros(n, np.float32)
    for note in notes:
        dry = sf.play(note.instrument, note.midi, note.end - note.start, note.cents)
        dry = dry / (np.sqrt(np.mean(dry[:int(0.3 * SR)] ** 2)) + 1e-9) * 0.05 * note.velocity
        y = fftconvolve(dry, ir)[:n]
        at = int(note.start * SR)
        note.sound = y[:n - at].astype(np.float32)
        mix[at:at + len(note.sound)] += note.sound
    beat = np.zeros(n, np.float32)
    for at_s, name, level in drums or []:
        raw = next(s for s in sf.samples if s[0].split(b"\0")[0].decode("latin1") == name)
        y = resample_poly(sf.pcm[raw[1]:raw[2]], SR // 100, raw[5] // 100)
        y = y / (np.abs(y).max() + 1e-9) * level
        y = fftconvolve(y, ir)
        at = int(at_s * SR)
        y = y[:n - at]
        beat[at:at + len(y)] += y
    mix += beat
    rng = np.random.default_rng(seed + 1)
    mix += rng.standard_normal(n).astype(np.float32) * 10 ** (noise_db / 20)
    scale = 0.7 / np.abs(mix).max()
    for note in notes:
        note.sound *= scale
    return mix * scale


# ---------------------------------------------------------------- pieces of music

def chord_notes(root, kind):
    return [root + i for i in {"maj": (0, 4, 7), "min": (0, 3, 7), "maj7": (0, 4, 7, 11),
                               "min7": (0, 3, 7, 10), "dom7": (0, 4, 7, 10)}[kind]]


def melody(rng, scale, beats, beat_s, start_at, center, rests=0.12):
    """A line that wanders over a scale, as (start, end, pitch)."""
    out, at, i = [], start_at, min(range(len(scale)), key=lambda k: abs(scale[k] - center))
    end = start_at + beats * beat_s
    while at < end - 1e-6:
        length = rng.choice([0.5, 0.5, 1, 1, 1, 2]) * beat_s
        length = min(length, end - at)
        if rng.random() > rests:
            out.append((at, at + length * rng.uniform(0.8, 0.98), scale[i]))
        i = int(np.clip(i + rng.choice([-2, -1, -1, 1, 1, 2, 3, -3]), 0, len(scale) - 1))
        at += length
    return out


def scale_of(root, low, high, steps=(0, 2, 4, 5, 7, 9, 11)):
    return [m for m in range(low, high + 1) if (m - root) % 12 in steps]


def piece(sf, kind, seed):
    """Returns (mix, notes). The same seed always gives the same piece."""
    rng = np.random.default_rng(seed)
    root = int(rng.integers(0, 12))
    beat = float(rng.uniform(0.42, 0.62))
    bars = 6
    seconds = bars * 4 * beat + 2.0
    notes, drums = [], []
    progression = [(0, "maj"), (9, "min"), (5, "maj"), (7, "dom7"), (2, "min7"), (7, "maj")]

    def add(at, end, midi, inst, level=1.0):
        velocity = level * float(10 ** (rng.uniform(-6, 0) / 20))
        notes.append(Note(at, end, int(midi), velocity, inst, cents=float(rng.normal(0, 8))))

    if kind == "solo":
        inst, low, high = [("AltoSax (TB) v2.3", 55, 78), ("Flute TB", 62, 86),
                           ("SoloTrumpet", 58, 79), ("Oboe (Orch)", 62, 84),
                           ("Clarinet", 55, 79)][seed % 5]
        for a, b, m in melody(rng, scale_of(root, low, high), bars * 4, beat, 0.3,
                              (low + high) // 2):
            add(a, b, m, inst)
    if kind in ("piano", "band", "strings"):
        inst = {"piano": "Piano 1", "band": "Nylon Guitar", "strings": "Strings CLP1"}[kind]
        for bar in range(bars):
            offset, quality = progression[(bar + seed) % len(progression)]
            base = 48 + (root + offset) % 12
            tones = chord_notes(base, quality)
            if kind == "strings":
                for m in tones:
                    add(0.3 + bar * 4 * beat, 0.3 + (bar + 1) * 4 * beat - 0.05,
                        m + 12 * (m < 52), inst, 0.6)
            else:
                for hit in (0, 2):
                    spread = rng.uniform(0, 0.02) if kind == "piano" else 0.012
                    for k, m in enumerate(tones):
                        at = 0.3 + (bar * 4 + hit) * beat + k * spread
                        add(at, at + 1.8 * beat, m, inst, 0.7)
            if kind in ("band", "strings"):
                bass = 36 + (root + offset) % 12
                for hit in ((0, 2, 3) if kind == "band" else (0,)):
                    length = {0: 1.9, 2: 0.9, 3: 0.9}[hit] if kind == "band" else 3.9
                    add(0.3 + (bar * 4 + hit) * beat, 0.3 + (bar * 4 + hit + length) * beat, bass,
                        "Fingered Bass", 0.9)
        lead = {"piano": "Piano 1", "band": "AltoSax (TB) v2.3", "strings": "Oboe (Orch)"}[kind]
        for a, b, m in melody(rng, scale_of(root, 67, 84), bars * 4, beat, 0.3, 74):
            add(a, b, m, lead, 1.1)
        if kind == "band":
            for step in range(bars * 8):
                at = 0.3 + step * beat / 2
                drums.append((at, "High Hat Closed", 0.05))
                if step % 8 in (0, 5):
                    drums.append((at, "Bass Drum New", 0.25))
                if step % 8 in (2, 6):
                    drums.append((at, "Snare 1", 0.2))
    notes.sort(key=lambda n: (n.start, n.midi))
    mix = render(sf, notes, seconds, seed=seed, drums=drums)
    return mix, notes


PIECES = {f"{kind}{seed}": (kind, seed)
          for kind in ("solo", "piano", "band", "strings") for seed in range(3)}
