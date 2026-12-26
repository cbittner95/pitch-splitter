"""What several of the test files use."""

import time

import numpy as np

from pitch_splitter import cli
from pitch_splitter.audio import peak_of, rms_of, to_db
from pitch_splitter.notes import midi_to_ableton_name
from pitch_splitter.settings import Settings
from pitch_splitter.takes import Take


def sine(freq_hz: float, sr: int = 44100, duration_s: float = 0.5,
         amp: float = 0.5, channels: int = 2) -> np.ndarray:
    t = np.arange(int(round(sr * duration_s)), dtype=np.float64) / sr
    wave = (amp * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)
    return np.repeat(wave[:, np.newaxis], channels, axis=1)


def make_take(pitch: int, start_frame: int, audio: np.ndarray,
              confidence: float = 0.8) -> Take:
    return Take(
        pitch=pitch,
        note_name=midi_to_ableton_name(pitch),
        confidence=confidence,
        start_frame=start_frame,
        end_frame=start_frame + audio.shape[0],
        audio=audio,
        rms_db=to_db(rms_of(audio)),
        peak_db=to_db(peak_of(audio)),
    )


def plucks(notes, sr: int = 44100, duration_s: float = 3.0, partials: int = 3) -> np.ndarray:
    """Quiet noise plus decaying tones, given as (start in seconds, frequency[, level])."""
    t = np.arange(int(sr * duration_s)) / sr
    mix = 1e-4 * np.random.default_rng(0).standard_normal(t.size)
    for start, freq, level in ((*note, 0.2)[:3] for note in notes):
        since = np.maximum(t - start, 0)
        mix += level * np.exp(-4 * since) * sum(
            np.sin(2 * np.pi * freq * k * since) / k for k in range(1, partials + 1))
    return mix.astype(np.float32)[:, np.newaxis]


def hz(pitch: float) -> float:
    return 440 * 2 ** ((pitch - 69) / 12)


def notes_of(*pitches):
    return [(i * 0.5, i * 0.5 + 0.5, pitch, 0.8, None) for i, pitch in enumerate(pitches)]


# Every field differs from its default, with values that %g or ms/s conversion would lose.
CUSTOM = Settings(
    onset_threshold=0.45, frame_threshold=0.123456, min_duration_s=0.1234567891,
    min_confidence=0.123456789, audible_only=False, one_per_chord=True,
    min_note=0, max_note=66, max_overlap=0.25,
    merge_gap_ms=0.0, snap_edges=True, pre_roll_ms=12345.678, tail_ms=0.0,
    fade_in_ms=1.5, fade_out_ms=33.0, fade_curve="linear", takes_per_pitch=3,
    rank_by="isolation", fill_missing=True, fill_range="octaves", fill_low=40, fill_high=90,
    fill_max_shift=5, gate_threshold_db=-55.5, normalize_lufs=-23.5, max_gain_db=None,
    compress=False, comp_threshold_db=-20.25, comp_ratio=4.0, comp_attack_ms=3.0,
    comp_release_ms=250.0, comp_makeup_db=-1.5, pitch_correct=False, pitch_tolerance_cents=7.0,
    skip_bend_cents=66.7, peak_ceiling_db=-0.3, true_peak=True, zone_mode="root",
    export_mode="velocity", ampeg_release_s=0.4, pitch_correct_stage="before",
    note_naming="standard", write_metadata=False, write_sampler_map=False, write_sfz=False,
)


def cli_settings(*argv, module=cli):
    parser = module.build_parser()
    return module.settings_from_args(parser.parse_args(["x.wav", *map(str, argv)]), parser)


def pump(gui, until):
    """Run the window's event loop until the condition holds."""
    deadline = time.monotonic() + 30
    while not until():
        assert time.monotonic() < deadline, "timed out"
        gui.root.update()
        time.sleep(0.005)


def settle(gui):
    """Wait until the window shows what a run would do now."""
    pump(gui, until=lambda: not (gui.typing or gui.refresh_due or gui.waiting_look
                                 or gui.threads.busy))
    gui.root.update()


def slices_of(gui):
    return [take.source for take in gui.plan.slices]


def rows_of(table):
    """The rows of a list: whether each is ticked, and its texts."""
    tree = table.tree
    return [(tree.item(row, "image")[0] == str(table.boxes[True]), *tree.item(row, "values"))
            for row in tree.get_children()]


def at(gui, source):
    """Where a note is in the picture."""
    left, upper, right, lower = next(
        box for take, box in zip(gui.map.drawn, gui.map.boxes) if take.source == source)
    return {"x": round((left + right) / 2), "y": round((upper + lower) / 2)}


def click(widget, x, y, times=1):
    for _ in range(times):
        widget.event_generate("<Button-1>", x=x, y=y)
        widget.event_generate("<ButtonRelease-1>", x=x, y=y)
