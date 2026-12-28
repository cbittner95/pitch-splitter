"""A whole run, from a recording to its slices: see process().

Pipeline: decode -> detect notes -> join split notes and leave out overtones ->
[leave out ignored sections] -> [strongest note of each chord] -> filter ->
estimate the key -> slice -> rank/select takes per pitch -> [copy takes to the
pitches that have none] -> [noise gate] -> normalize -> compress ->
[pitch-correct, and move copies to their pitch] -> peak ceiling -> fades ->
write WAVs, metadata.csv, <stem>.sfz and sampler_map.json.
"""

import contextlib
import math
import sys
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from . import detection, processing
from .audio import load_audio, peak_of, quietest_level, rms_of, to_db
from .config import OUTPUT_SUBTYPE
from .export import (
    MAX_GROUP_TAKES,
    describe_instrument,
    unique_output_dir,
    write_metadata_csv,
    write_sampler_map,
    write_sfz,
)
from .listening import (
    SNAP_TRIM_S,
    Listener,
    join_split_notes,
    leave_out_overtones,
    merge_close_same_pitch,
    strongest_of_chords,
)
from .notes import estimate_key, midi_to_note_name
from .sections import Range, clock, room_around, span, union
from .settings import Settings
from .takes import (
    Take,
    bend_range_cents_of,
    compute_overlap_ratios,
    fill_missing,
    rank_and_select,
)
from .version import SCHEMA_VERSION, __version__


class Cancelled(Exception):
    """Raised by a progress callback to stop the run."""


@dataclass
class Choice:
    """Which detected notes get a slice: see choose_notes(). A note here is a tuple of
    (start, end, pitch, confidence, overlap, bend, source)."""
    notes: list[tuple]
    left_out: list[tuple[tuple, str, str]]  # (note, the setting that leaves it out, why)
    picked: set[tuple[int, float]]          # sources that get a slice whatever the settings say
    attacks: dict[float, float]             # detected start -> attack, when snapping to those
    keys: list[str]                         # the two musical keys that fit the notes best
    key_is_clear: bool
    ignored: list[Range] = field(default_factory=list)  # which parts give no slices


PICK_SLACK_S = 0.05  # how far other detector settings may move a note that was picked by hand


def source_of(event: tuple) -> tuple[int, float]:
    """What tells a detected note (start, end, pitch, ...) from all others."""
    return event[2], event[0]


def find_picks(picks: dict[tuple[int, float], bool],
               events: list[tuple]) -> dict[tuple[int, float], bool]:
    """The user's choices for these detected notes, by each note's own (pitch, start)."""
    found = {}
    for (pitch, start), wanted in picks.items():
        nearest = min((event[0] for event in events if event[2] == pitch),
                      key=lambda other: abs(other - start), default=math.inf)
        if abs(nearest - start) <= PICK_SLACK_S:
            found[pitch, nearest] = wanted
    return found


def choose_notes(note_events: list, listener: Listener, s: Settings, log=print, warn=print,
                 picks: dict[tuple[int, float], bool] | None = None, ignored=()) -> Choice:
    """Decide which detected notes get a slice, as far as that can be told before they're
    cut out and compared (see cut_takes).

    `picks` holds the user's own choices, by a note's (pitch, start): True gives it a
    slice whatever the settings say, and False leaves it out. `ignored` holds the parts of
    the recording that give no slices, as (start, end). Notes that start in them are left
    out, even picked ones, and notes that reach into them end there."""
    events: list[tuple[float, float, int, float, float | None]] = []
    onsets: dict[tuple[int, float], float] = {}
    out_of_range = 0
    for start, end, pitch, amp, *extra in note_events:
        pitch_int = int(pitch)
        if not 0 <= pitch_int <= 127:
            out_of_range += 1
            continue
        bends, onset = (*extra, None, None)[:2]
        events.append((
            float(start), float(end), pitch_int, float(amp), bend_range_cents_of(bends),
        ))
        if onset is not None:
            onsets[pitch_int, float(start)] = onset
    if out_of_range:
        warn(f"Skipped {out_of_range} detected note(s) outside MIDI range 0-127.")

    if s.merge_gap_ms is not None:
        before_merge = len(events)
        events = merge_close_same_pitch(events, s.merge_gap_ms)
        if len(events) < before_merge:
            log(f"Merged notes:  {before_merge - len(events)} same-pitch duplicate(s) "
                f"(gap <= {s.merge_gap_ms} ms)")
    listener.onset_threshold, listener.onsets = s.onset_threshold, onsets
    if s.audible_only or s.snap_edges:
        before_merge = len(events)
        events = join_split_notes(events, listener)
        if len(events) < before_merge:
            log(f"Joined notes:  {before_merge - len(events)} continued without a new attack")

    found = events
    reasons: dict[tuple[int, float], tuple[str, str]] = {}  # source -> (setting, why)
    confident = [event for event in events if event[3] >= s.min_confidence]
    if s.audible_only:
        events = leave_out_overtones(confident, listener, s.min_confidence)
        if len(events) < len(confident):
            log(f"Left out:      {len(confident) - len(events)} that a listener would hardly "
                "hear as notes, such as overtones")
        reasons.update((source_of(event), (
            "audible_only", "hardly heard as a note of its own, such as an overtone"))
            for event in set(confident) - set(events))
        confident = events
    reasons.update((source_of(event), ("min_confidence", f"confidence {event[3]:.2f} is below "
                                   f"Min confidence ({s.min_confidence:g})"))
                   for event in found if event[3] < s.min_confidence)

    overlaps = {source_of(event): overlap
                for event, overlap in zip(events, compute_overlap_ratios(events))}

    def note_from(event: tuple) -> tuple:
        return (*event[:4], overlaps.get(source_of(event)), event[4], source_of(event))

    # Up to here, notes in ignored sections count too: they may still sound after them.
    starts = {event[0] for event in confident}
    ignored = union(ignored)
    if ignored:
        rooms = {source_of(event): room_around(ignored, event[0]) for event in found}
        for event in found:
            source = source_of(event)
            if rooms[source] is None:
                start, end = ignored[bisect_right(ignored, (event[0], math.inf)) - 1]
                reasons[source] = "ignored", f"starts in an ignored section ({span(start, end)})"
            elif event[1] > rooms[source][1] and source in overlaps:
                others = [other for other in events if source_of(other) != source]
                overlaps[source] = compute_overlap_ratios(
                    [*others, (event[0], rooms[source][1], *event[2:])])[-1]

        def in_its_room(events: list[tuple]) -> list[tuple]:
            return [(start, min(end, rooms[pitch, start][1]), pitch, *rest)
                    for start, end, pitch, *rest in events if rooms[pitch, start]]

        ignored_notes = [event for event in found if rooms[source_of(event)] is None]
        confident, usable = in_its_room(confident), in_its_room(found)
        found = [*ignored_notes, *usable]
        log(f"Ignored:       {', '.join(span(*part) for part in ignored)}; "
            f"{len(ignored_notes)} note(s) start there")
    else:
        usable = found

    picked = find_picks(picks or {}, usable)
    unwanted = {source for source, wanted in picked.items() if not wanted}
    reasons.update(dict.fromkeys(unwanted, ("picks", "left out by you")))
    notes = [note_from(event) for event in confident if source_of(event) not in unwanted]
    if s.one_per_chord:
        strongest = strongest_of_chords(notes, listener)
        log(f"Chords:        {len(notes) - len(strongest)} note(s) left out, as each chord gets "
            "one slice, for its strongest note")
        reasons.update(dict.fromkeys(
            {note[-1] for note in notes} - {note[-1] for note in strongest},
            ("one_per_chord", "another note of its chord is stronger")))
        notes = strongest

    def flaw(note: tuple) -> tuple[str, str] | None:
        """The first of the other filters that a note doesn't pass, and why."""
        start, end, pitch, _amp, overlap, *_rest = note
        if (end - start) < s.min_duration_s:
            return "min_duration_s", f"shorter than Min duration ({s.min_duration_s * 1000:g} ms)"
        if s.min_note is not None and pitch < s.min_note:
            return "min_note", f"below Min note ({midi_to_note_name(s.min_note, s.note_naming)})"
        if s.max_note is not None and pitch > s.max_note:
            return "max_note", f"above Max note ({midi_to_note_name(s.max_note, s.note_naming)})"
        if s.max_overlap is not None and overlap > s.max_overlap:
            return "max_overlap", (f"other notes overlap {overlap:.0%} of it, and Max overlap "
                                   f"is {s.max_overlap:g}")
        return None

    candidates = []
    for note in notes:
        if reason := flaw(note):
            reasons[note[-1]] = reason
        else:
            candidates.append(note)

    if picked:
        chosen = {note[-1] for note in candidates}
        for event in usable:
            source = source_of(event)
            if picked.get(source) and source not in chosen:
                others = [other for other in events if source_of(other) != source]
                overlaps[source] = compute_overlap_ratios([*others, event])[-1]
                candidates.append(note_from(event))
                reasons.pop(source, None)
        log(f"Your choices:  {len(picked) - len(unwanted)} note(s) added, "
            f"{len(unwanted)} left out")
    log(f"Notes kept:    {len(candidates)} "
        f"(min duration {s.min_duration_s}s, min confidence {s.min_confidence})")

    counts = Counter(c[2] for c in candidates)
    if counts:
        log("Pitches:       " + ", ".join(
            midi_to_note_name(p, s.note_naming) + (f" x{n}" if n > 1 else "")
            for p, n in sorted(counts.items())))

    keys, key_is_clear = estimate_key(confident)
    if keys:
        log("Key:           " + (f"{keys[0]} (estimate)" if key_is_clear
                                 else f"unclear, perhaps {keys[0]} or {keys[1]}"))

    starts |= {note[0] for note in candidates}
    return Choice(
        notes=candidates,
        left_out=[(note_from(event), *reasons[source_of(event)])
                  for event in found if source_of(event) in reasons],
        picked=set(picked) - unwanted,
        attacks=listener.attacks_near(sorted(starts)) if s.snap_edges else {},
        keys=keys, key_is_clear=key_is_clear, ignored=ignored,
    )


def cut_takes(choice: Choice, audio: np.ndarray, sr: int, s: Settings,
              log=print, warn=None) -> tuple[list[Take], list[Take]]:
    """Cut the chosen notes out of the recording, keep the best takes of each pitch, and fill
    in pitches that have none if the settings say so.

    Returns the takes that get a slice, in the order and with the names of their files,
    and a take for every other note, which says why that is left out."""
    pre = int(round(s.pre_roll_ms / 1000.0 * sr))
    tail = int(round(s.tail_ms / 1000.0 * sr))
    attacks = sorted(choice.attacks.values())

    def cut(note: tuple, left_out: str = "", why: str = "") -> Take:
        # NOTE: this slices the ORIGINAL mixed waveform. basic-pitch tells us
        # *when* each note sounds, but it does not separate sources, so any
        # other notes overlapping this time window (chords, bass, drums, reverb
        # tails, ...) will still be audible in the slice.
        start_s, end_s, pitch, conf, overlap, bend_cents, source = note
        end_frame = min(audio.shape[0], int(round(end_s * sr)) + tail)
        # Padding and attacks don't reach into ignored sections.
        first, last = room_around(choice.ignored, start_s) or (0.0, math.inf)
        if start_s in choice.attacks and choice.attacks[start_s] < last:
            start_s = choice.attacks[start_s]
            # End just before the attack of a note that starts as this one ends, but
            # keep the minimum duration and at least half of the note.
            earliest = max(start_s + s.min_duration_s, (start_s + end_s) / 2, end_s - SNAP_TRIM_S)
            following = bisect_left(attacks, earliest)
            if following < len(attacks):
                end_frame = min(end_frame, int(round((attacks[following] - 0.004) * sr)))
        start_frame = max(round(first * sr), int(round(start_s * sr)) - pre)
        if last < math.inf:
            end_frame = min(end_frame, round(last * sr))
        return Take(
            pitch, midi_to_note_name(pitch, s.note_naming), conf, start_frame, end_frame,
            audio[start_frame:end_frame], overlap_ratio=overlap, bend_range_cents=bend_cents,
            source=source, left_out=left_out, why=why,
        )

    takes, others = [], []
    for note, left_out, why in (*((note, "", "") for note in choice.notes), *choice.left_out):
        take = cut(note, left_out, why)
        if take.end_frame <= take.start_frame:
            continue
        if left_out:
            others.append(take)
            continue
        take.peak_db = to_db(peak_of(take.audio))
        if s.gate_threshold_db is not None and take.peak_db < s.gate_threshold_db:
            take.left_out = "gate_threshold_db"  # the gate would silence all of it
            take.why = f"never gets as loud as the noise gate ({s.gate_threshold_db:g} dBFS)"
            others.append(take)
            continue
        take.rms_db = to_db(rms_of(take.audio))
        takes.append(take)
    if s.gate_threshold_db is not None:
        too_quiet = sum(take.left_out == "gate_threshold_db" for take in others)
        log(f"Noise gate:    {s.gate_threshold_db:g} dBFS (the recording's quietest parts reach "
            f"about {quietest_level(audio, sr):.0f}); {too_quiet} note(s) dropped as too quiet")

    kept = rank_and_select(takes, s.rank_by, s.takes_per_pitch, sr=sr, always=choice.picked)
    if s.takes_per_pitch > 0:
        log(f"Takes kept:    {len(kept)} (best {s.takes_per_pitch} per pitch, "
            f"ranked by {s.rank_by})")
    copies, too_far = fill_missing(kept, s) if s.fill_missing else ([], [])
    if copies:
        log(f"Filled in:     {len(copies)} missing note(s), {copies[0].note_name} to "
            f"{copies[-1].note_name}, moved by up to {max(abs(t.shift) for t in copies)} "
            "semitone(s)")
    if too_far:
        (warn or log)(f"{len(too_far)} missing note(s) not filled in, as no slice is within "
                      f"{s.fill_max_shift} semitone(s): " + ", ".join(
                          midi_to_note_name(pitch, s.note_naming) for pitch in too_far))
    # Sort by pitch, then by time, so slice indices follow the browser order.
    kept = sorted([*kept, *copies], key=lambda t: (t.pitch, t.start_frame))
    for idx, t in enumerate(kept, start=1):
        t.filename = f"{t.pitch:03d}_{t.note_name}_{idx:03d}.wav"
        if t.source in choice.picked and not t.shift:
            t.why = "added by you"
    for t in takes:
        if not t.filename:
            t.left_out = "takes_per_pitch"
            t.why = (f"ranked {t.take_rank} of {t.takes_at_pitch} takes of {t.note_name}, and "
                     f"Takes per pitch keeps {s.takes_per_pitch}")
            others.append(t)
    return kept, others


def _slice_entry(t: Take, sr: int) -> dict:
    slice_start, slice_end = t.start_frame / sr, t.end_frame / sr
    return {
        "filename": t.filename,
        "midi_note": t.pitch,
        "note_name": t.note_name,
        "start_time_s": round(slice_start, 4),
        "end_time_s": round(slice_end, 4),
        "duration_s": round(slice_end - slice_start, 4),
        "confidence": round(t.confidence, 4),
        "take_rank": t.take_rank,
        "takes_at_pitch": t.takes_at_pitch,
        "score": round(t.score, 4),
        "rms_db": round(t.rms_db, 2) if math.isfinite(t.rms_db) else None,
        "peak_db": round(t.peak_db, 2) if math.isfinite(t.peak_db) else None,
        **t.processing,
        "overlap_ratio": round(t.overlap_ratio, 4),
        "bend_range_cents": (
            round(t.bend_range_cents, 1) if t.bend_range_cents is not None else None
        ),
        "filled_from": t.filled_from or None,
        "fill_shift_semitones": t.shift or None,
    }


def process(input_path: Path, parent_dir: Path, settings: Settings | None = None,
            log=print, progress=None,
            picks: dict[tuple[int, float], bool] | None = None, ignored=()) -> dict:
    """Detect notes in input_path and write slices to a new folder in parent_dir.

    `log` receives every progress message (the GUI passes a thread-safe one).
    `progress` is called often with the fraction done so far. It may raise an
    exception (such as Cancelled) to stop the run, which then leaves no output.
    `picks` adds or leaves out single notes, and `ignored` leaves out parts of the
    recording: see choose_notes().
    Returns a summary dict (output folder, counts, settings, and one entry per slice).
    """
    s = settings or Settings()
    warnings: list[str] = []

    def stage(start: float, end: float):
        """Progress callback for a stage that takes the run from `start` to `end`."""
        return lambda fraction: progress and progress(start + (end - start) * fraction)

    def warn(msg: str) -> None:
        warnings.append(msg)
        if log is print:
            print(f"Warning: {msg}", file=sys.stderr)
        else:
            log(f"Warning: {msg}")

    log(f"Input file:    {input_path}")

    with tempfile.TemporaryDirectory() as td:
        audio, sr, analysis_path, decoder = load_audio(input_path, Path(td), log)
        total_frames, channels = audio.shape
        log(f"Audio:         {sr} Hz, {channels} channel(s), "
            f"{total_frames / sr:.2f} s (decoded with {decoder})")

        log("Running basic-pitch note detection (this can take a moment)...")
        note_events = detection.detect_notes(
            analysis_path, s, stage(0.0, 1.0 if s.dry_run else 0.4))
    log(f"Notes detected: {len(note_events)}")

    duration = total_frames / sr
    for start, end in ignored:
        if start >= duration and end < math.inf:
            warn(f"Nothing to ignore from {span(start, end)}: the recording ends at "
                 f"{clock(duration)}.")
    ignored = union((start, min(end, duration)) for start, end in ignored)
    choice = choose_notes(note_events, Listener(audio, sr), s, log, warn, picks, ignored)
    slicing = stage(0.4, 1.0)
    takes, others = cut_takes(choice, audio, sr, s, log, warn)
    if not takes:
        msg = (
            "No notes passed the filters."
            if s.dry_run
            else "No notes passed the filters; no slices were written."
        )
        warn(msg)

    slices: list[dict] = []
    summary = {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "dry_run": s.dry_run,
        "input_file": str(input_path),
        "decoder": decoder,
        "output_dir": None,
        "metadata_csv": None,
        "sfz": None,
        "sampler_map": None,
        "sample_rate": sr,
        "channels": channels,
        "notes_detected": len(note_events),
        "notes_passed_filters": len(choice.notes) - sum(
            take.left_out == "gate_threshold_db" for take in others),
        "notes_kept": sum(not take.shift for take in takes),
        "notes_filled": sum(take.shift != 0 for take in takes),
        "estimated_key": choice.keys[0] if choice.key_is_clear else None,
        "ignored_sections": [[round(start, 4), round(end, 4)] for start, end in ignored],
        "settings": asdict(s),
        "warnings": warnings,
        "slices": slices,
    }
    if s.dry_run:
        for idx, t in enumerate(takes, start=1):
            slices.append(_slice_entry(t, sr))
            minutes, seconds = divmod(round(t.start_frame / sr, 2), 60)
            log(f"  [{idx:3d}/{len(takes)}] {t.filename:<16} {minutes:3.0f}:{seconds:05.2f} "
                f"{(t.end_frame - t.start_frame) / sr:6.2f} s  conf {t.confidence:.2f}  "
                f"overlap {t.overlap_ratio:4.0%}  " + (
                    f"filled in from {t.filled_from} ({t.shift:+d})" if t.shift
                    else f"take {t.take_rank}/{t.takes_at_pitch}"))
        log(f"Dry run:       would write {len(slices)} slice(s) (no files created)")
        return summary

    parent_dir.mkdir(parents=True, exist_ok=True)
    out_dir = unique_output_dir(parent_dir, input_path.stem)
    out_dir.mkdir()

    csv_path = out_dir / "metadata.csv" if s.write_metadata else None
    sfz_path = out_dir / f"{input_path.stem}.sfz" if s.write_sfz else None
    map_path = out_dir / "sampler_map.json" if s.write_sampler_map else None
    written = [path for path in (csv_path, sfz_path, map_path) if path]
    try:
        for idx, t in enumerate(takes, start=1):
            slicing((idx - 1) / len(takes))
            segment = processing.process_take(t, sr, s, log)
            if channels == 1:
                segment = segment[:, 0]  # write mono files as mono
            written.append(out_dir / t.filename)
            sf.write(str(written[-1]), segment, sr, subtype=OUTPUT_SUBTYPE)
            slices.append(_slice_entry(t, sr))
            log(f"  [{idx:3d}/{len(takes)}] {t.filename}")

        if csv_path:
            write_metadata_csv(csv_path, slices)
        if sfz_path or map_path:
            instrument = describe_instrument(takes, s.zone_mode, s.export_mode)
        instrument_writers = [
            (sfz_path, lambda path: write_sfz(
                path, takes, s.zone_mode, s.export_mode, s.ampeg_release_s, instrument)),
            (map_path, lambda path: write_sampler_map(
                path, takes, sr, s.zone_mode, input_path.name, s.export_mode,
                s.ampeg_release_s, s.note_naming, instrument)),
        ]
        for path, writer in instrument_writers:
            if path:
                writer(path)
    except BaseException:  # including Ctrl-C
        # Don't leave a partial folder that looks like a finished one. Remove only
        # what this run wrote; rmdir keeps the folder if anything else is in it.
        for path in written:
            with contextlib.suppress(OSError):
                path.unlink()
        with contextlib.suppress(OSError):
            out_dir.rmdir()
        raise

    limit = MAX_GROUP_TAKES[s.export_mode]
    crowded = [f"{midi_to_note_name(p, s.note_naming)} ({n})"
               for p, n in Counter(t.pitch for t in takes).items() if n > limit]
    if crowded and (sfz_path or map_path):
        warn(f"More takes of {', '.join(crowded)} than a sampler can map; the instrument uses "
             f"the best {limit} of each. Every WAV was still written.")

    log(f"Output folder: {out_dir}")
    summary["output_dir"] = str(out_dir)
    for key, path in (("metadata_csv", csv_path), ("sfz", sfz_path), ("sampler_map", map_path)):
        summary[key] = str(path) if path else None
    return summary
