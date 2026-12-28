"""What a run writes besides the slices: an .sfz instrument, sampler_map.json and
metadata.csv."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .config import AMPEG_RELEASE_S, EXPORT_MODE, NOTE_NAMING, ZONE_EDGE_SEMITONES
from .notes import midi_to_note_name
from .takes import Take
from .version import SCHEMA_VERSION, __version__

# SFZ's seq_length goes up to 100, and there are 127 velocities to split into layers.
MAX_GROUP_TAKES = {"round-robin": 100, "velocity": 127}
CSV_COLUMNS = [
    "filename", "midi_note", "note_name", "start_time_s", "end_time_s", "duration_s",
    "confidence", "take_rank", "takes_at_pitch", "score", "rms_db", "peak_db",
    "lufs_before", "gain_db", "comp_max_gr_db", "comp_makeup_db", "pitch_offset_cents",
    "pitch_shift_cents", "peak_limit_db", "lufs_after", "overlap_ratio", "bend_range_cents",
    "filled_from", "fill_shift_semitones",
]


def unique_output_dir(parent: Path, stem: str) -> Path:
    """Return parent/<stem>_slices, or <stem>_slices_2, _3, ... if it already exists."""
    candidate = parent / f"{stem}_slices"
    n = 2
    while candidate.exists():
        candidate = parent / f"{stem}_slices_{n}"
        n += 1
    return candidate


def key_zones(roots: list[int], mode: str) -> dict[int, tuple[int, int]]:
    """Map each root note to a (lokey, hikey) range."""
    roots = sorted(set(roots))
    if mode == "root":
        return {r: (r, r) for r in roots}
    zones = {}
    for i, r in enumerate(roots):
        lo = (roots[i - 1] + r) // 2 + 1 if i > 0 else max(0, r - ZONE_EDGE_SEMITONES)
        hi = (r + roots[i + 1]) // 2 if i < len(roots) - 1 else min(127, r + ZONE_EDGE_SEMITONES)
        zones[r] = (lo, hi)
    return zones


def velocity_ranges(count: int) -> list[tuple[int, int]]:
    """Split MIDI velocity 1..127 into `count` contiguous, non-overlapping ranges."""
    if count <= 1:
        return [(1, 127)]
    ranges = []
    for i in range(count):
        lo = 1 + (i * 127) // count
        hi = ((i + 1) * 127) // count if i < count - 1 else 127
        ranges.append((lo, max(lo, hi)))
    return ranges


def group_by_pitch(takes: list[Take], export_mode: str) -> dict[int, list[Take]]:
    """Group takes by pitch (lowest first). Within a pitch they are ordered best
    take first for round robins, or softest to loudest for velocity layers.
    Only the best MAX_GROUP_TAKES of a pitch are used."""
    by_pitch: dict[int, list[Take]] = {}
    for t in sorted(takes, key=lambda t: (t.pitch, t.take_rank)):
        group = by_pitch.setdefault(t.pitch, [])
        if len(group) < MAX_GROUP_TAKES[export_mode]:
            group.append(t)
    if export_mode == "velocity":
        for group in by_pitch.values():
            group.sort(key=lambda t: (t.rms_db, t.start_frame))
    return by_pitch


@dataclass(frozen=True)
class InstrumentLayer:
    """One sample and the place it has in this key's export."""

    take: Take
    lovel: int
    hivel: int
    position: int


@dataclass(frozen=True)
class InstrumentZone:
    """One root note and the MIDI keys and layers that use it."""

    root_note: int
    lokey: int
    hikey: int
    layers: tuple[InstrumentLayer, ...]


@dataclass(frozen=True)
class InstrumentDescription:
    """The plain-Python answer for zones, round robins and velocity layers."""

    export_mode: str
    zones: tuple[InstrumentZone, ...]

    def slices_for(self, key: int, velocity: int = 127) -> list[Take]:
        """Return the takes that can play for a key and velocity, in play order."""
        for zone in self.zones:
            if not zone.lokey <= key <= zone.hikey:
                continue
            if self.export_mode == "round-robin":
                return [layer.take for layer in zone.layers]
            return [layer.take for layer in zone.layers
                    if layer.lovel <= velocity <= layer.hivel]
        return []


def describe_instrument(
    takes: list[Take],
    mode: str,
    export_mode: str = EXPORT_MODE,
) -> InstrumentDescription:
    """Work out once what zones and take positions an instrument has."""
    by_pitch = group_by_pitch(takes, export_mode)
    zones = key_zones(list(by_pitch), mode)
    instrument_zones = []
    for pitch, group in by_pitch.items():
        lo, hi = zones[pitch]
        vel_bounds = velocity_ranges(len(group))
        layers = tuple(
            InstrumentLayer(take=t, lovel=lovel, hivel=hivel, position=position)
            for position, (t, (lovel, hivel)) in enumerate(zip(group, vel_bounds), start=1)
        )
        instrument_zones.append(InstrumentZone(pitch, lo, hi, layers))
    return InstrumentDescription(export_mode, tuple(instrument_zones))


def write_sfz(
    path: Path,
    takes: list[Take],
    mode: str,
    export_mode: str = EXPORT_MODE,
    ampeg_release_s: float = AMPEG_RELEASE_S,
    instrument: InstrumentDescription | None = None,
) -> None:
    """Write a plain SFZ instrument: one <group> per root note, one opcode per
    line, CRLF line endings, and sample paths that are bare filenames, so they
    resolve from the .sfz file's own folder. No comments, <control> or
    default_path, for the widest player compatibility (sforzando, sfizz,
    SFZ Studio and other mobile players)."""
    instrument = instrument or describe_instrument(takes, mode, export_mode)
    lines = []
    for zone in instrument.zones:
        lines += ["<group>", f"lokey={zone.lokey}", f"hikey={zone.hikey}",
                  f"pitch_keycenter={zone.root_note}",
                  f"ampeg_release={ampeg_release_s:g}"]
        if instrument.export_mode == "round-robin" and len(zone.layers) > 1:
            lines.append(f"seq_length={len(zone.layers)}")
        for layer in zone.layers:
            lines += ["<region>", f"sample={layer.take.filename}"]
            if instrument.export_mode == "velocity":
                lines += [f"lovel={layer.lovel}", f"hivel={layer.hivel}"]
            elif len(zone.layers) > 1:
                lines.append(f"seq_position={layer.position}")
    path.write_bytes("".join(f"{line}\r\n" for line in lines).encode("ascii"))


def write_sampler_map(
    path: Path,
    takes: list[Take],
    sr: int,
    mode: str,
    source: str,
    export_mode: str = EXPORT_MODE,
    ampeg_release_s: float = AMPEG_RELEASE_S,
    naming: str = NOTE_NAMING,
    instrument: InstrumentDescription | None = None,
) -> None:
    """Write the same zones and round-robin or velocity groups as JSON."""
    instrument = instrument or describe_instrument(takes, mode, export_mode)
    zone_list = []
    for zone in instrument.zones:
        entries = []
        for layer in zone.layers:
            t = layer.take
            entry = {
                "sample": t.filename,
                "take_rank": t.take_rank,
                "score": round(t.score, 4),
                "confidence": round(t.confidence, 4),
                "overlap_ratio": round(t.overlap_ratio, 4),
            }
            if t.shift:
                entry["filled_from"] = t.filled_from
                entry["fill_shift_semitones"] = t.shift
            if instrument.export_mode == "velocity":
                entry["lovel"] = layer.lovel
                entry["hivel"] = layer.hivel
            else:
                entry["seq_position"] = layer.position
            entries.append(entry)
        prefix = "velocity_layer" if instrument.export_mode == "velocity" else "round_robin"
        zone_list.append({
            "root_note": zone.root_note,
            "root_name": midi_to_note_name(zone.root_note, naming),
            "lokey": zone.lokey,
            "hikey": zone.hikey,
            "export_mode": instrument.export_mode,
            f"{prefix}_count": len(zone.layers),
            "velocity_layers" if instrument.export_mode == "velocity" else "round_robin": entries,
        })
    label = "Ableton (MIDI 60 = C3)" if naming == "ableton" else "Standard (MIDI 60 = C4)"
    path.write_text(json.dumps({
        "version": __version__, "schema_version": SCHEMA_VERSION,
        "source": source, "sample_rate": sr, "zone_mode": mode,
        "export_mode": instrument.export_mode, "ampeg_release_s": ampeg_release_s,
        "note_naming": label, "zones": zone_list,
    }, indent=2) + "\n", encoding="utf-8")


def write_metadata_csv(path: Path, slices: list[dict]) -> None:
    """The first seven columns are the original ones; processing columns are
    left empty when that step was off."""
    fixed4 = {"start_time_s", "end_time_s", "duration_s", "confidence", "score", "overlap_ratio"}
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for row in slices:
            writer.writerow([
                f"{row[c]:.4f}" if c in fixed4 and row.get(c) is not None
                else ("" if row.get(c) is None else row[c])
                for c in CSV_COLUMNS
            ])
