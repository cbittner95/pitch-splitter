"""What the window says about things."""

from ..sections import Section, clock, span
from ..takes import Take

# What the Info box says when there's nothing else to say
TIPS = ("Click a note to hear it. Double-click it to add it or leave it out. Click the waveform "
        "to play from there, or drag over it to ignore a part. The mouse wheel zooms, and "
        "dragging below the waveform moves the picture.")

SLOW_SOUND = "Sounds start and stop faster with sounddevice: pip install sounddevice."


def format_number(value: float | None) -> str:
    """Shortest text that reads back as exactly `value` (blank for None)."""
    if value is None:
        return ""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def count_of(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def describe_take(take: Take, sr: int, separator: str = "  ·  ") -> str:
    """What there is to say about a take."""
    parts = [f"{take.note_name} at {clock(take.start_frame / sr)}, "
             f"{(take.end_frame - take.start_frame) / sr:.2f} s long",
             f"confidence {take.confidence:.2f}" + (
                 "" if take.overlap_ratio is None else f", {take.overlap_ratio:.0%} overlapped")]
    if take.shift:
        parts = [f"{take.note_name}, filled in with {take.filled_from} from "
                 f"{clock(take.start_frame / sr)}, {parts[0].split(', ')[-1]}",
                 f"moved {'up' if take.shift > 0 else 'down'} by "
                 + count_of(abs(take.shift), "semitone")]
    elif take.left_out:
        parts.append(f"No slice: {take.why}")
    elif take.takes_at_pitch > 1:
        parts.append(f"ranked {take.take_rank} of {take.takes_at_pitch} takes of {take.note_name}")
    else:
        parts.append(f"the only take of {take.note_name}")
    if take.why and not take.left_out:
        parts[-1] += f", {take.why}"
    return separator.join(parts)


def describe_section(section: Section, known: bool) -> str:
    """What there is to say about a part of the recording: one of its ignored sections, or
    not yet."""
    about = f"{span(section.start, section.end)}, {section.end - section.start:.2f} s long"
    if not known:
        return f"Marked: {about}.  Drag its edges to change it, then choose what to do with it."
    return (f"{'Ignored' if section.on else 'Switched off'}: {about}.  Drag its edges to "
            "change it.")


def describe_processing(info: dict) -> str:
    """What processing did to a slice."""
    parts = []
    if "gain_db" in info:
        parts.append(f"{info['gain_db']:+.1f} dB of gain")
    if "comp_max_gr_db" in info:
        parts.append(f"compressed by up to {info['comp_max_gr_db']:.1f} dB")
    if "pitch_shift_cents" in info:
        shift, offset = info["pitch_shift_cents"], info["pitch_offset_cents"]
        parts.append(f"pitch moved by {shift:+.0f} cents" if shift
                     else "pitch left alone" if offset is None else "pitch already in tune")
    if info.get("peak_limit_db"):
        parts.append(f"{info['peak_limit_db']:.1f} dB for the peak ceiling")
    if info.get("gated_ms"):
        parts.append(f"{info['gated_ms']} ms silenced by the gate")
    return "Processing: " + ", ".join(parts) if parts else "Without processing"
