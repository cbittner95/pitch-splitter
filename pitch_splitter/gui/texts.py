"""What the window says about things."""

from ..takes import Take

# What the Info box says when there's nothing else to say
TIPS = ("Click a note to hear it. Double-click it to add it or leave it out. Click the waveform "
        "to hear the recording from there. The mouse wheel zooms, and dragging moves the "
        "picture.")
# ... and about each setting
HELP = {
    "min_confidence": "Leaves out notes that basic-pitch is less sure of. To get notes below "
                      "0.3, lower the frame threshold too.",
    "onset_threshold": "How sure basic-pitch must be that a note starts. Lower splits notes "
                       "more: try it when repeated notes come out as one. Higher merges them.",
    "frame_threshold": "How sure basic-pitch must be that a note is sounding. Lower finds more "
                       "and longer notes, but well below 0.2 mostly noise.",
    "min_duration_s": "Leaves out shorter notes. Those under about 35 ms are never found.",
    "audible_only": "Leaves out what you wouldn't hear as a note of its own, such as "
                    "overtones, and joins notes that basic-pitch split. If real notes are "
                    "missing, turn this off.",
    "one_per_chord": "Makes one slice of each chord, named after the note that is heard most "
                     "strongly, instead of one for each of its notes.",
    "min_note": "Leaves out lower notes. Type a name such as C1 or F#4, or a MIDI number.",
    "max_note": "Leaves out higher notes. Type a name such as C1 or F#4, or a MIDI number.",
    "max_overlap": "Leaves out notes when others sound during more than this part of them. "
                   "At 0, only notes that sound alone are left.",
    "merge_gap_ms": "Makes one note of two at the same pitch, if the gap between them is no "
                    "longer than this.",
    "takes_per_pitch": "How many slices to keep of each note, best first. Several become round "
                       "robins or velocity layers: see Export. 0 keeps all of them.",
    "rank_by": "What makes a take better than others. The score weighs up confidence, how "
               "much it sounds alone (isolation), loudness (RMS), length and peak.",
    "snap_edges": "Starts each slice where you begin to hear it, and ends it before the next "
                  "note's attack. basic-pitch's own times are often 10 to 30 ms late.",
    "pre_roll_ms": "How much of the recording to keep before each note.",
    "tail_ms": "How much of the recording to keep after each note.",
    "fade_in_ms": "Prevents a click at the start. A long one softens the attack.",
    "fade_out_ms": "Prevents a click at the end.",
    "fade_curve": "Cosine starts and ends gently. Linear changes at the same rate throughout.",
    "gate_threshold_db": "Silences what stays below this level, and leaves out notes that never "
                         "reach it. It belongs between the noise and the quietest notes, so it "
                         "starts out 10 dB above the quietest parts of the recording.",
    "normalize_lufs": "Brings all slices to the same loudness.",
    "max_gain_db": "The most that a quiet slice gets turned up, because its noise comes up too.",
    "compress": "Turns the loudest moments of each slice down.",
    "comp_threshold_db": "Compression turns down what is louder than this.",
    "comp_ratio": "How much it does that: at 4, what is 4 dB over the threshold ends up "
                  "1 dB over it.",
    "comp_attack_ms": "How fast it responds. A slow attack lets the start of a note through.",
    "comp_release_ms": "How fast it lets go again.",
    "comp_makeup_db": "Gain after compression. Automatic makes a slice as loud as it was before.",
    "peak_ceiling_db": "Turns a processed slice down if its peak is higher than this.",
    "true_peak": "Also finds the peaks between samples, which a converter would play. Slower.",
    "pitch_correct": "Moves each slice to the nearest semitone with Rubber Band, and keeps its "
                     "timbre (formants).",
    "pitch_correct_stage": "After slicing, each slice is measured and corrected. Before slicing, "
                           "the whole recording is, by its overall tuning. That's too slow to "
                           "do here, so what you hear in this window isn't corrected then.",
    "pitch_tolerance_cents": "Leaves alone what is no further out of tune than this.",
    "skip_bend_cents": "Leaves notes alone whose pitch bends this much or more, such as slides.",
    "note_naming": "What the files and notes are called: Ableton calls MIDI note 60 C3, "
                   "and most others call it C4.",
    "zone_mode": "Spread also plays each slice on the keys around it, up to the next slice's. "
                 "Root plays it only on its own key.",
    "export_mode": "What a sampler does with several takes of a note: play them in turn "
                   "(round-robin), or by how hard you play, softest to loudest (velocity).",
    "ampeg_release_s": "How long a note takes to fade out in the .sfz instrument after you let "
                       "go of its key.",
    "write_metadata": "Where to write the details of every slice, as a table.",
    "write_sampler_map": "A list of the zones for other samplers and scripts.",
    "write_sfz": "An instrument for samplers such as sforzando.",
}


def format_number(value: float | None) -> str:
    """Shortest text that reads back as exactly `value` (blank for None)."""
    if value is None:
        return ""
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def clock(seconds: float, digits: int = 2) -> str:
    """Minutes and seconds, such as 1:02.50."""
    minutes, seconds = divmod(round(seconds, digits), 60)
    return f"{minutes:.0f}:{seconds:0{digits + 3 if digits else 2}.{digits}f}"


def count_of(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def describe_take(take: Take, sr: int, separator: str = "  ·  ") -> str:
    """What there is to say about a take."""
    parts = [f"{take.note_name} at {clock(take.start_frame / sr)}, "
             f"{(take.end_frame - take.start_frame) / sr:.2f} s long",
             f"confidence {take.confidence:.2f}" + (
                 "" if take.overlap_ratio is None else f", {take.overlap_ratio:.0%} overlapped")]
    if take.left_out:
        parts.append(f"No slice: {take.why}")
    elif take.takes_at_pitch > 1:
        parts.append(f"ranked {take.take_rank} of {take.takes_at_pitch} takes of {take.note_name}")
    else:
        parts.append(f"the only take of {take.note_name}")
    if take.why and not take.left_out:
        parts[-1] += f", {take.why}"
    return separator.join(parts)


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
