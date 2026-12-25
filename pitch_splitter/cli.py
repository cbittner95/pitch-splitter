"""The command line."""

import argparse
import contextlib
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from . import pipeline
from .audio import expand_input
from .config import (
    AMPEG_RELEASE_S,
    AUDIBLE_ONLY,
    COMP_ATTACK_MS,
    COMP_RATIO,
    COMP_RELEASE_MS,
    COMP_THRESHOLD_DB,
    COMPRESS,
    EXPORT_MODE,
    FADE_CURVE,
    FADE_IN_MS,
    FADE_MS,
    FADE_OUT_MS,
    FRAME_THRESHOLD,
    GATE_THRESHOLD_DB,
    MAX_GAIN_DB,
    MIN_CONFIDENCE,
    MIN_NOTE_DURATION_S,
    NORMALIZE_LUFS,
    NOTE_NAMING,
    ONE_PER_CHORD,
    ONSET_THRESHOLD,
    PEAK_CEILING_DB,
    PITCH_CORRECT,
    PITCH_CORRECT_STAGE,
    PITCH_TOLERANCE_CENTS,
    PRE_ROLL_MS,
    RANK_BY,
    SNAP_EDGES,
    TAIL_MS,
    TAKES_PER_PITCH,
    TRUE_PEAK,
    WRITE_METADATA,
    WRITE_SAMPLER_MAP,
    WRITE_SFZ,
    ZONE_MODE,
)
from .notes import parse_note_name
from .settings import (
    EXPORT_MODES,
    FADE_CURVES,
    RANK_METRICS,
    RAW_SETTINGS,
    Settings,
    ToolMissing,
    check_setting,
    check_settings,
    drop_unavailable_steps,
    flag_label,
    read_preset,
)
from .version import SCHEMA_VERSION, __version__


class JsonAwareArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits {"error": "..."} on stdout when --json is active."""

    def __init__(self, *args, json_mode: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.json_mode = json_mode

    def error(self, message: str):
        if self.json_mode:
            print(f"error: {message}", file=sys.stderr)
            print(json.dumps({"error": message}))
            sys.exit(2)
        super().error(message)


def build_parser(json_mode: bool = False) -> argparse.ArgumentParser:
    parser = JsonAwareArgumentParser(
        json_mode=json_mode,
        description=(
            "Detect notes with basic-pitch and slice audio files into one "
            "24-bit WAV per note, named for Ableton (060_C3_001.wav), plus "
            "metadata.csv, an SFZ instrument and sampler_map.json. "
            "With no INPUT, opens the GUI instead."
        ),
        epilog=(
            "examples:\n"
            "  python pitch_splitter.py song.wav -o ./out\n"
            "  python pitch_splitter.py song.mp3 -o ./out --min-confidence 0.2 --tail-ms 30\n"
            "  python pitch_splitter.py keys.m4a -o ./out --takes-per-pitch 3 --no-pitch-correct\n"
            "  python pitch_splitter.py song.wav -o ./out --raw   # every take, no processing\n"
            "  python pitch_splitter.py song.wav -o ./out --raw --best-only --pitch-correct \\\n"
            "      --pitch-correct-stage before\n"
            "  python pitch_splitter.py ./recordings -o ./out --preset my-preset.json\n"
            "  python pitch_splitter.py song.wav -o ./out --json > result.json\n"
            "\n"
            "exit codes: 0 success, 1 processing error, 2 bad arguments or missing tool, "
            "130 interrupted.\n"
            "With --json, progress goes to stderr and stdout holds only one JSON\n"
            "object: output_dir, sfz, sampler_map, notes_detected, notes_kept,\n"
            "settings, warnings, slices[]. On failure it is {\"error\": \"...\"}.\n"
            "For a folder or several files it is succeeded, failed, settings, warnings\n"
            "and results[], with one such object per file."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", nargs="*", type=Path,
        help="audio file(s) to split (WAV, AIFF, FLAC; MP3, OGG, M4A and more via "
             "ffmpeg), or folders of them. Omit to open the GUI.",
    )
    parser.add_argument(
        "--gui", action="store_true",
        help="open the GUI (an INPUT or --preset given here is pre-filled; set other "
             "options in the window)",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=None,
        help="parent folder for the new <input_stem>_slices folder "
             "(created if missing; default: current directory)",
    )
    parser.add_argument(
        "--preset", type=Path, default=None, metavar="FILE",
        help="start from the settings in a preset saved by the GUI, or in a saved --json "
             "result; other flags override it",
    )

    # Each flag below is stored under the name of the Settings field it sets (except
    # --fade-ms, --best-only, --raw and --no-normalize) and is None unless given.
    g = parser.add_argument_group("detection and slicing")
    g.add_argument("--onset-threshold", type=float, default=None, metavar="0.05-0.95",
                   help="how sure the detector must be that a note starts; lower splits "
                        f"notes more, higher merges them (default: {ONSET_THRESHOLD})")
    g.add_argument("--frame-threshold", type=float, default=None, metavar="0.05-0.95",
                   help="how sure the detector must be that a note is sounding; lower finds "
                        f"more and longer notes (default: {FRAME_THRESHOLD})")
    g.add_argument("--min-duration", dest="min_duration_s", type=float, default=None,
                   metavar="SECONDS",
                   help=f"drop notes shorter than this (default: {MIN_NOTE_DURATION_S})")
    g.add_argument("--min-confidence", type=float, default=None, metavar="0-1",
                   help=f"drop notes below this amplitude/confidence (default: {MIN_CONFIDENCE}; "
                        "going lower also needs a lower --frame-threshold)")
    g.add_argument("--audible-only", action=argparse.BooleanOptionalAction, default=None,
                   help="keep only what a listener would hear as notes: leave out detections "
                        "that other notes' overtones explain, and rejoin notes that the "
                        f"detector split (default: {'on' if AUDIBLE_ONLY else 'off'}, "
                        "or off with --raw)")
    g.add_argument("--one-per-chord", action=argparse.BooleanOptionalAction, default=None,
                   help="make only one slice of each chord, for the note that is heard most "
                        "strongly, instead of one for each of its notes "
                        f"(default: {'on' if ONE_PER_CHORD else 'off'})")
    g.add_argument("--min-note", type=str, default=None, metavar="NOTE",
                   help="drop notes below this MIDI number or note name (e.g. 36 or C1; "
                        "octaves follow --note-naming)")
    g.add_argument("--max-note", type=str, default=None, metavar="NOTE",
                   help="drop notes above this MIDI number or note name (e.g. 96 or C6)")
    g.add_argument("--max-overlap", type=float, default=None, metavar="0-1",
                   help="drop notes overlapped by other notes more than this fraction (0-1)")
    g.add_argument("--merge-gap-ms", type=float, default=None, metavar="MS",
                   help="merge overlapping or close same-pitch detections within this gap (ms)")
    g.add_argument("--snap-edges", action=argparse.BooleanOptionalAction, default=None,
                   help="start each slice where its attack becomes audible, instead of where "
                        "the detector puts it (often 10-30 ms late), end it before the next "
                        "note's attack, and rejoin notes that the detector split (default: "
                        f"{'on' if SNAP_EDGES else 'off'})")
    g.add_argument("--pre-roll-ms", type=float, default=None, metavar="MS",
                   help=f"padding before each onset (default: {PRE_ROLL_MS})")
    g.add_argument("--tail-ms", type=float, default=None, metavar="MS",
                   help=f"padding after each note end (default: {TAIL_MS})")
    g.add_argument("--fade-ms", type=float, default=None, metavar="MS",
                   help=f"set both fade-in and fade-out length (default with --raw: {FADE_MS})")
    g.add_argument("--fade-in-ms", type=float, default=None, metavar="MS",
                   help=f"fade-in length to prevent clicks (default: {FADE_IN_MS}, "
                        f"or {FADE_MS} with --raw)")
    g.add_argument("--fade-out-ms", type=float, default=None, metavar="MS",
                   help=f"fade-out length to prevent clicks (default: {FADE_OUT_MS}, "
                        f"or {FADE_MS} with --raw)")
    g.add_argument("--fade-curve", choices=FADE_CURVES, default=None,
                   help=f"fade curve shape (default: {FADE_CURVE}, or linear with --raw)")

    g = parser.add_argument_group("take selection (per pitch, before processing)")
    g.add_argument("--takes-per-pitch", type=int, default=None, metavar="N",
                   help="keep only the N best takes of each pitch; extra kept takes "
                        f"become round robins or velocity layers; 0 = keep all "
                        f"(default: {TAKES_PER_PITCH}, or 0 with --raw)")
    g.add_argument("--best-only", action="store_true",
                   help="export only the single best take of each pitch (no round robins "
                        "or layers); same as --takes-per-pitch 1, and also applies with --raw")
    g.add_argument("--rank-by", choices=RANK_METRICS, default=None,
                   help="how takes are ranked; 'score' combines confidence, isolation, "
                        f"RMS, duration and peak (default: {RANK_BY})")

    g = parser.add_argument_group(
        "processing (on by default with conservative settings)")
    g.add_argument("--raw", action="store_true",
                   help="keep every detected note and take, and skip normalization, "
                        "compression and pitch correction (the original unprocessed "
                        "output); flags given alongside it still apply")
    g.add_argument("--gate-threshold-db", type=float, default=None, metavar="DB",
                   help="noise gate: silence what stays below this level (dBFS), and drop "
                        "notes that never reach it. Try 10 above the recording's noise, "
                        "which the log reports (default: "
                        f"{'off' if GATE_THRESHOLD_DB is None else GATE_THRESHOLD_DB})")
    g.add_argument("--normalize-lufs", type=float, default=None, metavar="LUFS",
                   help=f"loudness target for each slice (default: {NORMALIZE_LUFS}; "
                        "needs pyloudnorm)")
    g.add_argument("--max-gain-db", type=float, default=None, metavar="DB",
                   help=f"maximum positive loudness-normalization boost (default: {MAX_GAIN_DB}; "
                        "prevents very quiet bleed from amplifying noise)")
    g.add_argument("--no-normalize", action="store_true",
                   help="skip loudness normalization")
    g.add_argument("--compress", action=argparse.BooleanOptionalAction, default=None,
                   help=f"compress each slice after normalization (default: "
                        f"{'on' if COMPRESS else 'off'})")
    g.add_argument("--comp-threshold-db", type=float, default=None, metavar="DB",
                   help=f"compressor threshold (default: {COMP_THRESHOLD_DB})")
    g.add_argument("--comp-ratio", type=float, default=None, metavar="RATIO",
                   help=f"compressor ratio, >= 1 (default: {COMP_RATIO})")
    g.add_argument("--comp-attack-ms", type=float, default=None, metavar="MS",
                   help=f"compressor attack (default: {COMP_ATTACK_MS})")
    g.add_argument("--comp-release-ms", type=float, default=None, metavar="MS",
                   help=f"compressor release (default: {COMP_RELEASE_MS})")
    g.add_argument("--comp-makeup-db", type=float, default=None, metavar="DB",
                   help="gain added after compression (default: auto, which restores "
                        "each slice's loudness from before compression)")
    g.add_argument("--pitch-correct", action=argparse.BooleanOptionalAction, default=None,
                   help="snap each slice to the nearest semitone with Rubber Band, "
                        "preserving formants; needs librosa and the rubberband CLI (default: "
                        f"{'on' if PITCH_CORRECT else 'off'})")
    g.add_argument("--pitch-correct-stage", choices=("after", "before"), default=None,
                   help="after: correct each slice separately; before: measure the "
                        "whole recording's overall tuning and correct it once, then "
                        f"slice (default: {PITCH_CORRECT_STAGE})")
    g.add_argument("--pitch-tolerance-cents", type=float, default=None,
                   metavar="CENTS",
                   help=("skip correction when within this many cents "
                         f"(default: {PITCH_TOLERANCE_CENTS})"))
    g.add_argument("--skip-bend-cents", type=float, default=None, metavar="CENTS",
                   help="skip pitch correction when basic-pitch bend range >= this "
                        "(1/3-semitone resolution; default: off)")
    g.add_argument("--peak-ceiling-db", type=float, default=None, metavar="DB",
                   help="lower processed slices whose peak exceeds this dBFS "
                        f"(default: {PEAK_CEILING_DB}; only when processing is on)")
    g.add_argument("--true-peak", action=argparse.BooleanOptionalAction, default=None,
                   help="use 4x-oversampled inter-sample peak for --peak-ceiling-db "
                        f"(needs scipy; default: {'on' if TRUE_PEAK else 'off'})")

    g = parser.add_argument_group("naming and export")
    g.add_argument("--note-naming", choices=("ableton", "standard"), default=None,
                   help="ableton: MIDI 60 = C3; standard: MIDI 60 = C4 "
                        f"(default: {NOTE_NAMING})")
    g.add_argument("--zone-mode", choices=("spread", "root"), default=None,
                   help="spread: zones fill the keys between root notes; root: each "
                        f"zone is only its root key (default: {ZONE_MODE})")
    for flag, what, default in (("metadata", "metadata.csv", WRITE_METADATA),
                                ("sampler-map", "sampler_map.json", WRITE_SAMPLER_MAP),
                                ("sfz", "the .sfz instrument", WRITE_SFZ)):
        g.add_argument(f"--{flag}", dest=f"write_{flag.replace('-', '_')}", default=None,
                       action=argparse.BooleanOptionalAction,
                       help=f"write {what} (default: {'on' if default else 'off'})")
    g.add_argument("--export-mode", choices=EXPORT_MODES, default=None,
                   help="round-robin: multiple takes cycle; velocity: map takes "
                        f"softest-to-loudest across lovel/hivel (default: {EXPORT_MODE})")
    g.add_argument("--ampeg-release", dest="ampeg_release_s", type=float, default=None,
                   metavar="SECONDS",
                   help=f"SFZ ampeg_release time (default: {AMPEG_RELEASE_S})")

    parser.add_argument("--dry-run", action="store_true",
                        help="detect, filter, and rank notes without writing files or processing")
    parser.add_argument("--json", action="store_true",
                        help="print a JSON summary to stdout; progress goes to stderr")
    return parser


def settings_from_args(args: argparse.Namespace,
                       parser: argparse.ArgumentParser) -> tuple[Settings, list[str]]:
    """Build Settings from the flags; returns (settings, warnings).

    The defaults are overridden by --preset, then --raw, then every other flag."""
    if args.no_normalize and args.normalize_lufs is not None:
        parser.error("--no-normalize and --normalize-lufs can't be used together")
    if args.best_only and args.takes_per_pitch not in (None, 1):
        parser.error("--best-only can't be combined with --takes-per-pitch other than 1")

    warnings: list[str] = []
    try:
        values = asdict(Settings())
        if args.preset is not None:
            try:
                preset, warnings = read_preset(args.preset)
            except (OSError, ValueError) as exc:
                raise ValueError(f"couldn't load preset {args.preset}: {exc}") from None
            values = asdict(preset)
        if args.raw:
            values.update(RAW_SETTINGS)
        if args.fade_ms is not None:
            values["fade_in_ms"] = values["fade_out_ms"] = check_setting(
                "fade_in_ms", args.fade_ms, lambda _name: "--fade-ms")
        if args.no_normalize:
            values["normalize_lufs"] = None
        if args.best_only:
            values["takes_per_pitch"] = 1
        values.update({name: value for name, value in vars(args).items()
                       if name in values and value is not None})
        for name in ("min_note", "max_note"):
            if isinstance(values[name], str):
                values[name] = parse_note_name(values[name], values["note_naming"])
        settings = check_settings(values, flag_label)
    except ValueError as exc:
        parser.error(str(exc))

    if settings.normalize_lufs is None and args.max_gain_db is not None:
        warnings.append("--max-gain-db ignored because normalization is disabled")
    if not settings.compress and any(
        getattr(args, n) is not None
        for n in ("comp_threshold_db", "comp_ratio", "comp_attack_ms",
                  "comp_release_ms", "comp_makeup_db")
    ):
        warnings.append("compressor options ignored because compression is disabled")
    if not settings.pitch_correct and (
        args.pitch_tolerance_cents is not None
        or args.skip_bend_cents is not None
        or args.pitch_correct_stage is not None
    ):
        warnings.append("pitch-correction options ignored because pitch correction is disabled")
    if not settings.any_processing and (args.peak_ceiling_db is not None or args.true_peak):
        warnings.append("peak-ceiling options ignored because all processing is disabled")

    if not settings.dry_run:
        explicit = set()
        if args.normalize_lufs is not None:
            explicit.add("normalize")
        if args.pitch_correct:
            explicit.add("pitch_correct")
        if args.true_peak:
            explicit.add("true_peak")
        try:
            warnings.extend(drop_unavailable_steps(settings, explicit))
        except ToolMissing as exc:
            parser.error(str(exc))
    return settings, warnings


def run_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if isinstance(parser, JsonAwareArgumentParser):
        parser.json_mode = args.json
    files = []
    for path in args.input:
        try:
            found = expand_input(path)
        except FileNotFoundError:
            parser.error(f"input file not found: {path}")
        except OSError as exc:
            parser.error(f"can't read {path}: {exc}")
        if not found:
            parser.error(f"no audio files in {path}")
        files += found
    settings, warnings = settings_from_args(args, parser)
    output_parent = args.output_dir if args.output_dir is not None else Path.cwd()
    for w in warnings:
        print(f"Warning: {w}", file=sys.stderr)

    # The arguments decide, not how many files a folder holds, so that scripts
    # know which JSON to expect.
    if len(args.input) > 1 or args.input[0].is_dir():
        return run_batch(files, output_parent, settings, warnings, args.json)
    input_path = files[0]
    try:
        if args.json:
            # Keep stdout clean for the JSON (basic-pitch prints to stdout too).
            with contextlib.redirect_stdout(sys.stderr):
                summary = pipeline.process(input_path, output_parent, settings)
            summary["warnings"] = warnings + summary.get("warnings", [])
            print(json.dumps(summary, indent=2))
        else:
            pipeline.process(input_path, output_parent, settings)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        if args.json:
            print(json.dumps({"error": "Interrupted", "warnings": warnings}))
        return 130
    except Exception as exc:
        traceback.print_exc()
        if args.json:
            payload = {"error": f"{type(exc).__name__}: {exc}"}
            if warnings:
                payload["warnings"] = warnings
            print(json.dumps(payload))
        return 1
    return 0


def run_batch(files: list[Path], output_parent: Path, settings: Settings,
              warnings: list[str], as_json: bool) -> int:
    """Process several files with the same settings. One that fails doesn't stop
    the others. Returns the exit code."""
    results: list[dict] = []
    interrupted = False
    # Keep stdout clean for the JSON, as in run_cli().
    with contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext():
        for n, path in enumerate(files, start=1):
            print(f"\n=== [{n}/{len(files)}] {path.name} ===")
            try:
                results.append(pipeline.process(path, output_parent, settings))
            except KeyboardInterrupt:
                print("Interrupted.", file=sys.stderr)
                interrupted = True
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"ERROR processing {path.name}: {error}", file=sys.stderr)
                results.append({"input_file": str(path), "error": error})
        failed = sum("error" in r for r in results)
        print(f"\nDone: {len(results) - failed} of {len(files)} file(s) processed"
              + (f", {failed} failed" if failed else ""))
    if as_json:
        print(json.dumps({
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            **({"error": "Interrupted"} if interrupted else {}),
            "succeeded": len(results) - failed,
            "failed": failed,
            "settings": asdict(settings),
            "warnings": warnings,
            "results": results,
        }, indent=2))
    return 130 if interrupted else 1 if failed else 0


def main(argv=None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser(json_mode="--json" in raw_argv)
    # Intermixed parsing also accepts files after an option (a.wav -o out b.wav),
    # but it mishandles "--" before Python 3.12.
    parse = parser.parse_args if "--" in raw_argv else parser.parse_intermixed_args
    args = parse(raw_argv)
    if args.gui or not args.input:
        from .gui.window import run_gui

        return run_gui(args.input, args.preset)
    return run_cli(args, parser)
