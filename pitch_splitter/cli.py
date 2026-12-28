"""The command line."""

import argparse
import contextlib
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from . import config, pipeline
from .audio import expand_input
from .sections import all_but, parse_range, union
from .settings import (
    NOTE_LIMITS,
    OPTIONS,
    RAW_SETTINGS,
    Settings,
    ToolMissing,
    check_setting,
    check_settings,
    drop_unavailable_steps,
    flag_label,
    is_off,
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


def add_flags(group, *names: str) -> None:
    """Add the flags of these settings. Each is stored under the name of its setting, and is
    None unless given."""
    def as_text(value) -> str:
        return "on" if value is True else "off" if is_off(value) else str(value)

    for name in names:
        option = OPTIONS[name]
        if option.kind is bool:
            details = {"action": argparse.BooleanOptionalAction}
        elif option.choices:
            details = {"choices": tuple(option.choices)}
        else:
            details = {"metavar": option.metavar, "type": (
                str if name in NOTE_LIMITS else int if option.kind is int else float)}
        group.add_argument(flag_label(name), dest=name, default=None, help=option.help.format(
            default=as_text(option.default), raw=as_text(option.raw)), **details)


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
            "  python pitch_splitter.py song.wav -o ./out --keep-only 0:12-3:05\n"
            "  python pitch_splitter.py song.wav -o ./out --raw   # every take, no processing\n"
            "  python pitch_splitter.py song.wav -o ./out --raw --best-only --pitch-correct\n"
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

    # These are about one recording, so they aren't settings: see ignored_from_args().
    g = parser.add_argument_group("parts of the recording (which itself is never changed)")
    g.add_argument("--ignore", action="append", default=[], metavar="START-END",
                   help="make no slices from this part, such as 0:00-0:12.5, or 3:05- for all "
                        "from there on; can be repeated")
    g.add_argument("--keep-only", action="append", default=[], metavar="START-END",
                   help="ignore everything but this part; can be repeated to keep several")

    # The flags that aren't settings themselves are up to settings_from_args().
    g = parser.add_argument_group("detection and slicing")
    add_flags(g, "onset_threshold", "frame_threshold", "min_duration_s", "min_confidence",
              "audible_only", "one_per_chord", "min_note", "max_note", "max_overlap",
              "merge_gap_ms", "snap_edges", "pre_roll_ms", "tail_ms")
    g.add_argument("--fade-ms", type=float, default=None, metavar="MS",
                   help="set both fade-in and fade-out length "
                        f"(default with --raw: {config.FADE_MS})")
    add_flags(g, "fade_in_ms", "fade_out_ms", "fade_curve")

    g = parser.add_argument_group("take selection (per pitch, before processing)")
    add_flags(g, "takes_per_pitch")
    g.add_argument("--best-only", action="store_true",
                   help="export only the single best take of each pitch (no round robins "
                        "or layers); same as --takes-per-pitch 1, and also applies with --raw")
    add_flags(g, "rank_by")

    g = parser.add_argument_group("filling in missing notes")
    add_flags(g, "fill_missing", "fill_range", "fill_low", "fill_high", "fill_max_shift")

    g = parser.add_argument_group(
        "processing (on by default with conservative settings)")
    g.add_argument("--raw", action="store_true",
                   help="keep every detected note and take, and skip normalization, "
                        "compression, pitch correction and --snap-edges (slices just as they "
                        "were cut); flags given alongside it still apply")
    add_flags(g, "gate_threshold_db", "normalize_lufs", "max_gain_db")
    g.add_argument("--no-normalize", action="store_true",
                   help="skip loudness normalization")
    add_flags(g, "compress", "comp_threshold_db", "comp_ratio", "comp_attack_ms",
              "comp_release_ms", "comp_makeup_db", "pitch_correct",
              "pitch_tolerance_cents", "skip_bend_cents", "peak_ceiling_db", "true_peak")

    g = parser.add_argument_group("naming and export")
    add_flags(g, "note_naming", "zone_mode", "write_metadata", "write_sampler_map", "write_sfz",
              "export_mode", "ampeg_release_s")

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
        settings = check_settings(values, flag_label)
    except ValueError as exc:
        parser.error(str(exc))

    given = {name for name in OPTIONS if getattr(args, name) is not None}
    for step, what, why in (
            ("fill_missing", "fill options", "filling in missing notes"),
            ("normalize_lufs", "--max-gain-db", "normalization"),
            ("compress", "compressor options", "compression"),
            ("pitch_correct", "pitch-correction options", "pitch correction")):
        if is_off(getattr(settings, step)) and any(OPTIONS[n].part_of == step for n in given):
            warnings.append(f"{what} ignored because {why} is disabled")
    if not settings.any_processing and (args.peak_ceiling_db is not None or args.true_peak):
        warnings.append("peak-ceiling options ignored because all processing is disabled")

    if not settings.dry_run:
        try:
            warnings.extend(drop_unavailable_steps(settings, given))
        except ToolMissing as exc:
            parser.error(str(exc))
    return settings, warnings


def ignored_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list:
    """Which parts of the recording to ignore."""
    try:
        ignored = [parse_range(text) for text in args.ignore]
        if args.keep_only:
            ignored += all_but(map(parse_range, args.keep_only))
    except ValueError as exc:
        parser.error(str(exc))
    if ignored and (len(args.input) > 1 or args.input[0].is_dir()):
        parser.error("--ignore and --keep-only are about one recording, so they need a single "
                     "input file")
    return union(ignored)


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
    ignored = ignored_from_args(args, parser)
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
                summary = pipeline.process(input_path, output_parent, settings,
                                           ignored=ignored)
            summary["warnings"] = warnings + summary.get("warnings", [])
            print(json.dumps(summary, indent=2))
        else:
            pipeline.process(input_path, output_parent, settings, ignored=ignored)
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
