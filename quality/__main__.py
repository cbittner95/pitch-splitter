"""Measure pitch-splitter, and compare it with the last saved scores: python -m quality"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from pitch_splitter.audio import load_audio
from pitch_splitter.cli import build_parser, settings_from_args

from .pieces import PIECES, SR, SoundFont, piece
from .scores import quiet, score

BASELINE = Path(__file__).with_name("baseline.json")
# score -> (heading, digits, whether more is better, or None if it's neither)
COLUMNS = {
    "missed": ("missed", 0, False),
    "false": ("false", 0, False),
    "slices": ("slices", 0, None),
    "ghosts": ("ghosts", 0, False),
    "late": ("late %", 0, False),
    "cents": ("cents off", 1, False),
    "clean": ("clean dB", 1, True),
    "length": ("length s", 2, True),
    "replay": ("replay", 3, True),
}
COUNTS = {"missed", "false", "slices", "ghosts"}  # added up over pieces, not averaged


def together(rows: list[dict]) -> dict:
    """The scores of several pieces as one."""
    return {name: float((np.sum if name in COUNTS else np.mean)([row[name] for row in rows]))
            for name in COLUMNS if all(name in row for row in rows)}


def report(results: dict[str, dict], before: dict[str, dict]) -> str:
    """A table with a line per kind of piece and per recording. Changes are in brackets."""
    groups: dict[str, list[str]] = {}
    for name in results:
        groups.setdefault(name[:-1] if name in PIECES else name, []).append(name)
    made = [name for name in results if name in PIECES]
    if len(made) > 1:
        groups["all pieces"] = made
    table = [["", *(heading for heading, *_rest in COLUMNS.values())]]
    for title, names in groups.items():
        now = together([results[name] for name in names])
        old = together([before[name] for name in names]) if before.keys() >= set(names) else {}
        line = [title[:30]]
        for name, (_heading, digits, more_is_better) in COLUMNS.items():
            cell = f"{now[name]:.{digits}f}" if name in now else "-"
            change = round(now.get(name, 0) - old.get(name, now.get(name, 0)), digits)
            if change:
                verdict = "" if more_is_better is None else (
                    " +" if (change > 0) == more_is_better else " !")
                cell += f" ({change:+.{digits}f}{verdict})"
            line.append(cell)
        table.append(line)
    widths = [max(map(len, column)) for column in zip(*table)]
    return "\n".join(line[0].ljust(widths[0]) + "".join(
        cell.rjust(width + 3) for cell, width in zip(line[1:], widths[1:])) for line in table)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.prog, parser.epilog = "python -m quality", None
    parser.description = (
        "Score pitch-splitter on pieces with known notes, or on your own recordings, and "
        f"compare with the last saved scores. INPUT: {', '.join(PIECES)}, a kind of piece "
        "such as piano, or audio files (default: all pieces). Takes the same settings as "
        "pitch-splitter; other options have no effect.")
    parser.add_argument("--baseline", type=Path, default=BASELINE, metavar="FILE",
                        help="the saved scores to compare with")
    parser.add_argument("--update", action="store_true",
                        help="save the new scores in that file. Those of your own recordings "
                             "are only saved with --baseline")
    args = parser.parse_intermixed_args(argv)
    settings, warnings = settings_from_args(args, parser)
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    names: list[str] = []
    for given in map(str, args.input or ["all"]):
        matches = [name for name in PIECES if given in ("all", name, name[:-1])]
        if not matches and not Path(given).is_file():
            parser.error(f"no such piece or file: {given}")
        names += matches or [given]

    before = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
    font, results = SoundFont(), {}
    for name in dict.fromkeys(names):
        print(f"{name}...", file=sys.stderr)
        if name in PIECES:
            mix, notes = piece(font, *PIECES[name])
            results[name] = score(mix[:, np.newaxis], SR, settings, notes)
        else:
            with tempfile.TemporaryDirectory() as folder:
                audio, sr, *_rest = load_audio(Path(name), Path(folder), quiet)
            results[Path(name).stem] = score(audio, sr, settings)
    print(report(results, before))
    if before:
        print("\nIn brackets: the change since the saved scores (+ better, ! worse)")
    if args.update:
        keep = {name: {key: round(value, 4) for key, value in row.items()}
                for name, row in results.items() if name in PIECES or args.baseline != BASELINE}
        args.baseline.write_text(json.dumps(before | keep, indent=1, sort_keys=True) + "\n")
        print(f"Saved in {args.baseline}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
