import numpy as np

from helpers import make_take
from pitch_splitter.gui.texts import clock, count_of, describe_processing, describe_take


def test_descriptions():
    assert [clock(*args) for args in ((0,), (62.5,), (59.996,), (3600, 0), (0.25, 1))] == [
        "0:00.00", "1:02.50", "1:00.00", "60:00", "0:00.2"]
    assert (count_of(0, "slice"), count_of(1, "slice")) == ("0 slices", "1 slice")
    take = make_take(60, 44100, np.zeros((22050, 1)), confidence=0.876)
    take.takes_at_pitch, take.take_rank, take.overlap_ratio = 3, 2, 0.5
    assert describe_take(take, 44100, "; ") == (
        "C3 at 0:01.00, 0.50 s long; confidence 0.88, 50% overlapped; ranked 2 of 3 takes of C3")
    take.shift, take.filled_from, take.note_name = -2, "C3", "A#2"
    assert describe_take(take, 44100, "; ") == (
        "A#2, filled in with C3 from 0:01.00, 0.50 s long; moved down by 2 semitones")
    assert describe_processing({}) == "Without processing"
    assert describe_processing({
        "gain_db": 3.21, "comp_max_gr_db": 2.0, "pitch_shift_cents": -12.4,
        "pitch_offset_cents": 12.4, "peak_limit_db": -1.5, "gated_ms": 40}) == (
        "Processing: +3.2 dB of gain, compressed by up to 2.0 dB, pitch moved by -12 cents, "
        "-1.5 dB for the peak ceiling, 40 ms silenced by the gate")
    for offset, text in ((None, "left alone"), (1.0, "already in tune")):
        info = {"pitch_shift_cents": 0, "pitch_offset_cents": offset}
        assert text in describe_processing(info)
