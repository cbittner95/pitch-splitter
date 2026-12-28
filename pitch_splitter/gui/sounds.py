"""Hearing notes and tracks."""

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import processing
from ..pipeline import Cancelled
from ..settings import OPTIONS, Settings
from ..takes import Take
from .player import LivePlayer, SystemPlayer
from .texts import describe_processing
from .threads import Threads
from .track import Spot, Track


class Sounds:
    """Prepares the sound of a take, or of a track, and plays it.

    It calls changed() whenever there's something new to show: whether it's `busy`, or the
    `note`, which is what there is to say about the latest sound."""

    LIMIT_S = 300  # how much of a track to play at most
    KEEP = 30      # how many prepared takes to keep at least
    AHEAD_S = 3    # how much of slices that are lined up to prepare before they start
    REST_S = 10    # how long to keep the sound card after a sound, so that the next starts at once

    def __init__(self, threads: Threads, folder: Path, log, changed):
        self.threads, self.log, self.changed = threads, log, changed
        self.player = self.spare = SystemPlayer(folder)         # the spare is for when it fails
        self.why_spare = ""                                     # why there's no better player
        try:
            self.player = LivePlayer(folder)
        except RuntimeError as exc:
            self.why_spare = str(exc)
        self.used = -math.inf                                   # when the player was last in use
        self.ready: dict[tuple, tuple[np.ndarray, dict]] = {}   # the takes that are prepared
        self.wanted: tuple | None = None                        # what is being prepared
        self.latest: tuple | None = None                        # what was played last
        self.playing: tuple[float, float] | None = None         # from when to when
        self.going_on = False                                   # whether what's wanted should
                                                                # take the place of that
        self.waiting: tuple | None = None                       # what to go on with after that
        self.note = ""

    @property
    def busy(self) -> bool:
        """Whether something is playing, or will be soon."""
        return bool(self.playing or self.wanted)

    @property
    def spot(self) -> Spot | None:
        """Which spot of a track is playing, or will be soon. None if it's a single take."""
        if self.playing:
            return None if self.latest[1] else self._spot_now()
        if self.wanted:
            track, take, start, *_rest = self.wanted
            return None if take else track.spot_at(start)
        return None

    def play(self, track: Track, take: Take | None, start: float, settings: Settings,
             end: float = math.inf) -> None:
        """Play a take the way a run with these settings would write it, or else the track
        from `start` to `end`, as soon as it's ready."""
        self.stop()
        self.wanted, self.going_on = (track, take, start, settings, end), False
        self.waiting = None
        self._say("Preparing the sound…")
        self._go_on()

    def go_on(self, track: Track, take: Take | None, settings: Settings) -> bool:
        """Go on from the same moment, but with this track or take, and with these settings, as
        soon as that's ready. Returns False if that moment isn't heard there."""
        if not self.busy:
            return True
        *_rest, start, _settings, end = self.wanted or self.latest
        if not take:
            start = track.find(self.spot)
            if start is None:
                return False
            if track.lined_up:
                end = math.inf
        new = track, take, start, settings, end
        if self.going_on and self.wanted:  # That comes first, or else nothing would change
            self.waiting = track, take, settings  # for as long as a slider moves.
        elif self._content(*new) != self._content(*(self.wanted or self.latest)):
            self.wanted, self.going_on = new, bool(self.playing)
            self._go_on()
        return True

    def _go_on_waiting(self) -> None:
        if self.waiting:
            waiting, self.waiting = self.waiting, None
            self.go_on(*waiting)

    def rest(self) -> None:
        """Let go of the sound card if it isn't in use."""
        if not self.playing and self.player.broken and self.spare.available:
            self._use_spare(self.player.fault())
        if self.playing or self.player.busy:
            self.used = time.monotonic()
        elif time.monotonic() - self.used > self.REST_S:
            self.used = math.inf  # until the next sound
            self.player.close()

    def stop(self) -> None:
        """Stop the sound, or preparing it."""
        self.player.stop()
        if self.wanted:
            self.note = ""
        self.playing = self.wanted = self.waiting = None
        self.changed()

    def follow(self) -> Spot | None:
        """Which spot is playing by now, or None if the sound has just ended."""
        end, fault = self.playing[1], self.player.fault()
        if not fault and (self._time_now() < end or self.player.busy):
            return self._spot_now()
        self.playing = None
        if fault and self.player.broken and self.spare.available:
            self._use_spare(fault)
            self.play(*self.latest)
            return None
        if self.going_on:  # but this isn't ready yet: it's too late for it
            self.wanted = self.waiting = None
        if fault:
            self.note = f"Couldn't play it: {fault}"
        self.changed()
        return None

    def _time_now(self) -> float:
        return self.playing[0] + max(0.0, time.monotonic() - self.player.since)

    def _spot_now(self) -> Spot:
        track, take, *_rest = self.latest
        seconds = min(self._time_now(), self.playing[1])
        return (take.key, seconds) if take else track.spot_at(seconds)

    def _say(self, note: str) -> None:
        self.note = note
        self.changed()

    def _frames(self, track: Track, start: float, end: float) -> tuple[int, int]:
        """The first frame of a track to play, and the one after the last."""
        end = min(end, track.duration, start + self.LIMIT_S)
        return round(start * track.sr), round(end * track.sr)

    @staticmethod
    def _key(track: Track, take: Take, settings: Settings) -> tuple:
        """Tells whether a prepared take is still the one that's wanted."""
        return (track.recording.path, track.recording.version, take.key, take.start_frame,
                take.end_frame, take.bend_range_cents, Sounds._matters(settings))

    @staticmethod
    def _matters(settings: Settings) -> tuple:
        """Those settings that make a difference to how a slice sounds."""
        return tuple(getattr(settings, name) for name, option in OPTIONS.items()
                     if option.same_slices or name == "gate_threshold_db")

    @staticmethod
    def _content(track: Track, take: Take | None, _start: float, settings: Settings,
                 _end: float) -> tuple:
        """Tells whether two sounds would be the same, wherever they start and end."""
        if take:
            return Sounds._key(track, take, settings)
        if track.view == "all":
            return track.view, track.recording.path, track.recording.version
        return track.view, *(Sounds._key(track, each, settings) for each in track.slices)

    def _go_on(self) -> None:
        """Play what's wanted if it's ready. If not, prepare it as soon as the thread is free."""
        if not self.wanted:
            return
        track, take, start, settings, end = self.wanted
        takes = ([take] if take
                 else [part[0] for part in track.parts(*self._frames(track, start, end))]
                 if track.lined_up else [])
        keys = [self._key(track, each, settings) for each in takes]
        if take and keys[0] in self.ready:
            self._begin(*self.ready[keys[0]])
            self._go_on_waiting()
        elif "sound" not in self.threads.busy:
            for key in keys:  # these are the last to go
                if key in self.ready:
                    self.ready[key] = self.ready.pop(key)
            while len(self.ready) > max(self.KEEP, len(keys)):
                del self.ready[next(iter(self.ready))]
            self.threads.start("sound", self._prepare, self.wanted, dict(self.ready),
                               then=self._go_on)

    def _prepare(self, wanted: tuple, ready: dict) -> None:
        """Make a sound (on the sound thread)."""
        track, take, start, settings, end = wanted
        try:
            if take:
                sound, info = self._prepare_take(track, take, settings, ready)
            else:
                (first, last), info = self._frames(track, start, end), {}
                if track.lined_up:
                    sound = self._line_up(wanted, first, last, ready)
                else:
                    sound = track.recording.audio[first:last]
                    if track.view == "muted":
                        sound = sound * self._openings(track, first, last, settings)
                sound = self._playable(sound)
        except Cancelled:
            pass
        except Exception as exc:
            self.threads.tell(self._failed, wanted, str(exc))
        else:
            self.threads.tell(self._prepared, wanted, sound, info, len(sound))

    def _prepare_take(self, track: Track, take: Take, settings: Settings,
                      ready: dict) -> tuple[np.ndarray, dict]:
        """Process a take the way a run would, unless that's `ready`. Returns its sound, and
        what processing did."""
        key = self._key(track, take, settings)
        if key not in ready:
            info: dict = {}
            ready[key] = self._playable(processing.process_take(
                replace(take, processing=info), track.sr, settings, self.log)), info
            self.threads.tell(self.ready.__setitem__, key, ready[key])
        return ready[key]

    def _line_up(self, wanted: tuple, first: int, last: int, ready: dict) -> np.ndarray:
        """These frames of a track that's lined up, with every slice as a run would write it.
        The beginning can play while the rest is being prepared."""
        track, _take, _start, settings, _end = wanted
        parts = track.parts(first, last)
        sound = np.zeros((last - first, 1), np.float32)
        enough = self.AHEAD_S * track.sr if self.player.gapless else math.inf
        for number, (take, there, here) in enumerate(parts, 1):
            if wanted is not self.wanted and not self._is_playing(wanted):  # by now
                raise Cancelled
            if there.start >= enough:
                self.threads.tell(self._prepared, wanted, self._playable(sound[:there.start]), {},
                                  len(sound))
                enough = 2 * there.start
            if self._key(track, take, settings) not in ready:
                self.threads.tell(self._on_part, wanted, f"{number} of {len(parts)}")
            part, _info = self._prepare_take(track, take, settings, ready)
            if part.shape[1] > sound.shape[1]:
                sound = np.zeros((last - first, part.shape[1]), np.float32)
            part = part[here]  # which pitch correction can have made a bit shorter
            sound[there][:len(part)] = part
        return sound

    @staticmethod
    def _openings(track: Track, first: int, last: int, settings: Settings) -> np.ndarray:
        """What to multiply these frames of a track by to mute all but its slices, which fade
        in and out as those of a run do."""
        gain = np.zeros((last - first, 1), np.float32)
        for take, there, here in track.parts(first, last):
            opening = processing.fade(np.ones((take.end_frame - take.start_frame, 1), np.float32),
                                      track.sr, settings)
            gain[there] = np.maximum(gain[there], opening[here])
        return gain

    @staticmethod
    def _playable(sound: np.ndarray) -> np.ndarray:
        if sound.shape[1] > 2:
            sound = sound.mean(axis=1, keepdims=True)
        return np.clip(sound, -1, 1).astype(np.float32)

    def _on_part(self, wanted: tuple, which: str) -> None:
        if wanted is self.wanted and not self.going_on:
            self._say(f"Preparing the sound… slice {which}")

    def _failed(self, wanted: tuple, reason: str) -> None:
        if wanted is self.wanted:
            self.wanted = None
            self._say(f"Couldn't prepare the sound: {reason}")
            self._go_on_waiting()

    def _is_playing(self, wanted: tuple) -> bool:
        return bool(self.playing) and not self.wanted and wanted is self.latest

    def _prepared(self, wanted: tuple, sound: np.ndarray, info: dict, frames: int) -> None:
        """A sound is ready, or at least its beginning. All of it will have so many `frames`."""
        if wanted is self.wanted:
            self._begin(sound, info, frames)
            self._go_on_waiting()
        elif self._is_playing(wanted):  # there's more of it now
            self.player.swap(sound, wanted[0].sr, 0, frames)

    def _begin(self, sound: np.ndarray, info: dict, frames: int | None = None) -> None:
        track, take, start, _settings, end = self.wanted
        if take:
            start, end = take.start_frame / track.sr, take.end_frame / track.sr
        else:
            end = self._frames(track, start, end)[1] / track.sr
        shift = self._shift_to(start) if self.playing and self.going_on else None
        if self.playing and self.going_on and shift is None:
            self.wanted = None  # that moment isn't in it any more
            return
        self.latest, self.wanted, self.playing = self.wanted, None, None
        try:
            if shift is None:
                self.player.play(sound, track.sr, not take, frames)
            else:
                self.player.swap(sound, track.sr, shift, frames)
        except (OSError, RuntimeError) as exc:
            self._say(f"Couldn't play it: {exc}")
            return
        self.used = time.monotonic()
        self.playing = start, end
        self._say(describe_processing(info) if take else "")

    def _shift_to(self, start: float) -> int | None:
        """How many frames later a moment comes in the sound that's wanted, which begins at
        `start`, than in the one that's playing. None if it doesn't come in it."""
        old, old_take, *_rest = self.latest
        new, take, *_rest = self.wanted
        shift = round(self.playing[0] * old.sr) - round(start * new.sr)
        if take:
            return shift
        now = min(self._time_now(), self.playing[1])
        there = now if old_take else new.find(old.spot_at(now))
        return None if there is None else shift + round((there - now) * new.sr)

    def _use_spare(self, why: str) -> None:
        self.log(f"Playing with {self.spare} from now on, as sounddevice failed: {why}")
        self.player.quit()
        self.player = self.spare
