"""Playing sounds."""

import os
import shutil
import subprocess
from pathlib import Path


class Player:
    """Plays one sound at a time, with a player that the system already has."""
    COMMANDS = (("afplay",), ("pw-play",), ("paplay",), ("aplay", "-q"),
                ("ffplay", "-nodisp", "-autoexit", "-loglevel", "error"), ("play", "-q"))

    def __init__(self):
        found = ([shutil.which(name), *options] for name, *options in self.COMMANDS)
        self.command = next((command for command in found if command[0]), None)
        self.process: subprocess.Popen | None = None

    @property
    def available(self) -> bool:
        return os.name == "nt" or self.command is not None

    def play(self, path: Path) -> None:
        self.stop()
        if os.name == "nt":
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self.process = subprocess.Popen(
                [*self.command, str(path)], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def stop(self) -> None:
        if os.name == "nt":
            import winsound
            winsound.PlaySound(None, 0)
        elif self.process:
            self.process.kill()
            self.process.communicate()
            self.process = None

    @property
    def busy(self) -> bool:
        """Whether the sound is still going, as far as can be told."""
        return self.process is not None and self.process.poll() is None

    def fault(self) -> str:
        """What went wrong, if the player gave up."""
        if self.process is None or not self.process.poll():
            return ""
        process, self.process = self.process, None
        message = process.communicate()[1].strip() or f"{self.command[0]} failed"
        return message.splitlines()[-1]
