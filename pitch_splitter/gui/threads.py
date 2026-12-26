"""Work on other threads."""

import contextlib
import queue
import threading


class Threads:
    """Does whatever takes time on threads of their own, so that the window keeps
    responding. There's at most one of each kind.

    Only the window's own thread may use Tk. The others tell() it what to call, and it does
    so as soon as it comes to deliver()."""

    def __init__(self):
        self.busy: set[str] = set()  # the kinds at work
        self.queue: queue.Queue = queue.Queue()

    def start(self, kind: str, job, *args, then=lambda: None) -> None:
        """Do a job on a thread of its own, and call `then` once that has ended."""
        def work():
            try:
                job(*args)
            finally:
                self.tell(self._ended, kind, then)

        self.busy.add(kind)
        threading.Thread(target=work, daemon=True).start()

    def tell(self, function, *args) -> None:
        """Have the window's thread call a function. Safe to use from any thread."""
        self.queue.put((function, *args))

    def deliver(self) -> None:
        """Call what the other threads have asked for."""
        with contextlib.suppress(queue.Empty):
            while True:
                function, *args = self.queue.get_nowait()
                function(*args)

    def _ended(self, kind: str, then) -> None:
        self.busy.discard(kind)
        then()
