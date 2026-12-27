"""A studio server that nobody has used for 24 hours ends by itself. The next order starts it again.

Used = an order or another POST, somebody opening its page, a job running or waiting. A question about the status is no use: the
app asks every few seconds for as long as it is open, and the server would never end.
"""
import os
import threading
import time
from collections.abc import Callable

HOURS = 24.0


class Idle:
    def __init__(self) -> None:
        self.last = time.time()  # the clock on the wall: a night asleep counts too

    def used(self) -> None:
        self.last = time.time()

    def watch(self, server, busy: Callable[[], bool]) -> None:
        """`server.serve_forever()` returns once the time is up. HALO_SERVER_IDLE_HOURS is for the tests."""
        limit = float(os.environ.get("HALO_SERVER_IDLE_HOURS") or HOURS) * 3600

        def look() -> None:
            while True:
                time.sleep(min(60.0, limit / 4))
                if busy():
                    self.used()
                elif time.time() - self.last >= limit:
                    print(f"not used for {limit / 3600:g} h: the server ends, the next order starts it again", flush=True)
                    server.shutdown()
                    return

        threading.Thread(target=look, daemon=True, name="idle-exit").start()
