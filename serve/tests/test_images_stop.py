"""Lane.stop(): the state is written even when the waits fail, and self.proc is kept for poll() callers. A fake
process whose wait raises twice (TimeoutExpired on the first and on the kill's second) must not make stop() raise.
"""
import contextlib
import io
import subprocess
import unittest

from serve.images import Images, Lane


class FlakyProc:
    """Alive by poll(); terminate and kill are recorded; wait always raises TimeoutExpired."""

    def __init__(self):
        self.calls = []

    def poll(self):
        return None

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")

    def wait(self, timeout=None):
        self.calls.append(f"wait:{timeout}")
        raise subprocess.TimeoutExpired("sd-server", timeout)


class QuietProc:
    """Alive by poll(); the first wait succeeds."""

    def __init__(self):
        self.calls = []

    def poll(self):
        return None

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")

    def wait(self, timeout=None):
        self.calls.append(f"wait:{timeout}")
        return 0


def bare_lane(proc):
    lane = object.__new__(Lane)
    lane.proc = proc
    lane.card = 1
    lane.state = "ready"
    return lane


class ImagesStop(unittest.TestCase):
    def test_wait_raises_twice_still_stops(self):
        proc = FlakyProc()
        lane = bare_lane(proc)
        lane.stop()   # must not raise
        self.assertEqual(lane.state, "stopped")
        self.assertIs(lane.proc, proc, "stop() nulled self.proc: poll() callers lost the handle")
        self.assertEqual(proc.calls, ["terminate", "wait:30", "kill", "wait:10"])

    def test_wait_succeeds_without_kill(self):
        proc = QuietProc()
        lane = bare_lane(proc)
        lane.stop()
        self.assertEqual(lane.state, "stopped")
        self.assertEqual(proc.calls, ["terminate", "wait:30"])

    def test_the_console_says_a_card_is_free_only_when_it_is(self):
        # (Lapilli) a chat model that then finds no room there has its reason in the log
        for proc, free in ((QuietProc(), True), (FlakyProc(), False)):
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                bare_lane(proc).stop()
            self.assertEqual("its card is free" in said.getvalue(), free, said.getvalue())
            self.assertEqual("card 1 does not end" in said.getvalue(), not free, said.getvalue())

    def test_no_process_still_stops(self):
        lane = bare_lane(None)
        lane.stop()
        self.assertEqual(lane.state, "stopped")

    def test_one_card_that_does_not_end_does_not_keep_the_others(self):
        # (Lapilli) two cards of images: the second sd-server is stopped even when the first one's end is late
        first, second = FlakyProc(), QuietProc()
        images = object.__new__(Images)
        images.lanes = [bare_lane(first), bare_lane(second)]
        images.stop()
        self.assertEqual([lane.state for lane in images.lanes], ["stopped", "stopped"])
        self.assertEqual(second.calls, ["terminate", "wait:30"])


if __name__ == "__main__":
    unittest.main()
