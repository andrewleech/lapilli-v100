"""(Lapilli) Router.remove: About > Models' "Remove" takes a model out of the router's list only when nothing holds it."""
import unittest
from unittest import mock

from serve.router import Router, Turn


class Fake:
    def __init__(self, name):
        self.model = name
        self.stopped = False

    def served_names(self):
        return [self.model]

    def stop(self):
        self.stopped = True


class RemoveTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = Fake("a"), Fake("b"), Fake("c")
        self.r = Router([self.a, self.b, self.c])

    def test_an_idle_model_leaves(self):
        self.assertEqual(self.r.remove(self.b), "removed")
        self.assertEqual([s.model for s in self.r.services], ["a", "c"])
        self.assertTrue(self.b.stopped)
        self.assertIsNone(self.r.service_for("b"))
        self.assertIs(self.r.service_for("c"), self.c)
        self.assertEqual(self.r.remove(self.b), "removed")          # twice: nothing more happens

    def test_what_holds_a_model(self):
        self.r.current = self.b
        self.assertEqual(self.r.remove(self.b), "loaded")
        self.r.current = None
        self.r._unloading = self.b
        self.assertEqual(self.r.remove(self.b), "loaded")
        self.r._unloading = None
        self.r.cache = {self.b}                                      # parked, and its unload refused: kept
        with mock.patch.object(self.r, "unload", return_value="busy") as un:
            self.assertEqual(self.r.remove(self.b), "busy")
            un.assert_called_once_with(self.b)
        self.r.cache = None
        self.r.swap = {"svc": self.c, "from": "a", "phase": "loading", "since": 0.0}
        self.assertEqual(self.r.remove(self.c), "busy")
        self.r.swap = None
        self.r.queue.append(Turn(self.c))
        self.assertEqual(self.r.remove(self.c), "busy")
        self.r.queue.clear()
        self.assertEqual(self.r.remove(self.a), "front")
        self.assertEqual(([s.model for s in self.r.services], [s.stopped for s in (self.a, self.b, self.c)]),
                         (["a", "b", "c"], [False, False, False]))

    def test_a_running_engine_holds_its_model(self):
        class Engine:
            running = True

            def alive(self):
                return self.running
        self.c.engine = Engine()
        self.assertEqual(self.r.remove(self.c), "loaded")
        self.c.engine.running = False
        self.assertEqual(self.r.remove(self.c), "removed")

    def test_a_reader_of_the_old_list_finishes_it(self):
        seen = []
        for s in self.r.services:
            seen.append(s.model)
            if s is self.a:
                self.assertEqual(self.r.remove(self.b), "removed")
        self.assertEqual((seen, [s.model for s in self.r.services]), (["a", "b", "c"], ["a", "c"]))

    def test_a_parked_model_is_ended_first(self):
        cache = {self.b}

        def unload(svc, idle_for=None):
            cache.discard(svc)
            return "unloaded"
        self.r.cache = cache
        with mock.patch.object(self.r, "unload", side_effect=unload) as un:
            self.assertEqual(self.r.remove(self.b), "removed")
            un.assert_called_once_with(self.b)
        self.assertEqual([s.model for s in self.r.services], ["a", "c"])

    def test_the_only_model_stays(self):
        r = Router([self.a])
        self.assertEqual(r.remove(self.a), "last")
        self.assertEqual((r.services, self.a.stopped), ([self.a], False))


if __name__ == "__main__":
    unittest.main()
