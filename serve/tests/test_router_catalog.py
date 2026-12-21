"""(Lapilli) A pack of the models catalog joins the router after its start (Router.add) and leaves it (Router.remove): its
engines join and leave `engines`, the list upstream's router walks to stop the models, set the VRAM reserve, sample the
telemetry and close them at the server's exit; a pool's replicas (--gpu-mode pool) with it."""
from __future__ import annotations

import unittest
from unittest import mock

from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.tests.test_router import TEMPLATE, SwapEngine
from serve.util.text import ByteTokenizer


class CatalogEngines(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.events = []
        self.template = ChatTemplate.from_file(TEMPLATE)
        self.svcs = {n: self.service(n) for n in ("A", "B")}
        self.router = Router(list(self.svcs.values()))

    def tearDown(self):
        self.router.stop()

    def service(self, name, model=None):
        e = SwapEngine(self.tok, name, self.events)
        e.model_path = f"/packs/{name}.basalt"
        return Service(e, self.tok, self.template, model_name=model or name)

    def test_a_pack_joins_and_leaves_the_engines(self):
        c = self.service("C")
        self.router.add(c)
        self.assertIn(c, self.router.services)
        self.assertTrue(any(s is c for s in self.router.engines))
        self.router.add(c)                                          # added twice: still once
        self.assertEqual(sum(s is c for s in self.router.engines), 1)
        with mock.patch.object(c, "stop", wraps=c.stop) as stopped:
            self.assertEqual(self.router.remove(c), "removed")
        stopped.assert_called_once()
        self.assertNotIn(c, self.router.services)
        self.assertFalse(any(s is c for s in self.router.engines))
        self.assertEqual([s.model for s in self.router.engines], ["A", "B"])

    def test_a_pooled_pack_brings_and_takes_its_replicas(self):
        d, d2 = self.service("D"), self.service("D replica", model="D")
        d.gpu_index, d2.gpu_index = 0, 1                       # as server.py sets them before sharing
        d2.share_model_state(d)
        self.router.add(d, [d, d2])
        self.assertEqual(self.router.pools[d], [d, d2])
        self.assertIs(self.router.primary[d2], d)
        self.assertTrue(all(any(s is r for s in self.router.engines) for r in (d, d2)))
        self.assertEqual(self.router.replicas_for(d), [d, d2])
        with mock.patch.object(d, "stop", wraps=d.stop) as s1, mock.patch.object(d2, "stop", wraps=d2.stop) as s2:
            self.assertEqual(self.router.remove(d), "removed")
        s1.assert_called_once()
        s2.assert_called_once()
        self.assertNotIn(d, self.router.pools)
        self.assertNotIn(d2, self.router.primary)
        self.assertFalse(any(s is r for s in self.router.engines for r in (d, d2)))

    def test_the_front_model_is_not_removed(self):
        a = self.svcs["A"]
        self.assertEqual(self.router.remove(a), "front")
        self.assertTrue(any(s is a for s in self.router.engines))


if __name__ == "__main__":
    unittest.main()
