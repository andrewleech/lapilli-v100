"""(Lapilli) Which batch slot a request gets, beyond Basalt's rules (test_parallel.PickSlot, test_session_affinity.py, test_slot_hint.py): the
spare slots a session's turns set aside, and the slots a request without a session took from their owner."""
import unittest

from serve.tests import test_parallel


class OwnSlots(unittest.TestCase):
    engine = test_parallel.PickSlot.engine

    def test_the_slot_a_turn_would_have_taken_counts_as_the_sessions(self):
        """(Lapilli) A session kept in its slot by its latest turn leaves the others unowned: one more counts as its own at each such
        turn, so a request without a session is not confined to the last ones."""
        e = self.engine(4)
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s2")
        e.slot_held, e.slot_used = [1700, 1700, 200, 300], [5.0, 6.0, 8.0, 7.0]
        meet = [1500, 0, 0, 0]
        self.assertEqual(e.pick_slot([0] * 4, 300), 3)                                   # a title: the two unowned slots only
        self.assertEqual(e.pick_slot(meet, 1600, "s1", turns={0}), 0)
        # nothing to count when the session would stay there anyway, and nothing for a request without one
        for held, cancelled, session, pin in ((1500, False, "s1", False), (1700, True, "s1", False), (1700, False, "s1", True),
                                              (1700, False, None, False)):
            e.slot_held[0], e.slot_cancelled = held, [cancelled, False, False, False]
            e.claim_spare(0, meet, 1600, session, pin)
            self.assertEqual(e.slot_owner, {0: "s1", 1: "s2"}, (held, cancelled, session, pin))
        e.slot_held[0], e.slot_cancelled = 1700, [False] * 4
        e.claim_spare(0, meet, 1600, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s2", 3: "s1"})                      # the unowned one used longest ago
        e.claim_spare(0, meet, 1600, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s2", 3: "s1", 2: "s1"})
        self.assertEqual(e.pick_slot([0] * 4, 300), 0)                                   # every slot has an owner: any of them
        e.claim_spare(0, meet, 1600, "s1")                                                  # and no other session loses its own
        self.assertEqual(e.slot_owner[1], "s2")

    def test_a_spare_slot_stands_for_what_the_session_would_have_left_behind(self):
        """(Lapilli) The slot a turn would have taken holds nothing of the session, but had the session moved, its conversation as it
        was then would be left in one of the two: what would be read there goes to the spare slot, not over the conversation."""
        e = self.engine(3)
        e.claim_slot(0, "s1")
        e.slot_held, e.slot_used = [1700, 0, 0], [5.0, 0.0, 1.0]
        e.claim_spare(0, [1500, 0, 0], 1600, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s1"})
        self.assertEqual(e.pick_slot([0] * 3, 300, "s1"), 2)            # another conversation of the session: an unowned slot first
        e.claim_slot(2, "s2")
        e.slot_held, e.slot_used = [6000, 211, 300], [5.0, 6.0, 7.0]
        self.assertEqual(e.pick_slot([0] * 3, 300, "s1"), 1)            # then the spare one, though its conversation is the older
        self.assertEqual(e.pick_slot([1200, 0, 0], 1300, "s1"), 1)      # also when the two share a system prompt
        self.assertEqual(e.pick_slot([5000, 0, 0], 5100, "s1"), 0)      # an edited message of that conversation stays in its slot
        e.claim_slot(1, None)                                           # a request without a session ran there: nothing left behind
        self.assertEqual(e.slot_owner, {0: "s1", 2: "s2"})
        self.assertEqual(e.pick_slot([1200, 0, 0], 1300, "s1"), 0)

    def test_a_slot_taken_from_its_owner_is_not_the_first_to_go(self):
        """(Lapilli) A chat without a session takes a session's slot, which Basalt then leaves without an owner. The title and the tags
        asked after its answer have no session either: they go to the least recently used slot, not over the chat at every turn."""
        e = self.engine(2)
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s2")
        e.slot_held, e.slot_used = [5000, 4000], [1.0, 2.0]
        self.assertEqual(e.pick_slot([0, 0], 3000), 0)                  # the chat: the least recently used slot
        e.claim_slot(0, None)
        self.assertEqual((e.slot_owner, e.slot_loose), ({1: "s2"}, {0}))
        e.slot_held[0], e.slot_used[0] = 3200, 3.0
        self.assertEqual(e.pick_slot([0, 0], 300), 1)                   # its title
        self.assertEqual(e.pick_slot([3200, 0], 3300), 0)               # its next turn stays
        self.assertEqual(e.pick_slot([2900, 0], 3300, turns={0}), 0)    # also with the earlier thinking left out
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot([0, 0], 300), 0)                   # the only one free: taken
        e.slot_busy[1] = False
        e.slot_held[0] = 0
        self.assertEqual(e.pick_slot([0, 0], 300), 0)                   # it holds nothing any more: the first again
        e.claim_slot(0, "s3")
        self.assertEqual((e.slot_owner, e.slot_loose), ({0: "s3", 1: "s2"}, set()))


if __name__ == "__main__":
    unittest.main()
