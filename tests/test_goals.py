import json
import unittest
from pathlib import Path

from policy.goals import Part, Seat, interpret


class GoalInterpreterTests(unittest.TestCase):
    def test_single_part_tray_phrasings(self):
        for part in ("bolt", "washer"):
            plan = interpret(f"Pick up the {part} and put it in the tray.")
            self.assertEqual([(item.part.value, item.seat.value) for item in plan.placements],
                             [(part, "tray")])
            self.assertEqual(plan.skill_family, "pick_to_tray")

    def test_fixture_order_follows_instruction(self):
        bolt_first = interpret(
            "Insert the smaller bolt into its hole and seat the nut in its hex pocket."
        )
        self.assertEqual([item.part for item in bolt_first.placements], [Part.BOLT, Part.NUT])
        self.assertEqual([item.seat for item in bolt_first.placements], [Seat.HOLE, Seat.HEX_POCKET])
        self.assertEqual(bolt_first.placements[0].selector, "smallest")

        nut_first = interpret(
            "Seat the nut in its hex pocket and the smaller bolt in its hole."
        )
        self.assertEqual([item.part for item in nut_first.placements], [Part.NUT, Part.BOLT])

    def test_nearest_selector(self):
        plan = interpret(
            "Insert the bolt nearer the tray into the hole that matches its size, "
            "then seat the nut in the hex pocket that matches its size."
        )
        self.assertEqual(plan.placements[0].selector, "nearest_tray")


if __name__ == "__main__":
    unittest.main()
