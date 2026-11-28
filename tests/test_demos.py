import unittest

from policy.demos import DEMONSTRATIONS, retrieve


class DemoLibraryTest(unittest.TestCase):
    def test_every_demo_has_both_alignment_frames_and_interactions(self):
        for demo in DEMONSTRATIONS:
            self.assertEqual({"source", "target"}, {w.frame for w in demo.waypoints})
            self.assertIn("interact_grasp", {w.stage for w in demo.waypoints})
            self.assertIn("interact_release", {w.stage for w in demo.waypoints})

    def test_retrieval_prefers_exact_pose(self):
        self.assertEqual("bolt-lying-4000120", retrieve("bolt_to_tray", "bolt", "lying").name)
        self.assertEqual("bolt-upright-4000000", retrieve("bolt_to_tray", "bolt", "upright").name)
        self.assertEqual("washer-flat-4000001", retrieve("bolt_to_tray", "washer", "flat").name)


if __name__ == "__main__":
    unittest.main()
