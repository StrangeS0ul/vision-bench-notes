import unittest

from frame_budget import frame_budget


class FrameBudgetTests(unittest.TestCase):
    def test_serial_fps_uses_total_time_for_both_frames(self):
        rows = [(2, 1, 5, 2), (6, 3, 15, 6)]
        result = frame_budget(iter(rows))
        self.assertEqual(
            result["stage_ms"],
            {"capture": 4, "resize": 2, "inference": 10, "render": 4},
        )
        self.assertEqual(result["mean_ms"], 20)
        self.assertEqual(result["fps"], 50)

    def test_p95_uses_nearest_rank_on_unsorted_frame_times(self):
        rows = [(0, 0, ms, 0) for ms in range(20, 0, -1)]
        self.assertEqual(frame_budget(rows)["p95_ms"], 19)
        rows.append((0, 0, 100, 0))
        self.assertEqual(frame_budget(rows)["p95_ms"], 20)

    def test_single_frame_can_have_zero_duration_stages(self):
        result = frame_budget([(0, 0, 12.5, 0)])
        self.assertEqual(result["p95_ms"], 12.5)
        self.assertEqual(result["fps"], 80)

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            frame_budget([])

    def test_one_invalid_frame_invalidates_the_batch(self):
        for row in (
            (1, 2, 3),
            (1, 2, 3, 4, 5),
            (0, 0, 0, 0),
            (1, -1, 3, 4),
            (1, 2, float("nan"), 4),
            (1, 2, 3, float("inf")),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                frame_budget([(1, 2, 3, 4), row])


if __name__ == "__main__":
    unittest.main()
