import unittest

from benchmarks.benchmark_utilization import BLOCKS, rounded_slots


class TestBlockEstimates(unittest.TestCase):
    def test_whole_blocks_cover_the_context_with_less_than_one_block_unused(self):
        for block in BLOCKS:
            for filled in range(1025):
                slots = rounded_slots(filled, block)
                self.assertEqual(slots % block, 0)
                self.assertLessEqual(filled, slots)
                self.assertLess(slots - filled, block)

    def test_rounding_can_exceed_static_capacity(self):
        # A 36-token prompt generates eight tokens at an eight-token limit.
        self.assertEqual(rounded_slots(43, 16), 48)
        self.assertGreater(rounded_slots(43, 16), 36 + 8)
