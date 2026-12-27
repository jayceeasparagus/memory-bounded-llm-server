import random
import unittest
from types import SimpleNamespace

import torch

from engine.kv_cache_calculator import KVCacheCalculator
from engine.kv_cache_manager import KVCacheManager


MIB = 1024 ** 2
QWEN = SimpleNamespace(
    num_hidden_layers=24, num_key_value_heads=2, hidden_size=896, num_attention_heads=14
)


class TestKVCacheManager(unittest.TestCase):
    def setUp(self):
        self.calc = KVCacheCalculator(QWEN, torch.float32)
        self.manager = KVCacheManager(self.calc, 48 * MIB)

    def test_refusal_release_and_retry(self):
        manager = self.manager
        for request_id, positions in [("A", 1024), ("B", 512), ("C", 256)]:
            self.assertTrue(manager.reserve(request_id, positions))

        self.assertEqual(manager.available_bytes, 6 * MIB)
        self.assertFalse(manager.reserve("D", 512))
        self.assertEqual(manager.reserved_bytes, 42 * MIB)
        self.assertEqual(manager.release("A"), 24 * MIB)
        self.assertEqual(manager.available_bytes, 30 * MIB)
        self.assertTrue(manager.reserve("D", 512))
        self.assertEqual(manager.available_bytes, 18 * MIB)
        for request_id in ("B", "C", "D"):
            manager.release(request_id)
        self.assertEqual(manager.available_bytes, manager.budget_bytes)

    def test_exact_fit_and_one_byte_short(self):
        for budget, fits in [(24 * MIB, True), (24 * MIB - 1, False)]:
            with self.subTest(budget=budget):
                manager = KVCacheManager(self.calc, budget)
                self.assertEqual(manager.can_reserve(1024), fits)
                self.assertEqual(manager.reserved_bytes, 0)
                self.assertEqual(manager.reserve("A", 1024), fits)
                self.assertEqual(manager.available_bytes, 0 if fits else budget)

    def test_duplicate_reservation_and_double_release(self):
        self.manager.reserve("A", 512)
        with self.assertRaises(ValueError):
            self.manager.reserve("A", 256)
        self.assertEqual(self.manager.release("A"), 12 * MIB)
        with self.assertRaises(KeyError):
            self.manager.release("A")
        self.assertEqual(self.manager.reserved_bytes, 0)

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            KVCacheManager(self.calc, -1)
        for positions in (0, -1, 0.5, True):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                self.manager.reserve("A", positions)
        self.assertEqual(self.manager.reserved_bytes, 0)

    def test_seeded_reservation_stress(self):
        rng = random.Random(42)
        live = {}
        refused = 0
        # Independent accounting in positions, including a sub-token remainder.
        unit = 24 * 1024
        budget = 2048 * unit + 17
        manager = KVCacheManager(self.calc, budget)
        for step in range(10_000):
            if live and rng.random() < 0.4:
                key = rng.choice(list(live))
                self.assertEqual(manager.release(key), live.pop(key) * unit)
            else:
                key = str(step)
                size = rng.randint(1, 1024)
                fits = sum(live.values()) + size <= 2048
                self.assertEqual(manager.reserve(key, size), fits)
                if fits:
                    live[key] = size
                else:
                    refused += 1
            self.assertEqual(manager.reserved_bytes, sum(live.values()) * unit)
            self.assertEqual(manager.available_bytes, budget - sum(live.values()) * unit)
            self.assertGreaterEqual(manager.available_bytes, 17)
        self.assertGreater(refused, 0)
        for key in live:
            manager.release(key)
        self.assertEqual(manager.available_bytes, budget)

    def test_fp16_uses_half_the_bytes(self):
        half = KVCacheCalculator(QWEN, torch.float16)
        manager = KVCacheManager(half, 12 * MIB)
        self.assertTrue(manager.reserve("A", 1024))
        self.assertEqual(manager.available_bytes, 0)
        self.assertFalse(manager.reserve("B", 1))
