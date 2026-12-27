import unittest
from types import SimpleNamespace

import torch

from engine.kv_block_pool import KVBlockPool


class TestBlockTables(unittest.TestCase):
    def setUp(self):
        config = SimpleNamespace(num_hidden_layers=24, num_key_value_heads=2,
                                 hidden_size=896, num_attention_heads=14)
        self.pool = KVBlockPool(config, torch.float32, 4 * 16 * 24 * 1024)
        self.tables = self.pool.tables
        self.tables.create("A")
        self.tables.create("B")

    def append(self, owner, count):
        old = self.tables.filled_positions(owner)
        self.assertTrue(self.tables.begin_append(owner, count))
        self.assertEqual(self.tables.filled_positions(owner), old)
        self.write_and_commit(owner, count)
        self.assertEqual(self.tables.filled_positions(owner), old + count)

    def write_and_commit(self, owner, count):
        data = torch.zeros(1, 2, count, 64)
        for layer in range(self.pool.num_layers):
            self.pool.write_layer(owner, layer, data, data)
        self.tables.commit(owner)

    def test_prefill_and_single_position_growth(self):
        self.assertEqual(self.pool.assigned_bytes, 0)
        self.append("A", 36)
        self.assertEqual(self.tables.capacity("A"), 48)
        for _ in range(12):
            self.append("A", 1)
        self.assertEqual(self.tables.block_ids("A"), (0, 1, 2))
        self.append("A", 1)
        self.assertEqual(self.tables.capacity("A"), 64)
        self.assertEqual(self.pool.free_bytes, 0)
        self.tables.release("A")
        self.assertEqual(self.pool.assigned_bytes, 0)

    def test_noncontiguous_order_survives_reuse(self):
        self.append("A", 16)
        self.append("B", 16)
        self.append("A", 16)
        self.tables.release("B")
        self.append("A", 17)
        self.assertEqual(self.tables.block_ids("A"), (0, 2, 3, 1))
        for logical, physical in enumerate((0, 2, 3, 1)):
            self.assertEqual(self.tables.physical_block("A", logical), physical)
            self.assertEqual(self.pool.allocator.owner_of(physical), "A")

    def test_failed_growth_preserves_prefix_and_can_retry(self):
        self.append("A", 15)
        self.append("B", 32)
        self.assertFalse(self.tables.begin_append("A", 18))
        self.assertEqual(self.tables.block_ids("A"), (0,))
        self.assertEqual(self.tables.filled_positions("A"), 15)
        self.assertEqual(self.pool.allocator.free_count, 1)
        with self.assertRaises(RuntimeError):
            self.tables.commit("A")
        self.tables.release("B")
        self.append("A", 18)
        self.assertEqual(self.tables.block_ids("A"), (0, 3, 1))

    def test_abort_and_cancel(self):
        self.append("A", 15)
        for count in (1, 18):
            self.assertTrue(self.tables.begin_append("A", count))
            self.tables.abort("A")
            self.assertEqual(self.tables.filled_positions("A"), 15)
            self.assertEqual(self.tables.block_ids("A"), (0,))
            self.assertEqual(self.pool.allocator.free_count, 3)
        self.assertTrue(self.tables.begin_append("A", 34))
        self.tables.release("A")
        self.assertEqual(self.pool.assigned_bytes, 0)
        with self.assertRaises(KeyError):
            self.tables.release("A")
        self.tables.create("A")
        self.assertEqual(self.tables.filled_positions("A"), 0)
        self.assertEqual(self.tables.block_ids("A"), ())

    def test_invalid_transitions(self):
        with self.assertRaises(ValueError):
            self.tables.create("A")
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.tables.begin_append("A", count)
        with self.assertRaises(RuntimeError):
            self.tables.abort("A")
        self.assertTrue(self.tables.begin_append("A", 1))
        with self.assertRaises(RuntimeError):
            self.tables.begin_append("A", 1)
        for index in (-1, 1, False, 0.5):
            with self.assertRaises(IndexError):
                self.tables.physical_block("A", index)
        self.write_and_commit("A", 1)
        with self.assertRaises(RuntimeError):
            self.tables.commit("A")
