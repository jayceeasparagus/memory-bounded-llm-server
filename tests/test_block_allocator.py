import random
import unittest
from types import SimpleNamespace

import torch

from engine.block_allocator import BlockAllocator
from engine.kv_block_pool import KVBlockPool


class TestBlockAllocator(unittest.TestCase):
    def test_growth_exhaustion_and_reuse(self):
        alloc = BlockAllocator(8)
        self.assertEqual(alloc.allocate("A", 3), (0, 1, 2))
        self.assertEqual(alloc.allocate("B", 2), (3, 4))
        self.assertIsNone(alloc.allocate("C", 4))
        self.assertEqual(alloc.free_count, 3)
        alloc.free("A", (0, 1, 2))
        self.assertEqual(alloc.allocate("C", 4), (5, 6, 7, 0))
        self.assertEqual(alloc.allocate("B", 2), (1, 2))
        self.assertIsNone(alloc.allocate("A"))
        self.assertEqual(alloc.assigned_count, 8)

    def test_invalid_release_is_all_or_nothing(self):
        alloc = BlockAllocator(4)
        alloc.allocate("A", 2)
        alloc.allocate("B")
        for bad in (0, 2, 3, -1, 4, True, 1.0):
            with self.subTest(bad=bad), self.assertRaises((ValueError, IndexError)):
                alloc.free("A", [0, bad])
            self.assertEqual(alloc.free_count, 1)
            self.assertEqual([alloc.owner_of(i) for i in range(4)], ["A", "A", "B", None])
        alloc.free("A", (0, 1))
        with self.assertRaisesRegex(ValueError, "already free"):
            alloc.free("A", (0,))
        self.assertEqual(alloc.allocate("C", 3), (3, 0, 1))
        with self.assertRaisesRegex(ValueError, "another request"):
            alloc.free("A", (0,))

    def test_empty_and_invalid_inputs(self):
        self.assertIsNone(BlockAllocator(0).allocate("A"))
        alloc = BlockAllocator(1)
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                alloc.allocate("A", count)
        for owner in ("", None, 1):
            with self.assertRaises(ValueError):
                alloc.allocate(owner)
        self.assertEqual(alloc.free_count, 1)

    def test_pool_reuses_storage_without_moving_live_neighbor(self):
        config = SimpleNamespace(num_hidden_layers=24, num_key_value_heads=2,
                                 hidden_size=896, num_attention_heads=14)
        block = 16 * 24 * 1024
        pool = KVBlockPool(config, torch.float32, 2 * block + 17)
        alloc = pool.allocator
        a, = alloc.allocate("A")
        b, = alloc.allocate("B")
        addr = pool.layer_views(a, 0)[0].data_ptr()
        pool.layer_views(b, 0)[0].fill_(7)
        self.assertEqual(pool.free_bytes, 0)
        alloc.free("A", [a])
        self.assertEqual(pool.free_bytes, block)
        self.assertEqual(pool.assigned_bytes, block)
        c, = alloc.allocate("C")
        keys, _ = pool.layer_views(c, 0)
        self.assertEqual(keys.data_ptr(), addr)
        keys.fill_(3)
        self.assertTrue((pool.layer_views(b, 0)[0] == 7).all())
        alloc.free("B", [b])
        alloc.free("C", [c])
        self.assertEqual(pool.assigned_bytes, 0)
        self.assertEqual(pool.free_bytes, pool.allocated_bytes)
        self.assertEqual(pool.allocated_bytes, 2 * block)

    def test_seeded_churn(self):
        rng = random.Random(42)
        alloc = BlockAllocator(32)
        live = {}
        for _ in range(10_000):
            if live and rng.random() < 0.45:
                block = rng.choice(list(live))
                alloc.free(live.pop(block), [block])
            else:
                count = rng.randint(1, 6)
                owner = rng.choice("ABC")
                ids = alloc.allocate(owner, count)
                if len(live) + count > 32:
                    self.assertIsNone(ids)
                else:
                    self.assertEqual(len(ids), count)
                    for block in ids:
                        self.assertNotIn(block, live)
                        live[block] = owner
            self.assertEqual(alloc.free_count, 32 - len(live))
            self.assertEqual([alloc.owner_of(i) for i in range(32)],
                             [live.get(i) for i in range(32)])
        for block, owner in live.items():
            alloc.free(owner, [block])
        self.assertEqual(set(alloc.allocate("final", 32)), set(range(32)))
