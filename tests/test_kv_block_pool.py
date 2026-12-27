import unittest
from types import SimpleNamespace

import torch

from engine.kv_block_pool import KVBlockPool


QWEN = SimpleNamespace(
    num_hidden_layers=24, num_key_value_heads=2, hidden_size=896, num_attention_heads=14
)
BLOCK = 16 * 24 * 1024


class TestKVBlockPool(unittest.TestCase):
    def test_exact_budget_and_remainder(self):
        for budget in (0, BLOCK - 1, BLOCK, 2 * BLOCK + 17):
            with self.subTest(budget=budget):
                pool = KVBlockPool(QWEN, torch.float32, budget)
                count, remainder = divmod(budget, BLOCK)
                self.assertEqual(pool.shape, (count, 24, 2, 2, 16, 64))
                self.assertEqual(pool.capacity_positions, 16 * count)
                self.assertEqual(pool.unusable_bytes, remainder)
                self.assertEqual(pool.allocated_bytes, budget - remainder)
                with self.assertRaises(IndexError):
                    pool.layer_views(count, 0)

    def test_dtype_and_block_size(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            positions = 16 if dtype == torch.float32 else 32
            for size in (4, 8, 16, 32):
                pool = KVBlockPool(QWEN, dtype, BLOCK, size)
                self.assertEqual(pool.num_blocks, positions // size)
                self.assertEqual(pool.block_bytes, BLOCK * size // positions)
                self.assertLessEqual(pool.allocated_bytes, BLOCK)

    def test_writable_views_share_storage_without_overlap(self):
        pool = KVBlockPool(QWEN, torch.float32, 2 * BLOCK)
        keys, values = pool.layer_views(0, 0)
        self.assertEqual(keys.shape, (2, 16, 64))
        self.assertEqual(values.shape, keys.shape)
        self.assertTrue(keys.is_contiguous() and values.is_contiguous())
        base = keys.untyped_storage().data_ptr()
        keys[:, 15, :].fill_(7)
        values[:, 15, :].fill_(-3)
        for block in range(2):
            for layer in range(24):
                k, v = pool.layer_views(block, layer)
                for view in (k, v):
                    self.assertEqual(view.untyped_storage().data_ptr(), base)
                self.assertEqual(k.data_ptr() - base, block * BLOCK + layer * 2 * k.nbytes)
                self.assertEqual(v.data_ptr() - k.data_ptr(), k.nbytes)
                if block == layer == 0:
                    self.assertTrue((k[:, 15] == 7).all())
                    self.assertTrue((v[:, 15] == -3).all())
                    k, v = k[:, :15], v[:, :15]
                self.assertEqual(k.count_nonzero().item() + v.count_nonzero().item(), 0)

    def test_invalid_inputs_and_negative_indices(self):
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                KVBlockPool(QWEN, torch.float32, bad)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                KVBlockPool(QWEN, torch.float32, BLOCK, bad)
        with self.assertRaises(ValueError):
            KVBlockPool(QWEN, torch.int32, BLOCK)
        pool = KVBlockPool(QWEN, torch.float32, BLOCK)
        for block, layer in [(-1, 0), (0, -1), (0, 24), (False, 0), (0, 0.5)]:
            with self.assertRaises(IndexError):
                pool.layer_views(block, layer)
