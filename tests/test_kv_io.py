import unittest
from types import SimpleNamespace

import torch

from engine.kv_block_pool import KVBlockPool


class TestKVIO(unittest.TestCase):
    def setUp(self):
        config = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2,
                                 hidden_size=12, num_attention_heads=3)
        self.pool = KVBlockPool(config, torch.float32, 4 * 4 * 128, block_size=4)
        self.tables = self.pool.tables
        for owner in ("A", "B"):
            self.tables.create(owner)

    def data(self, count, base):
        return torch.arange(count * 8, dtype=torch.float32).reshape(1, 2, count, 4) + base

    def append(self, owner, data):
        self.assertTrue(self.tables.begin_append(owner, data.shape[2]))
        for layer in range(2):
            self.pool.write_layer(owner, layer, data + layer, -data - layer)
        self.tables.commit(owner)

    def check(self, owner, expected):
        for layer in range(2):
            k, v = self.pool.gather_layer(owner, layer)
            self.assertTrue(torch.equal(k, expected + layer))
            self.assertTrue(torch.equal(v, -expected - layer))
            k.zero_()
            self.assertTrue(torch.equal(self.pool.gather_layer(owner, layer)[0],
                                        expected + layer))

    def test_scattered_multiblock_append(self):
        a, b, more = self.data(3, 1), self.data(4, 100), self.data(8, 300)
        self.append("A", a)
        self.append("B", b)
        self.append("A", more)
        self.assertEqual(self.tables.block_ids("A"), (0, 2, 3))
        self.check("A", torch.cat((a, more), dim=2))
        self.check("B", b)
        for pos, physical in enumerate([0]*4 + [2]*4 + [3]*3):
            self.assertEqual(self.tables.address("A", pos), (physical, pos % 4))
        for pos in (-1, 11, 12, True, 0.5):
            with self.assertRaises(IndexError):
                self.tables.address("A", pos)

    def test_partial_write_abort_and_retry(self):
        a, more = self.data(3, 10), self.data(4, 200)
        self.append("A", a)
        self.assertTrue(self.tables.begin_append("A", 4))
        self.pool.write_layer("A", 0, more, -more)
        with self.assertRaises(RuntimeError):
            self.tables.commit("A")
        with self.assertRaises(RuntimeError):
            self.pool.write_layer("A", 0, more, -more)
        self.check("A", a)
        self.tables.abort("A")
        self.check("A", a)
        self.assertEqual(self.pool.allocator.free_count, 3)
        retry = self.data(2, 500)
        self.append("A", retry)
        self.check("A", torch.cat((a, retry), dim=2))

    def test_reuse_hides_stale_tail(self):
        self.append("A", self.data(16, 999))
        self.tables.release("A")
        self.check("B", self.data(0, 0))
        b = self.data(1, 15)
        self.append("B", b)
        self.assertEqual(self.tables.block_ids("B"), (0,))
        self.assertGreater(self.pool.layer_views(0, 0)[0][0, 1, 0].item(), 999)
        self.check("B", b)
        with self.assertRaises(IndexError):
            self.tables.address("B", 1)
        with self.assertRaises(KeyError):
            self.pool.gather_layer("A", 0)

    def test_write_validation(self):
        x = self.data(2, 1)
        with self.assertRaises(RuntimeError):
            self.pool.write_layer("A", 0, x, x)
        self.assertTrue(self.tables.begin_append("A", 2))
        for bad in (x.half(), x[0], x[:, :, :1], x.to("meta")):
            with self.assertRaises(ValueError):
                self.pool.write_layer("A", 0, x, bad)
        self.assertEqual(self.pool.layer_views(0, 0)[0].count_nonzero().item(), 0)
        self.tables.abort("A")
