import unittest
import weakref
from contextlib import closing

import torch

from engine.model_runner import ModelRunner
from engine.block_cache import BlockCacheManager
from engine.kv_block_pool import KVBlockPool
from engine.kv_cache_calculator import KVCacheCalculator
from engine.kv_cache_manager import KVCacheManager
from engine.request import RequestState
from engine.request_queue import RequestQueue


class TestGeneration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.runner = ModelRunner()
        cls.calc = KVCacheCalculator(cls.runner.model.config, cls.runner.model.dtype)

    @torch.inference_mode()
    def test_qwen_prefill_and_decode_kv_round_trip(self):
        model = self.runner.model
        inputs = self.runner.tokenize("What is the capital of France?")
        length = inputs["input_ids"].shape[1]
        pool = KVBlockPool(model.config, model.dtype, self.calc.bytes_for(64))
        pool.tables.create("A")
        output = model(**inputs, use_cache=True)
        for count in (length, 1):
            if count == 1:
                token = output.logits[:, -1:].argmax(dim=-1)
                output = model(input_ids=token, cache=output.cache, use_cache=True,
                               attention_mask=token.new_ones((1, length + 1)))
            self.assertTrue(pool.tables.begin_append("A", count))
            for i, layer in enumerate(output.cache.layers):
                pool.write_layer("A", i, layer.keys[:, :, -count:], layer.values[:, :, -count:])
            pool.tables.commit("A")
            for i, layer in enumerate(output.cache.layers):
                k, v = pool.gather_layer("A", i)
                self.assertTrue(torch.equal(k, layer.keys))
                self.assertTrue(torch.equal(v, layer.values))
                self.assertTrue(k.is_contiguous() and v.is_contiguous())
        pool.tables.release("A")
        self.assertEqual(pool.assigned_bytes, 0)

    def test_wait_then_retry_and_finish(self):
        prompt = "What is the capital of France?"
        req = self.runner.prepare_request(prompt, 32)
        manager = KVCacheManager(self.calc, self.calc.bytes_for(req.positions))
        manager.reserve("other", 1)
        self.assertEqual(self.runner.run_request(req, manager), RequestState.WAITING)
        self.assertIsNone(req.started_at)
        self.assertEqual(req.generated_ids, [])
        self.assertEqual(manager.reserved_bytes, self.calc.bytes_per_token)
        self.assertEqual(manager.allocated_bytes, 0)
        manager.release("other")
        self.assertEqual(self.runner.run_request(req, manager), RequestState.COMPLETED)
        self.assertEqual(req.generated_ids, self.runner.generate_reference(prompt, 32))
        self.assertLess(len(req.generated_ids), req.max_new_tokens)
        self.assertLessEqual(req.created_at, req.started_at)
        self.assertLessEqual(req.started_at, req.first_token_at)
        self.assertLessEqual(req.first_token_at, req.finished_at)
        self.assertEqual(manager.reserved_bytes, 0)
        self.assertEqual(manager.allocated_bytes, 0)
        with self.assertRaises(RuntimeError):
            self.runner.run_request(req, manager)

    def test_retained_forward_error_releases_cache(self):
        req = self.runner.prepare_request("Hello", 3)
        manager = KVCacheManager(self.calc, self.calc.bytes_for(req.positions))
        queue = RequestQueue(self.runner, manager, 1)
        queue.submit(req)
        refs = []

        def interrupt_decode(model, args, kwargs):
            if req.generated_ids:
                refs.extend(weakref.ref(t) for layer in kwargs["cache"].layers
                            for t in (layer.keys, layer.values))
                raise RuntimeError("Injected decode error")

        # Keep the exception alive like a failed future or a logging system.
        errors = []
        with self.runner.model.register_forward_pre_hook(interrupt_decode, with_kwargs=True):
            try:
                queue.run_next()
            except RuntimeError as error:
                errors.append(error)
        self.assertEqual([str(e) for e in errors], ["Injected decode error"])
        self.assertEqual(req.state, RequestState.FAILED)
        self.assertEqual(len(refs), 48)
        self.assertEqual(manager.reserved_bytes, 0)
        self.assertEqual(manager.allocated_bytes, 0)
        self.assertEqual(sum(ref() is not None for ref in refs), 0)
        retry = self.runner.prepare_request(req.prompt, req.max_new_tokens)
        queue.submit(retry)
        self.assertIs(queue.run_next(), retry)
        self.assertEqual(retry.generated_ids, self.runner.generate_reference(req.prompt, 3))
        self.assertEqual(req.generated_ids, retry.generated_ids[:1])

    def test_repeated_pressure_and_recovery(self):
        prompts = ["Count from 1 to 100.", "What is the capital of France?"]
        expected = {p: self.runner.generate_reference(p, 3) for p in prompts}
        capacity = max(self.runner.prepare_request(p, 3).positions for p in prompts)
        manager = KVCacheManager(self.calc, self.calc.bytes_for(capacity))
        queue = RequestQueue(self.runner, manager, 2)
        for cycle in range(12):
            prompt = prompts[cycle % 2]
            req = self.runner.prepare_request(prompt, 3)
            survivor = self.runner.prepare_request(prompts[1 - cycle % 2], 3)
            self.assertTrue(manager.reserve("blocker", capacity - req.positions + 1))
            manager.allocate("blocker", self.runner.model)
            queue.submit(req)
            queue.submit(survivor)
            self.assertIsNone(queue.run_next())
            self.assertEqual(req.generated_ids, [])
            self.assertEqual(manager.available_bytes, self.calc.bytes_for(req.positions - 1))
            manager.release("blocker")
            refs = []

            def track(model, args, kwargs):
                if not refs:
                    refs.extend(weakref.ref(t) for layer in kwargs["cache"].layers
                                for t in (layer.keys, layer.values))

            def observe(token_id):
                self.assertLessEqual(manager.allocated_bytes, manager.reserved_bytes)
                self.assertLessEqual(manager.reserved_bytes, manager.budget_bytes)
                self.assertEqual(manager.filled_positions,
                                 len(current.prompt_ids) + len(current.generated_ids) - 1)
                if current is req and cycle % 3 == 0:
                    req.cancel()
                if current is req and cycle % 3 == 1:
                    raise RuntimeError("Injected stream failure")

            with self.runner.model.register_forward_pre_hook(track, with_kwargs=True):
                for current in (req, survivor):
                    refs.clear()
                    if current is req and cycle % 3 == 1:
                        with self.assertRaisesRegex(RuntimeError, "Injected stream failure"):
                            queue.run_next(observe)
                    else:
                        self.assertIs(queue.run_next(observe), current)
                    state = RequestState.COMPLETED
                    if current is req:
                        state = (RequestState.CANCELLED, RequestState.FAILED,
                                 RequestState.COMPLETED)[cycle % 3]
                    self.assertEqual(current.state, state)
                    ids = expected[current.prompt]
                    self.assertEqual(current.generated_ids,
                                     ids if state == RequestState.COMPLETED else ids[:1])
                    self.assertEqual(len(refs), 48)
                    self.assertTrue(all(ref() is None for ref in refs))
                    self.assertEqual(manager.reserved_bytes, 0)
                    self.assertEqual(manager.allocated_bytes, 0)
            self.assertEqual(queue.waiting_count, 0)

    def test_fifo_under_real_cache_pressure(self):
        first = self.runner.prepare_request("What is the capital of France?", 32)
        second = self.runner.prepare_request("Hello", 2)
        manager = KVCacheManager(self.calc, self.calc.bytes_for(first.positions))
        queue = RequestQueue(self.runner, manager, max_waiting=2)
        manager.reserve("other", 1)
        manager.allocate("other", self.runner.model)
        for req in (first, second):
            self.assertEqual(queue.submit(req), RequestState.WAITING)
        self.assertTrue(manager.can_reserve(second.positions))
        self.assertIsNone(queue.run_next())
        self.assertEqual(queue.waiting_count, 2)
        self.assertIsNone(first.started_at)
        self.assertIsNone(second.started_at)
        self.assertEqual(manager.allocated_bytes, self.calc.bytes_per_token)
        manager.release("other")

        def check_budget(token_id):
            self.assertEqual(manager.allocated_bytes, manager.reserved_bytes)
            self.assertLessEqual(manager.reserved_bytes, manager.budget_bytes)

        for req in (first, second):
            self.assertIs(queue.run_next(check_budget), req)
            self.assertEqual(req.state, RequestState.COMPLETED)
            self.assertEqual(req.generated_ids, self.runner.generate_reference(
                req.prompt, req.max_new_tokens))
            self.assertEqual(manager.allocated_bytes, 0)
            self.assertEqual(manager.reserved_bytes, 0)
        self.assertIsNone(queue.run_next())

    def test_queue_rejections_and_cancellation(self):
        req = self.runner.prepare_request("Hello", 2)
        manager = KVCacheManager(self.calc, self.calc.bytes_for(req.positions))
        queue = RequestQueue(self.runner, manager, max_waiting=1)
        queue.submit(req)
        with self.assertRaises(ValueError):
            queue.submit(req)
        for limit, reason in [(3, "exceeds_kv_budget"), (2, "queue_full")]:
            other = self.runner.prepare_request("Hello", limit)
            self.assertEqual(queue.submit(other), RequestState.REJECTED)
            self.assertEqual(other.error, reason)
            self.assertIsNone(other.started_at)
            self.assertIsNotNone(other.finished_at)
        empty = self.runner.prepare_request("Hello", 0)
        self.assertEqual(queue.submit(empty), RequestState.COMPLETED)
        req.cancel()
        replacement = self.runner.prepare_request("Hello", 1)
        self.assertEqual(queue.submit(replacement), RequestState.WAITING)
        self.assertIs(queue.run_next(), replacement)
        self.assertEqual(req.generated_ids, [])
        self.assertEqual(queue.waiting_count, 0)
        self.assertEqual(manager.reserved_bytes, 0)

    def test_queue_survives_worker_error(self):
        manager = KVCacheManager(self.calc, self.calc.bytes_for(128))
        queue = RequestQueue(self.runner, manager, max_waiting=1)
        first = self.runner.prepare_request("Hello", 2)
        next_req = self.runner.prepare_request("Goodbye", 1)
        queue.submit(first)

        def fail(token_id):
            self.assertEqual(queue.submit(next_req), RequestState.WAITING)
            raise RuntimeError("Stream closed")

        with self.assertRaisesRegex(RuntimeError, "Stream closed"):
            queue.run_next(fail)
        self.assertEqual(first.state, RequestState.FAILED)
        self.assertEqual(manager.allocated_bytes, 0)
        self.assertIs(queue.run_next(), next_req)
        self.assertEqual(next_req.state, RequestState.COMPLETED)
        self.assertEqual(manager.reserved_bytes, 0)

    def test_static_storage_reused_from_prefill_through_eos(self):
        req = self.runner.prepare_request("What is the capital of France?", 32)
        budget = self.calc.bytes_for(req.positions)
        manager = KVCacheManager(self.calc, budget)
        snapshots = []
        lengths = []
        refs = []

        def before_forward(model, args, kwargs):
            cache = kwargs["cache"]
            snapshots.append(manager.storage_sizes(cache))
            if not refs:
                self.assertEqual(manager.filled_positions, 0)
                refs.extend(weakref.ref(t) for layer in cache.layers
                            for t in (layer.keys, layer.values))

        def after_token(token_id):
            self.assertEqual(manager.allocated_bytes, budget)
            lengths.append(manager.filled_positions)

        with self.runner.model.register_forward_pre_hook(before_forward, with_kwargs=True):
            self.runner.run_request(req, manager, after_token)

        self.assertEqual(len(snapshots[0]), 48)
        self.assertTrue(all(s == snapshots[0] for s in snapshots))
        self.assertEqual(lengths, list(range(36, 44)))
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(manager.allocated_bytes, 0)
        self.assertEqual(manager.filled_positions, 0)

    def test_reject_mismatched_precision_before_allocating(self):
        wrong = KVCacheCalculator(self.runner.model.config, torch.float16)
        manager = KVCacheManager(wrong, wrong.bytes_for(1024))
        req = self.runner.prepare_request("Hello", 1)
        with self.assertRaisesRegex(ValueError, "loaded model"):
            self.runner.run_request(req, manager)
        self.assertEqual(req.state, RequestState.FAILED)
        self.assertEqual(manager.reserved_bytes, 0)
        self.assertEqual(manager.allocated_bytes, 0)

    def test_two_live_caches_have_disjoint_storage(self):
        manager = KVCacheManager(self.calc, self.calc.bytes_for(96))
        self.assertTrue(manager.reserve("A", 32))
        self.assertTrue(manager.reserve("B", 64))
        a = manager.storage_sizes(manager.allocate("A", self.runner.model))
        b = manager.storage_sizes(manager.allocate("B", self.runner.model))
        self.assertTrue(a.keys().isdisjoint(b))
        self.assertEqual(manager.allocated_bytes, manager.budget_bytes)
        with self.assertRaises(ValueError):
            manager.allocate("A", self.runner.model)
        manager.release("A")
        self.assertEqual(manager.allocated_bytes, self.calc.bytes_for(64))
        manager.release("B")
        self.assertEqual(manager.allocated_bytes, 0)

    def test_cancel_during_generation(self):
        req = self.runner.prepare_request("Count from 1 to 100.", 8)
        manager = KVCacheManager(self.calc, self.calc.bytes_for(req.positions))

        def stop_after_two(token_id):
            self.assertEqual(manager.available_bytes, 0)
            if len(req.generated_ids) == 2:
                req.cancel()

        self.assertEqual(self.runner.run_request(req, manager, stop_after_two),
                         RequestState.CANCELLED)
        req.cancel()
        self.assertEqual(req.generated_ids, self.runner.generate_reference(req.prompt, 2))
        self.assertEqual(manager.reserved_bytes, 0)
        self.assertEqual(manager.allocated_bytes, 0)

    def test_callback_failure_releases_reservation(self):
        manager = KVCacheManager(self.calc, self.calc.bytes_for(1024))
        req = self.runner.prepare_request("Hello", 4)

        def fail(token_id):
            raise RuntimeError("Output stream closed")

        with self.assertRaisesRegex(RuntimeError, "Output stream closed"):
            self.runner.run_request(req, manager, fail)
        self.assertEqual(req.state, RequestState.FAILED)
        self.assertEqual(req.error, "Output stream closed")
        self.assertEqual(len(req.generated_ids), 1)
        self.assertEqual(manager.reserved_bytes, 0)
        self.assertEqual(manager.allocated_bytes, 0)

    def test_no_allocation_before_start_or_for_zero_output(self):
        manager = KVCacheManager(self.calc, 0)
        req = self.runner.prepare_request("Hello", 1)
        req.cancel()
        self.assertEqual(req.state, RequestState.CANCELLED)
        with self.assertRaises(RuntimeError):
            req.record_token(1)
        empty = self.runner.prepare_request("Hello", 0)
        self.assertEqual(self.runner.run_request(empty, manager), RequestState.COMPLETED)
        self.assertIsNone(empty.first_token_at)
        self.assertEqual(empty.generated_ids, [])
        self.assertEqual(manager.reserved_bytes, 0)

    @torch.inference_mode()
    def test_block_forward_rollback_and_retry(self):
        model = self.runner.model
        manager = BlockCacheManager(model, self.calc.bytes_for(48), block_size=4)
        self.assertTrue(manager.reserve("A", 40))
        cache = manager.allocate("A", model)
        inputs = self.runner.tokenize("What is the capital of France?")
        with cache.forward_step(36):
            out = model(**inputs, cache=cache, use_cache=True)
        token = out.logits[:, -1:].argmax(-1)
        mask = token.new_ones((1, 37))
        before = manager.pool.gather_layer("A", 0)

        def interrupt(module, args, result):
            self.assertEqual(cache.get_seq_length(), 36)
            self.assertEqual(manager.pool.tables.capacity("A"), 40)
            raise RuntimeError("Injected middle-layer failure")

        with model.model.layers[11].register_forward_hook(interrupt):
            with self.assertRaisesRegex(RuntimeError, "middle-layer failure"):
                with cache.forward_step(1):
                    model(input_ids=token, attention_mask=mask, cache=cache, use_cache=True)
        self.assertEqual(cache.get_seq_length(), 36)
        self.assertEqual(manager.pool.tables.capacity("A"), 36)
        for old, current in zip(before, manager.pool.gather_layer("A", 0)):
            self.assertTrue(torch.equal(old, current))
        with cache.forward_step(1):
            out = model(input_ids=token, attention_mask=mask, cache=cache, use_cache=True)
        self.assertEqual(cache.get_seq_length(), 37)
        self.assertEqual([token.item(), out.logits[:, -1].argmax(-1).item()],
                         self.runner.generate_reference("What is the capital of France?", 2))
        manager.release("A")
        self.assertEqual(manager.assigned_bytes, 0)

    def test_shared_pool_pressure_and_reclamation(self):
        # 11 blocks guaranteed to the counter, 10 to the other active request.
        manager = BlockCacheManager(self.runner.model, self.calc.bytes_for(84), block_size=4)
        pool = manager.pool
        queue = RequestQueue(self.runner, manager, 1)
        cases = [("Count from 1 to 100.", 5), ("What is the capital of France?", 4),
                 ("What is the capital of Italy?", 4)]
        expected = [self.runner.generate_reference(*case) for case in cases]

        def verify_live(*requests):
            owned = set()
            for req in requests:
                ids = pool.tables.block_ids(req.request_id)
                self.assertTrue(owned.isdisjoint(ids))
                owned.update(ids)
                for block in ids:
                    self.assertEqual(pool.allocator.owner_of(block), req.request_id)
                self.assertEqual(pool.tables.filled_positions(req.request_id),
                                 len(req.prompt_ids) + len(req.generated_ids) - 1)
            self.assertEqual(len(owned), pool.allocator.assigned_count)
            self.assertLessEqual(manager.assigned_bytes, manager.reserved_bytes)
            self.assertLessEqual(manager.reserved_bytes, manager.budget_bytes)
            self.assertEqual(pool.free_bytes + pool.assigned_bytes, pool.allocated_bytes)

        for outcome in ("complete", "cancel", "fail"):
            with self.subTest(outcome=outcome):
                a, b, c = [self.runner.prepare_request(*case) for case in cases]
                with closing(self.runner.request_tokens(a, manager)) as first, \
                     closing(self.runner.request_tokens(b, manager)) as second:
                    next(first)
                    next(second)
                    verify_live(a, b)
                    self.assertEqual(manager.available_bytes, 0)
                    self.assertEqual(pool.allocator.free_count, 2)
                    queue.submit(c)
                    self.assertIsNone(queue.run_next())
                    self.assertEqual(c.state, RequestState.WAITING)
                    next(first)
                    next(second)
                    next(first)
                    verify_live(a, b)
                    self.assertEqual(pool.allocator.free_count, 0)
                    released = set(pool.tables.block_ids(b.request_id))
                    if outcome == "complete":
                        list(second)
                        self.assertEqual(b.state, RequestState.COMPLETED)
                        self.assertEqual(b.generated_ids, expected[1])
                    elif outcome == "cancel":
                        b.cancel()
                        self.assertEqual(list(second), [])
                        self.assertEqual(b.state, RequestState.CANCELLED)
                    else:
                        def interrupt(module, args, result):
                            raise RuntimeError("Injected shared-pool failure")
                        hook = self.runner.model.model.layers[11].register_forward_hook
                        with hook(interrupt), self.assertRaisesRegex(RuntimeError, "shared-pool"):
                            next(second)
                        self.assertEqual(b.state, RequestState.FAILED)
                    if outcome != "complete":
                        self.assertEqual(b.generated_ids, expected[1][:2])
                    verify_live(a)
                    self.assertEqual(pool.allocator.free_count, 10)
                    reused = set()

                    def check_reuse(token):
                        verify_live(a, c)
                        reused.update(pool.tables.block_ids(c.request_id))

                    self.assertIs(queue.run_next(check_reuse), c)
                    self.assertEqual(released, reused)
                    self.assertEqual(c.generated_ids, expected[2])
                    verify_live(a)
                    list(first)
                    self.assertEqual(a.generated_ids, expected[0])
                    self.assertEqual(a.state, RequestState.COMPLETED)
                self.assertEqual(manager.reserved_bytes, 0)
                self.assertEqual(manager.assigned_bytes, 0)
                self.assertEqual(pool.allocator.free_count, 21)
                self.assertEqual(queue.waiting_count, 0)

    def test_block_stream_close_reclaims_without_another_token(self):
        manager = BlockCacheManager(self.runner.model, self.calc.bytes_for(48))
        req = self.runner.prepare_request("Hello", 4)
        with closing(self.runner.request_tokens(req, manager)) as stream:
            next(stream)
            self.assertGreater(manager.assigned_bytes, 0)
        self.assertEqual(req.state, RequestState.CANCELLED)
        self.assertEqual(len(req.generated_ids), 1)
        self.assertEqual(manager.reserved_bytes, 0)
        self.assertEqual(manager.assigned_bytes, 0)

    def test_block_queue_rounding_and_cancel(self):
        req = self.runner.prepare_request("What is the capital of France?", 32)
        manager = BlockCacheManager(self.runner.model, self.calc.bytes_for(79))
        queue = RequestQueue(self.runner, manager, 2)
        self.assertEqual(queue.submit(req), RequestState.REJECTED)
        self.assertEqual(req.error, "exceeds_kv_budget")
        req = self.runner.prepare_request("What is the capital of France?", 12)
        queue.submit(req)
        self.assertIs(queue.run_next(lambda _: req.cancel()), req)
        self.assertEqual(req.state, RequestState.CANCELLED)
        self.assertEqual(manager.assigned_bytes, 0)
        self.assertEqual(manager.reserved_bytes, 0)

    def test_block_generation_fragmented_and_incremental(self):
        manager = BlockCacheManager(self.runner.model, self.calc.bytes_for(56), block_size=8)
        pool = manager.pool
        # Put block 0 last so the live request wraps around the pool.
        self.assertTrue(manager.reserve("warm", 1))
        warm = manager.allocate("warm", self.runner.model)
        with torch.inference_mode(), warm.forward_step(1):
            data = torch.zeros(1, 2, 1, 64)
            for i in range(24):
                warm.update(data, data, i)
        manager.release("warm")
        req = self.runner.prepare_request("Count from 1 to 100.", 17)
        snapshots = []

        def observe(token):
            snapshots.append((manager.filled_positions, pool.tables.block_ids(req.request_id)))
            self.assertLessEqual(manager.assigned_bytes, manager.reserved_bytes)
            self.assertLessEqual(manager.reserved_bytes, manager.budget_bytes)

        self.assertEqual(self.runner.run_request(req, manager, observe), RequestState.COMPLETED)
        self.assertEqual(req.generated_ids, self.runner.generate_reference(req.prompt, 17))
        self.assertEqual(snapshots[0], (39, (1, 2, 3, 4, 5)))
        self.assertEqual(snapshots[-1], (55, (1, 2, 3, 4, 5, 6, 0)))
        self.assertEqual(manager.assigned_bytes, 0)
        self.assertEqual(manager.reserved_bytes, 0)
        self.assertEqual(manager.allocated_bytes, self.calc.bytes_for(56))

    def test_greedy_output(self):

        cases = [
            ("What is the capital of France?", 32),
            ("What is 2 + 2?", 1),
            ("Count from 1 to 100.", 6),
            (
                "The sky is blue. " * 30
                + "What color is the sky?",
                12,
            ),
            ("Hello", 0),
        ]

        for prompt, limit in cases:
            with self.subTest(prompt=prompt, limit=limit):

                expected = self.runner.generate_reference(
                    prompt,
                    limit,
                )

                uncached = self.runner.generate_uncached(
                    prompt,
                    limit,
                )

                cached = self.runner.generate_cached(
                    prompt,
                    limit,
                )

                req = self.runner.prepare_request(prompt, limit)
                manager = KVCacheManager(self.calc, self.calc.bytes_for(req.positions))
                self.assertEqual(self.runner.run_request(req, manager), RequestState.COMPLETED)
                self.assertEqual(req.generated_ids, expected)
                self.assertEqual(manager.allocated_bytes, 0)

                blocks = BlockCacheManager(self.runner.model, self.calc.bytes_for(256))
                blocked = self.runner.prepare_request(prompt, limit)
                self.assertEqual(self.runner.run_request(blocked, blocks), RequestState.COMPLETED)
                self.assertEqual(blocked.generated_ids, expected)
                self.assertEqual(blocks.assigned_bytes, 0)
                self.assertEqual(blocks.reserved_bytes, 0)

                self.assertLessEqual(len(expected), limit)

                self.assertEqual(uncached, expected)
                self.assertEqual(cached, expected)
