"""CPU-only tests for prefetch hook ownership. Run with PYTHONPATH=. python -m unittest bench.test_expert_prefetch."""

from contextlib import ExitStack
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from inference.model.sm120_expert_offload import ExpertPrefetch


class HookOwnershipTest(unittest.TestCase):
    def setUp(self):
        self.manager = ExpertPrefetch([()])
        self.block = torch.nn.Identity()
        self.block.register_forward_pre_hook(self.manager.start)
        self.block.register_forward_hook(self.manager.finish, always_call=True)
        self.input = SimpleNamespace(device=torch.device("cuda:0"))
        self.mocks = ExitStack()
        self.addCleanup(self.mocks.close)
        self.stream = self.mocks.enter_context(patch.object(torch.cuda, "Stream"))
        self.mocks.enter_context(patch.object(torch.cuda, "current_stream"))
        self.mocks.enter_context(patch.object(self.manager, "enqueue"))

    def test_competing_thread_cannot_release_active_forward(self):
        entered, finish = threading.Event(), threading.Event()
        failures = []

        def hold(x):
            entered.set()
            if not finish.wait(5):
                raise TimeoutError("Test did not release the successful invocation")
            return x

        self.block.forward = hold

        def invoke():
            try:
                self.block(self.input)
            except BaseException as exc:
                failures.append(exc)

        worker = threading.Thread(target=invoke)
        worker.start()
        try:
            self.assertTrue(entered.wait(5))
            with self.assertRaisesRegex(RuntimeError, "already active"):
                self.block(self.input)
            self.assertTrue(self.manager.guard.locked())
            self.assertEqual(len(self.manager.slots), 2)
        finally:
            finish.set()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertFalse(failures)
        self.assertFalse(self.manager.guard.locked())

    def test_nested_attempt_does_not_pop_outer_owner(self):
        def recurse(x):
            with self.assertRaisesRegex(RuntimeError, "already active"):
                self.block(x)
            self.assertTrue(self.manager.guard.locked())
            self.assertEqual(len(self.manager.slots), 2)
            return x

        self.block.forward = recurse
        self.assertIs(self.block(self.input), self.input)
        self.assertFalse(self.manager.guard.locked())

    def test_setup_and_forward_failures_allow_retry(self):
        self.stream.side_effect = RuntimeError("injected allocation failure")
        with self.assertRaisesRegex(RuntimeError, "injected allocation failure"):
            self.block(self.input)
        self.assertFalse(self.manager.guard.locked())
        self.stream.side_effect = None
        with patch.object(self.block, "forward", side_effect=ValueError("injected compute failure")):
            with self.assertRaisesRegex(ValueError, "injected compute failure"):
                self.block(self.input)
        self.assertFalse(self.manager.guard.locked())
        self.assertIs(self.block(self.input), self.input)
        self.assertFalse(self.manager.guard.locked())


if __name__ == "__main__":
    unittest.main()
