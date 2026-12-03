"""tools/test_setup_ergo.py - Amazon Ergo's context choices (maya.py): the setup's context menu is the contexts
whose f16 KV cache fits beside the model - the 16 global layers keep every token, the 48 sliding-window ones a
window of 512 - so a 512 GB PC is offered 1M and a 62 GB one stops at 32K.  No GPU, no network.

    python -m unittest tools.test_setup_ergo -v
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import maya  # noqa: E402


class TheCache(unittest.TestCase):
    def test_the_size(self):
        self.assertAlmostEqual(maya.ergo_kv_gb(262144), 17.28, places=2)    # 256K
        self.assertAlmostEqual(maya.ergo_kv_gb(1048576), 68.82, places=2)   # 1M

    def test_the_window(self):
        # doubling the context doubles only the global layers' part: the sliding ones keep 512 tokens
        grow = maya.ergo_kv_gb(1048576) - maya.ergo_kv_gb(524288)
        self.assertLess(grow, maya.ergo_kv_gb(524288))
        self.assertAlmostEqual(grow, 512 * 1024 * 65536 / 1e9, places=3)


class TheOptions(unittest.TestCase):
    def test_a_big_pc(self):
        with patch.object(maya, "mem_gb", return_value=(512.0, 400.0)):
            got, rec = maya.ergo_context_options()
        self.assertEqual(got, maya.ERGO_CONTEXTS)          # 2K ... 1M, all of them
        self.assertEqual(rec, 1048576)                      # 1M is the recommended one
        self.assertEqual(maya.context_label(rec), "1M")

    def test_a_small_pc(self):
        with patch.object(maya, "mem_gb", return_value=(62.0, 40.0)):
            got, rec = maya.ergo_context_options()
        self.assertNotIn(1048576, got)                      # (the model streams: half the RAM to the KV cache)
        self.assertEqual(rec, 32768)                        # (the menu offers 256K, the answer stays 32K)
        self.assertIn(rec, got)

    def test_an_explicit_context_too_large(self):
        # the setup refuses it in one line (set_up_ergo's check): 1M alone needs more than this PC's RAM
        self.assertGreater(maya.ergo_kv_gb(1048576), 62.0 * 0.95)
        self.assertLess(maya.ergo_kv_gb(32768), 62.0 * 0.95)


if __name__ == "__main__":
    unittest.main()
