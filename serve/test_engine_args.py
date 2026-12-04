"""serve/server.py's engine_args: with several GPUs it adds --layer-split for the engines that split by layers - not
for maya-ik2 (experts), maya-ergo (experts, cached across the cards) or maya-ling (one request at a time).

    python -m unittest serve.test_engine_args
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import engine_args  # noqa: E402


class LayerSplit(unittest.TestCase):
    def test_ergo_splits_experts_not_layers(self):
        cfg = {"exe": "/b/maya-ergo", "args": ["--model", "/m"], "gpu": [0, 1],
               "installer": {"family": "ergo"}}
        self.assertEqual(engine_args(cfg), ["--model", "/m"])

    def test_glm_still_splits_layers(self):
        cfg = {"exe": "/b/maya", "args": ["--glm-pack", "/p"], "gpu": [0, 1],
               "installer": {"family": "glm"}}
        self.assertEqual(engine_args(cfg), ["--glm-pack", "/p", "--layer-split", "auto"])

    def test_one_gpu_gets_none(self):
        cfg = {"exe": "/b/maya", "args": ["--glm-pack", "/p"], "gpu": [0], "installer": {"family": "glm"}}
        self.assertEqual(engine_args(cfg), ["--glm-pack", "/p"])


if __name__ == "__main__":
    unittest.main()
