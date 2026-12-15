# Project Maya - qwen3next
"""tools/test_setup_qwen3next.py - Qwen3-Coder-Next in the setup (maya.py's "qwen3next" family,
tools/qwen3next_setup.py), on a fake install: no network, no GPU, no engine build.

  - the 22 UD quants of unsloth's manifest, their setup ids, full names, file names and config stems;
  - the quant a PC is suggested and how it runs there (fit verdicts, never refused);
  - --model / --qwen3next-quant parsing and the setup's model list;
  - set_up_qwen3next from the PC check to the config on a tiny GGUF: the config's arguments (lookup drafting,
    no MTP/PLE/vision, calibration store, F16 cache by default), its installer record and sampling;
  - the tokenizer's qwen2 pre-tokenizer through serve/qwen4_tokenizer.py.

    python -m unittest tools.test_setup_qwen3next -v
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "serve")]

import maya  # noqa: E402
import maya_quants as Q  # noqa: E402
import qwen3next_setup as Q3S  # noqa: E402

REPO = "unsloth/Qwen3-Coder-Next-GGUF"
REV = "ce09c67b53bc8739eef83fe67b2f5d293c270632"


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, kvs: list, tensors: list) -> Path:
    """A GGUF v3 header (u32, string and bool values; one-dimensional F32 tensor infos), no tensor data."""
    out = bytearray(b"GGUF") + struct.pack("<Iqq", 3, len(tensors), len(kvs))
    for key, value in kvs:
        out += _s(key)
        if isinstance(value, bool):
            out += struct.pack("<I?", 7, value)
        elif isinstance(value, str):
            out += struct.pack("<I", 8) + _s(value)
        else:
            out += struct.pack("<II", 4, int(value))
    for name in tensors:
        out += _s(name) + struct.pack("<IqIQ", 1, 4, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def args(**kw) -> SimpleNamespace:
    base = dict(model=None, qwen3next_quant=None, qwen4moe_quant=None, qwen_quant=None, hy4_quant=None,
                mm3_quant=None, ds4_quant=None, ling_quant=None, ik2_quant=None, qwen4moe_kv=None,
                model_dir=None, models_dir=None, gguf_dir=None, draft=None, backend="cuda", yes=True, check=False,
                port=None, host=None, api_key=None, env=[], no_vision=False, context=None, gpus=None, gpu=None,
                nvcc=None, host_compiler=None, repack=False, rebuild=False, parallel=None, drafting=None,
                force_fit=False, download_model=False, vram_reserve_mib=None)
    base.update(kw)
    return SimpleNamespace(**base)


def said(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            got = fn(*a, **k)
        except SystemExit as e:
            got = e
    return got, out.getvalue()


class TempDir(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.addCleanup(self._td.cleanup)


class Names(TempDir):
    def test_manifest_quants(self):
        man = Q3S.load_manifest()
        self.assertTrue(Q3S.published(man))
        self.assertEqual(man["repo"], REPO)
        self.assertEqual(man["revision"], REV)
        self.assertEqual(len(Q3S.listed(man)), 22)
        self.assertEqual(Q3S.DEFAULT_QUANT, "UD-Q4_K_XL")
        self.assertIn("UD-Q4_K_XL", Q3S.listed(man))
        self.assertAlmostEqual(Q3S.main_gb(man, "UD-Q4_K_XL"), 49.60847872)
        self.assertEqual(Q3S.download_gb(man, "UD-Q4_K_XL"), Q3S.main_gb(man, "UD-Q4_K_XL"))
        p = Q3S.plan(man, "ud-q4_k_xl", self.root)
        self.assertEqual(p["first"].name, "Qwen3-Coder-Next-UD-Q4_K_XL.gguf")
        self.assertTrue(all(w.role == "part" for w in p["wants"]))

    def test_every_quant_resolves(self):
        for name in Q3S.QUANT_NAMES:
            key = name.lower()
            with self.subTest(quant=name):
                self.assertEqual(Q3S.key_of(name), key)
                self.assertEqual(Q3S.key_of(f"qwen3-coder-next-{key}"), key)
                self.assertEqual(Q3S.key_of(f"Qwen3-Coder-Next-{name}.gguf"), key)
                self.assertEqual(Q3S.key_of(f"{REPO}:{name}"), key)
                self.assertEqual(Q.resolve(f"qwen3-coder-next-{key}"), ("qwen3next", key))
                self.assertEqual(Q.setup_id("qwen3next", key), f"qwen3-coder-next-{key}")
                self.assertEqual(Q.full_name("qwen3next", key), f"Qwen3-Coder-Next-{name}")
                self.assertEqual(Q.config_stem("qwen3next", key), f"maya-qwen3-coder-next-{key}")
                self.assertEqual(Q3S.resolve(f"Qwen3-Coder-Next-{name}.gguf"), ("qwen3next", key))
                self.assertEqual(Q.shown("qwen3next", key), f"Qwen3-Coder-Next · {name}")
        self.assertIsNone(Q3S.key_of("not-a-quant"))
        self.assertEqual(Q.resolve("qwen3-coder-next"), ("qwen3next", None))
        self.assertEqual(Q.resolve("Qwen3-Coder-Next"), ("qwen3next", None))

    def test_config_family_and_defaults(self):
        cfg = {"exe": str(self.root / "build" / "maya-qwen4moe"), "model_name": "qwen3-coder-next",
               "args": ["--model", "/models/Qwen3-Coder-Next-UD-Q4_K_XL.gguf", "--drafting", "lookup"],
               "installer": {"family": "qwen3next", "model": "qwen3next", "quant": "UD-Q4_K_XL",
                             "qwen3next_quant": "ud-q4_k_xl"}}
        self.assertEqual(Q.family_of(cfg), "qwen3next")
        self.assertEqual(Q.config_key(cfg), "ud-q4_k_xl")
        self.assertEqual(Q.tier_of(cfg), "UD-Q4_K_XL")
        self.assertEqual(Q.model_defaults(cfg), ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "none"))
        self.assertEqual(Q3S.defaults(cfg["installer"])[1], "none")


class Suggestion(unittest.TestCase):
    def test_fit_verdicts_never_refuse(self):
        man = Q3S.load_manifest()
        self.assertEqual(Q3S.suggested_gguf(man, [32.0], 64.0, 8192, "f16"), "UD-IQ2_M")
        self.assertEqual(Q3S.suggested_gguf(man, [16.0], 64.0, 8192, "f16"), "UD-Q4_K_XL")
        self.assertEqual(Q3S.suggested_gguf(man, [128.0], 64.0, 8192, "f16"), "UD-Q8_K_XL")
        self.assertEqual(Q3S.suggested_gguf(man, [], 16.0, 8192, "f16"), "UD-TQ1_0")
        self.assertEqual(Q3S.suggested_gguf(man, [], 64.0, 8192, "f16"), "UD-Q4_K_XL")
        v = Q3S.fit_verdict("ud-q4_k_xl", [64.0], 64.0, 8192, "f16")
        self.assertEqual(v["mode"], "gpu")
        v = Q3S.fit_verdict("ud-q4_k_xl", [12.0], 64.0, 8192, "f16")
        self.assertEqual(v["mode"], "gpu+ram")
        v = Q3S.fit_verdict("ud-q4_k_xl", [4.0], 8.0, 8192, "f16")
        self.assertEqual(v["mode"], "drive")
        self.assertTrue(v["runs"])
        self.assertIsNone(Q3S.fit_verdict(None, [32.0], 64.0, 8192, "f16")["mode"])
        notes = Q3S.context_notes([32.0], 64.0, "ud-q4_k_xl", "f16")
        self.assertEqual(sorted(notes), list(Q3S.CONTEXTS))
        self.assertTrue(all("cache" in s for s in notes.values()))
        self.assertEqual(Q3S.cache_bytes(8192, "f16") // 8192 >= 24576, True)
        self.assertLess(Q3S.cache_bytes(8192, "q8"), Q3S.cache_bytes(8192, "f16"))


class Menu(TempDir):
    def test_model_option_and_family(self):
        a = args(model="qwen3-coder-next-ud-q4_k_xl")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.qwen3next_quant), (maya.QWEN3NEXT, "ud-q4_k_xl"))
        self.assertEqual(maya.choose_family(a, {}), "qwen3next")
        a = args(qwen3next_quant="UD-Q4_K_XL")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(maya.choose_family(a, {}), "qwen3next")
        a = args(model="qwen3-coder-next-ud-q4_k_xl", qwen3next_quant="UD-Q6_K")
        why = maya.model_option(a)
        self.assertIn("give one of them", why)

    def test_the_model_list_has_it(self):
        seen = {}

        def pick(question, intro, opts, default, yes, *x):
            seen["opts"] = opts
            seen["default"] = default
            return default
        with mock.patch.object(maya, "choose", pick):
            maya.choose_family(args(), {})
        names = [o[0] for o in seen["opts"]]
        self.assertIn("Qwen3-Coder-Next", names)
        self.assertEqual(names.index("Qwen3-Coder-Next"), names.index("Qwen4-35B-A3B") + 1)
        self.assertEqual(seen["default"], names.index("Qwen4-35B-A3B"))

    def test_check_preview_mentions_qwen3next(self):
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0}]}
        with mock.patch.object(maya, "qwen4_host", return_value={
                "vrams": [32.0], "ram_gb": 64.0, "unified": False, "ram_total_gb": 64.0, "disk_free_gb": 1000.0,
                "model_dir": None}):
            got, out = said(maya.qwen3next_check_preview, args(model="qwen3-coder-next-ud-q4_k_xl"), pc)
        self.assertNotIsInstance(got, SystemExit)
        self.assertIn("Qwen3-Coder-Next: suggested", out)


class FakeInstall(TempDir):
    def setUp(self):
        super().setUp()
        self.models = self.root / "models"
        d = self.models / "Qwen3-Coder-Next"
        self.first = write_gguf(d / "Qwen3-Coder-Next-UD-Q4_K_XL.gguf", [
            ("general.architecture", "qwen3next"), ("general.name", "Qwen3-Coder-Next"),
            ("qwen3next.block_count", 48), ("qwen3next.expert_count", 512),
            ("qwen3next.context_length", 262144), ("tokenizer.ggml.pre", "qwen2")],
            ["blk.0.attn_norm.weight", "blk.0.ffn_gate_inp.weight"])
        data = self.first.read_bytes()
        self.man = {"repo": REPO, "revision": REV, "license": "Apache-2.0",
                    "files": {self.first.name: [len(data), hashlib.sha256(data).hexdigest()]},
                    "quants": {"UD-Q4_K_XL": {"folder": "", "files": {
                        self.first.name: [len(data), hashlib.sha256(data).hexdigest()]}}}}
        self.d = d

    def run_setup(self, a, pc=None, prev=None):
        repo = self.root / "repo"
        repo.mkdir(exist_ok=True)
        exe = repo / "build" / "maya-qwen4moe"
        built = []

        def build_step(a_, pc_, llama, target="maya"):
            built.append((target, pc_.get("backend")))
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_text('#!/bin/sh\nif [ "$1" = "--backends" ]; then echo "cpu cuda"; exit 0; fi\n'
                           'if [ "$1" = "--version" ]; then echo "maya-qwen4moe test"; exit 0; fi\nexit 2\n',
                           encoding="utf-8")
            exe.chmod(0o755)
            return {"lib_dirs": []}

        def tokenizer(first, out, own_template=None, again=False):
            t = Path(out) / "tokenizer"
            t.mkdir(parents=True, exist_ok=True)
            (t / "vocab.json").write_text("{}", encoding="utf-8")
            (t / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
            return t, f"tokenizer: {t}"

        pc = pc or {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0}], "archs": [70]}
        host = {"vrams": [g["vram_gb"] for g in pc["gpus"]], "ram_gb": 64.0, "unified": False,
                "ram_total_gb": 64.0, "disk_free_gb": 1000.0, "model_dir": None}
        with mock.patch.object(maya, "ROOT", repo), mock.patch.object(maya, "QWEN4_EXE", exe), \
                mock.patch.object(maya, "check_pc", return_value=pc), \
                mock.patch.object(maya, "qwen4_host", return_value=host), \
                mock.patch.object(maya, "mem_gb", return_value=(64.0, 60.0)), \
                mock.patch.object(maya, "tools_step", return_value=Path("/llama")), \
                mock.patch.object(maya, "build_step", build_step), \
                mock.patch.object(maya, "check_build_disk_space", return_value=None), \
                mock.patch.object(Q3S, "load_manifest", return_value=self.man), \
                mock.patch.object(Q3S, "tokenizer", tokenizer), \
                mock.patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")), \
                mock.patch.object(maya, "offer_download", mock.Mock(side_effect=AssertionError("download"))):
            got, out = said(maya.set_up_qwen3next, a, prev or {})
        return got, out, built

    def test_the_whole_setup(self):
        got, out, built = self.run_setup(args(models_dir=str(self.models), qwen3next_quant="ud-q4_k_xl"))
        self.assertEqual(built, [("maya-qwen4moe", "cuda")])
        self.assertIsInstance(got, Path, out)
        self.assertEqual(got.name, "maya-qwen3-coder-next-ud-q4_k_xl.json")
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--model") + 1], str(self.first))
        self.assertEqual(ar[ar.index("--backend") + 1], "cuda")
        self.assertEqual(ar[ar.index("--kv") + 1], "f16")
        self.assertEqual(ar[ar.index("--drafting") + 1], "lookup")
        self.assertIn("--cal-file", ar)
        for flag in ("--mtp", "--ple", "--mmproj"):
            self.assertNotIn(flag, ar)
        self.assertEqual(cfg["model_name"], "qwen3-coder-next")
        self.assertEqual(cfg["lookup_policy"], "copy_edit")
        self.assertEqual(cfg["reasoning_effort"], "none")
        self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual(cfg["installer"]["family"], "qwen3next")
        self.assertEqual(cfg["installer"]["model"], "qwen3next")
        self.assertEqual(cfg["installer"]["qwen3next_quant"], "ud-q4_k_xl")
        self.assertEqual(cfg["installer"]["quant"], "UD-Q4_K_XL")
        self.assertEqual(cfg["installer"]["drafting"], "lookup")
        self.assertEqual((cfg["backend"], cfg["gpu"]), ("cuda", [0]))
        self.assertIn("engram table: none; MTP: none; pictures: off", out)

    def test_drafting_off_and_q8_cache(self):
        got, out, _ = self.run_setup(args(models_dir=str(self.models), qwen3next_quant="ud-q4_k_xl",
                                          drafting="off", qwen4moe_kv="q8"))
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--drafting") + 1], "off")
        self.assertEqual(ar[ar.index("--kv") + 1], "q8")

    def test_intel_forces_plain_decoding(self):
        pc = {"backend": "intel", "gpus": [{"index": 0, "vram_gb": 16.0}], "archs": []}
        got, out, _ = self.run_setup(args(models_dir=str(self.models), qwen3next_quant="ud-q4_k_xl",
                                          backend="intel", drafting="lookup"), pc=pc)
        cfg = json.loads(got.read_text(encoding="utf-8"))
        ar = cfg["args"]
        self.assertEqual(ar[ar.index("--drafting") + 1], "off")
        self.assertEqual(cfg["env"]["SYCL_CACHE_PERSISTENT"], "1")


class Tokenizer(unittest.TestCase):
    def test_qwen2_pre_loader(self):
        import qwen4_tokenizer as QT
        self.assertIn("qwen2", QT.PRE_TYPES)
        self.assertEqual(QT._split("a\u0301", "qwen2"), ["a", "\u0301"])
        self.assertNotEqual(QT._split("a\u0301", "qwen2"), QT._split("a\u0301", "qwen35"))


if __name__ == "__main__":
    unittest.main()
