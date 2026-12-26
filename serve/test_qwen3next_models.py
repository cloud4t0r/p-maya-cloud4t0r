# Project Maya - qwen3next
"""serve/test_qwen3next_models.py - Qwen3-Coder-Next on the Models page and in /api/pull: a config as the setup
writes it read back (the GGUF read in place, the trained context from its header, the settings shown, lookup drafting
only, no MTP/images/parallel), the settings written back as maya-qwen4moe's own flags, and its catalog rows and
download command.  Tiny header-only GGUFs stand in for the model; no GPU, no network, no engine.

    python -m unittest serve.test_qwen3next_models -v
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import model_pull
from serve import models as M

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import maya_quants as Q  # noqa: E402
import qwen3next_setup as Q3S  # noqa: E402
from serve import qwen4_tokenizer as QT  # noqa: E402

MODEL_FILE = "Qwen3-Coder-Next-UD-Q4_K_XL.gguf"


def gguf(path: Path, kv: dict, tensors: list) -> Path:
    def gstr(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
    for k, v in kv.items():
        out += gstr(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + gstr(v)
        else:
            out += struct.pack("<II", 4, int(v))
    for i, name in enumerate(tensors):
        out += gstr(name) + struct.pack("<IQIQ", 1, 4, 0, i * 32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def model_kv() -> dict:
    return {"general.architecture": "qwen3next", "general.name": "Qwen3-Coder-Next",
            "qwen3next.context_length": 262144, "qwen3next.block_count": 48, "qwen3next.expert_count": 512,
            "tokenizer.ggml.pre": "qwen2"}


def setup_config(root: Path, models_dir: Path, backend: str = "cuda", gpus=(0,), drafting: str = "lookup",
                 **more) -> tuple:
    model = models_dir / "Qwen3-Coder-Next"
    first = gguf(model / MODEL_FILE, model_kv(),
                 ["blk.0.attn_norm.weight", "blk.0.ffn_gate_inp.weight"])
    tok = model / "maya-qwen4moe" / "tokenizer"
    tok.mkdir(parents=True, exist_ok=True)
    (tok / "vocab.json").write_text("{}", encoding="utf-8")
    (tok / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    args = ["--serve", "--model", str(first), "--max-context", "32768", "--kv", "f16"]
    if backend in ("hip", "intel"):
        args += ["--backend", {"hip": "hip", "intel": "sycl"}[backend]]
    if len(gpus) > 1:
        args += ["--gpus", ",".join(str(i) for i in range(len(gpus)))]
    args += ["--drafting", drafting, "--cal-file",
             str(model / "maya-qwen4moe" / "qwen4moe-calibration-ud-q4_k_xl.txt")]
    cfg = {"exe": str(root / "build" / "maya-qwen4moe"), "backend": backend, "gpu": list(gpus), "args": args,
           "cwd": str(root), "tokenizer": str(tok), "chat_template": str(tok / "chat_template.jinja"),
           "model_name": "qwen3-coder-next", "port": 8080,
           "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
           "reasoning_effort": "none", "lookup_policy": "copy_edit",
           "installer": {"family": "qwen3next", "model": "qwen3next", "quant": "UD-Q4_K_XL",
                         "qwen3next_quant": "ud-q4_k_xl", "drafting": drafting,
                         "models_dir": str(models_dir), "model_dir": str(model),
                         "cal_file": str(model / "maya-qwen4moe" / "qwen4moe-calibration-ud-q4_k_xl.txt")}, **more}
    path = root / "maya-qwen3-coder-next-ud-q4_k_xl.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path, cfg


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.d = Path(self._td.name)
        self.root, self.models = self.d / "maya", self.d / "models"
        self.root.mkdir()
        self.models.mkdir()
        self.model = self.models / "Qwen3-Coder-Next"


class Reading(Base):
    def test_family_pack_and_trained_context(self):
        first = gguf(self.model / MODEL_FILE, model_kv(),
                     ["blk.0.attn_norm.weight", "blk.0.ffn_gate_inp.weight"])
        path, cfg = setup_config(self.root, self.models)
        self.assertEqual(M.family(cfg), "qwen3next")
        self.assertEqual(M.pack_of(cfg), self.model / "maya-qwen4moe")
        self.assertEqual(M.qwen4moe_gguf(cfg), first)
        self.assertEqual(M.trained_context_of(cfg), 262144)
        self.assertEqual(M.quant_label(cfg, path), "UD-Q4_K_XL")
        self.assertIsNone(M.missing(cfg))

    def test_the_settings_shown(self):
        setup_config(self.root, self.models)
        _, cfg = setup_config(self.root, self.models)
        s = M.settings_of(cfg)
        self.assertEqual((s["context"], s["gpus"], s["images"], s["parallel"], s["kv"], s["draft"]),
                         (32768, [0], False, 1, "f16", "lookup"))
        self.assertEqual((s["reserve_gb"], s["prefill_chunk"], s["cpu_threads"], s["ablate"]),
                         (None, None, None, False))
        self.assertEqual(M.qwen4moe_draft_of(["--drafting", "lookup"], "qwen3next"), "lookup")
        self.assertEqual(M.qwen4moe_draft_of(["--drafting", "off"], "qwen3next"), "none")
        self.assertEqual(M.qwen4moe_draft_of([], "qwen3next"), "lookup")
        c = M.choices(cfg)
        self.assertEqual((c["draft"], c["images"], c["kv"]), (["lookup", "none"], False, ["f16", "q8"]))
        self.assertIs(M.qwen4moe_has_mtp(cfg), False)
        self.assertEqual(M.ablate_choice(cfg)["available"], False)

    def test_intel_choices(self):
        _, cfg = setup_config(self.root, self.models, backend="intel", drafting="off")
        self.assertEqual(M.choices(cfg)["draft"], ["none"])
        self.assertEqual(M.settings_of(cfg)["draft"], "none")
        with self.assertRaisesRegex(ValueError, "not on Intel GPUs"):
            M.apply(cfg, {"draft": "lookup"})

    def test_the_page_figures(self):
        setup_config(self.root, self.models)
        path, _ = setup_config(self.root, self.models)
        gpus = [{"index": 0, "vram_gb": 32.0, "arch": "sm_80", "name": "Test GPU"}]
        with mock.patch.object(M, "machine_gpus", return_value=gpus), \
                mock.patch.object(M, "hy4_ram_gb", return_value=64.0), \
                mock.patch.object(M, "apu_gpu_gib", return_value=None):
            d = M.describe(path, None)
        self.assertEqual(d["family"], "qwen3next")
        self.assertEqual(d["context_range"]["max"], 262144)
        self.assertEqual(d["context_range"]["trained"], 262144)
        self.assertEqual(d["context_range"]["tested"], 32768)
        self.assertEqual(d["contexts"], list(Q3S.CONTEXTS))
        self.assertEqual(d["qwen4moe_kv_bytes"], {"f16": 24576, "q8": 13056})
        self.assertIn("qwen4moe_fit", d)
        self.assertEqual(d["qwen4moe_fit"]["f16"]["32768"]["mode"], "gpu+ram")


class Writing(Base):
    def test_unchanged_settings_change_nothing(self):
        setup_config(self.root, self.models)
        _, cfg = setup_config(self.root, self.models)
        self.assertEqual(M.apply(cfg, {})["args"], cfg["args"])
        self.assertEqual(M.apply(cfg, M.shown_settings(cfg))["args"], cfg["args"])

    def test_only_the_engines_own_flags(self):
        setup_config(self.root, self.models)
        _, cfg = setup_config(self.root, self.models, gpus=(0, 1))
        out = M.apply(cfg, {"context": 131072, "gpus": [1, 0, 2], "kv": "q8", "draft": "none", "reserve_gb": 2.5,
                            "prefill_chunk": 1024, "cpu_threads": 16})
        a = out["args"]
        self.assertEqual([M.flag(a, f) for f in ("--max-context", "--gpus", "--kv", "--drafting", "--reserve-gb",
                                                   "--prefill-chunk", "--cpu-threads")],
                         ["131072", "0,1,2", "q8", "off", "2.5", "1024", "16"])
        self.assertEqual(out["gpu"], [0, 1, 2])
        back = M.apply(out, {"gpus": [0], "kv": "f16", "draft": "lookup", "reserve_gb": None, "prefill_chunk": None,
                             "cpu_threads": None})
        b = back["args"]
        self.assertEqual([M.flag(b, f) for f in ("--max-context", "--gpus", "--kv", "--drafting", "--reserve-gb",
                                                   "--prefill-chunk", "--cpu-threads")],
                         ["131072", None, "f16", "lookup", None, None, None])
        self.assertEqual(back["gpu"], [0])

    def test_per_gpu_vram_reserve_lists(self):
        setup_config(self.root, self.models)
        _, cfg = setup_config(self.root, self.models, gpus=(0, 1))
        cfg["args"] += ["--reserve-gb", "0.5,1.0"]
        self.assertEqual(M.settings_of(cfg)["reserve_gb"], "0.5,1")   # (canonical: settings' number formatting)
        out = M.apply(cfg, M.shown_settings(cfg))
        self.assertEqual(M.flag(out["args"], "--reserve-gb"), "0.5,1")
        self.assertEqual(M.apply(out, M.shown_settings(out))["args"], out["args"])
        out = M.apply(cfg, {"reserve_gb": "0.5, 1.5"})
        self.assertEqual(M.flag(out["args"], "--reserve-gb"), "0.5,1.5")
        self.assertEqual(M.apply(out, M.shown_settings(out))["args"], out["args"])
        self.assertEqual(M.flag(M.apply(cfg, {"reserve_gb": 2.5})["args"], "--reserve-gb"), "2.5")
        self.assertEqual(M.flag(M.apply(cfg, {"reserve_gb": "0.5"})["args"], "--reserve-gb"), "0.5")
        self.assertNotIn("--reserve-gb", M.apply(cfg, {"reserve_gb": ""})["args"])
        for bad in ("0.5,", "x", "0.5,65", True):
            with self.assertRaises(ValueError, msg=bad):
                M.apply(cfg, {"reserve_gb": bad})

    def test_what_it_does_not_have_yet(self):
        setup_config(self.root, self.models)
        path, cfg = setup_config(self.root, self.models)
        with self.assertRaisesRegex(ValueError, "one request at a time"):
            M.apply(cfg, {"parallel": 2})
        with self.assertRaisesRegex(ValueError, "text only"):
            M.apply(cfg, {"images": True})
        M.apply(cfg, {"parallel": 1, "images": False})
        with self.assertRaisesRegex(ValueError, "KV cache: F16"):
            M.apply(cfg, {"kv": "fp8"})
        with self.assertRaisesRegex(ValueError, "Drafting: lookup"):
            M.apply(cfg, {"draft": "mtp"})
        for key, bad in (("reserve_gb", 65), ("prefill_chunk", 8), ("cpu_threads", 0)):
            with self.assertRaises(ValueError, msg=key):
                M.apply(cfg, {key: bad})

    def test_runs_from_includes_the_gguf(self):
        path, cfg = setup_config(self.root, self.models)
        runs = [Path(p) for p in M.runs_from(cfg)]
        self.assertIn((self.model / MODEL_FILE).resolve(), runs)
        self.assertIn((self.model / "maya-qwen4moe").resolve(), runs)


class Catalog(unittest.TestCase):
    ROWS = {"ud-iq1_s": {"name": "UD-IQ1_S", "download_gb": 21.51},
            "ud-q4_k_xl": {"name": "UD-Q4_K_XL", "download_gb": 49.61}}

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)

    def cat(self, backend="cuda", ccs=(70,), platform="linux", rows=None, on_cpu=False):
        with mock.patch.object(model_pull.sys, "platform", platform), \
                mock.patch.object(model_pull, "_qwen3next_downloads",
                                  return_value=self.ROWS if rows is None else rows), \
                mock.patch.object(model_pull, "_qwen4_on_cpu", return_value=on_cpu):
            return {m["id"]: m for m in model_pull.catalog(self.root, {}, {"backend": backend}, list(ccs),
                                                           other_sizes={}) if m["family"] == Q.QWEN3NEXT}

    def test_rows_where_the_setup_runs_it(self):
        c = self.cat()
        self.assertEqual(set(c), {"qwen3-coder-next-ud-iq1_s", "qwen3-coder-next-ud-q4_k_xl"})
        r = c["qwen3-coder-next-ud-q4_k_xl"]
        self.assertEqual((r["name"], r["group"], r["by"], r["size_gb"], r["installed"]),
                         ("Qwen3-Coder-Next · UD-Q4_K_XL", "other", "unsloth", 49.6, False))
        self.assertIn("text only; prompt-lookup drafting; one answer at a time", r["note"])
        self.assertEqual(set(self.cat(ccs=())), set(c))
        self.assertEqual(set(self.cat("hip", ())), set(c))
        self.assertEqual(set(self.cat("intel", ())), set(c))
        self.assertEqual(set(self.cat(platform="win32")), set(c))
        self.assertEqual(set(self.cat(ccs=(61,))), set(c))
        self.assertEqual(self.cat(ccs=(52,)), {})
        self.assertEqual(self.cat("metal", ()), {})
        self.assertEqual(self.cat(rows={}), {})

    def test_notes_say_where_it_computes(self):
        c = self.cat(on_cpu=True)
        self.assertIn("computed on the CPU for now", c["qwen3-coder-next-ud-q4_k_xl"]["note"])
        self.assertIn("an experiment on Intel GPUs", self.cat("intel", ())["qwen3-coder-next-ud-q4_k_xl"]["note"])

    def test_installed(self):
        cfg = {"exe": "/b/maya-qwen4moe", "args": [], "installer": {"family": "qwen3next", "quant": "UD-Q4_K_XL",
                                                                    "qwen3next_quant": "ud-q4_k_xl"}}
        (self.root / "maya-qwen3-coder-next-ud-q4_k_xl.json").write_text(json.dumps(cfg), encoding="utf-8")
        c = self.cat()
        self.assertEqual((c["qwen3-coder-next-ud-q4_k_xl"]["installed"],
                          c["qwen3-coder-next-ud-iq1_s"]["installed"]), (True, False))

    def test_the_setup_command(self):
        cmd = model_pull.setup_command("qwen3-coder-next-ud-q4_k_xl",
                                       {"installer": {"models_dir": "/m"}, "backend": "hip"})
        self.assertEqual(cmd[cmd.index("--model"):cmd.index("--download-model")],
                         ["--model", "qwen3-coder-next-ud-q4_k_xl"])
        self.assertEqual(cmd[-2:], ["--backend", "hip"])
        self.assertIn("--models-dir", cmd)

    def test_the_manifest_through_the_setups_reader(self):
        got = model_pull._qwen3next_downloads()
        self.assertEqual(len(got), 22)
        self.assertEqual(got["ud-q4_k_xl"]["name"], "UD-Q4_K_XL")
        self.assertAlmostEqual(got["ud-q4_k_xl"]["download_gb"], 49.60847872)


class Tokenizer(unittest.TestCase):
    def test_qwen2_pack_loads(self):
        goldens = ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json"
        v = json.loads(goldens.read_text(encoding="utf-8"))["vocabularies"]["qwen4"]
        tok = QT.Qwen4Tokenizer(v["tokens"], v["token_type"], v["merges"], "qwen2", v["meta"],
                                chat_template=Q3S.TEMPLATE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            pack = QT.write_pack_dir(tok, Path(td) / "tokenizer")
            got = QT.load_tokenizer(pack, pre_types=("qwen4", "qwen2"))
            self.assertIsInstance(got, QT.Qwen4Tokenizer)
            self.assertEqual(got.pre, "qwen2")


if __name__ == "__main__":
    unittest.main()
