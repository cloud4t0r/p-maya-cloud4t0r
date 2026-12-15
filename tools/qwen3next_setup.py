# Project Maya - qwen3next
"""Qwen3-Coder-Next's setup, for maya.py (the "qwen3next" family, the same maya-qwen4moe engine).

Qwen3-Coder-Next (Qwen/Qwen3-Coder-Next, architecture qwen3next: 80B with 3B active a token, 48 layers, 512 routed
experts and 10 a token) is the plain ancestor of Qwen4: no MTP block, no PLE/engram table, no QSA indexer, no
hyper-connections and no vision tower.  Its GGUF quants are unsloth's, read in place by maya-qwen4moe; its tokenizer
is Qwen2's (pre "qwen2").  This module holds what is this model's own - the download manifest, the quant names, the
fit figures and the config arguments - while maya.py runs the steps (the PC, the choices, the build, the download, the
config) as it does for Qwen4-35B-A3B (tools/qwen4moe_setup.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen4moe_setup as Q4  # noqa: E402

FAMILY = "qwen3next"
ENGINE = Q4.ENGINE
MODEL = "Qwen3-Coder-Next"
SHOWN = "Qwen3-Coder-Next"
MODEL_NAME = "qwen3-coder-next"
REPO = "unsloth/Qwen3-Coder-Next-GGUF"
LICENSE = "Apache-2.0"
MANIFEST = ROOT / "tools" / "qwen4" / "qwen3next_download.json"
TEMPLATE = ROOT / "tools" / "qwen3next" / "chat_template.jinja"
DIR = Q4.DIR
SOURCES = Q4.SOURCES
CAL_NAME = Q4.CAL_NAME
KEPT_FLAGS = Q4.KEPT_FLAGS

QUANT_NAMES = ("UD-TQ1_0", "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_M", "UD-Q2_K_XL", "UD-IQ3_XXS", "UD-IQ3_S",
               "UD-Q3_K_S", "UD-Q3_K_M", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M",
               "UD-Q4_K_XL", "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL")
QUANT_KEYS = {n.lower(): n for n in QUANT_NAMES}
OFFERED = QUANT_NAMES
DEFAULT_QUANT = "UD-Q4_K_XL"
SUGGESTED_TOP = "UD-Q8_K_XL"
CONTEXTS = (8192, 32768, 65536, 131072, 262144)
DEFAULT_CONTEXT = 131072
DEFAULT_KV = "f16"
KV_CHOICES = ("f16", "q8")
ROOM_GB = 5.8
KV_PER_32K = {"f16": 0.75, "q8": 0.40}
RAM_HEADROOM_GB = 6.0
APU_RAM_SHARE = 0.08
# Qwen/Qwen3-Coder-Next's card (temperature 1.0, top_p 0.95, top_k 20; no thinking mode)
DEFAULTS = ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}, "none")
SPARE_GB = 3.0

SPLIT_RX = Q4.SPLIT_RX
_ARCH = "qwen3next"


class Refused(Q4.Refused):
    """A setup that cannot go on: why, and what to do (maya.py's fail)."""


Pin = Q4.Pin
Want = Q4.Want


def load_manifest(path=None) -> dict:
    """The download manifest ({} when it is not there yet or cannot be read)."""
    try:
        data = json.loads(Path(path or MANIFEST).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def published(man: dict) -> bool:
    """Whether the setup may download from the manifest: it names the repo and the commit (40 hex digits)."""
    return bool(man.get("repo")) and bool(re.fullmatch(r"[0-9a-f]{40}", str(man.get("revision") or "")))


def key_of(text, model: str | None = None) -> str | None:
    """A quant key ("ud-q4_k_xl") from any Qwen3-Coder-Next name, id or file name, or None."""
    low = str(text or "").strip().lower()
    if low.startswith("hf.co/"):
        low = low[len("hf.co/"):]
    repo_prefix = f"{REPO.lower()}:"
    if low.startswith(repo_prefix):
        low = low[len(repo_prefix):]
    if low.endswith(".gguf"):
        low = low[:-5]
    for prefix in ("qwen3-coder-next-", "qwen3next-", "qwen3next_", f"{REPO.split('/')[-1].lower()}-"):
        if low.startswith(prefix):
            low = low[len(prefix):]
            break
    if low.startswith("qwen3-coder-next-"):
        low = low[len("qwen3-coder-next-"):]
    return low if low in QUANT_KEYS else None


def name_of(key) -> str | None:
    """The quant's name in the repo ("UD-Q4_K_XL") for its key, or None."""
    return QUANT_KEYS.get(str(key or "").strip().lower())


def maker_of(key) -> str:
    return "unsloth"


def is_fitq(key) -> bool:
    return False


def resolve(text) -> tuple | None:
    """(FAMILY, key) for a model/quant name on maya.py's command line, or None."""
    low = str(text or "").strip().lower().removeprefix("hf.co/")
    repo = REPO.lower()
    bare = (FAMILY, MODEL.lower(), "qwen3-coder", "qwen3next", "qwen/qwen3-coder-next", repo)
    if low in bare:
        return FAMILY, None
    if low.startswith(f"{repo}:"):
        k = key_of(low[len(repo) + 1:])
        return (FAMILY, k) if k else None
    k = key_of(low)
    return (FAMILY, k) if k else None


def setup_id(key) -> str:
    return f"qwen3-coder-next-{str(key).lower()}"


def full_name(key) -> str | None:
    n = name_of(key)
    return f"{MODEL}-{n}" if n else None


def config_stem(key) -> str:
    k = str(key).lower() if key else ""
    return f"maya-qwen3-coder-next-{k}" if k in QUANT_KEYS else "maya-qwen3-coder-next"


def shown(key=None, gb: float | None = None) -> str:
    what = name_of(key) if key else None
    return (SHOWN + Q4.SEP + what if what else SHOWN) + (f" ({gb:.0f} GB)" if gb else "")


def ids() -> list:
    return [setup_id(n.lower()) for n in OFFERED]


def defaults(inst: dict) -> tuple:
    return dict(DEFAULTS[0]), DEFAULTS[1]


def pinned(man: dict) -> dict:
    """{path in the repo: Pin} for every file the manifest pins with a size and a sha256."""
    return Q4.pinned(man)


def quant_parts(man: dict, name: str) -> list:
    """A quant's files in repo order (path in the repo: its name; the manifest's folder, when it has one)."""
    q = (man.get("quants") or {}).get(name) if isinstance(man.get("quants"), dict) else None
    if not isinstance(q, dict):
        return []
    folder = str(q.get("folder") or "").strip("/")
    files = sorted((q.get("files") or {}).keys())
    return [f"{folder}/{f}" if folder and "/" not in f else f for f in files]


def listed(man: dict) -> list:
    """The OFFERED quants whose files the manifest pins, in the menu's order."""
    pins = pinned(man)
    out = []
    for n in OFFERED:
        parts = quant_parts(man, n)
        if parts and all(p in pins for p in parts):
            out.append(n)
    return out


def main_gb(man: dict, name: str) -> float | None:
    pins = pinned(man)
    parts = quant_parts(man, name)
    if not parts or any(p not in pins for p in parts):
        return None
    return sum(pins[p].size for p in parts) / 1e9


def download_gb(man: dict, name: str) -> float | None:
    return main_gb(man, name)


def local_path(model_dir: Path, hub: str) -> Path:
    """Where a repo file sits on this PC: the manifest's layout under the model folder, or flat in the folder when a
    file is already there under its plain name."""
    d = Path(model_dir)
    flat = d / hub.rpartition("/")[2]
    return flat if not (d / hub).exists() and flat.exists() and "/" in hub else d / hub


def part_here(pins: dict, hub: str, model_dir) -> bool:
    w = local_path(Path(model_dir), hub)
    return w.is_file() and w.stat().st_size == pins[hub].size


def find_quant(man: dict, model_dir: Path) -> str | None:
    """A quant of the manifest whose file is already in a folder, or None."""
    for n in reversed(QUANT_NAMES):
        parts = quant_parts(man, n)
        if parts and (local_path(model_dir, parts[0]).is_file() or Path(model_dir, parts[0]).is_file()):
            return n
    return None


def plan(man: dict, key, model_dir: Path, backend: str = "cuda", **_ignored) -> dict:
    """The files to download for a quant: what maya.py's preflight and file step read (wants, first, notes)."""
    name = name_of(key)
    if name is None:
        raise Refused(f"{key!r} is not a quant of {MODEL}", "one of: " + ", ".join(ids()))
    pins = pinned(man)
    parts = quant_parts(man, name)
    if not parts or any(p not in pins for p in parts):
        raise Refused(f"{MANIFEST.name} pins no files for {shown(key)}",
                      f"the manifest ({MANIFEST}) is not there yet or lists no {name}")
    d = Path(model_dir)
    first_local = local_path(d, parts[0])
    wants = [Want("part", p, first_local if i == 0 else local_path(d, p), pins[p]) for i, p in enumerate(parts)]
    return {"name": name, "key": name.lower(), "first": first_local, "table": None, "mtp": None, "mmproj": None,
            "skipped": None, "notes": [], "bundled": None, "table_type": None, "wants": wants}


def need_bytes(p: dict) -> int:
    return Q4.need_bytes(p)


def disk_shortfall(p: dict, free_bytes: int, spare_gb: float = SPARE_GB) -> float:
    return Q4.disk_shortfall(p, free_bytes, spare_gb)


def missing(p: dict) -> list:
    return Q4.missing(p)


def groups(p: dict, about: str) -> list:
    return Q4.groups(p, about)


def kv_of(value, prev=None) -> str:
    v = str(value if value not in (None, "") else (prev or DEFAULT_KV)).lower()
    if v in ("q8", "q8_0", "int8", "8bit", "8-bit"):
        return "q8"
    if v in ("f16", "fp16", "half"):
        return "f16"
    raise Refused(f"the cache's format {value!r}: F16 (the default) or Q8 (int8)",
                  "Q8 is smaller, F16 the sharper one")


def kv_in_args(args, default: str = DEFAULT_KV) -> str:
    a = [str(x) for x in args or []]
    return kv_of(a[a.index("--kv") + 1], default) if "--kv" in a[:-1] else kv_of(default)


def room_gb(ctx: int, kv: str = DEFAULT_KV) -> float:
    return ROOM_GB + KV_PER_32K[kv_of(kv)] * max(1, int(ctx)) / 32768


def apu_margin_gb(ram_gb: float) -> float:
    return max(8.0, APU_RAM_SHARE * float(ram_gb or 0))


def apu_budget_gb(gpu_free_gb, ram_gb: float) -> float:
    return max(0.0, min(float(gpu_free_gb or 0), float(ram_gb or 0) - apu_margin_gb(ram_gb)))


def engine_cards(vrams) -> list:
    return [float(v or 0) for v in (vrams or [])]


# Qwen3-Coder-Next's geometry (its GGUF's qwen3next.* keys: 48 layers, every fourth a full-attention one, 512 routed
# experts and 10 a token, 2 KV heads of 256 values, the rest linear attention with a 128-wide state).
Q3N_GEOM = {
    "arch": "qwen3next", "n_layer": 48, "n_mtp": 0, "n_ctx_train": 262144, "n_embd": 2048, "n_vocab": 151936,
    "n_head": 16, "n_head_kv": 2, "head_k": 256, "head_v": 256, "n_expert": 512, "n_expert_used": 10,
    "kinds": "LLLF" * 12, "ssm": {"conv": 4, "state": 128, "groups": 16, "dt_rank": 32, "inner": 4096},
    "hc": 1, "indexer": None, "ple": None,
}


def cache_bytes(ctx: int, kv: str = DEFAULT_KV) -> int:
    """The cache for a context: the attention layers' rows plus the fixed linear-attention state and its restore
    points, from the fit planner's own count for this geometry."""
    try:
        import qwen4moe_fit as QF
        return QF.engine_cache_bytes(Q3N_GEOM, int(ctx), 1, kv_of(kv), restore_points=2, mtp=False)["total"]
    except Exception:  # noqa: BLE001
        return int(KV_PER_32K[kv_of(kv)] * (1 << 30) * max(1, int(ctx)) / 32768) + 33 * (1 << 20)


def fit_verdict(key, vrams, ram_gb: float, ctx: int, kv: str = DEFAULT_KV, unified: bool = False,
                ram_total_gb: float | None = None, parallel: int = 1, table=None, mtp: str = "main") -> dict:
    """How a quant runs on this PC: resident (gpu), hybrid (gpu+ram), unified memory, CPU or drive (slower), with the
    cache's memory at the context.  A quant is never refused; one the planner has no size for reports mode None."""
    name = name_of(key) or str(key or "")
    gb = main_gb(load_manifest(), name) if name_of(key) else None
    cache = cache_bytes(ctx, kv)
    cache_gb = cache / 1e9
    if gb is None:
        return {"quant": name, "mode": None, "mode_name": None, "speed": "", "cache_bytes": cache,
                "cache_gb": cache_gb, "ssd_gb": 0.0, "fits": None, "runs": None, "line": "", "why": "",
                "plan": {}}
    cards = engine_cards(vrams)
    if unified:
        budget = apu_budget_gb(max(cards or [0.0]), float(ram_total_gb if ram_total_gb is not None else ram_gb))
        usable = max(0.0, budget - room_gb(ctx, kv))
        needed = gb + cache_gb
        if needed <= usable:
            mode, mode_name, speed = "unified", "unified memory", "fast"
        else:
            mode, mode_name, speed = "drive", "drive", "slower (experts from the drive)"
    elif cards:
        gpu_usable = max(0.0, sum(cards) - room_gb(ctx, kv))
        total = gpu_usable + max(0.0, float(ram_gb or 0.0) - RAM_HEADROOM_GB)
        needed = gb + cache_gb
        if needed <= gpu_usable:
            mode, mode_name, speed = "gpu", "resident", "fast"
        elif needed <= total:
            mode, mode_name, speed = "gpu+ram", "hybrid", "good"
        else:
            mode, mode_name, speed = "drive", "drive", "slower (experts from the drive)"
    else:
        total = max(0.0, float(ram_gb or 0.0) - RAM_HEADROOM_GB)
        needed = gb + cache_gb
        if needed <= total:
            mode, mode_name, speed = "cpu", "CPU and RAM", "slow"
        else:
            mode, mode_name, speed = "drive", "drive", "slower (experts from the drive)"
    return {"quant": name, "mode": mode, "mode_name": mode_name, "speed": speed, "cache_bytes": cache,
            "cache_gb": cache_gb, "ssd_gb": 0.0, "fits": mode != "drive", "runs": True,
            "line": f"{mode_name}, {speed}", "why": "", "plan": {}}


def context_note(vrams, ram_gb: float, key, ctx: int, kv: str = DEFAULT_KV, unified: bool = False,
                 ram_total_gb: float | None = None, parallel: int = 1, table=None) -> str:
    v = fit_verdict(key, vrams, ram_gb, ctx, kv, unified, ram_total_gb)
    gb, mode = v["cache_gb"], v["mode_name"]
    return f"{gb:.2f} GB cache, {mode}" if gb and mode else (f"{gb:.2f} GB cache" if gb else (mode or ""))


def context_notes(vrams, ram_gb: float, key=None, kv: str = DEFAULT_KV, unified: bool = False,
                  ram_total_gb: float | None = None, table=None) -> dict:
    return {n: context_note(vrams, ram_gb, key, n, kv, unified, ram_total_gb, table=table) for n in CONTEXTS}


def _capacities(vrams, ram_gb: float, ctx: int, kv: str, unified: bool, ram_total_gb: float | None) -> tuple:
    """(GPU memory for the main file, VRAM + RAM together for it), GB, with the context's room kept."""
    room = room_gb(ctx, kv)
    cards = engine_cards(vrams)
    if unified:
        budget = apu_budget_gb(max(cards or [0.0]), float(ram_total_gb if ram_total_gb is not None else ram_gb))
        one = max(0.0, budget - room)
        return one, one
    gpu = max(0.0, sum(cards) - room) if cards else 0.0
    return gpu, gpu + max(0.0, float(ram_gb or 0.0) - RAM_HEADROOM_GB)


def suggested_gguf(man: dict, vrams, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
                   unified: bool = False, ram_total_gb: float | None = None) -> str | None:
    names = listed(man)
    if not names:
        return None
    gpu, both = _capacities(vrams, ram_gb, ctx, kv, unified, ram_total_gb)
    by_size = sorted(names, key=lambda n: main_gb(man, n) or 0.0)
    fits = [n for n in by_size if (main_gb(man, n) or 0.0) <= gpu]
    if fits:
        return fits[-1]
    if DEFAULT_QUANT in names and (main_gb(man, DEFAULT_QUANT) or 0.0) <= both:
        return DEFAULT_QUANT
    held = [n for n in by_size if (main_gb(man, n) or 0.0) <= both]
    return held[-1] if held else by_size[0]


def recommend(man: dict, vrams, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
              unified: bool = False, ram_total_gb: float | None = None, disk_free_gb: float | None = None,
              model_dir=None) -> dict:
    q = suggested_gguf(man, vrams, ram_gb, ctx, kv, unified, ram_total_gb)
    return {"quant": q, "fitq": None, "fitq_runs": False, "why": ""}


def suggested(man: dict, vrams, ram_gb: float, ctx: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV,
              unified: bool = False, ram_total_gb: float | None = None, disk_free_gb: float | None = None,
              model_dir=None) -> str | None:
    return recommend(man, vrams, ram_gb, ctx, kv, unified, ram_total_gb, disk_free_gb, model_dir)["quant"]


def drafting_of(how, prev_args: list) -> str:
    """--drafting for Qwen3-Coder-Next: "lookup" (the prompt lookup, the default) or "off"."""
    if how is None and "--drafting" in prev_args[:-1]:
        how = prev_args[prev_args.index("--drafting") + 1]
    how = str(how or "lookup").lower()
    return "off" if how in ("off", "none", "0", "false") else "lookup"


def engine_backend(backend: str | None, exe=None) -> str:
    return Q4.engine_backend(backend, exe)


def cpu_note(backend: str | None, exe=None) -> str:
    return Q4.cpu_note(backend, exe)


def flags_in_help(text: str) -> frozenset:
    return Q4.flags_in_help(text)


def cal_path(model_dir, key=None) -> Path:
    return Q4.cal_path(model_dir, key)


def cal_summary(cal_file, first: Path, exe, backend: str = "cpu") -> str:
    return Q4.cal_summary(cal_file, first, exe, backend)


def cal_file(cfg: dict) -> Path | None:
    return Q4.cal_file(cfg)


def profile_beside(cal_file) -> Path | None:
    return Q4.profile_beside(cal_file)


def reserve_flag(mib: int) -> tuple:
    return Q4.reserve_flag(mib)


def engine_args(first: Path, ctx: int, kv: str, gpus, drafting: str, cal_file: Path,
                reserve_gb: float | None = None, backend: str = "cpu") -> list:
    args = ["--serve", "--model", str(first), "--max-context", str(int(ctx)), "--kv", kv_of(kv)]
    if isinstance(gpus, int):
        gpus = list(range(max(0, gpus)))
    gpus = [int(g) for g in (gpus or [])]
    if backend and backend != "cpu":
        args += ["--backend", backend]
    if len(gpus) > 1:
        dev_ids = gpus if backend in ("intel", "sycl") else list(range(len(gpus)))
        args += ["--gpus", ",".join(str(i) for i in dev_ids)]
    if reserve_gb is not None:
        args += ["--reserve-gb", f"{reserve_gb:.1f}"]
    args += ["--drafting", drafting]
    args += ["--cal-file", str(cal_file)]
    prof = profile_beside(cal_file)
    if prof is not None:
        args += ["--profile", str(prof)]
    return args


def installer(key, quant: str, drafting: str, table=None, mtp=None, vision=None, mtp_explicit=False) -> dict:
    return {"family": FAMILY, "model": "qwen3next", "quant": quant,
            **({"qwen3next_quant": key} if key else {}), "drafting": drafting}


def tokenizer(first: Path, out: Path, own_template: Path | None = None, again: bool = False) -> tuple:
    """<model folder>/maya-qwen4moe/tokenizer from the GGUF (serve/qwen4_tokenizer.py: tokenizer.json with pre
    "qwen2", vocab.json, merges.txt, the chat template).  The template: a chat_template.jinja beside the model wins,
    else the GGUF's own, else tools/qwen3next/chat_template.jinja.  Written again only when the GGUF, the template or
    the tokenizer module changed."""
    tdir = Path(out) / "tokenizer"
    sig = {"name": Path(first).name, "size": Path(first).stat().st_size, "tokenizer": Q4.tokenizer_hash(),
           "template": hashlib.sha256(own_template.read_bytes()).hexdigest()[:16] if own_template else None,
           "family": FAMILY, "pre": "qwen2"}
    try:
        rec = json.loads((Path(out) / SOURCES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = {}
    if not again and rec == sig and (tdir / "vocab.json").is_file() and (tdir / "tokenizer.json").is_file():
        return tdir, f"tokenizer already written: {tdir}"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from serve.qwen4_tokenizer import Qwen4Tokenizer, write_pack_dir
    tok = Qwen4Tokenizer.from_gguf(first)
    write_pack_dir(tok, tdir)
    embedded = tok.chat_template
    if own_template is not None:
        (tdir / "chat_template.jinja").write_text(own_template.read_text(encoding="utf-8"), encoding="utf-8")
        said = "the chat template beside the model"
    elif embedded:
        said = "the GGUF's own chat template"
        if TEMPLATE.is_file() and TEMPLATE.read_text(encoding="utf-8").strip() != embedded.strip():
            said += f" (it differs from {TEMPLATE.relative_to(ROOT)}; the GGUF's is used, as llama.cpp does)"
    else:
        (tdir / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
        said = f"the model's chat template ({TEMPLATE.relative_to(ROOT)}: the GGUF has none)"
    (Path(out) / SOURCES).write_text(json.dumps(sig, indent=1), encoding="utf-8")
    return tdir, f"tokenizer: {tdir} (pre {tok.pre}, {tok.n_vocab} tokens; {said})"


def model_files(cfg: dict) -> list:
    return Q4.model_files(cfg)


def load_line(cfg: dict) -> list:
    args = [str(x) for x in cfg.get("args") or []]
    backend = args[args.index("--backend") + 1] if "--backend" in args[:-1] else "cpu"
    where = "on the CPU (this PC has no GPU the engine computes on, or its build has none for it)" \
        if backend == "cpu" else "on the GPU (" + backend.upper() + ")"
    return [f"{SHOWN}: the engine reads the GGUF files in place (no pack) and computes {where};",
            "loading takes seconds to a minute; one answer at a time, text only."]


def page_data(cfg: dict, fam: str, cur: dict, picked, machine_gpus, ram_gb, apu_gib=None) -> dict:
    if fam != FAMILY:
        return {}
    import qwen4moe_fit as QF
    back = str(cfg.get("backend") or "cuda").lower()
    cards = [g for g in machine_gpus(back) if g.get("index") in picked]
    ram = float(ram_gb() or 0.0)
    unified = any(QF.is_unified(g) for g in cards)
    vrams = []
    for g in cards:
        if not QF.is_unified(g):
            vrams.append(float(g.get("vram_gb") or 0))
            continue
        fig = float(apu_gib([g]) or 0.0) if apu_gib else 0.0
        vrams.append(fig or apu_budget_gb(max(float(g.get("vram_gb") or 0), ram), ram))
    vrams = vrams or [0.0] * len(picked)
    ctxs = sorted({*CONTEXTS, int(cur.get("context") or 0)} - {0})
    key = cfg.get("installer", {}).get("qwen3next_quant") if isinstance(cfg.get("installer"), dict) else None
    fits = {}
    for k in KV_CHOICES:
        fits[k] = {}
        for c in ctxs:
            v = fit_verdict(key, vrams, ram, c, k, unified=unified, ram_total_gb=ram)
            fits[k][str(c)] = {kk: v[kk] for kk in ("mode", "mode_name", "speed", "cache_gb", "fits", "runs")}
    try:
        rates = {k: QF.engine_cache_bytes(Q3N_GEOM, 4096, 1, k, restore_points=2, mtp=False)["per_token"]
                 for k in KV_CHOICES}
    except Exception:  # noqa: BLE001
        rates = {k: cache_bytes(4096, k) // 4096 for k in KV_CHOICES}
    out = {"qwen4moe_kv_bytes": {**rates}}
    if key and name_of(key):
        out["qwen4moe_fit"] = fits
    return out
