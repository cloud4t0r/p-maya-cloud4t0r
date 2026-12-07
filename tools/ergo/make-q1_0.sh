#!/usr/bin/env bash
# tools/ergo/make-q1_0.sh - rebuild a smaller Ergo from ggml-org's MXFP4 GGUF.
#
#   routed experts (ffn_up_exps, ffn_down_exps)  -> --experts (q1_0 or iq1_s)   see below
#   everything else (attention, shared experts,
#   embeddings, output, dense layer 0)           -> Q8_0   24 GB
#   routers and per-expert norms                 -> F32    1 GB
#
# --experts q1_0 (default)  1.125 bpw, ~177.7 GB - binary weights: this model answers only "locations"; kept as the
#                           baseline of the experiment.
# --experts iq1_s           1.5625 bpw, ~236 GB  - needs the published importance matrix (downloaded automatically).
#
#   tools/ergo/make-q1_0.sh download           only the 622 GB MXFP4 source (resumable)
#   tools/ergo/make-q1_0.sh quantize           only the build, from a source already downloaded
#   tools/ergo/make-q1_0.sh [all]              both (the default)
#
#   --experts T     q1_0 (default) or iq1_s (also iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs - the IQ types take the imatrix)
#   --yes           unattended: replaces the model without asking (keeps the 622 GB download)
#   --drop-source   delete the 622 GB MXFP4 GGUF once the model is in place
#   --check         typemap + dry-run only (implies 'quantize'; nothing written)
#
# Examples:
#   tools/ergo/make-q1_0.sh download                  # tonight: fetch the 622 GB
#   tools/ergo/make-q1_0.sh quantize --check          # next morning: the exact size, no write
#   tools/ergo/make-q1_0.sh quantize                  # then the build (asks before replacing)
#   tools/ergo/make-q1_0.sh --yes                     # both, unattended
#   tools/ergo/make-q1_0.sh --experts iq1_s quantize  # ~236 GB, the IQ1_S experts
#
# Steps: download (resumable) -> typemap from the GGUF's own tensor list -> imatrix (the IQ types) -> dry-run and a
# free-space check -> quantize -> size check -> smoke test through llama-server -> replace the model and point
# maya-ergo.json at it.
#
# Env overrides: EXT (the external disk), SRC (the download folder), DEST_DIR (the model folder), EXPERTS,
#                REPO (the source repo), PORT (the smoke test's port), THREADS, PARALLEL (files at once).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXT="${EXT:-/run/media/brunets/SBext6To}"
SRC="${SRC:-$EXT/ergo-mxfp4}"
REPO="${REPO:-ggml-org/Ergo-GGUF}"
EXPERTS="${EXPERTS:-q1_0}"
LLAMA_CPP="$ROOT/build-ergo/llama.cpp"
QUANT="$LLAMA_CPP/build-hip/bin/llama-quantize"
SERVER="$LLAMA_CPP/build-hip/bin/llama-server"
PORT="${PORT:-8098}"
THREADS="${THREADS:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}"
PARALLEL="${PARALLEL:-2}"   # files downloaded at once (the SMR disk dislikes more streams)
export HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY="1"

YES=0; CHECK=0; DROP_SOURCE=0; MODE="all"
while [ $# -gt 0 ]; do
    case "$1" in
        download|quantize|all) MODE="$1" ;;
        --yes|-y) YES=1 ;;
        --check) CHECK=1 ;;
        --drop-source) DROP_SOURCE=1 ;;
        --experts)
            [ $# -ge 2 ] || { echo "--experts needs a value (q1_0, iq1_s, ...)" >&2; exit 2; }
            EXPERTS="$2"; shift ;;
        -h|--help) sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done
case "$EXPERTS" in
    q1_0|iq1_s|iq1_m|iq2_xxs|iq2_xs|iq2_s|iq3_xxs) ;;
    *) echo "--experts: unknown type '$EXPERTS' (q1_0, iq1_s, iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs)" >&2; exit 2 ;;
esac
case "$EXPERTS" in iq*) NEEDS_IMATRIX=1 ;; *) NEEDS_IMATRIX=0 ;; esac
if [ "$CHECK" = 1 ] && [ "$MODE" = "download" ]; then
    echo "--check does not go with 'download' (it is a dry-run of the build)" >&2
    exit 2
fi

# The paths that follow from --experts: computed after the flag is read, or the file and folder would be the
# default type's (a run with --experts iq1_s would write into Ergo-Q1_0).
DEST_DIR="${DEST_DIR:-/mnt/gygabyte/llm_models/maya/Maya-data/models/Ergo-${EXPERTS^^}}"
DEST="$DEST_DIR/Ergo-${EXPERTS^^}.gguf"
MAP="$SRC/ergo-$EXPERTS-typemap.txt"
IMATRIX="$SRC/ergo-imatrix.gguf"
LOG_DIR="${LOG_DIR:-$SRC/logs}"

say()  { printf '\n== %s\n' "$*"; }
info() { printf '   %s\n' "$*"; }
warn() { printf '   WARNING: %s\n' "$*" >&2; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
gb()   { awk -v b="$1" 'BEGIN { printf "%.1f", b/1e9 }'; }

# ------------------------------------------------------------------ 0. checks
say "checks"
[ -d "$EXT" ] || die "$EXT is not mounted (pass EXT=<mount point>)"
mkdir -p "$DEST_DIR" 2>/dev/null || die "cannot create $DEST_DIR (pass DEST_DIR=<folder>)"
command -v curl >/dev/null || die "curl is needed for the smoke test"

PY=""
for p in python3 "$ROOT/.venv/bin/python"; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import huggingface_hub' 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || die "no python with huggingface_hub (python3 -m pip install --user huggingface_hub, or use $ROOT/.venv)"

if [ ! -x "$QUANT" ]; then
    info "llama-quantize is not built: building it"
    cmake --build "$LLAMA_CPP/build-hip" --target llama-quantize -j"$THREADS" >/dev/null
fi
[ -x "$QUANT" ] || die "$QUANT is missing"
[ -x "$SERVER" ] || die "$SERVER is missing"

avail_ext=$(df -B1 --output=avail "$EXT" | tail -1)
info "external: $(gb "$avail_ext") GB free on $EXT"
info "model folder: $DEST_DIR ($(gb "$(df -B1 --output=avail "$DEST_DIR" | tail -1)") GB free)"
info "mode: $MODE"
info "download: $PARALLEL files at once (PARALLEL=<n> to change)"

# The source is 622 GB; the typemap and logs are a few KB.
if [ "$CHECK" = 0 ] && [ "$avail_ext" -lt $((700 * 1024 * 1024 * 1024)) ]; then
    die "$EXT needs ~700 GB free for the 622 GB download (it has $(gb "$avail_ext") GB)"
fi
mkdir -p "$LOG_DIR"

# ------------------------------------------------------------------ 1. download
if [ "$MODE" = "quantize" ] || [ "$CHECK" = 1 ]; then
    say "1/7 the source (already downloaded)"
    FIRST=$(ls "$SRC"/Ergo-MXFP4-*-of-*.gguf 2>/dev/null | sort | head -1 || true)
    [ -n "$FIRST" ] || die "no source in $SRC: run '$0 download' first (622 GB)"
else
    say "1/7 download: $REPO (622 GB, resumable, $PARALLEL files at once)"
    PARALLEL="$PARALLEL" "$PY" - "$REPO" "$SRC" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, out = sys.argv[1], sys.argv[2]
n = max(1, min(8, int(os.environ.get("PARALLEL", "2"))))
print(f"   {n} files in parallel", flush=True)
path = snapshot_download(repo, local_dir=out, allow_patterns=["Ergo-MXFP4-*.gguf"], max_workers=n)
print("   downloaded to", path)
PY
    FIRST=$(ls "$SRC"/Ergo-MXFP4-*-of-*.gguf 2>/dev/null | sort | head -1 || true)
    [ -n "$FIRST" ] || die "no Ergo-MXFP4-*-of-*.gguf in $SRC"
fi
n_shards=$(ls "$SRC"/Ergo-MXFP4-*-of-*.gguf 2>/dev/null | wc -l)
src_bytes=$(du -cb "$SRC"/Ergo-MXFP4-*-of-*.gguf 2>/dev/null | tail -1 | cut -f1)
info "$n_shards shards, $(gb "${src_bytes:-0}") GB"
[ "$n_shards" -ge 7 ] || warn "expected 7 shards, found $n_shards - the download may be incomplete"
[ "${src_bytes:-0}" -ge $((600 * 1000 * 1000 * 1000)) ] || die "the source is only $(gb "${src_bytes:-0}") GB; finish the download"
if [ "$MODE" = "download" ]; then
    say "done: the source is in $SRC"
    info "next: $0 quantize    (or $0 quantize --check for the exact size, nothing written)"
    info "the 622 GB can be deleted later with '$0 quantize --drop-source'"
    exit 0
fi

# ------------------------------------------------------------------ 2. typemap
say "2/7 the typemap (experts $EXPERTS; the GGUF's own tensors, anchored)"
EXPERTS="$EXPERTS" "$PY" - "$ROOT" "$SRC" "$MAP" <<'PY'
import os, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "tools"))
import gguf_reader as G
experts = os.environ.get("EXPERTS", "q1_0")
src, out = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
shards = sorted(src.glob("Ergo-MXFP4-*-of-*.gguf"))
if not shards:
    sys.exit("no source shards")
lines, kinds = [], {}
for shard in shards:
    for t in G.GGUFFile(shard).tensors:
        if len(t.shape) < 2 or t.elements <= 1:
            continue                      # 1-D tensors stay F32 (llama-quantize never quantizes them)
        if "_exps.weight" in t.name:
            typ = experts               # the routed experts: the type asked for
        elif "ffn_gate_inp" in t.name or "ffn_post_exp_norm" in t.name:
            typ = "f32"                   # routers and per-expert output norms
        else:
            typ = "q8_0"                  # attention, shared experts, embeddings, output, dense layer 0
        lines.append(f"^{re.escape(t.name)}$={typ}")
        kinds[typ] = kinds.get(typ, 0) + 1
if not lines:
    sys.exit("no 2-D tensor found")
out.write_text("\n".join(lines) + "\n")
print(f"   {len(lines)} tensors: " + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())))
PY
[ -s "$MAP" ] || die "the typemap is empty"

# ------------------------------------------------------------------ 2b. imatrix (the IQ types)
IMARG=()
if [ "$NEEDS_IMATRIX" = 1 ]; then
    say "the imatrix (an IQ type refuses to build without one)"
    if [ -s "$IMATRIX" ] && [ "$(stat -c%s "$IMATRIX")" -ge 1500000000 ]; then
        info "imatrix: $IMATRIX"
    else
        "$PY" - "$IMATRIX" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download
src = hf_hub_download("HumanjavaEnterprises/Ergo-upstream-GGUF", "ergo-imatrix.gguf")
shutil.copyfile(src, sys.argv[1])
print("   ergo-imatrix.gguf: downloaded")
PY
        [ "$(stat -c%s "$IMATRIX")" -ge 1500000000 ] || die "the imatrix looks short: $(stat -c%s "$IMATRIX") bytes"
    fi
    IMARG=(--imatrix "$IMATRIX")
fi

# ------------------------------------------------------------------ 3. dry-run
say "3/7 the dry-run (the exact size, nothing written)"
"$QUANT" --dry-run --allow-requantize ${IMARG[@]+"${IMARG[@]}"} --tensor-type-file "$MAP" "$FIRST" "$SRC/dry-run.gguf" Q8_0 \
    >"$LOG_DIR/dry-run.log" 2>&1 || die "the dry-run failed (see $LOG_DIR/dry-run.log)"
NEW_BYTES=$("$PY" - "$LOG_DIR/dry-run.log" <<'PY'
import re, sys
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.search(r"quant size\s*=\s*([0-9.]+) MiB", t)
print(int(float(m.group(1)) * 1048576) if m else 0)
PY
)
[ "$NEW_BYTES" -gt 0 ] || die "could not read the dry-run's size (see $LOG_DIR/dry-run.log)"
info "new model: $(gb "$NEW_BYTES") GB"
if [ "$CHECK" = 1 ]; then
    say "done (--check): nothing was written"
    exit 0
fi

# Where to write it: the model's own disk when it fits beside the old file (a rename then, no copy).
avail_dest=$(df -B1 --output=avail "$DEST_DIR" | tail -1)
if [ "$avail_dest" -ge $((NEW_BYTES + 5 * 1024 * 1024 * 1024)) ]; then
    BUILD="$DEST.partial"; MOVE=0
    info "writing on $DEST_DIR ($(gb "$avail_dest") GB free)"
else
    BUILD="$SRC/Ergo-${EXPERTS^^}.gguf"; MOVE=1
    info "not enough room beside the old model: writing to $SRC, then copying"
    [ "$avail_ext" -ge $((NEW_BYTES + 10 * 1024 * 1024 * 1024)) ] || die "$EXT needs $(gb "$NEW_BYTES") GB more"
fi

# ------------------------------------------------------------------ 4. quantize
say "4/7 the quantize (Q8_0 base, the typemap's $EXPERTS experts; a few hours)"
date +%s > "$LOG_DIR/quantize.start"
"$QUANT" --allow-requantize ${IMARG[@]+"${IMARG[@]}"} --tensor-type-file "$MAP" "$FIRST" "$BUILD" Q8_0 \
    2>&1 | tee "$LOG_DIR/quantize.log"
got=$(stat -c%s "$BUILD")
info "wrote $(gb "$got") GB in $(( ($(date +%s) - $(cat "$LOG_DIR/quantize.start")) / 60 )) min"
# The dry-run's size is exact; a gap means a bug or a full disk, not a variant.
"$PY" - "$NEW_BYTES" "$got" <<'PY'
import sys
want, got = int(sys.argv[1]), int(sys.argv[2])
if abs(got - want) > want // 200:
    sys.exit(f"the file is {got} bytes, the dry-run said {want}: refusing to install it")
print("   size matches the dry-run")
PY

# ------------------------------------------------------------------ 5. smoke test
say "5/7 the smoke test (llama-server, CPU, one short answer)"
"$SERVER" -m "$BUILD" -c 512 -t "$THREADS" -ngl 0 --port "$PORT" --host 127.0.0.1 --no-webui \
    >"$LOG_DIR/smoke-server.log" 2>&1 &
SRV=$!
cleanup_srv() { kill "$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true; }
trap cleanup_srv EXIT
ok=0
for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    kill -0 "$SRV" 2>/dev/null || break
    sleep 2
done
[ "$ok" = 1 ] || { cleanup_srv; trap - EXIT; die "llama-server did not come up (see $LOG_DIR/smoke-server.log)"; }
ANSWER=$(curl -s --max-time 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":24,"temperature":0}' \
    | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"])' 2>/dev/null || true)
cleanup_srv; trap - EXIT
printf '   answer: %s\n' "${ANSWER:-<nothing>}"
"$PY" - "${ANSWER:-}" <<'PY' || warn "the model answered nothing or only whitespace - check before keeping it"
import sys
sys.exit(0 if sys.argv[1].strip() else 1)
PY

# ------------------------------------------------------------------ 6. replace
say "6/7 replace the model"
if [ "$MOVE" = 1 ]; then
    info "copying $(gb "$NEW_BYTES") GB to $DEST.partial (the old model stays until it lands)"
    cp --reflink=auto "$BUILD" "$DEST.partial"
    BUILD="$DEST.partial"
fi
if [ "$YES" = 0 ]; then
    printf '   Delete %s and install the new one? [y/N] ' "$DEST"
    read -r reply
    case "$reply" in y|Y|yes|YES) ;; *) die "kept the old model; the new one is at $BUILD" ;; esac
fi
mv -f "$DEST" "$DEST.old" 2>/dev/null || true
mv -f "$BUILD" "$DEST"
rm -f "$DEST.old"
info "installed $DEST ($(gb "$(stat -c%s "$DEST")") GB)"
rm -f "$DEST.partial"
info "free space now: $(gb "$(df -B1 --output=avail "$DEST_DIR" | tail -1)") GB on $DEST_DIR"

# The tokenizer lives beside the model (maya-ergo.json's tokenizer/chat_template): an old model folder deleted
# with its tokenizer gets it back from Amazon-FMR/Ergo, the manifest's pinned revision and sha256.
TOK_DIR="$DEST_DIR/maya-ergo/tokenizer"
if [ ! -f "$TOK_DIR/tokenizer.json" ] || [ ! -f "$TOK_DIR/chat_template.jinja" ]; then
    info "restoring the tokenizer into $TOK_DIR"
    "$PY" - "$ROOT" "$TOK_DIR" <<'PY'
import hashlib, json, pathlib, shutil, sys
from huggingface_hub import hf_hub_download
root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
man = json.loads((root / "tools/ergo/download.json").read_text())["tokenizer"]
out.mkdir(parents=True, exist_ok=True)
for name, (size, sha) in man["files"].items():
    dst = out / name
    if dst.is_file() and dst.stat().st_size == size and hashlib.sha256(dst.read_bytes()).hexdigest() == sha:
        print(f"   {name}: present")
        continue
    src = hf_hub_download(man["repo"], name, revision=man["revision"])
    shutil.copyfile(src, dst)
    got = hashlib.sha256(dst.read_bytes()).hexdigest()
    if dst.stat().st_size != size or got != sha:
        sys.exit(f"{name}: sha256 mismatch (got {got})")
    print(f"   {name}: downloaded")
PY
else
    info "tokenizer: $TOK_DIR"
fi

# maya-ergo.json points at the model file: a different experts type has its own file and folder, so update it here
# (args' --model, the tokenizer, the installer record).  A .bak keeps the config before the edit.
CFG="$ROOT/maya-ergo.json"
if [ -f "$CFG" ]; then
    cp -f "$CFG" "$CFG.bak-$(date +%Y%m%d-%H%M)" 2>/dev/null || true
    "$PY" - "$CFG" "$DEST" "$TOK_DIR" "$EXPERTS" "$DEST_DIR" <<'PY'
import json, pathlib, sys
cfg_path, model, tok, quant, model_dir = pathlib.Path(sys.argv[1]), *sys.argv[2:]
cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
args = list(cfg.get("args") or [])
if "--model" in args and args.index("--model") + 1 < len(args):
    args[args.index("--model") + 1] = model
else:
    args = ["--model", model, *args]
cfg["args"] = args
cfg["tokenizer"] = tok
cfg["chat_template"] = tok + "/chat_template.jinja"
inst = dict(cfg.get("installer") or {})
inst.update({"quant": quant, "model_dir": model_dir})
cfg["installer"] = inst
cfg_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
print("   config:", cfg_path, "->", model)
PY
fi

# ------------------------------------------------------------------ 7. the source
say "7/7 wrap-up"
drop=0
if [ -f "$SRC/Ergo-MXFP4-00001-of-00007.gguf" ]; then
    if [ "$DROP_SOURCE" = 1 ]; then
        drop=1
    elif [ "$YES" = 0 ]; then
        printf '   Delete the 622 GB MXFP4 source in %s? [y/N] ' "$SRC"
        if read -r r; then case "$r" in y|Y|yes|YES) drop=1 ;; esac; fi
    fi
fi
if [ "$drop" = 1 ]; then
    rm -f "$SRC"/Ergo-MXFP4-*.gguf
    info "source deleted"
else
    info "source kept: $SRC"
fi
warn "the running server, if any, still holds the old file: restart maya (./maya.sh) to load the new model"
info "the config (maya-ergo.json) needs no change: same path, same flags"
