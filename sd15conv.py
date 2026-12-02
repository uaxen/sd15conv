#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""sd15conv - SD1.5 checkpoint (.safetensors) -> NPU model, in phases, interruptible and resumable.

python sd15conv.py plan   config.yaml     # shows what will be done (runs nothing)
python sd15conv.py run    config.yaml     # runs (or resumes) everything; --until onnx = common part only
python sd15conv.py status config.yaml     # state of each phase/step
python sd15conv.py clean  config.yaml --stage gen|calibset|onnx|backend|all
python sd15conv.py doctor config.yaml     # checks packages (tested versions), prepare.sh, toolkit, SDK, disk and RAM
python sd15conv.py pins                   # prints the pinned versions (= requirements-sd15conv.txt)
python sd15conv.py check-onnx config.yaml [--sdk]   # ONNX files OK? (size, protobuf, external weights)
python sd15conv.py compare A.safetensors B.safetensors   # same VAE/CLIP/UNet?
python sd15conv.py pack|unpack ...        # moves the common part from one machine to another

COMMON stage (any backend): LoRA merge -> calibration data generation -> neutral
calibration set (.npy) -> ONNX. The backend (qnn, ...) only reads the common/ folder + manifest.json.
Status: see README and config.example.yaml. License of the UNet name tables: diffusers (Apache-2.0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

VERSION = "1.0.0"   # part of the ONNX cache key: changing it re-exports the ONNX. Do NOT change it in the middle of a conversion.
RELEASE = "1.0.0"   # public release (informational only; not part of any key)
HERE = Path(__file__).resolve().parent
STAGES = ["merge", "gen", "calibset", "onnx", "backend"]


class PipelineError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------
# utilities
# ----------------------------------------------------------------------------------------------
def log(msg: str) -> None:
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S', time.localtime(t))},{int((t % 1) * 1000):03d}] {msg}", flush=True)


def fmt_dur(sec: float) -> str:
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def jhash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def fingerprint(path) -> str:
    """Cheap, portable identity (size + hash of the start and end); does not depend on the path."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(4 << 20))
        if size > (8 << 20):
            f.seek(-(4 << 20), 2)
            h.update(f.read(4 << 20))
    return f"{size}:{h.hexdigest()[:20]}"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------------
DEFAULTS = {
    "workdir": "~/sd15conv_work",
    "cache_dir": "~/sd15conv_cache",
    "toolkit_dir": "~/npuconvertv2",
    "loras": [],
    "lora_strict": True,
    "generation": {
        "preset": "realistic",
        "prompts": [],
        "cfg": [7],
        "steps": {"mode": "cycle", "base": 28, "cycle": 9},
        "scheduler": {
            "algorithm_type": "dpmsolver++",
            "solver_order": 2,
            "solver_type": "midpoint",
            "lower_order_final": True,
            "use_karras_sigmas": True,
        },
        "seed": 1234,
        "device": "auto",
        "threads": None,
        "flush_denormal": False,
        "channels_last": False,
        "import_dir": None,
        "preset_file": str(HERE / "presets.yaml"),
    },
    "calibration": {"unet_samples": 400, "selection": "stratified", "max_abs": 7.2},
    "reuse": {"vae": "donor", "unet": "exact"},
    # Checks BEFORE starting (they fail in seconds, not hours later). Values in GiB.
    "preflight": {
        "check": True,              # false (or SD15CONV_PREFLIGHT=off, or run --skip-preflight) = skip everything; not recommended
        "oomd": "require",          # require | warn | off : systemd-oomd masked and inactive (see prepare.sh)
        "packages": "strict",       # strict | warn | off : package versions = the tested ones (PINNED_PACKAGES)
        "min_ram_swap_gb": 20,      # total RAM + swap (UNet quantization uses swap)
        "min_disk_free_gb": 30,     # free space for a full conversion (discounts what this model already uses)
        "disk_stop_gb": 2,          # during a run: below this the step is stopped cleanly (instead of crashing)
    },
    # ONNX compatibility with QNN 2.28 (found in a real run: recent PyTorch writes
    # Reshape allowzero=1 and opset > 14, which converter 2.28 rejects). null disables each fix.
    # The export wrapper (timestep embedding patch, no Slice) ALWAYS runs, even with opset: null.
    "onnx": {"opset": 14, "fix_reshape_allowzero": True, "cap_opset": 14},
    "backend": {
        "name": "qnn",
        "qnn": {
            "sdk_root": "/opt/qcom/aistack/qairt/2.28.0.241029",
            "tier": "min",
            "skip_components": [],
            "converter_flags": [
                "-n", "--preserve_io", "layout", "--use_per_channel_quantization",
                "--bias_bitwidth", "32", "--act_bitwidth", "16",
            ],
            "lib_target": "x86_64-linux-clang",
            "heartbeat_s": 120,
            # true = before the real quantization, converts 1 sample just to validate the graph in QNN
            # (minutes instead of finding an invalid operator at the end of calibration; ~45 min on the test VM).
            "smoke_test": False,
        },
    },
}
PATH_KEYS = ("workdir", "cache_dir", "toolkit_dir", "checkpoint")


def load_config(path, need_files: bool = True) -> dict:
    try:
        import yaml
    except ImportError:
        raise PipelineError("missing the yaml module: run  python3 -m pip install -r requirements-sd15conv.txt")
    raw = yaml.safe_load(Path(path).read_text()) or {}
    cfg = deep_merge(DEFAULTS, raw)
    for k in PATH_KEYS:
        if cfg.get(k):
            cfg[k] = str(Path(os.path.expanduser(str(cfg[k]))))
    for lo in cfg["loras"]:
        lo["path"] = str(Path(os.path.expanduser(str(lo["path"]))))
    gi = cfg["generation"]
    if gi.get("import_dir"):
        gi["import_dir"] = str(Path(os.path.expanduser(str(gi["import_dir"]))))
    validate_config(cfg, need_files)
    return cfg


def validate_config(cfg: dict, need_files: bool) -> None:
    err = []
    name = str(cfg.get("name", ""))
    if not name or not all(c.isalnum() or c in "_.-" for c in name):
        err.append("name: required, only letters, digits, _ . -")
    if "clip_skip" not in cfg or int(cfg["clip_skip"]) < 1:
        err.append("clip_skip: required (>=1) - must match the model's training")
    if need_files:
        if not cfg.get("checkpoint") or not Path(cfg["checkpoint"]).is_file():
            err.append(f"checkpoint: file not found: {cfg.get('checkpoint')}")
        for lo in cfg["loras"]:
            if not Path(lo["path"]).is_file():
                err.append(f"lora: file not found: {lo['path']}")
    for lo in cfg["loras"]:
        for k in ("unet", "text_encoder"):
            if not isinstance(lo.get(k, 1.0), (int, float)):
                err.append(f"lora {lo.get('path')}: '{k}' must be a number")
    g = cfg["generation"]
    if not g["cfg"] or any(float(c) <= 0 for c in g["cfg"]):
        err.append("generation.cfg: list of values > 0 (calibration needs the with/without prompt pair)")
    st = g["steps"]
    mode = st.get("mode")
    if mode == "cycle":
        if int(st.get("base", 0)) < 1 or int(st.get("cycle", 0)) < 1 or int(st["base"]) - (int(st["cycle"]) - 1) < 1:
            err.append("generation.steps (cycle): base>=1, cycle>=1 and base-(cycle-1)>=1")
    elif mode == "fixed":
        if int(st.get("value", 0)) < 1:
            err.append("generation.steps (fixed): value>=1")
    elif mode == "list":
        if not st.get("values") or any(int(v) < 1 for v in st["values"]):
            err.append("generation.steps (list): values = list of integers >= 1")
    else:
        err.append("generation.steps.mode: cycle | fixed | list")
    if g["device"] not in ("auto", "cpu", "cuda", "mps"):
        err.append("generation.device: auto | cpu | cuda | mps")
    c = cfg["calibration"]
    if int(c["unet_samples"]) < 1:
        err.append("calibration.unet_samples >= 1")
    if c["selection"] not in ("stratified", "random"):
        err.append("calibration.selection: stratified | random")
    if cfg["reuse"]["vae"] not in ("donor", "strict", "off") or cfg["reuse"]["unet"] not in ("exact", "off"):
        err.append("reuse.vae: donor|strict|off ; reuse.unet: exact|off")
    ox = cfg["onnx"]
    for k in ("opset", "cap_opset"):
        if ox.get(k) is not None and int(ox[k]) < 7:
            err.append(f"onnx.{k}: integer >= 7 or null")
    if cfg["backend"]["name"] not in BACKENDS:
        err.append(f"backend.name: {' | '.join(BACKENDS)}")
    pf = cfg.get("preflight", {})
    if pf.get("oomd") not in ("require", "warn", "off"):
        err.append("preflight.oomd: require | warn | off")
    if pf.get("packages") not in ("strict", "warn", "off"):
        err.append("preflight.packages: strict | warn | off")
    for k in ("min_ram_swap_gb", "min_disk_free_gb", "disk_stop_gb"):
        if not isinstance(pf.get(k), (int, float)) or pf[k] < 0:
            err.append(f"preflight.{k}: number >= 0")
    if err:
        raise PipelineError("invalid configuration:\n  - " + "\n  - ".join(err))


def resolve_prompts(cfg: dict) -> list[dict]:
    g = cfg["generation"]
    out: list[dict] = []
    if g.get("preset"):
        presets = None
        try:
            import yaml
            presets = yaml.safe_load(Path(g["preset_file"]).read_text())
        except OSError:
            raise PipelineError(f"preset_file not found: {g['preset_file']}")
        if g["preset"] not in presets:
            raise PipelineError(f"preset '{g['preset']}' does not exist (available: {', '.join(presets)})")
        out += [dict(p) for p in presets[g["preset"]]]
    for p in g.get("prompts") or []:
        if isinstance(p, str):
            p = {"prompt": p, "negative": ""}
        out.append({"prompt": str(p["prompt"]), "negative": str(p.get("negative", ""))})
    if not out:
        raise PipelineError("no prompts: set generation.preset and/or generation.prompts")
    return out


def steps_for(cfg: dict, i: int) -> int:
    st = cfg["generation"]["steps"]
    if st["mode"] == "cycle":
        return int(st["base"]) - (i % int(st["cycle"]))
    if st["mode"] == "fixed":
        return int(st["value"])
    vals = st["values"]
    return int(vals[i % len(vals)])


def plan_images(cfg: dict) -> list[dict]:
    items = []
    seed = int(cfg["generation"]["seed"])
    for p in resolve_prompts(cfg):
        for c in cfg["generation"]["cfg"]:
            i = len(items)
            items.append({"i": i, "prompt": p["prompt"], "negative": p["negative"], "cfg": float(c),
                          "steps": steps_for(cfg, i), "seed": seed + i})
    return items


# ----------------------------------------------------------------------------------------------
# state (resume)
# ----------------------------------------------------------------------------------------------
class State:
    def __init__(self, path: Path):
        self.path = path
        self.data = read_json(path, {"version": VERSION, "steps": {}})

    def get(self, sid: str) -> dict:
        return self.data["steps"].get(sid, {})

    def update(self, sid: str, **kw) -> None:
        self.data["steps"].setdefault(sid, {}).update(kw)
        write_json(self.path, self.data)

    def drop(self, pred) -> None:
        self.data["steps"] = {k: v for k, v in self.data["steps"].items() if not pred(k)}
        write_json(self.path, self.data)


class Ctx:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = Path(cfg["workdir"]) / cfg["name"]
        self.common = self.root / "common"
        self.logs = self.root / "logs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = State(self.root / "state.json")
        self.keys: dict[str, str] = {}

    @property
    def model_path(self) -> Path:
        m = self.common / "merged.safetensors"
        return m if self.cfg["loras"] else Path(self.cfg["checkpoint"])

    @property
    def hashes(self) -> dict:
        return read_json(self.common / "component_hashes.json", {})


def run_step(ctx: Ctx, sid: str, key: str, fn, outputs_ok=lambda: True, label: str | None = None):
    """Runs fn() unless the step is already done with the same key and its outputs are present."""
    rec = ctx.state.get(sid)
    name = label or sid
    if rec.get("status") in ("done", "cached") and rec.get("key") == key and outputs_ok():
        log(f"[{name}] already complete ({rec['status']}) - skipping")
        return rec
    if rec.get("key") not in (None, key):
        log(f"[{name}] configuration changed - redoing")
    ctx.state.update(sid, status="running", key=key, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    t0 = time.time()
    log(f"[{name}] starting")
    try:
        extra = fn() or {}
    except KeyboardInterrupt:
        ctx.state.update(sid, status="interrupted", elapsed_s=round(time.time() - t0))
        raise
    except BaseException as e:
        ctx.state.update(sid, status="failed", elapsed_s=round(time.time() - t0), error=str(e)[:500])
        raise
    status = extra.pop("_status", "done")
    ctx.state.update(sid, status=status, elapsed_s=round(time.time() - t0), **extra)
    log(f"[{name}] {status} em {fmt_dur(time.time() - t0)}")
    return ctx.state.get(sid)


# ----------------------------------------------------------------------------------------------
# tensors / hashes per component
# ----------------------------------------------------------------------------------------------
COMP_PREFIX = {"vae": "first_stage_model.", "clip": "cond_stage_model.", "unet": "model.diffusion_model."}


class Reader:
    """Reader for .safetensors WITHOUT torch. numpy does not know bfloat16, so BF16 is decoded by hand
    (the high 16 bits of a float32) into float32. Supports F16/F32/BF16 (F64 and integers pass through as they are)."""
    _NP = {"F16", "F32", "F64", "I8", "I16", "I32", "I64", "U8", "BOOL"}

    def __init__(self, path):
        from safetensors import safe_open
        self.path = str(path)
        with open(self.path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        self.base = 8 + n
        self.meta = {k: v for k, v in header.items() if k != "__metadata__"}
        self._f = safe_open(self.path, framework="np")

    def keys(self) -> list:
        return list(self.meta)

    def get(self, k: str) -> np.ndarray:
        info = self.meta[k]
        dt = info["dtype"]
        if dt == "BF16":
            b, e = info["data_offsets"]
            with open(self.path, "rb") as f:
                f.seek(self.base + b)
                raw = f.read(e - b)
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(info["shape"])
        if dt in self._NP:
            return self._f.get_tensor(k)
        raise PipelineError(f"{self.path}: tensor '{k}' with dtype {dt} not supported (only F16/F32/BF16)")


def load_tensors(path) -> dict:
    r = Reader(path)
    return {k: r.get(k) for k in r.keys()}


def component_hashes(get_keys, get_tensor) -> dict:
    """Per-component hash, normalized to fp16 (fp16/fp32/bf16 with the same values give the same hash)."""
    keys = sorted(get_keys())
    out = {}
    for comp, prefix in COMP_PREFIX.items():
        h = hashlib.sha256()
        n = 0
        for k in keys:
            if k.startswith(prefix):
                h.update(k.encode())
                h.update(np.ascontiguousarray(get_tensor(k).astype(np.float16)).tobytes())
                n += 1
        out[comp] = {"sha256": h.hexdigest() if n else None, "tensors": n}
    return out


def hashes_of_file(path) -> dict:
    r = Reader(path)
    return component_hashes(r.keys, r.get)


# ----------------------------------------------------------------------------------------------
# LoRA merge (kohya formats: diffusers names 'lora_unet_down_blocks_...' or LDM 'lora_unet_input_blocks_...')
# UNet tables derived from scripts/convert_diffusers_to_original_stable_diffusion.py (diffusers, Apache-2.0)
# ----------------------------------------------------------------------------------------------
_UNET_DIRECT = [
    ("time_embed.0.weight", "time_embedding.linear_1.weight"),
    ("time_embed.0.bias", "time_embedding.linear_1.bias"),
    ("time_embed.2.weight", "time_embedding.linear_2.weight"),
    ("time_embed.2.bias", "time_embedding.linear_2.bias"),
    ("input_blocks.0.0.weight", "conv_in.weight"),
    ("input_blocks.0.0.bias", "conv_in.bias"),
    ("out.0.weight", "conv_norm_out.weight"),
    ("out.0.bias", "conv_norm_out.bias"),
    ("out.2.weight", "conv_out.weight"),
    ("out.2.bias", "conv_out.bias"),
]
_UNET_RESNET = [("in_layers.0", "norm1"), ("in_layers.2", "conv1"), ("out_layers.0", "norm2"),
                ("out_layers.3", "conv2"), ("emb_layers.1", "time_emb_proj"), ("skip_connection", "conv_shortcut")]


def _unet_layer_map() -> list:
    m = []
    for i in range(4):
        for j in range(2):
            m.append((f"input_blocks.{3 * i + j + 1}.0.", f"down_blocks.{i}.resnets.{j}."))
            if i < 3:
                m.append((f"input_blocks.{3 * i + j + 1}.1.", f"down_blocks.{i}.attentions.{j}."))
        for j in range(3):
            m.append((f"output_blocks.{3 * i + j}.0.", f"up_blocks.{i}.resnets.{j}."))
            if i > 0:
                m.append((f"output_blocks.{3 * i + j}.1.", f"up_blocks.{i}.attentions.{j}."))
        if i < 3:
            m.append((f"input_blocks.{3 * (i + 1)}.0.op.", f"down_blocks.{i}.downsamplers.0.conv."))
        m.append((f"output_blocks.{3 * i + 2}.{1 if i == 0 else 2}.", f"up_blocks.{i}.upsamplers.0."))
    m.append(("middle_block.1.", "mid_block.attentions.0."))
    for j in range(2):
        m.append((f"middle_block.{2 * j}.", f"mid_block.resnets.{j}."))
    return m


_UNET_LAYER = _unet_layer_map()


def hf_unet_key_to_ldm(k: str) -> str:
    v = k
    for sd, hf in _UNET_DIRECT:
        if k == hf:
            v = sd
    if "resnets" in k:
        for sd_part, hf_part in _UNET_RESNET:
            v = v.replace(hf_part, sd_part)
    for sd_part, hf_part in _UNET_LAYER:
        v = v.replace(hf_part, sd_part)
    return v


def hf_unet_lora_modules() -> list[str]:
    """UNet SD1.5 modules (diffusers names) a LoRA can be applied to (superset)."""
    mods = ["conv_in", "time_embedding.linear_1", "time_embedding.linear_2", "conv_out"]

    def resnet(p):
        return [f"{p}.conv1", f"{p}.conv2", f"{p}.time_emb_proj", f"{p}.conv_shortcut"]

    def attn(p):
        t = f"{p}.transformer_blocks.0"
        r = [f"{p}.proj_in", f"{p}.proj_out", f"{t}.ff.net.0.proj", f"{t}.ff.net.2"]
        for a in (1, 2):
            r += [f"{t}.attn{a}.to_q", f"{t}.attn{a}.to_k", f"{t}.attn{a}.to_v", f"{t}.attn{a}.to_out.0"]
        return r

    for i in range(4):
        for j in range(2):
            mods += resnet(f"down_blocks.{i}.resnets.{j}")
            if i < 3:
                mods += attn(f"down_blocks.{i}.attentions.{j}")
        for j in range(3):
            mods += resnet(f"up_blocks.{i}.resnets.{j}")
            if i > 0:
                mods += attn(f"up_blocks.{i}.attentions.{j}")
        if i < 3:
            mods.append(f"down_blocks.{i}.downsamplers.0.conv")
        mods.append(f"up_blocks.{i}.upsamplers.0.conv")
    for j in range(2):
        mods += resnet(f"mid_block.resnets.{j}")
    mods += attn("mid_block.attentions.0")
    return mods


def build_lora_index(ckpt_keys) -> dict:
    """module-name-in-LoRA -> weight key in the checkpoint (LDM/A1111 format)."""
    keys = set(ckpt_keys)
    idx: dict[str, str] = {}
    pu, pt = "model.diffusion_model.", "cond_stage_model.transformer."
    for k in keys:  # LDM names (kohya in LDM mode) and HF names of the text encoder
        if k.endswith(".weight") and k.startswith(pu):
            idx["lora_unet_" + k[len(pu):-7].replace(".", "_")] = k
        elif k.endswith(".weight") and k.startswith(pt + "text_model.encoder.layers."):
            mod = k[len(pt):-7].replace(".", "_")
            idx["lora_te_" + mod] = k
            idx["lora_te1_" + mod] = k
    for hf in hf_unet_lora_modules():  # diffusers names (the most common case on CivitAI)
        ldm = pu + hf_unet_key_to_ldm(hf + ".weight")
        if ldm in keys:
            idx["lora_unet_" + hf.replace(".", "_")] = ldm
    return idx


_LORA_PARTS = {"lora_down.weight": "down", "lora_up.weight": "up", "lora_A.weight": "down",
               "lora_B.weight": "up", "alpha": "alpha"}


def parse_lora(path) -> tuple[dict, list]:
    groups: dict[str, dict] = {}
    unsupported = []
    for k, v in load_tensors(path).items():
        mod, _, part = k.partition(".")
        if part in _LORA_PARTS:
            groups.setdefault(mod, {})[_LORA_PARTS[part]] = v
        else:
            unsupported.append(k)
    return groups, unsupported


def apply_loras(tensors: dict, loras: list, strict: bool) -> dict:
    idx = build_lora_index(tensors.keys())
    acc: dict[str, np.ndarray] = {}
    report = {"loras": []}
    for lo in loras:
        groups, unsupported = parse_lora(lo["path"])
        if unsupported:
            raise PipelineError(f"{lo['path']}: unsupported format (LoHa/LoKr/CP/OFT/DoRA?): {unsupported[:6]} ...")
        w_unet, w_te = float(lo.get("unet", 1.0)), float(lo.get("text_encoder", 1.0))
        r = {"path": lo["path"], "unet": w_unet, "text_encoder": w_te, "matched": 0, "skipped_zero_weight": 0,
             "unmatched": [], "incomplete": [], "alpha_missing": 0}
        for mod, g in sorted(groups.items()):
            if "down" not in g or "up" not in g:
                r["incomplete"].append(mod)
                continue
            target = idx.get(mod)
            if target is None and mod.startswith("lora_unet_"):
                target = idx.get(mod)  # no further variants: stays unmatched
            if target is None:
                r["unmatched"].append(mod)
                continue
            w = w_te if target.startswith("cond_stage_model.") else w_unet
            if w == 0:
                r["skipped_zero_weight"] += 1
                continue
            cur = acc.get(target)
            if cur is None:
                cur = tensors[target].astype(np.float32)
            up, down = g["up"].astype(np.float32), g["down"].astype(np.float32)
            rank = down.shape[0]
            up2, down2 = up.reshape(up.shape[0], -1), down.reshape(rank, -1)
            if up2.shape[1] != rank:
                raise PipelineError(f"{mod}: inconsistent shape (up {up.shape}, down {down.shape})")
            delta = up2 @ down2
            if delta.size != cur.size:
                raise PipelineError(f"{mod} -> {target}: delta shape {delta.shape} does not fit {cur.shape}")
            if "alpha" in g:
                alpha = float(np.asarray(g["alpha"]).reshape(-1)[0])
            else:
                alpha = float(rank)
                r["alpha_missing"] += 1
            acc[target] = cur + (w * alpha / rank) * delta.reshape(cur.shape)
            r["matched"] += 1
        orphans = [m for m, g in groups.items() if set(g) == {"alpha"}]
        r["alpha_orphans"] = len(orphans)
        report["loras"].append(r)
        if r["matched"] == 0 and r["skipped_zero_weight"]:
            log(f"  WARNING: LoRA {Path(lo['path']).name}: the modules match but were all ignored (strength 0): no effect")
        elif r["matched"] == 0:
            raise PipelineError(f"{lo['path']}: no module matched the checkpoint (LoRA for another architecture?)")
        if strict and (r["unmatched"] or r["incomplete"]):
            raise PipelineError(
                f"{lo['path']}: {len(r['unmatched'])} unmatched modules and {len(r['incomplete'])} incomplete "
                f"(e.g.: {(r['unmatched'] + r['incomplete'])[:5]}). Use lora_strict: false to ignore them.")
    for k, v in acc.items():
        tensors[k] = v.astype(tensors[k].dtype)
    report["modified_tensors"] = len(acc)
    return report


def need_file(path, what: str) -> None:
    if not path or not Path(path).is_file():
        raise PipelineError(f"{what} not found: {path}")


def check_sd15_arch(path) -> None:
    """Fails in seconds if the checkpoint is not SD1.x (the toolkit only converts SD1.5): 4-channel UNet and 768
    cross-attention (CLIP ViT-L/14). SD2.x has 1024 and inpainting/instruct-pix2pix have 8-9 channels; finding out only after hours
    of calibration and quantization is the worst case. If the keys are not present, it warns and lets the run continue (does not block)."""
    meta = Reader(path).meta
    pu = "model.diffusion_model."
    checks = [(pu + "input_blocks.0.0.weight", 1, 4, "UNet with 4 input channels"),
              (pu + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight", 1, 768, "cross-attention 768 (CLIP ViT-L/14 of SD1.x)")]
    seen = 0
    for k, axis, want, what in checks:
        info = meta.get(k)
        if not info or len(info["shape"]) <= axis:
            continue
        seen += 1
        if info["shape"][axis] != want:
            raise PipelineError(f"checkpoint is not SD1.x: {k} has shape {info['shape']} (expected: {what}). "
                                "The toolkit only converts SD1.5 (not SD2.x, SDXL, inpainting...).")
    log("  checkpoint: SD1.x architecture confirmed (4-channel UNet, cross-attention 768)" if seen == len(checks)
        else "  WARNING: could not confirm the SD1.x architecture (UNet keys not found); continuing")


def stage_merge(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    ctx.common.mkdir(parents=True, exist_ok=True)
    need_file(cfg.get("checkpoint"), "checkpoint")
    check_sd15_arch(cfg["checkpoint"])
    for lo in cfg["loras"]:
        need_file(lo["path"], "LoRA")
    if not cfg["loras"]:
        h = hashes_of_file(cfg["checkpoint"])
        write_json(ctx.common / "merge_report.json", {"loras": [], "note": "no LoRA: original checkpoint"})
    else:
        log("loading the checkpoint (all tensors in RAM)...")
        tensors = load_tensors(cfg["checkpoint"])  # bf16 -> fp32 (lossless); fp16/fp32 kept
        report = apply_loras(tensors, cfg["loras"], cfg["lora_strict"])
        if not any(k.startswith(COMP_PREFIX["vae"]) for k in tensors):
            raise PipelineError("the result has no VAE weights (first_stage_model.*) - invalid checkpoint for conversion")
        write_json(ctx.common / "merge_report.json", report)
        h = component_hashes(tensors.keys, tensors.__getitem__)
        from safetensors.numpy import save_file
        tmp = ctx.common / "merged.safetensors.tmp"
        save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(tmp), metadata={"format": "pt"})
        os.replace(tmp, ctx.common / "merged.safetensors")
        for r in report["loras"]:
            log(f"  LoRA {Path(r['path']).name}: {r['matched']} modules applied, {len(r['unmatched'])} unmatched")
    for comp in ("vae", "clip", "unet"):
        if not h[comp]["tensors"]:
            raise PipelineError(f"checkpoint has no '{comp}' tensors ({COMP_PREFIX[comp]}*): non-A1111/LDM key format?")
    write_json(ctx.common / "component_hashes.json", h)
    return {"hashes": {k: (v["sha256"] or "")[:12] for k, v in h.items()}}


# ----------------------------------------------------------------------------------------------
# calibration data generation (per image, with checkpoint)
# ----------------------------------------------------------------------------------------------
def gen_dir(ctx: Ctx) -> Path:
    return ctx.common / "calib_gen" / ctx.keys["gen"][:12]


def valid_ckpt(path: Path) -> bool:
    try:
        with np.load(path) as z:
            return all(k in z.files for k in ("unet_sample", "unet_t", "unet_text", "vae_latent"))
    except Exception:
        return False


def gen_done(ctx: Ctx) -> bool:
    d = gen_dir(ctx)
    n = len(plan_images(ctx.cfg))
    return all(valid_ckpt(d / "ckpt" / f"{i:04d}.npz") and (d / "images" / f"{i:04d}.png").exists() for i in range(n))


def stage_gen(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    g = cfg["generation"]
    d = gen_dir(ctx)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    (d / "images").mkdir(parents=True, exist_ok=True)
    items = plan_images(cfg)
    if g.get("import_dir"):
        src = Path(g["import_dir"])
        log(f"importing calibration from {src} (not generating)")
        got = 0
        for it in items:
            for sub, ext in (("ckpt", "npz"), ("images", "png")):
                f = src / sub / f"{it['i']:04d}.{ext}"
                if f.exists():
                    shutil.copy2(f, d / sub / f.name)
            got += int(valid_ckpt(d / "ckpt" / f"{it['i']:04d}.npz") and (d / "images" / f"{it['i']:04d}.png").exists())
        if got != len(items):
            raise PipelineError(f"import_dir has {got}/{len(items)} valid images")
        return {"imported_from": str(src)}
    todo = [it for it in items if not (valid_ckpt(d / "ckpt" / f"{it['i']:04d}.npz") and (d / "images" / f"{it['i']:04d}.png").exists())]
    log(f"{len(items) - len(todo)}/{len(items)} images already done; {len(todo)} to go "
        f"({sum(it['steps'] for it in todo)} UNet steps)")
    if not todo:
        return {}

    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    from PIL import Image

    dev = g["device"]
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    if g.get("threads"):
        torch.set_num_threads(int(g["threads"]))
    if g.get("flush_denormal"):
        torch.set_flush_denormal(True)
    log(f"dispositivo={dev} dtype={dtype} threads={torch.get_num_threads()}")
    pipe = StableDiffusionPipeline.from_single_file(str(ctx.model_path), safety_checker=None, torch_dtype=dtype)
    skip = int(cfg["clip_skip"])
    if skip > 1:
        pipe.text_encoder.text_model.encoder.layers = pipe.text_encoder.text_model.encoder.layers[: -(skip - 1)]
    pipe = pipe.to(dev)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, beta_schedule="scaled_linear",
                                                             **g["scheduler"])
    text_encoder, unet, vae, tok, sch = pipe.text_encoder, pipe.unet, pipe.vae, pipe.tokenizer, pipe.scheduler
    if g.get("channels_last"):
        unet = unet.to(memory_format=torch.channels_last)
    t_all = time.time()
    done_steps = 0
    total_steps = sum(it["steps"] for it in todo)
    for it in todo:
        t0 = time.time()
        ids = tok([it["negative"], it["prompt"]], padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            emb = text_encoder(ids)[0]
        gen = torch.Generator(device="cpu").manual_seed(int(it["seed"]))
        latents = torch.randn((1, unet.config.in_channels, 64, 64), generator=gen, dtype=torch.float32).to(dev, emb.dtype)
        sch.set_timesteps(it["steps"], device=dev)
        latents = latents * sch.init_noise_sigma
        samples, tsl = [], []
        for s, t in enumerate(sch.timesteps):
            lm = sch.scale_model_input(torch.cat([latents] * 2), t)
            samples.append(lm.float().cpu().numpy())
            tsl.append(int(t))
            if g.get("channels_last"):
                lm = lm.contiguous(memory_format=torch.channels_last)
            with torch.no_grad():
                npred = unet(lm, t, encoder_hidden_states=emb).sample
            n_u, n_t = npred.chunk(2)
            latents = sch.step(n_u + it["cfg"] * (n_t - n_u), t, latents).prev_sample
            done_steps += 1
            if s % 5 == 4:
                eta = (time.time() - t_all) / done_steps * (total_steps - done_steps)
                log(f"  image {it['i'] + 1}/{len(items)} step {s + 1}/{it['steps']} | total ETA ~{fmt_dur(eta)}")
        latents = latents / vae.config.scaling_factor
        with torch.no_grad():
            img = vae.decode(latents).sample
        img = ((img / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).float().numpy() * 255).round().astype("uint8")[0]
        Image.fromarray(img).save(d / "images" / f"{it['i']:04d}.png")
        tmp = d / "ckpt" / f"{it['i']:04d}.tmp.npz"
        np.savez(tmp, unet_sample=np.stack(samples).astype(np.float32), unet_t=np.array(tsl, dtype=np.int64),
                 unet_text=emb.float().cpu().numpy(), vae_latent=latents.float().cpu().numpy(),
                 cfg=np.array(it["cfg"]), seed=np.array(it["seed"]))
        os.replace(tmp, d / "ckpt" / f"{it['i']:04d}.npz")
        log(f"image {it['i'] + 1}/{len(items)} ready in {fmt_dur(time.time() - t0)} (checkpoint saved) | {sys_status(ctx.root)}")
    return {}


# ----------------------------------------------------------------------------------------------
# NEUTRAL calibration set (.npy) - shared by all backends
# ----------------------------------------------------------------------------------------------
def stage_calibset(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    c = cfg["calibration"]
    d = gen_dir(ctx)
    files = sorted((d / "ckpt").glob("[0-9][0-9][0-9][0-9].npz"))
    items = plan_images(cfg)
    files = [f for f in files if int(f.stem) < len(items)]
    cand_s, cand_t, cand_e = [], [], []
    lat, n_filtered = [], 0
    for f in files:
        with np.load(f) as z:
            samp, ts, text, vl = z["unet_sample"], z["unet_t"], z["unet_text"], z["vae_latent"]
        lat.append(vl[0])
        for s in range(samp.shape[0]):
            if float(np.abs(samp[s]).max()) > float(c["max_abs"]):
                n_filtered += 1
                continue
            for b in (0, 1):  # 0 = without prompt, 1 = with prompt
                cand_s.append(samp[s, b])
                cand_t.append(int(ts[s]))
                cand_e.append(text[b])
    n_cand = len(cand_s)
    if n_cand == 0:
        raise PipelineError("no valid sample (did all of them exceed calibration.max_abs?)")
    n = min(int(c["unet_samples"]), n_cand)
    order = np.argsort(np.array(cand_t), kind="stable")
    if c["selection"] == "stratified":
        pick = order[np.linspace(0, n_cand - 1, n).round().astype(int)]  # includes the timestep extremes
    else:
        rng = np.random.default_rng(int(cfg["generation"]["seed"]))
        pick = np.sort(rng.choice(n_cand, size=n, replace=False))
    pick = np.array(sorted(set(pick.tolist())))
    out = ctx.common / "calib"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    np.save(out / "unet_sample.npy", np.stack([cand_s[i] for i in pick]).astype(np.float32))
    np.save(out / "unet_timestep.npy", np.array([cand_t[i] for i in pick], dtype=np.int64))
    np.save(out / "unet_text.npy", np.stack([cand_e[i] for i in pick]).astype(np.float32))
    np.save(out / "vae_decoder_latent.npy", np.stack(lat).astype(np.float32))
    from PIL import Image
    imgs = []
    for f in sorted((d / "images").glob("[0-9][0-9][0-9][0-9].png"))[: len(files)]:
        im = np.asarray(Image.open(f).convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
        imgs.append(im.transpose(2, 0, 1) * 2 - 1)
    np.save(out / "vae_encoder_image.npy", np.stack(imgs).astype(np.float32))
    hist = np.histogram([cand_t[i] for i in pick], bins=10, range=(0, 1000))[0].tolist()
    manifest = {"unet": {"samples": int(len(pick)), "candidates": int(n_cand), "steps_filtered_by_max_abs": n_filtered,
                         "selection": c["selection"], "timestep_histogram_10_bins": hist,
                         "inputs": {"sample": [4, 64, 64], "timestep": "int64 scalar", "text": [77, 768]}},
                "vae_decoder": {"samples": len(lat), "input": [4, 64, 64]},
                "vae_encoder": {"samples": len(imgs), "input": [3, 512, 512], "range": [-1, 1]}}
    write_json(out / "manifest.json", manifest)
    log(f"calibration: UNet {len(pick)}/{n_cand} samples, VAE dec {len(lat)}, VAE enc {len(imgs)}; timestep histogram {hist}")
    return {"unet_samples": int(len(pick))}


# ----------------------------------------------------------------------------------------------
# ONNX (via export_onnx.py from the Local Dream toolkit: keeps the app's input/output contract)
# ----------------------------------------------------------------------------------------------
ONNX_EXPECTED = ["clip/model.onnx", "clip/pos_emb.bin", "clip/token_emb.bin", "unet/model.onnx",
                 "vae_encoder/model.onnx", "vae_decoder/model.onnx"]


def onnx_ok(ctx: Ctx) -> bool:
    return all((ctx.common / "onnx" / p).exists() for p in ONNX_EXPECTED)


# Runs export_onnx.py inside this wrapper. Adjustments, all found in real runs:
#  1) forced opset_version (recent PyTorch exports opset > 14, which QNN 2.28 rejects);
#  2) get_timestep_embedding without Slice: QNN 2.28 rejects /time_proj/Slice ("Stride is zero").
#     NOTE: the toolkit ships its OWN COPY of diffusers in redefined_modules/diffusers/models/,
#     so patching only the installed diffusers is not enough. The patch scans ALL loaded modules
#     that have the symbol, and repeats it inside torch.onnx.export (when the export has already imported everything).
_EXPORT_WRAPPER = """
import math, runpy, sys
sys.path.insert(0, {tk!r})  # with 'python -c' sys.path[0] would be the cwd; the toolkit has redefined_modules

def _gte(timesteps, embedding_dim, flip_sin_to_cos=False, downscale_freq_shift=1, scale=1, max_period=10000, **_kw):
    import torch
    half = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half - downscale_freq_shift)
    emb = scale * (timesteps[:, None].float() * torch.exp(exponent)[None, :])
    s, c = torch.sin(emb), torch.cos(emb)
    return torch.cat([c, s] if flip_sin_to_cos else [s, c], dim=-1)  # same as slice+flip, without Slice

def _patch(verbose=False):
    hits = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            fn = getattr(mod, "get_timestep_embedding", None)
            if fn is None or fn is _gte:
                continue
            mod.get_timestep_embedding = _gte
            hits.append(name)
        except Exception:
            pass
    if verbose:
        print("sd15conv: get_timestep_embedding without Slice -> " +
              (", ".join(hits) if hits else "NO NEW MODULE (already patched in an earlier call, or the patch did not take effect!)"), file=sys.stderr)
    return hits

def _patch_geglu(verbose=False):
    import torch
    hits = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        try:
            cls = getattr(mod, "GEGLU", None)
            if cls is not None and not getattr(cls, "_sd15conv_patched", False):
                def _geglu_fwd(self, hidden_states, *args, **kwargs):
                    hidden_states = self.proj(hidden_states, *args, **kwargs)
                    half = self.proj.out_features // 2
                    hidden_states, gate = torch.split(hidden_states, [half, half], dim=-1)
                    if hasattr(self, "mult_1"):
                        return self.mult_1(hidden_states, self.gelu(gate))
                    return hidden_states * self.gelu(gate)
                cls.forward = _geglu_fwd
                cls._sd15conv_patched = True
                hits.append(name)
        except Exception:
            pass
    if verbose:
        print("sd15conv: GEGLU without Slice -> " +
              (", ".join(hits) if hits else "NO NEW MODULE (already patched in an earlier call, or the patch did not take effect!)"), file=sys.stderr)
    return hits

for _m in ("diffusers.models.embeddings", "redefined_modules.diffusers.models.embeddings",
           "diffusers.models.activations", "redefined_modules.diffusers.models.activations"):
    try:
        __import__(_m)
    except Exception:
        pass
_patch()
_patch_geglu()

# 3) transformers >= 5: CLIPEncoder.forward no longer has 'causal_attention_mask'. The toolkit's export_onnx.py
#    passes it by keyword; there it falls into **kwargs and is ignored WITHOUT error -> CLIP exported without causal mask
#    (good images, prompt ignored). Here it is translated to 'attention_mask' (4D additive mask, eager path).
#    With transformers 4.x the parameter exists and nothing is changed.
try:
    import inspect
    from transformers.models.clip import modeling_clip as _mc
    _enc = _mc.CLIPEncoder
    if "causal_attention_mask" not in inspect.signature(_enc.forward).parameters:
        _enc_fwd = _enc.forward
        def _clip_fwd(self, inputs_embeds, attention_mask=None, causal_attention_mask=None, **kw):
            if causal_attention_mask is not None:
                attention_mask = causal_attention_mask if attention_mask is None else attention_mask + causal_attention_mask
            return _enc_fwd(self, inputs_embeds, attention_mask=attention_mask, **kw)
        _enc.forward = _clip_fwd
        print("sd15conv: CLIPEncoder.forward adapted (causal_attention_mask -> attention_mask)", file=sys.stderr)
except Exception as _e:
    print("WARNING: CLIP causal mask patch not applied (%s: %s)" % (type(_e).__name__, _e), file=sys.stderr)

try:
    import torch
    _orig = torch.onnx.export
    def _export(*args, **kwargs):
        if {opset!r} is not None:
            kwargs.setdefault("opset_version", {opset!r})
        _patch(verbose=True)   # the export modules only exist now
        _patch_geglu(verbose=True)
        return _orig(*args, **kwargs)
    torch.onnx.export = _export
except Exception as _e:
    print("WARNING: torch.onnx.export not available (%s): opset not forced" % _e, file=sys.stderr)

sys.argv = {argv!r}
runpy.run_path({script!r}, run_name="__main__")
"""


def sanitize_onnx(onnx_root: Path, fix_allowzero: bool, cap_opset) -> dict:
    """Adjusts the ONNX for QNN 2.28 WITHOUT loading the weights (the UNet is ~3.4 GB and protobuf cannot exceed 2 GB):
    Reshape allowzero 1->0 and (optionally) opset above cap_opset reduced. External weights stay untouched."""
    import onnx
    paths = sorted(onnx_root.glob("*/model.onnx"))
    if not paths:
        raise PipelineError(f"no model.onnx in {onnx_root}")
    report = {}
    for path in paths:
        model = onnx.load(str(path), load_external_data=False)
        n, capped = 0, None
        if fix_allowzero:
            for node in model.graph.node:
                if node.op_type == "Reshape":
                    for attr in node.attribute:
                        if attr.name == "allowzero" and attr.i != 0:
                            attr.i = 0
                            n += 1
        if cap_opset:
            for op in model.opset_import:
                if op.domain in ("", "ai.onnx") and op.version > int(cap_opset):
                    capped = (op.version, int(cap_opset))
                    op.version = int(cap_opset)
        report[path.parent.name] = {"reshape_allowzero_fixed": n, "opset_capped": capped}
        if n or capped:
            tmp = path.with_suffix(".onnx.tmp")
            onnx.save(model, str(tmp))  # same directory: the relative references to the external weights stay valid
            os.replace(tmp, path)
            log(f"  ONNX {path.parent.name}: {n} Reshape allowzero->0" + (f", opset {capped[0]}->{capped[1]}" if capped else ""))
    return report


def _slice_problems(mo) -> list:
    """Slices that QNN 2.28 rejects in StridedSlice validation (found in a real run).
    The time_proj one comes from the slice+flip of get_timestep_embedding: the export wrapper eliminates it."""
    import onnx
    pb, tp, inits = [], [], None
    for n in mo.graph.node:
        if n.op_type != "Slice":
            continue
        if "time_proj" in n.name:
            tp.append(n.name)
            continue
        if len(n.input) >= 5:
            if inits is None:
                inits = {t.name: t for t in mo.graph.initializer}
            t = inits.get(n.input[4])
            if t is not None and t.data_location != onnx.TensorProto.EXTERNAL:
                try:
                    if any(int(v) == 0 for v in onnx.numpy_helper.to_array(t).reshape(-1)):
                        pb.append(f"Slice '{n.name}' with step 0 (QNN rejects stride 0)")
                except Exception:
                    pass
    if tp:
        pb.append(f"{len(tp)} Slice(s) in time_proj (e.g.: {tp[0]}): QNN 2.28 rejects them ('Stride is zero'). "
                  "The get_timestep_embedding patch did not take effect in this export - see logs/onnx_export.log "
                  "(the line 'sd15conv: get_timestep_embedding without Slice -> ...') and re-export")
    return pb


def fix_vae_encoder_onnx(src: Path, dst: Path, external_data: bool = False) -> dict:
    """The VAE encoder exported by torch 2.8 (opset 14) has two constructs that QNN 2.28 refuses (real run):
    (1) Pad(0,1,0,1) before the downsample Conv, with the pads computed in the graph -> 'Expected 512 but got 513' at the previous Add;
    (2) torch.chunk(mean/logvar) as 2 Slices with limits computed in the graph -> 'Stride is zero'.
    Rewrites the graph in a mathematically equivalent way: Pad -> Conv padding; chunk -> a single Split.
    Only writes 'dst' if something changed. Returns the counts.
    external_data=True (UNet, ~3.4 GB of external weights): reads ONLY the graph, without loading the weights; 'dst' keeps the
    references to the external weights (the caller must make them available next to 'dst', see fix_unet)."""
    import numpy as np
    import onnx
    from onnx import TensorProto as TP, helper as oh, numpy_helper as nh, shape_inference
    m = onnx.load(str(src), load_external_data=not external_data)
    st = {"pads": 0, "slices": 0, "chunks": 0}
    g = m.graph
    def shapes() -> dict:
        out = {}
        for v in list(shape_inference.infer_shapes(m, data_prop=True).graph.value_info) + list(g.input):
            out[v.name] = [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
        return out

    rank = {k: len(v) for k, v in shapes().items()}
    cv = {t.name: nh.to_array(t) for t in g.initializer if len(t.dims) <= 1 and t.data_location != onnx.TensorProto.EXTERNAL}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    cv[n.output[0]] = nh.to_array(a.t)
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)

    # (1) Pad -> padding of the next Conv (only constant 4D Pad with (0,1,0,1), value 0, and Conv without its own padding)
    for n in list(g.node):
        if n.op_type != "Pad" or len(n.input) < 2 or rank.get(n.input[0]) != 4:
            continue
        if next((a.s for a in n.attribute if a.name == "mode"), b"constant") != b"constant":
            continue
        if len(n.input) > 2 and n.input[2] in cv and float(cv[n.input[2]]) != 0.0:  # known value != 0: not zero padding
            continue
        pads = cv.get(n.input[1])
        if pads is not None and pads.tolist() != [0, 0, 0, 0, 0, 0, 1, 1]:
            continue  # constant pads that differ from the diffusers downsample: do not touch
        users = cons.get(n.output[0], [])
        if len(users) != 1 or users[0].op_type != "Conv":
            continue
        conv = users[0]
        cp = next((a for a in conv.attribute if a.name == "pads"), None)
        if (cp is not None and any(cp.ints)) or any(a.name == "auto_pad" and a.s != b"NOTSET" for a in conv.attribute):
            continue
        if cp is None:
            cp = conv.attribute.add()
            cp.name, cp.type = "pads", onnx.AttributeProto.INTS
        del cp.ints[:]
        cp.ints.extend([0, 0, 1, 1])  # [H_start, W_start, H_end, W_end]
        conv.input[0] = n.input[0]
        n.output[0] = n.output[0] + "_removed"  # the Pad node is left unused and is removed at the end
        st["pads"] += 1

    # (2) Slice with limits computed in the graph -> constants; then, sibling slices that divide an axis -> Split
    from onnx.reference import ReferenceEvaluator
    graph_in = {i.name for i in g.input} - {t.name for t in g.initializer}
    shp = shapes()  # recomputed AFTER the Pad: with dynamic pads the downstream shapes were unknown

    def eval_param(stop, target, dims):
        seen, keep, stack = set(), set(), [target]
        while stack:
            t = stack.pop()
            if t == stop or t in seen:
                continue
            seen.add(t)
            if t in graph_in:
                raise RuntimeError("depends on more than the shape of the input tensor")
            p = prod.get(t)
            if p is not None:
                keep.add(id(p))
                stack.extend(i for i in p.input if i)
        sub_nodes = [n0 for n0 in g.node if id(n0) in keep]
        if len(sub_nodes) > 50:
            raise RuntimeError("subgraph too large")
        if any(stop in n0.input and n0.op_type not in ("Shape", "Size") for n0 in sub_nodes):
            raise RuntimeError("the limits depend on the tensor VALUES, not only its shape (evaluating with zeros would give a wrong result)")
        used = {i for n0 in sub_nodes for i in n0.input}
        sg = oh.make_graph(sub_nodes, "sub", [oh.make_tensor_value_info(stop, TP.FLOAT, dims)], [oh.make_empty_tensor_value_info(target)],
                           [t for t in g.initializer if t.name in used])
        sub = oh.make_model(sg, opset_imports=list(m.opset_import))
        sub.ir_version = m.ir_version
        return ReferenceEvaluator(sub).run(None, {stop: np.zeros(dims, np.float32)})[0]

    parts = []
    for n in list(g.node):
        if n.op_type != "Slice":
            continue
        par = [(n.input[k] if k < len(n.input) and n.input[k] else None) for k in range(1, 5)]  # starts, ends, axes, steps
        if all(p is None or p in cv for p in par):
            continue
        dims = shp.get(n.input[0])
        if not dims or any(d is None for d in dims):
            continue
        try:
            vals = [None if p is None else (cv[p] if p in cv else eval_param(n.input[0], p, dims)) for p in par]
        except Exception as e:
            log(f"  WARNING: Slice '{n.name}' not evaluated ({e}); left as it is")
            continue
        s0, e0, ax, sp = vals
        ax = list(range(len(s0))) if ax is None else [int(x) for x in ax]
        sp = [1] * len(s0) if sp is None else [int(x) for x in sp]
        if any(x < 0 for x in sp):
            continue
        r = len(dims)
        b, e_, t_ = [0] * r, list(dims), [1] * r
        for a, x0, x1, x2 in zip(ax, s0, e0, sp):
            b[a % r], e_[a % r], t_[a % r] = slice(int(x0), int(x1), x2).indices(dims[a % r])
        diff = [a for a in range(r) if (b[a], e_[a]) != (0, dims[a])]
        if len(diff) == 1 and all(x == 1 for x in t_):
            parts.append(dict(node=n, data=n.input[0], axis=diff[0], start=b[diff[0]], end=e_[diff[0]], dims=dims))
        names = []
        for key, v in (("starts", b), ("ends", e_), ("axes", list(range(r))), ("steps", t_)):
            nm = f"{n.name}/{key}_static"
            g.initializer.append(nh.from_array(np.array(v, np.int64), nm))
            names.append(nm)
        del n.input[1:]
        n.input.extend(names)
        st["slices"] += 1
    opset = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=0)
    groups = {}
    for p in parts:
        groups.setdefault((p["data"], p["axis"]), []).append(p)
    nodes = list(g.node)
    for (data, axis), ps in groups.items():
        ps.sort(key=lambda p: p["start"])
        if not (opset >= 13 and len(ps) >= 2 and ps[0]["start"] == 0 and ps[-1]["end"] == ps[0]["dims"][axis]
                and all(a["end"] == b["start"] for a, b in zip(ps, ps[1:]))):
            continue
        sp_name = f"{data}/split_static"
        g.initializer.append(nh.from_array(np.array([p["end"] - p["start"] for p in ps], np.int64), sp_name))
        first = min(nodes.index(p["node"]) for p in ps)
        nodes = [x for x in nodes if all(x is not p["node"] for p in ps)]
        nodes.insert(first, oh.make_node("Split", [data, sp_name], [p["node"].output[0] for p in ps], axis=axis, name=f"/Split_chunk_{st['chunks']}"))
        st["chunks"] += 1

    if not any(st.values()):
        return st
    # removes unused nodes (Pad, Shape/Gather/Mul of the limits...), unused initializers and old shapes
    needed = {o.name for o in g.output}
    keep = []
    for n in reversed(nodes):
        if any(o in needed for o in n.output):
            keep.append(n)
            needed.update(i for i in n.input if i)
    keep.reverse()
    del g.node[:]
    g.node.extend(keep)
    used = {i for n in g.node for i in n.input}
    inits = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(inits)
    del g.value_info[:]
    onnx.save(m, str(dst))
    return st


def dynamic_slices(m) -> int:
    """Number of Slices whose starts/ends/axes/steps are NOT constants (QNN 2.28 rejects them: 'Stride is zero')."""
    ini = {t.name for t in m.graph.initializer}
    cst = {o for n in m.graph.node if n.op_type == "Constant" for o in n.output}
    return sum(1 for n in m.graph.node if n.op_type == "Slice" and any(i and i not in ini and i not in cst for i in n.input[1:]))


def onnx_report(path: Path) -> dict:
    """Diagnosis of a model.onnx WITHOUT loading the weights: size, protobuf reading, external weight files."""
    import onnx
    rep: dict = {"file": str(path), "size": path.stat().st_size, "problems": []}
    pb = rep["problems"]
    if rep["size"] == 0:
        pb.append("empty file")
        return rep
    if rep["size"] > 2_000_000_000:
        pb.append(f"model.onnx is {rep['size'] / 1e9:.1f} GB (>2 GB): protobuf cannot read it; the weights must be in external files")
    try:
        mo = onnx.load(str(path), load_external_data=False)
    except Exception as e:
        pb.append(f"could not read the protobuf ({type(e).__name__}: {str(e)[:120]}) - corrupted/truncated file?")
        return rep
    rep.update(ir_version=mo.ir_version, nodes=len(mo.graph.node),
               opset=[(o.domain or "ai.onnx", o.version) for o in mo.opset_import])
    rep["slice_nodes"] = sum(1 for n in mo.graph.node if n.op_type == "Slice")
    rep["dynamic_slices"] = dynamic_slices(mo)
    pb.extend(_slice_problems(mo))
    ext: dict[str, int] = {}
    embedded = 0
    for t in mo.graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            kv = {e.key: e.value for e in t.external_data}
            need = int(kv.get("offset", 0)) + int(kv.get("length", 0))
            ext[kv.get("location", "?")] = max(ext.get(kv.get("location", "?"), 0), need)
        else:
            embedded += len(t.raw_data)
    for loc, need in ext.items():
        f = path.parent / loc
        if not f.exists():
            pb.append(f"external weights file '{loc}' is missing")
        elif f.stat().st_size < need:
            pb.append(f"'{loc}' truncated: has {f.stat().st_size} bytes and needs >= {need}")
    rep.update(external_files=len(ext), external_bytes=sum(ext.values()), embedded_bytes=embedded)
    return rep


def validate_onnx_dir(root: Path) -> None:
    bad = []
    for p in sorted(root.glob("*/model.onnx")):
        r = onnx_report(p)
        if r["problems"]:
            bad.append(f"{p.parent.name}: " + "; ".join(r["problems"]))
    if bad:
        raise PipelineError("invalid ONNX (detected before quantizing):\n" + "\n".join(bad) +
                            "\nRedo only the ONNX with:  sd15conv.py clean <cfg> --stage onnx  and  run  (calibration and VAEs are kept)")


def stage_onnx(ctx: Ctx) -> dict:
    tk = Path(ctx.cfg["toolkit_dir"])
    script = tk / "export_onnx.py"
    if not script.is_file():
        raise PipelineError(f"cannot find {script} (toolkit_dir)")
    ox = ctx.cfg["onnx"]
    out = ctx.common / "onnx"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    argv = ["export_onnx.py", "--model_path", str(ctx.model_path), "--clip_skip", str(ctx.cfg["clip_skip"])]
    opset = None if ox.get("opset") is None else int(ox["opset"])
    # the wrapper always runs: even with opset: null, the timestep embedding patch is still needed
    wrapper = _EXPORT_WRAPPER.format(tk=str(tk), opset=opset, argv=argv, script=str(script))
    run_cmd(ctx, "onnx_export", [sys.executable, "-c", wrapper], cwd=out, heartbeat=120.0,
            show=f"python export_onnx.py {' '.join(argv[1:])}   [opset_version={opset}, timestep without Slice]")
    missing = [p for p in ONNX_EXPECTED if not (out / p).exists()]
    if missing:
        raise PipelineError(f"export_onnx.py finished but these are missing: {missing}")
    if ox.get("fix_reshape_allowzero") or ox.get("cap_opset"):
        log("adjusting the ONNX for QNN (Reshape allowzero / opset)")
        rep_ = sanitize_onnx(out, bool(ox.get("fix_reshape_allowzero")), ox.get("cap_opset"))
        write_json(out / "sanitize_report.json", rep_)
    validate_onnx_dir(out)
    return {}


# ----------------------------------------------------------------------------------------------
# running external tools, with memory/swap monitoring
# ----------------------------------------------------------------------------------------------
def _meminfo() -> dict:
    d = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            d[k] = int(v.split()[0])
    except OSError:
        pass
    return d


def _vmstat() -> dict:
    d = {}
    try:
        for line in open("/proc/vmstat"):
            k, v = line.split()
            if k in ("pswpin", "pswpout"):
                d[k] = int(v)
    except OSError:
        pass
    return d


def disk_free_gb(path) -> float:
    """Free space (GiB) of the filesystem of 'path' (or of the nearest existing parent). NaN if it cannot be measured."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 2 ** 30
    except OSError:
        return float("nan")


def sys_status(path) -> str:
    """CURRENT state (not peaks): RAM and swap used + free disk. This is what is shown on screen every 2 minutes."""
    m = _meminfo()
    parts = []
    if m:
        gi = 1048576.0
        ram_t, ram_a = m.get("MemTotal", 0) / gi, m.get("MemAvailable", 0) / gi
        sw_t, sw_f = m.get("SwapTotal", 0) / gi, m.get("SwapFree", 0) / gi
        parts.append(f"RAM {ram_t - ram_a:.1f}/{ram_t:.1f} GiB")
        parts.append(f"swap {sw_t - sw_f:.1f}/{sw_t:.1f} GiB")
    parts.append(f"disk free {disk_free_gb(path):.1f} GiB")
    return " | ".join(parts)


def min_free_gib(ctx) -> float:
    """Lowest free space between the workdir and the cache_dir (they may be on different disks)."""
    vals = [disk_free_gb(ctx.root)]
    cd = ctx.cfg.get("cache_dir")
    if cd:
        vals.append(disk_free_gb(cd))
    vals = [v for v in vals if v == v]   # no NaN
    return min(vals) if vals else float("inf")


class Monitor(threading.Thread):
    def __init__(self, csv: Path, interval: float = 30.0, disk_path=None):
        super().__init__(daemon=True)
        self.csv, self.interval, self._stop_ev = csv, interval, threading.Event()
        self.disk_path = disk_path or csv.parent
        self.min_avail_mb = None
        self.max_swap_mb = 0
        self.min_disk_gb = None
        self.v0 = _vmstat()
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        self.csv.write_text("time,mem_avail_MB,swap_used_MB,disk_free_GiB,pswpin,pswpout\n")

    def sample(self) -> None:
        m, v = _meminfo(), _vmstat()
        if not m:
            return
        avail = m.get("MemAvailable", 0) // 1024
        swap = (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) // 1024
        disk = disk_free_gb(self.disk_path)
        self.min_avail_mb = avail if self.min_avail_mb is None else min(self.min_avail_mb, avail)
        self.max_swap_mb = max(self.max_swap_mb, swap)
        if disk == disk:   # no NaN
            self.min_disk_gb = disk if self.min_disk_gb is None else min(self.min_disk_gb, disk)
        with open(self.csv, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')},{avail},{swap},{disk:.1f},{v.get('pswpin', 0)},{v.get('pswpout', 0)}\n")

    def run(self) -> None:
        while not self._stop_ev.wait(self.interval):
            self.sample()

    def finish(self) -> dict:
        self._stop_ev.set()
        self.sample()
        v = _vmstat()
        out = {"min_mem_available_MB": self.min_avail_mb, "max_swap_used_MB": self.max_swap_mb,
               "pswpout_pages": v.get("pswpout", 0) - self.v0.get("pswpout", 0)}
        if self.min_disk_gb is not None:
            out["min_disk_free_GiB"] = round(self.min_disk_gb, 1)
        return out

    def brief(self) -> str:
        return (f"mem_avail_min={self.min_avail_mb}MB swap_max={self.max_swap_mb}MB"
                + (f" disco_min={self.min_disk_gb:.1f}GiB" if self.min_disk_gb is not None else ""))


def run_cmd(ctx: Ctx, label: str, argv: list, cwd, sdk: str | None = None, env: dict | None = None,
            heartbeat: float = 120.0, show: str | None = None) -> dict:
    ctx.logs.mkdir(parents=True, exist_ok=True)
    safe = label.replace("/", "_")
    logf, timef = ctx.logs / f"{safe}.log", ctx.logs / f"{safe}.time"
    cmd = [str(a) for a in argv]
    if sdk:
        cmd = ["bash", "-c", 'source "$1/bin/envsetup.sh" >/dev/null 2>&1 || { echo "envsetup.sh failed" >&2; exit 97; }; '
                             'shift; exec "$@"', "_", str(sdk)] + cmd
    if os.path.exists("/usr/bin/time"):
        timef.unlink(missing_ok=True)
        cmd = ["/usr/bin/time", "-v", "-o", str(timef)] + cmd
    mon = Monitor(ctx.logs / f"{safe}.mem.csv", interval=float(os.environ.get("SD15CONV_MON_INTERVAL", 30)), disk_path=ctx.root)
    mon.start()
    stop_gb = float(ctx.cfg.get("preflight", {}).get("disk_stop_gb", 0) or 0)
    poll = max(0.2, min(float(heartbeat), float(os.environ.get("SD15CONV_POLL_S", 15))))
    t0 = time.time()
    last_hb = t0
    log(f"  $ {show or ' '.join(str(a) for a in argv)[:200]}")
    with open(logf, "ab") as lf:
        lf.write(f"\n===== {time.strftime('%F %T')}  {label} =====\n".encode())
        lf.flush()
        p = subprocess.Popen(cmd, cwd=str(cwd), env=dict(os.environ, **(env or {})), stdout=lf,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try:
                    rc = p.wait(timeout=poll)
                    break
                except subprocess.TimeoutExpired:
                    free = min_free_gib(ctx)
                    if stop_gb and free < stop_gb:   # stop cleanly instead of letting the disk fill up (crash in the middle of a step)
                        raise PipelineError(
                            f"disk almost full ({free:.1f} GiB free; minimum {stop_gb:g}): stopped '{label}' cleanly. "
                            "Free some space and run the same command again (it resumes at this step).")
                    if time.time() - last_hb >= float(heartbeat):
                        last_hb = time.time()
                        log(f"  ... {label}: running for {fmt_dur(time.time() - t0)} | {sys_status(ctx.root)}")
        except BaseException:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=20)
                except Exception:
                    pass
            except Exception:
                pass
            try:
                os.killpg(p.pid, signal.SIGKILL)   # nothing in the group survives (e.g. a worker that ignores SIGTERM)
            except Exception:
                pass
            mon.finish()
            raise
    metrics = mon.finish()
    metrics["wall_s"] = round(time.time() - t0)
    try:
        for line in timef.read_text().splitlines():
            if "Maximum resident set size" in line:
                metrics["max_rss_MB"] = int(line.split(":")[1]) // 1024
    except OSError:
        pass
    if rc != 0:
        tail = logf.read_text(errors="replace").splitlines()[-15:]
        raise PipelineError(f"{label} failed (rc={rc}). Log: {logf}\n" + "\n".join(tail))
    log(f"  ok: {label} in {fmt_dur(metrics['wall_s'])} | RSS max {metrics.get('max_rss_MB', '?')} MB | {mon.brief()}")
    return metrics


# ----------------------------------------------------------------------------------------------
# cache of compiled components (by content key)
# ----------------------------------------------------------------------------------------------
def cache_path(ctx: Ctx, backend: str, tier: str, comp: str, key: str) -> Path:
    return Path(ctx.cfg["cache_dir"]) / backend / tier / comp / key[:24]


def cache_get(ctx: Ctx, backend: str, tier: str, comp: str, key: str, dest: Path) -> bool:
    src = cache_path(ctx, backend, tier, comp, key)
    f = src / f"{comp}.bin"
    if (src / "OK").exists() and f.exists():
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest / f.name)
        return True
    return False


def cache_put(ctx: Ctx, backend: str, tier: str, comp: str, key: str, binfile: Path) -> None:
    d = cache_path(ctx, backend, tier, comp, key)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binfile, d / binfile.name)
    write_json(d / "meta.json", {"component": comp, "model": ctx.cfg["name"], "created": time.strftime("%F %T")})
    (d / "OK").write_text("ok")


# ----------------------------------------------------------------------------------------------
# backends
# ----------------------------------------------------------------------------------------------
class Backend:
    name = "base"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    def run(self) -> None:
        raise NotImplementedError


class MediatekBackend(Backend):
    """Reserved interface. NOT IMPLEMENTED: the NeuroPilot tools have not been verified.
    You already have in common/: ONNX (onnx/), neutral calibration .npy (calib/) and manifest.json."""
    name = "mediatek"

    def run(self) -> None:
        raise NotImplementedError(
            "backend 'mediatek' not implemented. The common stage (--until onnx) is ready: use common/onnx/ and "
            "common/calib/*.npy as input to the MediaTek converter, and implement the conversion here.")


class QnnBackend(Backend):
    name = "qnn"

    def __init__(self, ctx: Ctx):
        super().__init__(ctx)
        q = ctx.cfg["backend"]["qnn"]
        self.q = q
        self.tier = q["tier"]
        self.sdk = q["sdk_root"]
        self.work = ctx.root / "backends" / f"qnn-{self.tier}"
        self.out = self.work / f"output_512/qnn_models_{self.tier}"
        self.tk = Path(ctx.cfg["toolkit_dir"])

    # -- keys --------------------------------------------------------------------------------
    def opts(self) -> dict:
        return {"tier": self.tier, "flags": self.q["converter_flags"], "target": self.q["lib_target"],
                "sdk": Path(self.sdk).name,
                "htp_cfg": [file_sha256(self.tk / f"htp_backend_{self.tier}.json")[:12],
                            file_sha256(self.tk / f"htp_config_{self.tier}.json")[:12]]}

    def comp_key(self, comp: str) -> str:
        c, h = self.ctx.cfg, self.ctx.hashes
        g = c["generation"]
        data_id = ({"import": self.ctx.keys["gen"]} if g.get("import_dir")
                   else {"images": plan_images(c), "sched": g["scheduler"],
                         "dtype": "fp16" if g["device"] == "cuda" else "fp32"})
        gen_id = {"data": data_id, "clip_skip": c["clip_skip"], "clip": h["clip"]["sha256"],
                  "unet": h["unet"]["sha256"], "sel": c["calibration"]}
        if comp == "unet":
            ident = {"unet_w": h["unet"]["sha256"], "opts": self.opts()}
            if c["reuse"]["unet"] == "off":
                ident["model"] = c["name"]
            return jhash(ident | {"calib_identity": gen_id})
        mode = c["reuse"]["vae"]
        ident = {"vae_w": h["vae"]["sha256"], "comp": comp, "opts": self.opts()}
        if mode == "strict":
            ident["calib_identity"] = gen_id
        elif mode == "off":
            ident["model"] = c["name"]
        return jhash(ident)

    # -- steps -------------------------------------------------------------------------------
    def write_raw(self, name: str, rows: list[list[np.ndarray]]) -> None:
        d = self.work / f"{name}_input_raw"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        lines = []
        for i, row in enumerate(rows):
            paths = []
            for j, a in enumerate(row):
                a = np.ascontiguousarray(a)
                if a.dtype == np.int64:
                    a = a.astype(np.int32)
                p = d / f"{i}_{j}.raw"
                a.tofile(p)
                paths.append(f"./{name}_input_raw/{i}_{j}.raw")
            lines.append(" ".join(paths))
        (self.work / f"input_list_{name}.txt").write_text("\n".join(lines) + "\n")

    def prepare_inputs(self, comp: str) -> None:
        cal = self.ctx.common / "calib"
        if comp == "unet":
            s, t, e = (np.load(cal / f"unet_{x}.npy") for x in ("sample", "timestep", "text"))
            self.write_raw("unet", [[s[i], np.array(t[i], dtype=np.int64), e[i]] for i in range(len(s))])
        elif comp == "vae_decoder":
            self.write_raw("vae_decoder", [[x] for x in np.load(cal / "vae_decoder_latent.npy")])
        else:
            self.write_raw("vae_encoder", [[x] for x in np.load(cal / "vae_encoder_image.npy")])

    def fix_vae_encoder(self, src: Path) -> Path:
        """Adjusted copy of the VAE encoder ONNX for QNN 2.28 (see fix_vae_encoder_onnx). On error, uses the original."""
        dst = self.work / "onnx_fixed" / "vae_encoder.onnx"
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            st = fix_vae_encoder_onnx(src, dst)
        except Exception as e:
            log(f"  WARNING: adjusting the VAE encoder ONNX failed ({type(e).__name__}: {e}); using the original ONNX")
            return src
        if not dst.exists():
            log("  VAE encoder: ONNX without problematic Pad/Slice; using the original")
            return src
        log(f"  VAE encoder: ONNX adjusted for QNN (Pad->Conv: {st['pads']}, constant Slices: {st['slices']}, chunk->Split: {st['chunks']})")
        return dst

    def _check_slices(self, path: Path, comp: str, fatal: bool) -> None:
        """Slices with limits computed in the graph: QNN 2.28 rejects them ('Stride is zero'), but only at the end of quantization."""
        import onnx
        try:
            left = dynamic_slices(onnx.load(str(path), load_external_data=False))
        except Exception as e:
            log(f"  WARNING: could not check the Slices of {comp} ({type(e).__name__}: {e})")
            return
        if not left:
            return
        msg = f"{comp}: the ONNX has {left} Slice(s) with limits computed in the graph; QNN 2.28 rejects them ('Stride is zero')."
        if fatal:
            raise PipelineError(msg + " Aborted before spending hours on quantization (turn off with backend.qnn.strict_slices: false).")
        log("  WARNING: " + msg)

    def fix_unet(self, src: Path) -> Path:
        """Adjusted copy of the UNet ONNX: the GEGLU chunk() comes out as 2 Slices with limits computed in the graph (32 in SD1.5)
        -> 'Stride is zero' in QNN 2.28. Rewrites them as 1 Split (mathematically equal). Does not read or copy the weights
        (hard link to the original weights.pb; copies only if it is on another disk). Unlike the VAE encoder, FAILS EARLY if
        any computed Slice remains: the original would only fail hours later, at the end of quantization."""
        import onnx
        try:
            if dynamic_slices(onnx.load(str(src), load_external_data=False)) == 0:
                log("  UNet: ONNX without Slices with computed limits; using the original")
                return src
        except Exception as e:
            log(f"  WARNING: could not check the UNet Slices ({type(e).__name__}: {e}); trying the adjustment")
        ddir = self.work / "onnx_fixed" / "unet"
        dst = ddir / "model.onnx"
        shutil.rmtree(ddir, ignore_errors=True)
        ddir.mkdir(parents=True, exist_ok=True)
        try:
            st = fix_vae_encoder_onnx(src, dst, external_data=True)
        except Exception as e:
            raise PipelineError(f"UNet: the ONNX adjustment failed ({type(e).__name__}: {e}). Aborted before quantization.") from e
        if not dst.exists():
            left = dynamic_slices(onnx.load(str(src), load_external_data=False))
            if left:
                raise PipelineError(f"UNet: {left} Slice(s) with computed limits that could not be rewritten (see WARNING above); "
                                    "QNN will reject them. Aborted before spending hours on quantization.")
            log("  UNet: ONNX without Slices with computed limits; using the original")
            return src
        mo = onnx.load(str(dst), load_external_data=False)
        left = dynamic_slices(mo)
        if left:
            raise PipelineError(f"UNet: after the adjustment there are still {left} Slice(s) with computed limits. Aborted before quantization.")
        locs = {e.value for t in mo.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL
                for e in t.external_data if e.key == "location"}
        for loc in sorted(locs):
            if Path(loc).is_absolute() or ".." in Path(loc).parts:
                raise PipelineError(f"UNet: invalid external weights location: {loc}")
            s_, d_ = src.parent / loc, ddir / loc
            d_.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(s_, d_)
            except OSError:
                log(f"  UNet: no hard link for {loc}; copying ({s_.stat().st_size / 1e9:.1f} GB)")
                shutil.copy2(s_, d_)
        log(f"  UNet: ONNX adjusted for QNN (constant Slices: {st['slices']}, chunk->Split: {st['chunks']}, "
            f"remaining computed Slices: 0, external weights: {len(locs)})")
        return dst

    def component(self, comp: str) -> None:
        ctx, q = self.ctx, self.q
        key = self.comp_key(comp)
        binf = self.out / f"{comp}.bin"
        sid = f"qnn/{comp}"
        rec = ctx.state.get(sid)
        if rec.get("key") == key and rec.get("status") in ("done", "cached") and binf.exists():
            log(f"[{sid}] already complete - skipping")
            return
        reuse_on = (ctx.cfg["reuse"]["unet"] if comp == "unet" else ctx.cfg["reuse"]["vae"]) != "off"
        if reuse_on and cache_get(ctx, "qnn", self.tier, comp, key, self.out):
            log(f"[{sid}] CACHE: binary reused (identical {comp} weights and same options) - 0 s")
            ctx.state.update(sid, status="cached", key=key)
            return
        for sub in ("smoke", "quantize", "libgen", "ctxbin"):  # if the key changed, the old sub-steps are useless
            if ctx.state.get(f"{sid}/{sub}").get("key") not in (None, key):
                ctx.state.drop(lambda k, s=f"{sid}/{sub}": k == s)
        cdir = self.work / "quant" / comp
        cpp, binw = cdir / "model.cpp", cdir / "model.bin"
        lib = cdir / "lib" / q["lib_target"] / "libmodel.so"
        onnx = ctx.common / "onnx" / comp / "model.onnx"
        if comp == "vae_encoder" and q.get("fix_vae_encoder", True):
            onnx = self.fix_vae_encoder(onnx)
        elif comp == "unet" and q.get("fix_unet", True):
            onnx = self.fix_unet(onnx)
        if comp in ("vae_encoder", "unet"):
            self._check_slices(onnx, comp, fatal=bool(q.get("strict_slices", True)))
        elif comp == "vae_decoder":
            self._check_slices(onnx, comp, fatal=False)  # the decoder has always converted fine: only warns
        sdir = self.work / "smoke" / comp

        def smoke():
            """1 sample: validates the graph in QNN in minutes, instead of at the end of the whole calibration."""
            shutil.rmtree(sdir, ignore_errors=True)
            sdir.mkdir(parents=True)
            il = self.work / f"input_list_{comp}.txt"
            if not il.exists():
                self.prepare_inputs(comp)
            (self.work / f"input_list_{comp}_smoke.txt").write_text(il.read_text().splitlines()[0] + "\n")
            m = run_cmd(ctx, f"qnn_{comp}_smoke",
                        ["qnn-onnx-converter", "--input_network", onnx,
                         "--input_list", f"./input_list_{comp}_smoke.txt", *q["converter_flags"],
                         "-o", sdir / "model.cpp"], cwd=self.work, sdk=self.sdk, heartbeat=q["heartbeat_s"])
            for f in sdir.iterdir():  # do not keep ~1 GB of weights just to validate the graph
                if f.is_file():
                    f.unlink()
            (sdir / "OK").write_text("ok")
            return {"metrics": m}

        def quantize():
            shutil.rmtree(cdir, ignore_errors=True)
            cdir.mkdir(parents=True)
            self.prepare_inputs(comp)
            return {"metrics": run_cmd(ctx, f"qnn_{comp}_quantize",
                                       ["qnn-onnx-converter", "--input_network", onnx, "--input_list", f"./input_list_{comp}.txt",
                                        *q["converter_flags"], "-o", cpp], cwd=self.work, sdk=self.sdk, heartbeat=q["heartbeat_s"])}

        def libgen():
            shutil.rmtree(cdir / "lib", ignore_errors=True)
            return {"metrics": run_cmd(ctx, f"qnn_{comp}_libgen",
                                       ["qnn-model-lib-generator", "-c", cpp, "-b", binw, "-t", q["lib_target"], "-o", cdir / "lib"],
                                       cwd=self.work, sdk=self.sdk, heartbeat=q["heartbeat_s"])}

        def ctxbin():
            self.out.mkdir(parents=True, exist_ok=True)
            return {"metrics": run_cmd(ctx, f"qnn_{comp}_ctxbin",
                                       ["qnn-context-binary-generator", "--model", lib, "--backend",
                                        f"{self.sdk}/lib/{q['lib_target']}/libQnnHtp.so", "--output_dir", self.out,
                                        "--binary_file", comp, "--config_file", f"./htp_backend_{self.tier}.json"],
                                       cwd=self.work, sdk=self.sdk, heartbeat=q["heartbeat_s"])}

        if q.get("smoke_test"):
            run_step(ctx, f"{sid}/smoke", key, smoke, lambda: (sdir / "OK").exists(), f"{sid}: graph test (1 sample)")
        run_step(ctx, f"{sid}/quantize", key, quantize, lambda: cpp.exists() and binw.exists(), f"{sid}: quantization")
        run_step(ctx, f"{sid}/libgen", key, libgen, lib.exists, f"{sid}: lib")
        run_step(ctx, f"{sid}/ctxbin", key, ctxbin, binf.exists, f"{sid}: HTP binary")
        ctx.state.update(sid, status="done", key=key)
        if reuse_on:
            cache_put(ctx, "qnn", self.tier, comp, key, binf)

    def clip(self) -> None:
        ctx = self.ctx
        key = jhash({"clip": ctx.hashes["clip"]["sha256"], "clip_skip": ctx.cfg["clip_skip"], "onnx": ctx.keys["onnx"]})

        def go():
            self.out.mkdir(parents=True, exist_ok=True)
            mnn = self.tk / "MNNConvert"
            m = run_cmd(ctx, "qnn_clip_mnn", [mnn, "-f", "ONNX", "--modelFile", ctx.common / "onnx/clip/model.onnx",
                                              "--MNNModel", self.out / "clip_v2.mnn", "--fp16"], cwd=self.work)
            for f in ("pos_emb.bin", "token_emb.bin"):
                shutil.copy2(ctx.common / "onnx/clip" / f, self.out / f)
            shutil.copy2(self.tk / "tokenizer.json", self.out / "tokenizer.json")
            return {"metrics": m}

        run_step(ctx, "qnn/clip", key, go, lambda: all((self.out / f).exists() for f in
                                                       ("clip_v2.mnn", "pos_emb.bin", "token_emb.bin", "tokenizer.json")), "qnn/clip")

    def package(self, comps: list[str]) -> Path:
        ctx = self.ctx
        dist = ctx.root / "dist"
        dist.mkdir(exist_ok=True)
        zpath = dist / f"{ctx.cfg['name']}_qnn2.28_{self.tier}.zip"
        files = ["clip_v2.mnn", "pos_emb.bin", "token_emb.bin", "tokenizer.json"] + [f"{c}.bin" for c in comps]
        tmp = zpath.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # no compression: quantized weights do not compress
            for f in files:
                z.write(self.out / f, f"output_512/qnn_models_{self.tier}/{f}")
        os.replace(tmp, zpath)
        return zpath

    def preflight_onnx(self, comps: list[str]) -> None:
        """Reads the ONNX files in the SDK environment (the python3/onnx/protobuf that qnn-onnx-converter uses): fails in seconds."""
        paths = [str(self.ctx.common / "onnx" / c / "model.onnx") for c in comps]
        code = ("import sys, onnx, google.protobuf as g\n"
                "for p in sys.argv[1:]: onnx.load(p, load_external_data=False)\n"
                "print('onnx', onnx.__version__, '| protobuf', g.__version__, '| python', sys.version.split()[0])")
        r = subprocess.run(["bash", "-c", 'source "$1/bin/envsetup.sh" >/dev/null 2>&1 || exit 97; shift; python3 -c "$@"',
                            "_", self.sdk, code, *paths], capture_output=True, text=True)
        if r.returncode != 0:
            raise PipelineError(
                "the SDK environment (python3 after envsetup.sh) cannot read the ONNX files:\n" +
                "\n".join((r.stderr or r.stdout).strip().splitlines()[-6:]) +
                "\nCompare with your environment:  sd15conv.py check-onnx <cfg> --sdk   (onnx/protobuf versions)")
        log(f"  ONNX preflight in the SDK environment: {r.stdout.strip()}")

    def run(self) -> None:
        ctx, q = self.ctx, self.q
        if not Path(self.sdk, "bin", "envsetup.sh").is_file():
            raise PipelineError(f"invalid sdk_root (no bin/envsetup.sh): {self.sdk}")
        for need in ("MNNConvert", "tokenizer.json", f"htp_backend_{self.tier}.json", f"htp_config_{self.tier}.json"):
            if not (self.tk / need).exists():
                raise PipelineError(f"missing {self.tk / need}")
        self.work.mkdir(parents=True, exist_ok=True)
        for f in (f"htp_backend_{self.tier}.json", f"htp_config_{self.tier}.json"):
            shutil.copy2(self.tk / f, self.work / f)  # the JSON files refer to each other by relative path
        comps = [c for c in ("vae_encoder", "vae_decoder", "unet") if c not in q["skip_components"]]
        validate_onnx_dir(ctx.common / "onnx")
        self.preflight_onnx(comps)
        self.clip()
        for c in comps:  # VAE first: if the environment is wrong, it fails in minutes and not at the end of hours
            self.component(c)
        z = self.package(comps)
        log(f"DONE: {z} ({z.stat().st_size / 1e6:.0f} MB)")


BACKENDS = {"qnn": QnnBackend, "mediatek": MediatekBackend}


# ----------------------------------------------------------------------------------------------
# orchestration
# ----------------------------------------------------------------------------------------------
def compute_keys(ctx: Ctx) -> None:
    try:
        _compute_keys(ctx)
    except FileNotFoundError as e:
        man = read_json(ctx.common / "manifest.json")
        if not (man and man.get("keys")):
            raise PipelineError(f"missing file ({e.filename}) and no imported common package (manifest.json)")
        ctx.keys = man["keys"]
        log("checkpoint/LoRA absent on this machine: using the keys from the imported common package")


def _compute_keys(ctx: Ctx) -> None:
    cfg = ctx.cfg
    g = cfg["generation"]
    k = {}
    k["merge"] = jhash({"ckpt": fingerprint(cfg["checkpoint"]), "strict": cfg["lora_strict"],
                        "loras": [{"fp": fingerprint(lo["path"]), "unet": lo.get("unet", 1.0),
                                   "te": lo.get("text_encoder", 1.0)} for lo in cfg["loras"]]})
    if g.get("import_dir"):
        imp = sorted(p.name + fingerprint(p) for p in (Path(g["import_dir"]) / "ckpt").glob("*.npz"))
        k["gen"] = jhash({"import": imp, "n": len(plan_images(cfg))})
    else:
        k["gen"] = jhash({"merge": k["merge"], "clip_skip": cfg["clip_skip"], "images": plan_images(cfg),
                          "sched": g["scheduler"], "dev_dtype": "fp16" if g["device"] == "cuda" else "fp32"})
    k["calibset"] = jhash({"gen": k["gen"], "calib": cfg["calibration"]})
    tk = Path(cfg["toolkit_dir"])
    exp = tk / "export_onnx.py"
    redef = tk / "redefined_modules"
    # the export depends on the WHOLE toolkit (including the diffusers copy shipped in redefined_modules), on the wrapper
    # and on the script version: without this, editing sd15conv.py did not invalidate the ONNX and the old graph was reused
    redef_h = jhash([[str(p.relative_to(redef)), file_sha256(p)] for p in sorted(redef.rglob("*.py"))]) if redef.is_dir() else None
    k["onnx"] = jhash({"merge": k["merge"], "clip_skip": cfg["clip_skip"], "onnx_opts": cfg["onnx"],
                       "export": file_sha256(exp) if exp.is_file() else None,
                       "redefined": redef_h,
                       "wrapper": jhash({"version": VERSION, "src": _EXPORT_WRAPPER})})
    ctx.keys = k


def write_manifest(ctx: Ctx) -> None:
    man = {"tool": f"sd15conv {VERSION}", "name": ctx.cfg["name"], "clip_skip": ctx.cfg["clip_skip"], "resolution": 512,
           "loras": [{"file": Path(lo["path"]).name, "unet": lo.get("unet", 1.0), "text_encoder": lo.get("text_encoder", 1.0)}
                     for lo in ctx.cfg["loras"]],
           "component_hashes": ctx.hashes, "keys": ctx.keys,
           "calibration": read_json(ctx.common / "calib" / "manifest.json"),
           "onnx_dir": "onnx", "calib_dir": "calib",
           "stages": {s: ctx.state.get(s) for s in ("merge", "gen", "calibset", "onnx")}}
    write_json(ctx.common / "manifest.json", man)


def stage_selected(frm: str | None, until: str | None) -> list[str]:
    a = STAGES.index(frm) if frm else 0
    b = STAGES.index(until) if until else len(STAGES) - 1
    return STAGES[a:b + 1]


def cmd_run(args) -> int:
    cfg = load_config(args.config, need_files=False)
    ctx = Ctx(cfg)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    compute_keys(ctx)
    if args.force:
        i = STAGES.index(args.force)
        ctx.state.drop(lambda s: (s.split("/")[0] if "/" in s else s) in STAGES[i:] or
                                 (s.startswith("qnn/") and STAGES.index("backend") >= i))
    todo = stage_selected(args.from_stage, args.until)
    log(f"model '{cfg['name']}' | phases: {', '.join(todo)} | workdir: {ctx.root}")
    if not getattr(args, "skip_preflight", False):
        preflight(cfg, todo)

    def ready(stage: str, ok) -> bool:
        r = ctx.state.get(stage)
        return r.get("status") == "done" and r.get("key") == ctx.keys[stage] and ok()

    calib_ready = ready("calibset", lambda: (ctx.common / "calib" / "manifest.json").exists())
    onnx_ready = ready("onnx", lambda: onnx_ok(ctx))
    hashes_ok = (ctx.common / "component_hashes.json").exists()
    if "merge" in todo and not (hashes_ok and calib_ready and onnx_ready):
        run_step(ctx, "merge", ctx.keys["merge"], lambda: stage_merge(ctx),
                 lambda: (ctx.common / "component_hashes.json").exists() and (not cfg["loras"] or ctx.model_path.exists()),
                 "LoRA merge / hashes")
    if "gen" in todo and not calib_ready:
        run_step(ctx, "gen", ctx.keys["gen"], lambda: stage_gen(ctx), lambda: gen_done(ctx), "calibration generation")
    if "calibset" in todo:
        run_step(ctx, "calibset", ctx.keys["calibset"], lambda: stage_calibset(ctx),
                 lambda: (ctx.common / "calib" / "manifest.json").exists(), "neutral calibration set")
    if "onnx" in todo:
        run_step(ctx, "onnx", ctx.keys["onnx"], lambda: stage_onnx(ctx), lambda: onnx_ok(ctx), "ONNX export")
        write_manifest(ctx)
    elif not (ctx.common / "manifest.json").exists() and onnx_ready:
        write_manifest(ctx)
    if "backend" in todo:
        name = cfg["backend"]["name"]
        log(f"backend: {name}")
        BACKENDS[name](ctx).run()
    return 0


def cmd_plan(args) -> int:
    cfg = load_config(args.config, need_files=False)
    items = plan_images(cfg)
    steps = sum(it["steps"] for it in items)
    c = cfg["calibration"]
    print(f"model: {cfg['name']} | clip_skip {cfg['clip_skip']} | LoRAs: {len(cfg['loras'])}")
    for lo in cfg["loras"]:
        print(f"  - {Path(lo['path']).name}  unet={lo.get('unet', 1.0)} te={lo.get('text_encoder', 1.0)}")
    print(f"images: {len(items)} (prompts x cfg {cfg['generation']['cfg']}) | UNet steps: {steps} "
          f"| candidate samples (before the filter): {2 * steps}")
    if len(items) < 10:
        print("WARNING: fewer than 10 prompts (the original toolkit recommends at least 10)")
    print(f"UNet calibration: {c['unet_samples']} samples ({c['selection']}) | reuse: {cfg['reuse']}")
    print(f"backend: {cfg['backend']['name']} ({cfg['backend'].get(cfg['backend']['name'], {}).get('tier', '')})")
    print("steps per image:", [it["steps"] for it in items])
    return 0


def cmd_status(args) -> int:
    cfg = load_config(args.config, need_files=False)
    ctx = Ctx(cfg)
    steps = ctx.state.data["steps"]
    if not steps:
        print("(no state yet)")
    for sid, r in steps.items():
        el = fmt_dur(r["elapsed_s"]) if "elapsed_s" in r else "-"
        m = r.get("metrics") or {}
        extra = f" RSS={m.get('max_rss_MB', '?')}MB swap_max={m.get('max_swap_used_MB', '?')}MB" if m else ""
        print(f"{sid:28s} {r.get('status', '?'):12s} {el:>10s}{extra}")
    return 0


# TESTED versions (Ubuntu 22.04.5 LTS, Python 3.10.12, QAIRT 2.28.0.241029). Single source: 'sd15conv.py pins' generates
# requirements-sd15conv.txt from here. The local version suffix (e.g. 2.5.1+cpu) is ignored in the comparison.
PINNED_PACKAGES = {
    "torch": "2.5.1", "diffusers": "0.32.2", "transformers": "4.48.3", "tokenizers": "0.21.4",
    "huggingface-hub": "0.28.1", "accelerate": "1.15.0", "safetensors": "0.8.0",
    "onnx": "1.16.2", "protobuf": "4.25.9", "numpy": "2.2.6",
}
MINIMUM_PACKAGES = {"Pillow": "10.0", "PyYAML": "5.4.1"}      # only need to be >= (they do not affect the result)
TESTED_EXTRAS = {"torchvision": "0.20.1", "onnxscript": "0.7.2"}  # were installed in the tested environment; warning only
TESTED_PYTHON = (3, 10)


def _vt(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def _norm_ver(v: str) -> str:
    return v.split("+")[0].strip()


def check_packages(strict: bool = True, get_version=None) -> list:
    """Installed vs tested versions. strict=True: difference = FAIL; False: warning. 'get_version' only exists for tests."""
    from importlib import metadata
    gv = get_version or metadata.version
    bad = "FAIL" if strict else "WARN"
    rows = []
    py = sys.version_info
    rows.append(("OK" if py[:2] == TESTED_PYTHON else "WARN", f"Python {py.major}.{py.minor}.{py.micro}"
                 + ("" if py[:2] == TESTED_PYTHON else f" (tested with {TESTED_PYTHON[0]}.{TESTED_PYTHON[1]}.x)")))
    for name, want in PINNED_PACKAGES.items():
        try:
            have = gv(name)
        except metadata.PackageNotFoundError:
            rows.append((bad, f"{name}: not installed (expected {want})"))
            continue
        ok = _norm_ver(have) == want
        rows.append(("OK" if ok else bad, f"{name} {have}" + ("" if ok else f": expected {want}")))
    for name, minv in MINIMUM_PACKAGES.items():
        try:
            have = gv(name)
        except metadata.PackageNotFoundError:
            rows.append(("FAIL", f"{name}: not installed (minimum {minv})"))
            continue
        ok = _vt(have) >= _vt(minv)
        rows.append(("OK" if ok else bad, f"{name} {have}" + ("" if ok else f": minimum {minv}")))
    for name, want in TESTED_EXTRAS.items():
        try:
            have = gv(name)
        except metadata.PackageNotFoundError:
            continue
        if _norm_ver(have) != want:
            rows.append(("WARN", f"{name} {have}: the tested environment had {want} (not used by the script)"))
    return rows


def check_oomd(mode: str, query=None) -> list:
    """prepare.sh: systemd-oomd (Ubuntu) can kill the converter when RAM/swap gets tight (UNet quantization uses
    swap). It must be masked (persists across reboots) and inactive. 'query' only exists for tests."""
    if mode == "off":
        return []
    bad = "FAIL" if mode == "require" else "WARN"
    if query is None:
        def query():
            if not shutil.which("systemctl"):
                return None

            def one(arg):
                return subprocess.run(["systemctl", arg, "systemd-oomd"], capture_output=True, text=True, timeout=15).stdout.strip()
            return one("is-enabled"), one("is-active")
    st = query()
    if st is None:
        return [("OK", "systemd-oomd: no systemctl (system without systemd); nothing to check")]
    en, ac = st
    if ac == "active":
        return [(bad, "systemd-oomd is ACTIVE and may kill the converter when RAM runs out: run ./prepare.sh")]
    if en == "masked":
        return [("OK", "systemd-oomd masked and inactive (prepare.sh has already been run)")]
    if en in ("", "not-found"):
        return [("OK", "systemd-oomd not installed; nothing to do")]
    return [(bad, f"systemd-oomd inactive but not masked ({en}): it may start again. Run ./prepare.sh")]


def dir_size_gib(path) -> float:
    total, seen = 0, set()
    for dp, _dn, fns in os.walk(path):
        for f in fns:
            try:
                st = os.lstat(os.path.join(dp, f))
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:   # hardlinks (e.g. the weights of the adjusted UNet) count once
                continue
            seen.add(key)
            total += getattr(st, "st_blocks", 0) * 512 or st.st_size
    return total / 2 ** 30


def check_resources(cfg: dict, mi=None, free_fn=None, used_gib=None) -> list:
    """Total RAM+swap and free disk. The disk discounts what THIS model already uses (resuming does not need as much as starting).
    mi/free_fn/used_gib only exist for tests."""
    pf = cfg["preflight"]
    rows = []
    mi = _meminfo() if mi is None else mi
    if mi:
        gi = 1048576.0
        ram, swap = mi.get("MemTotal", 0) / gi, mi.get("SwapTotal", 0) / gi
        need = float(pf["min_ram_swap_gb"])
        ok = ram + swap >= need
        rows.append(("OK" if ok else "FAIL", f"RAM {ram:.1f} + swap {swap:.1f} = {ram + swap:.1f} GiB (minimum {need:g})"
                     + ("" if ok else ": increase the swap (e.g. a swapfile) before continuing")))
    free_fn = free_fn or disk_free_gb
    need_disk = float(pf["min_disk_free_gb"])
    if need_disk > 0:
        root = Path(cfg["workdir"]) / cfg["name"]
        used = (dir_size_gib(root) if root.exists() else 0.0) if used_gib is None else used_gib
        need = max(min(10.0, need_disk), need_disk - used)
        seen_dev = set()
        for i, (label, path) in enumerate((("workdir", cfg["workdir"]), ("cache_dir", cfg["cache_dir"]))):
            p = Path(path)
            while not p.exists() and p != p.parent:
                p = p.parent
            try:
                dev = os.stat(p).st_dev
            except OSError:
                continue
            if dev in seen_dev:
                continue
            seen_dev.add(dev)
            req = need if i == 0 else min(10.0, need_disk)
            free = free_fn(p)
            ok = free >= req
            extra = (f"need ~{req:.0f}: {need_disk:g} minus {used:.1f} already used by this model" if i == 0
                     else f"need ~{req:.0f}")
            rows.append(("OK" if ok else "FAIL", f"disk free {free:.1f} GiB in {label} ({p}); {extra}"
                         + ("" if ok else ": free some space (see 'du -h --max-depth=2 ~/sd15conv_work')")))
    return rows


def check_backend(cfg: dict, deep: bool = False) -> list:
    """Local Dream toolkit + QNN SDK (what the backend will need hours after the start)."""
    rows = []

    def add(level, text):
        rows.append((level, text))

    tk = Path(cfg["toolkit_dir"])
    q = cfg["backend"]["qnn"]
    tier = q["tier"]
    for need in ("export_onnx.py", "redefined_modules", "MNNConvert", "tokenizer.json", f"htp_backend_{tier}.json",
                 f"htp_config_{tier}.json"):
        add("OK" if (tk / need).exists() else "FAIL", f"toolkit: {tk / need}" if (tk / need).exists() else f"toolkit: missing {tk / need}")
    if (tk / "MNNConvert").exists() and not os.access(tk / "MNNConvert", os.X_OK):
        add("FAIL", "MNNConvert has no execute permission (chmod +x)")
    add("OK" if Path(cfg["generation"]["preset_file"]).exists() else "WARN", f"presets: {cfg['generation']['preset_file']}")
    add("OK" if os.path.exists("/usr/bin/time") else "WARN",
        "/usr/bin/time (per-step memory metrics)" + ("" if os.path.exists("/usr/bin/time") else ": sudo apt install time"))
    sdk = q["sdk_root"]
    if (Path(sdk) / "bin" / "envsetup.sh").is_file():
        r = subprocess.run(["bash", "-c", 'source "$1/bin/envsetup.sh" >/dev/null 2>&1 || exit 97; '
                                          'for t in qnn-onnx-converter qnn-model-lib-generator qnn-context-binary-generator clang; do '
                                          'command -v $t >/dev/null || echo $t; done', "_", sdk], capture_output=True, text=True)
        miss = r.stdout.split()
        add("OK" if r.returncode == 0 and not miss else "FAIL",
            f"SDK {sdk}" + (f": missing from PATH after envsetup: {', '.join(miss)}" if miss else ""))
        if deep and not miss:
            r = subprocess.run(["bash", "-c", 'source "$1/bin/envsetup.sh" >/dev/null 2>&1; qnn-onnx-converter --help >/dev/null 2>&1',
                                "_", sdk], capture_output=True, text=True, timeout=120)
            add("OK" if r.returncode == 0 else "FAIL", "qnn-onnx-converter --help (does it import onnx/protobuf without error?)")
        if not (Path(sdk) / "lib" / q["lib_target"] / "libQnnHtp.so").exists():
            add("FAIL", f"missing {sdk}/lib/{q['lib_target']}/libQnnHtp.so")
    else:
        add("FAIL", f"SDK: {sdk}/bin/envsetup.sh does not exist")
    return rows


def preflight(cfg: dict, todo: list) -> None:
    """Runs BEFORE the first phase: was prepare.sh run? packages at the tested versions? enough RAM+swap and disk?
    SDK/toolkit present? Fails in seconds with the full list of what is missing (nothing is started)."""
    pf = cfg["preflight"]
    if not pf.get("check", True) or os.environ.get("SD15CONV_PREFLIGHT", "").lower() == "off":
        log("preflight: DISABLED (preflight.check: false / SD15CONV_PREFLIGHT=off / --skip-preflight)")
        return
    t0 = time.time()
    groups = []   # (name, rows, summarize_if_all_ok)
    if pf["packages"] != "off":
        groups.append(("packages and Python", check_packages(strict=pf["packages"] == "strict"), True))
    groups.append(("systemd-oomd", check_oomd(pf["oomd"]), False))
    groups.append(("RAM+swap and disk", check_resources(cfg), False))
    if "backend" in todo and cfg["backend"]["name"] == "qnn":
        groups.append(("SDK and toolkit", check_backend(cfg, deep=False), True))
    tag = {"OK": "[ok]    ", "WARN": "[warn]  ", "FAIL": "[FAIL]  "}
    fails = []
    log("preflight:")
    for name, rows, summarize in groups:
        n_ok = sum(1 for lv, _ in rows if lv == "OK")
        for lv, t in rows:
            if lv == "OK" and summarize:
                continue
            log(f"  {tag[lv]}{t}")
            if lv == "FAIL":
                fails.append(t)
        if summarize and rows:
            log(f"  {'[ok]    ' if n_ok == len(rows) else '        '}{name}: {n_ok}/{len(rows)} checks ok")
    if fails:
        raise PipelineError("preflight failed - nothing was started:\n  - " + "\n  - ".join(fails)
                            + "\nPackages: python3 -m pip install -r requirements-sd15conv.txt | prepare.sh: ./prepare.sh"
                            + "\n(to ignore: preflight.check: false in the YAML, run --skip-preflight or SD15CONV_PREFLIGHT=off)")
    log(f"preflight ok in {time.time() - t0:.1f}s")


def cmd_pins(args) -> int:
    print("# Tested versions of sd15conv (Ubuntu 22.04.5 LTS, Python 3.10.12, QAIRT 2.28.0.241029).")
    print("# Generated by:  python3 sd15conv.py pins > requirements-sd15conv.txt")
    for k, v in PINNED_PACKAGES.items():
        print(f"{k}=={v}")
    for k, v in MINIMUM_PACKAGES.items():
        print(f"{k}>={v}")
    print("# installed in the tested environment (not used by the script; optional):")
    for k, v in TESTED_EXTRAS.items():
        print(f"# {k}=={v}")
    return 0


def cmd_doctor(args) -> int:
    cfg = load_config(args.config, need_files=False)
    rows = (check_packages(strict=True) + check_oomd("require") + check_resources(cfg) + check_backend(cfg, deep=args.deep))
    icon = {"OK": "[ok]  ", "WARN": "[warn]", "FAIL": "[FAIL]"}
    for lv, t in rows:
        print(f"{icon[lv]} {t}")
    n_fail = sum(1 for lv, _ in rows if lv == "FAIL")
    print(f"\n{n_fail} failure(s), {sum(1 for lv, _ in rows if lv == 'WARN')} warning(s)")
    return 1 if n_fail else 0


def cmd_check_onnx(args) -> int:
    import onnx
    from google.protobuf.internal import api_implementation
    cfg = load_config(args.config, need_files=False)
    ctx = Ctx(cfg)
    try:
        import google.protobuf as g
        pbv = g.__version__
    except Exception:
        pbv = "?"
    print(f"this python: onnx {onnx.__version__} | protobuf {pbv} ({api_implementation.Type()}) | {sys.executable}")
    root = ctx.common / "onnx"
    paths = sorted(root.glob("*/model.onnx"))
    if not paths:
        print(f"(no ONNX in {root})")
        return 1
    bad = 0
    for p in paths:
        r = onnx_report(p)
        ext = f"{r.get('external_files', 0)} external files ({r.get('external_bytes', 0) / 1e9:.2f} GB)"
        print(f"{'[FAIL]' if r['problems'] else '[ok]  '} {p.parent.name:12s} model.onnx {r['size'] / 1e6:9.1f} MB | opset {r.get('opset', '?')} | "
              f"nodes {r.get('nodes', '?')} | slices {r.get('slice_nodes', '?')} (computed: {r.get('dynamic_slices', '?')}) | {ext} | embedded {r.get('embedded_bytes', 0) / 1e6:.0f} MB")
        for pb in r["problems"]:
            print(f"        -> {pb}")
        bad += bool(r["problems"])
    if args.sdk:
        try:
            QnnBackend(ctx).preflight_onnx([p.parent.name for p in paths])
            print("[ok]   the SDK environment reads the ONNX files")
        except PipelineError as e:
            print(f"[FAIL] {e}")
            bad += 1
    return 1 if bad else 0


def cmd_cache_add(args) -> int:
    """Adopts into the cache an ALREADY compiled VAE (e.g. by another version of the script), so it is not redone."""
    cfg = load_config(args.config, need_files=False)
    ctx = Ctx(cfg)
    compute_keys(ctx)
    if not ctx.hashes:
        raise PipelineError("no component_hashes.json: run first  run --until merge")
    src = Path(args.bin)
    need_file(src, ".bin file")
    be = QnnBackend(ctx)
    tmp = ctx.root / "cache_add_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy2(src, tmp / f"{args.component}.bin")
    key = be.comp_key(args.component)
    cache_put(ctx, "qnn", be.tier, args.component, key, tmp / f"{args.component}.bin")
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"adopted {args.component} ({src.stat().st_size / 1e6:.0f} MB) into the cache: {cache_path(ctx, 'qnn', be.tier, args.component, key)}")
    log("only safe if the binary was compiled with the SAME VAE weights and the same options (flags, tier, SDK)")
    return 0


def cmd_clean(args) -> int:
    cfg = load_config(args.config, need_files=False)
    ctx = Ctx(cfg)
    targets = {"gen": [ctx.common / "calib_gen"], "calibset": [ctx.common / "calib"], "onnx": [ctx.common / "onnx"],
               "backend": [ctx.root / "backends", ctx.root / "dist"]}
    sel = list(targets) if args.stage == "all" else [args.stage]
    for s in sel:
        for p in targets[s]:
            shutil.rmtree(p, ignore_errors=True)
        ctx.state.drop(lambda k, s=s: (k == s) or (s == "backend" and k.startswith("qnn/")))
        log(f"cleaned: {s}")
    return 0


def cmd_compare(args) -> int:
    a, b = hashes_of_file(args.a), hashes_of_file(args.b)
    for comp in ("vae", "clip", "unet"):
        same = a[comp]["sha256"] == b[comp]["sha256"] and a[comp]["sha256"] is not None
        print(f"{comp:5s}: {'SAME' if same else 'DIFFERENT'} ({a[comp]['tensors']} / {b[comp]['tensors']} tensors)")
    return 0


def cmd_pack(args) -> int:
    cfg = load_config(args.config, need_files=False)
    ctx = Ctx(cfg)
    compute_keys(ctx)
    write_manifest(ctx)
    with tarfile.open(args.out, "w") as t:
        for rel in ("manifest.json", "component_hashes.json", "merge_report.json", "calib", "onnx"):
            if (ctx.common / rel).exists():
                t.add(ctx.common / rel, arcname=rel)
        if args.with_merged and (ctx.common / "merged.safetensors").exists():
            t.add(ctx.common / "merged.safetensors", arcname="merged.safetensors")
    log(f"common package: {args.out} ({Path(args.out).stat().st_size / 1e6:.0f} MB)")
    return 0


def cmd_unpack(args) -> int:
    cfg = load_config(args.config, need_files=False)
    ctx = Ctx(cfg)
    ctx.common.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.tarfile) as t:
        t.extractall(ctx.common, filter="data") if sys.version_info >= (3, 12) else t.extractall(ctx.common)
    man = read_json(ctx.common / "manifest.json", {})
    for s, rec in (man.get("stages") or {}).items():
        if rec.get("status") == "done":
            ctx.state.update(s, **{k: v for k, v in rec.items() if k not in ("metrics", "status")}, status="done")
    log("imported. The phase keys only match if the configuration is the same; otherwise 'run' redoes those phases.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sd15conv", description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="version", version=f"sd15conv {RELEASE}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("plan", "run", "status"):
        p = sub.add_parser(n)
        p.add_argument("config")
        if n == "run":
            p.add_argument("--from", dest="from_stage", choices=STAGES)
            p.add_argument("--until", choices=STAGES)
            p.add_argument("--force", choices=STAGES, help="redo this phase and the following ones")
            p.add_argument("--skip-preflight", action="store_true", help="skip the initial checks (not recommended)")
    p = sub.add_parser("doctor", help="checks the environment (packages, toolkit, SDK, disk, RAM)")
    p.add_argument("config")
    p.add_argument("--deep", action="store_true", help="also runs 'qnn-onnx-converter --help'")
    sub.add_parser("pins", help="prints the pinned package versions (= requirements-sd15conv.txt)")
    p = sub.add_parser("check-onnx", help="diagnoses the ONNX files of the common part (size, protobuf, external weights)")
    p.add_argument("config")
    p.add_argument("--sdk", action="store_true", help="also reads the ONNX files in the SDK environment (python3 after envsetup.sh)")
    p = sub.add_parser("cache-add", help="adopts an already compiled VAE into the cache (vae_encoder|vae_decoder)")
    p.add_argument("config")
    p.add_argument("--component", choices=["vae_encoder", "vae_decoder"], required=True)
    p.add_argument("--bin", required=True)
    p = sub.add_parser("clean")
    p.add_argument("config")
    p.add_argument("--stage", choices=["gen", "calibset", "onnx", "backend", "all"], required=True)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("pack")
    p.add_argument("config")
    p.add_argument("out")
    p.add_argument("--with-merged", action="store_true")
    p = sub.add_parser("unpack")
    p.add_argument("config")
    p.add_argument("tarfile")
    args = ap.parse_args(argv)
    fn = {"run": cmd_run, "plan": cmd_plan, "status": cmd_status, "clean": cmd_clean, "compare": cmd_compare,
          "pack": cmd_pack, "unpack": cmd_unpack, "doctor": cmd_doctor, "pins": cmd_pins, "check-onnx": cmd_check_onnx, "cache-add": cmd_cache_add}[args.cmd]
    try:
        return fn(args)
    except PipelineError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted - the state was saved; run the same command again to resume.", file=sys.stderr)
        return 130
    except NotImplementedError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        return 3
    except BrokenPipeError:  # e.g. "... | head": not an error
        return 0


if __name__ == "__main__":
    sys.exit(main())
