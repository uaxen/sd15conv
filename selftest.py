#!/usr/bin/env python3
"""Self-test for sd15conv: runs WITHOUT torch and WITHOUT the Qualcomm SDK (uses fake tools in a temporary directory).

    python selftest.py            # runs everything
    python selftest.py -k cache   # only the tests whose name contains 'cache'

Meant to detect regressions after you edit sd15conv.py. It does NOT validate image generation (needs
torch/diffusers/a real model), the real export_onnx.py or the real SDK.
"""
import importlib.util
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from safetensors.numpy import load_file, save_file

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "sd15conv.py"
spec = importlib.util.spec_from_file_location("sd15conv", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

T = Path(tempfile.mkdtemp(prefix="sd15conv_selftest_"))
ENV = dict(os.environ, SD15CONV_MON_INTERVAL="1", SD15CONV_PREFLIGHT="off", PYTHONPATH=str(T / "stubs"),
           PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""))   # the fake SDK's 'python3' = this one
rng = np.random.default_rng(1)
CONV = ("conv1", "conv2", "conv_shortcut", "proj_in", "proj_out", "conv_in", "conv_out", "downsamplers.0.conv", "upsamplers.0.conv")

def shp(hf):
    if hf.endswith("conv_in"):
        return (6, 4, 3, 3)            # SD1.x: 4 canais de entrada
    if hf.endswith(("attn2.to_k", "attn2.to_v")):
        return (6, 768)                # cross-attention 768
    if hf.endswith(CONV):
        return (6, 5) + ((1, 1) if hf.endswith(("proj_in", "proj_out")) else (3, 3))
    return (6, 5)

def make_ckpt(path, seed_unet, seed_vae, seed_clip):
    ck = {}
    r = np.random.default_rng(seed_unet)
    for hf in m.hf_unet_lora_modules():
        ck["model.diffusion_model." + m.hf_unet_key_to_ldm(hf + ".weight")] = r.standard_normal(shp(hf)).astype(np.float16)
    r = np.random.default_rng(seed_clip)
    for i in range(12):
        for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
            ck[f"cond_stage_model.transformer.text_model.encoder.layers.{i}.{part}.weight"] = r.standard_normal((6, 5)).astype(np.float16)
    r = np.random.default_rng(seed_vae)
    ck["first_stage_model.encoder.conv_in.weight"] = r.standard_normal((4, 3, 3, 3)).astype(np.float16)
    ck["first_stage_model.decoder.conv_out.weight"] = r.standard_normal((3, 4, 3, 3)).astype(np.float16)
    save_file(ck, str(path))
    return ck


def make_lora(path, modules, te_layers=(), rank=4, alpha=2.0):
    t = {}
    for hf in modules:
        o, i = shp(hf)[:2]
        ks = shp(hf)[2:]
        base = "lora_unet_" + hf.replace(".", "_")
        t[base + ".lora_down.weight"] = rng.standard_normal((rank, i) + ks).astype(np.float16)
        t[base + ".lora_up.weight"] = rng.standard_normal((o, rank) + ((1, 1) if ks else ())).astype(np.float16)
        t[base + ".alpha"] = np.array(alpha, dtype=np.float32)
    for l in te_layers:
        base = f"lora_te_text_model_encoder_layers_{l}_self_attn_q_proj"
        t[base + ".lora_down.weight"] = rng.standard_normal((rank, 5)).astype(np.float16)
        t[base + ".lora_up.weight"] = rng.standard_normal((6, rank)).astype(np.float16)
        t[base + ".alpha"] = np.array(4.0, dtype=np.float32)
    save_file(t, str(path))
    return t


def write_st(path, tensors):  # tensors: name -> (dtype, shape, bytes)  (writes safetensors by hand, e.g. BF16)
    header, off, blobs = {}, 0, []
    for k, (dt, shape, raw) in tensors.items():
        header[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def bf16_bits(a):
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def setup_world():
    (T / "models").mkdir()
    make_ckpt(T / "models/A.safetensors", 1, 1, 1)
    make_ckpt(T / "models/B.safetensors", 2, 1, 1)   # different UNet; VAE and CLIP equal to A's
    make_ckpt(T / "models/C.safetensors", 1, 9, 1)   # UNet and CLIP equal to A's; different VAE
    mods = m.hf_unet_lora_modules()
    sel = sorted({mods[i] for i in rng.choice(len(mods), 30, replace=False)} | {"mid_block.attentions.0.proj_in", "conv_out", "up_blocks.0.upsamplers.0.conv"})
    global LORA_MODS
    LORA_MODS = sel
    make_lora(T / "models/lora1.safetensors", sel, te_layers=(0, 5, 11))
    # "imported" calibration data (20 images, steps 28..20 in a cycle of 9, like the original)
    (T / "imp/ckpt").mkdir(parents=True)
    (T / "imp/images").mkdir()
    for i in range(20):
        steps = 28 - (i % 9)
        np.savez(T / f"imp/ckpt/{i:04d}.npz", unet_sample=(rng.standard_normal((steps, 2, 4, 64, 64)) * 1.5).astype(np.float32),
                 unet_t=np.linspace(999, 0, steps).round().astype(np.int64), unet_text=rng.standard_normal((2, 77, 768)).astype(np.float32),
                 vae_latent=rng.standard_normal((1, 4, 64, 64)).astype(np.float32), cfg=np.array(7.0), seed=np.array(1234 + i))
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")).save(T / f"imp/images/{i:04d}.png")
    # fake torch + fake toolkit (export_onnx.py creates minimal real ONNX files) + fake SDK
    (T / "stubs/torch").mkdir(parents=True)
    (T / "stubs/torch/__init__.py").write_text("from . import onnx\n")
    (T / "stubs/torch/onnx.py").write_text('import json\ndef export(model, args, f, **kw):\n    json.dump(kw, open("export_kwargs.json", "w"))\n')
    tk = T / "toolkit"
    (tk / "redefined_modules").mkdir(parents=True)
    (tk / "redefined_modules/__init__.py").write_text("MARK = 'ok'\n")
    (tk / "export_onnx.py").write_text('''import argparse, os, torch
from redefined_modules import MARK
import onnx, numpy as np
from onnx import helper, TensorProto
ap = argparse.ArgumentParser(); ap.add_argument("--model_path"); ap.add_argument("--clip_skip", type=int); a = ap.parse_args()
torch.onnx.export(None, None, "dummy.onnx")
def tiny(path):
    g = helper.make_graph([helper.make_node("Reshape", ["X", "s"], ["Y"], allowzero=1)], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])], [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])],
        [onnx.numpy_helper.from_array(np.array([3, 2], dtype="int64"), "s")])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), path)
for d, files in {"clip": ["pos_emb.bin", "token_emb.bin"], "unet": [], "vae_encoder": [], "vae_decoder": []}.items():
    os.makedirs(d, exist_ok=True); tiny(f"{d}/model.onnx")
    for f in files: open(f"{d}/{f}", "w").write("x")
''')
    (tk / "MNNConvert").write_text('#!/usr/bin/env bash\nwhile [ $# -gt 0 ]; do case $1 in --MNNModel) out=$2; shift 2;; *) shift;; esac; done\necho mnn > "$out"\n')
    os.chmod(tk / "MNNConvert", 0o755)
    (tk / "tokenizer.json").write_text("{}\n")
    (tk / "htp_backend_min.json").write_text('{"cfg":"./htp_config_min.json"}\n')
    (tk / "htp_config_min.json").write_text('{"O":3}\n')
    sdk = T / "sdk"
    for d in ("bin", "fakebin", "lib/x86_64-linux-clang"):
        (sdk / d).mkdir(parents=True)
    (sdk / "bin/envsetup.sh").write_text('export PATH="$(dirname "${BASH_SOURCE[0]}")/../fakebin:$PATH"\n')
    (sdk / "lib/x86_64-linux-clang/libQnnHtp.so").write_text("")
    tools = {
        "qnn-onnx-converter": '''while [ $# -gt 0 ]; do case $1 in --input_list) il=$2; shift 2;; -o) out=$2; shift 2;; --input_network) net=$2; shift 2;; *) shift;; esac; done
[ -f "$net" ] && [ -f "$il" ] || exit 3
for f in $(head -1 "$il"); do [ -f "$f" ] || { echo "raw missing $f" >&2; exit 5; }; done
if [[ "$net" == *unet* && -n "$FAKE_SLEEP_UNET" ]]; then sleep "$FAKE_SLEEP_UNET"; fi
mkdir -p "$(dirname "$out")"; echo "cpp $net" > "$out"; echo bin > "${out%.cpp}.bin"''',
        "qnn-model-lib-generator": '''while [ $# -gt 0 ]; do case $1 in -c) c=$2; shift 2;; -b) b=$2; shift 2;; -t) t=$2; shift 2;; -o) o=$2; shift 2;; *) shift;; esac; done
[ -f "$c" ] && [ -f "$b" ] || exit 6; mkdir -p "$o/$t"; cp "$c" "$o/$t/libmodel.so"''',
        "qnn-context-binary-generator": '''while [ $# -gt 0 ]; do case $1 in --model) mo=$2; shift 2;; --output_dir) od=$2; shift 2;; --binary_file) bf=$2; shift 2;; --config_file) cf=$2; shift 2;; *) shift;; esac; done
[ -f "$mo" ] && [ -f "$cf" ] && [ -f ./htp_config_min.json ] || exit 7; mkdir -p "$od"; cat "$mo" > "$od/$bf.bin"''',
    }
    for n, body in tools.items():
        (sdk / "fakebin" / n).write_text("#!/usr/bin/env bash\n" + body + "\n")
        os.chmod(sdk / "fakebin" / n, 0o755)


def cfg_file(name, ckpt, loras=None, **over):
    c = {"name": name, "checkpoint": str(T / ckpt), "clip_skip": 2, "workdir": str(T / "work"), "cache_dir": str(T / f"cache_{over.pop('cache', 'main')}"),
         "toolkit_dir": str(T / "toolkit"), "loras": loras or [],
         "generation": {"preset": "realistic", "import_dir": str(T / "imp"), "seed": 1234},
         "calibration": {"unet_samples": 100, "selection": "stratified"},
         "backend": {"name": "qnn", "qnn": {"sdk_root": str(T / "sdk"), "heartbeat_s": 600}}}
    for k, v in over.items():
        c[k] = v
    p = T / f"{name}.yaml"
    yaml.safe_dump(c, open(p, "w"), sort_keys=False)
    return str(p)


def cli(*args, env=None, check=True):
    r = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, env=env or ENV)
    if check and r.returncode != 0:
        raise AssertionError(f"rc={r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r


def expect_err(fn, frag):
    try:
        fn()
    except m.PipelineError as e:
        assert frag in str(e), str(e)
        return
    raise AssertionError(f"no error raised (expected '{frag}')")


# ---------------------------------------------------------------------------------------------- tests
def test_mapping_covers_whole_unet():
    ck = load_file(str(T / "models/A.safetensors"))
    idx = m.build_lora_index(ck.keys())
    mods = m.hf_unet_lora_modules()
    assert all("lora_unet_" + hf.replace(".", "_") in idx for hf in mods), "diffusers module without a match"
    assert len(set(idx[k] for k in idx if k.startswith("lora_unet_"))) == len(mods)


def test_lora_merge_correct_deltas_and_errors():
    base = load_file(str(T / "models/A.safetensors"))
    lora = load_file(str(T / "models/lora1.safetensors"))
    t = m.load_tensors(T / "models/A.safetensors")
    rep = m.apply_loras(t, [{"path": str(T / "models/lora1.safetensors"), "unet": 0.8, "text_encoder": 0.5}], True)
    assert rep["loras"][0]["matched"] == len(LORA_MODS) + 3 and not rep["loras"][0]["unmatched"]
    for hf in LORA_MODS:
        key = "model.diffusion_model." + m.hf_unet_key_to_ldm(hf + ".weight")
        pre = "lora_unet_" + hf.replace(".", "_")
        d, u = lora[pre + ".lora_down.weight"].astype(np.float32), lora[pre + ".lora_up.weight"].astype(np.float32)
        exp = base[key].astype(np.float32) + 0.8 * float(lora[pre + ".alpha"]) / d.shape[0] * (u.reshape(u.shape[0], -1) @ d.reshape(d.shape[0], -1)).reshape(base[key].shape)
        assert np.allclose(t[key].astype(np.float32), exp, atol=3e-3), hf
    assert all(t[k].dtype == np.float16 for k in t), "dtype changed"
    other = [k for k in base if np.array_equal(t[k], base[k])]
    assert len(other) == len(base) - len(LORA_MODS) - 3
    bad = dict(lora)
    bad["lora_unet_xyz.lora_down.weight"] = np.zeros((2, 5), np.float16)
    bad["lora_unet_xyz.lora_up.weight"] = np.zeros((6, 2), np.float16)
    save_file(bad, str(T / "bad1.safetensors"))
    expect_err(lambda: m.apply_loras(m.load_tensors(T / "models/A.safetensors"), [{"path": str(T / "bad1.safetensors")}], True), "unmatched")
    hada = dict(lora)
    hada["lora_unet_conv_in.hada_w1_a"] = np.zeros((2, 2), np.float16)
    save_file(hada, str(T / "bad2.safetensors"))
    expect_err(lambda: m.apply_loras(m.load_tensors(T / "models/A.safetensors"), [{"path": str(T / "bad2.safetensors")}], True), "unsupported")
    save_file({"lora_unet_conv_out.lora_down.weight": np.zeros((4, 5, 3, 3), np.float16), "lora_unet_conv_out.lora_up.weight": np.zeros((9, 4, 1, 1), np.float16)}, str(T / "bad3.safetensors"))
    expect_err(lambda: m.apply_loras(m.load_tensors(T / "models/A.safetensors"), [{"path": str(T / "bad3.safetensors")}], True), "does not fit")


def test_bf16_without_torch_and_equivalent_hashes():
    vals = (bf16_bits(rng.standard_normal((6, 5))).astype(np.uint32) << 16).view(np.float32)   # exactly representable in bf16
    write_st(T / "bf.safetensors", {"first_stage_model.w": ("BF16", (6, 5), bf16_bits(vals).tobytes()),
                                    "cond_stage_model.w": ("F16", (6, 5), vals.astype(np.float16).tobytes()),
                                    "model.diffusion_model.w": ("BF16", (6, 5), bf16_bits(vals * 2).tobytes())})
    write_st(T / "f16.safetensors", {"first_stage_model.w": ("F16", (6, 5), vals.astype(np.float16).tobytes()),
                                     "cond_stage_model.w": ("F16", (6, 5), vals.astype(np.float16).tobytes()),
                                     "model.diffusion_model.w": ("F16", (6, 5), (vals * 2).astype(np.float16).tobytes())})
    t = m.load_tensors(T / "bf.safetensors")
    assert np.array_equal(t["first_stage_model.w"], vals) and str(t["first_stage_model.w"].dtype) == "float32"
    a, b = m.hashes_of_file(T / "bf.safetensors"), m.hashes_of_file(T / "f16.safetensors")
    assert all(a[c]["sha256"] == b[c]["sha256"] for c in ("vae", "clip", "unet"))
    write_st(T / "f8.safetensors", {"first_stage_model.w": ("F8_E4M3", (2,), b"\x00\x00")})
    expect_err(lambda: m.hashes_of_file(T / "f8.safetensors"), "not supported")


def test_onnx_sanitizing_keeps_external_weights_intact():
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        print("   (onnx not installed: test skipped)")
        return
    root = T / "onnx_root"
    (root / "unet").mkdir(parents=True)
    big = np.arange(300_000, dtype=np.float32).reshape(300, 1000)
    g = helper.make_graph([helper.make_node("Reshape", ["X", "shape"], ["Y"], allowzero=1), helper.make_node("Add", ["Y", "W"], ["Z"])], "g",
                          [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1000, 300])], [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [300, 1000])],
                          [numpy_helper.from_array(np.array([300, 1000], dtype=np.int64), "shape"), numpy_helper.from_array(big, "W")])
    onnx.save_model(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(root / "unet/model.onnx"),
                    save_as_external_data=True, all_tensors_to_one_file=True, location="weights.pb", size_threshold=1024)
    ext_before = (root / "unet/weights.pb").read_bytes()
    rep = m.sanitize_onnx(root, True, 14)
    assert rep["unet"] == {"reshape_allowzero_fixed": 1, "opset_capped": (17, 14)}
    mod = onnx.load(str(root / "unet/model.onnx"), load_external_data=False)
    assert [a.i for a in mod.graph.node[0].attribute if a.name == "allowzero"] == [0] and mod.opset_import[0].version == 14
    assert (root / "unet/weights.pb").read_bytes() == ext_before
    full = onnx.load(str(root / "unet/model.onnx"))
    assert np.array_equal([numpy_helper.to_array(x) for x in full.graph.initializer if x.name == "W"][0], big)
    assert m.sanitize_onnx(root, True, 14)["unet"]["reshape_allowzero_fixed"] == 0   # idempotent


def test_full_pipeline_zip_and_onnx_wrapper():
    c = cfg_file("A", "models/A.safetensors", [{"path": str(T / "models/lora1.safetensors"), "unet": 0.7, "text_encoder": 0.0}])
    r = cli("run", c)
    assert "DONE" in r.stdout
    z = zipfile.ZipFile(T / "work/A/dist/A_qnn2.28_min.zip")
    names = [i.filename for i in z.infolist()]
    assert sorted(names) == sorted(f"output_512/qnn_models_min/{f}" for f in ("clip_v2.mnn", "pos_emb.bin", "token_emb.bin", "tokenizer.json", "vae_encoder.bin", "vae_decoder.bin", "unet.bin")), names
    assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    assert json.loads((T / "work/A/common/onnx/export_kwargs.json").read_text()) == {"opset_version": 14}
    man = json.loads((T / "work/A/common/manifest.json").read_text())
    assert man["calibration"]["unet"]["samples"] == 100 and max(man["calibration"]["unet"]["timestep_histogram_10_bins"]) - min(man["calibration"]["unet"]["timestep_histogram_10_bins"]) <= 4
    r2 = cli("run", c)
    assert "starting" not in r2.stdout and "DONE" in r2.stdout, r2.stdout


def test_vae_and_unet_cache_and_invalidation():
    cli("run", cfg_file("A0", "models/A.safetensors", cache="x"))
    r = cli("run", cfg_file("B", "models/B.safetensors", cache="x"))                  # same VAE -> cache; new UNet
    assert r.stdout.count("CACHE") == 2 and "qnn/unet: quantization] starting" in r.stdout, r.stdout
    r = cli("run", cfg_file("C", "models/C.safetensors", cache="x"))                  # same UNet+CLIP -> UNet from cache; new VAE
    assert "[qnn/unet] CACHE" in r.stdout and "qnn/vae_encoder: quantization] starting" in r.stdout, r.stdout
    c = yaml.safe_load(open(T / "A0.yaml"))
    c.update(name="A0n50")
    c["calibration"]["unet_samples"] = 50
    yaml.safe_dump(c, open(T / "A0n50.yaml", "w"), sort_keys=False)
    cli("run", T / "A0n50.yaml")
    assert len((T / "work/A0n50/backends/qnn-min/input_list_unet.txt").read_text().splitlines()) == 50


def test_keys_do_not_change_with_tuning_options():
    base = yaml.safe_load(open(cfg_file("K1", "models/A.safetensors")))
    keys = []
    for tweak in ({}, {"threads": 6}, {"flush_denormal": True, "channels_last": True}):
        c = json.loads(json.dumps(base))
        c["name"] = "K1"
        c["generation"].update(tweak)
        yaml.safe_dump(c, open(T / "K1t.yaml", "w"), sort_keys=False)
        cfg = m.load_config(T / "K1t.yaml")
        ctx = m.Ctx(cfg)
        m.compute_keys(ctx)
        if not ctx.hashes:
            m.stage_merge(ctx)
        keys.append((ctx.keys["gen"], m.QnnBackend(ctx).comp_key("unet"), m.QnnBackend(ctx).comp_key("vae_decoder")))
    assert keys[0] == keys[1] == keys[2], "threads/flush_denormal/channels_last must not invalidate keys (hours of work)"


SLEEP_TAG = "40.777"   # unique duration: only this test's 'sleep' processes count (pgrep -x caught the system's)

def _sleepers():
    return subprocess.run(["pgrep", "-f", f"^sleep {SLEEP_TAG}$"], capture_output=True, text=True).stdout.split()

def test_interrupt_and_resume():
    if shutil.which("pgrep") is None:
        print("   (pgrep missing: test skipped)")
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        name = "R" + sig.name
        c = cfg_file(name, "models/A.safetensors", cache=name)
        env = dict(ENV, FAKE_SLEEP_UNET=SLEEP_TAG)
        log = open(T / f"{name}.log", "w")
        p = subprocess.Popen([sys.executable, str(SCRIPT), "run", c], env=env, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 40 and "qnn/unet: quantization] starting" not in (T / f"{name}.log").read_text():
            time.sleep(0.3)
        time.sleep(1.5)
        assert _sleepers(), "the fake converter did not start"
        p.send_signal(sig)
        assert p.wait(timeout=40) == 130
        for _ in range(20):                      # up to 5 s for the whole group to die
            if not _sleepers():
                break
            time.sleep(0.25)
        left = _sleepers()
        assert not left, "child process was orphaned:\n" + subprocess.run(
            ["ps", "-o", "pid,ppid,pgid,etimes,args", "-p", ",".join(left)],
            capture_output=True, text=True).stdout
        st = cli("status", c).stdout
        assert "qnn/unet/quantize" in st and "interrupted" in st and "vae_decoder  " in st
        r = cli("run", c)                                                              # resumes without the sleep
        assert "[qnn/vae_decoder] already complete" in r.stdout and "qnn/unet: quantization] starting" in r.stdout and "DONE" in r.stdout


def test_tool_failure_message_and_state():
    c = cfg_file("F1", "models/A.safetensors", cache="F1")
    conv = T / "sdk/fakebin/qnn-onnx-converter"
    good = conv.read_text()
    conv.write_text("#!/usr/bin/env bash\necho 'MODEL_GRAPH_ERROR Graph Compose failure (simulated)' >&2\nexit 14\n")
    try:
        r = cli("run", c, check=False)
    finally:
        conv.write_text(good)
    assert r.returncode == 2 and "rc=14" in r.stderr and "Graph Compose failure" in r.stderr, r.stderr
    assert "failed" in cli("status", c).stdout


def test_pack_unpack_without_checkpoint():
    cli("run", cfg_file("P1", "models/A.safetensors", cache="P"), "--until", "onnx")
    tar = T / "P1_common.tar"
    cli("pack", T / "P1.yaml", tar)
    c = yaml.safe_load(open(T / "P1.yaml"))
    c.update(name="P2", workdir=str(T / "work_m2"), cache_dir=str(T / "cache_m2"), checkpoint="/does/not/exist/A.safetensors")
    c["generation"]["import_dir"] = "/does/not/exist/imp"
    yaml.safe_dump(c, open(T / "P2.yaml", "w"), sort_keys=False)
    cli("unpack", T / "P2.yaml", tar)
    r = cli("run", T / "P2.yaml")
    assert "DONE" in r.stdout and "LoRA merge" not in r.stdout.replace("already complete", ""), r.stdout
    assert (T / "work_m2/P2/dist/P2_qnn2.28_min.zip").exists()


def test_config_validation():
    base = yaml.safe_load(open(cfg_file("V1", "models/A.safetensors")))
    cases = {"without clip_skip": (lambda c: c.pop("clip_skip"), "clip_skip"),
             "invalid steps": (lambda c: c["generation"].update(steps={"mode": "cycle", "base": 5, "cycle": 9}), "steps"),
             "cfg zero": (lambda c: c["generation"].update(cfg=[0]), "cfg"),
             "name with space": (lambda c: c.update(name="a b"), "name"),
             "selection": (lambda c: c["calibration"].update(selection="x"), "selection"),
             "preset": (lambda c: c["generation"].update(preset="does_not_exist"), "preset"),
             "without prompts": (lambda c: c["generation"].update(preset=None, prompts=[]), "no prompts"),
             "opset": (lambda c: c.update(onnx={"opset": 3}), "onnx.opset")}
    for label, (mut, frag) in cases.items():
        c = json.loads(json.dumps(base))
        mut(c)
        yaml.safe_dump(c, open(T / "bad.yaml", "w"), sort_keys=False)
        r = cli("plan", T / "bad.yaml", check=False)
        assert r.returncode == 2 and frag in r.stderr, (label, r.stderr)


def test_corrupt_onnx_fails_early_and_recovers():
    c = cfg_file("OX", "models/A.safetensors", cache="OX")
    cli("run", c, "--until", "onnx")
    unet = T / "work/OX/common/onnx/unet/model.onnx"
    good = unet.read_bytes()
    unet.write_bytes(good[: len(good) // 2])                                           # truncated
    r = cli("run", c, check=False)
    assert r.returncode == 2 and "invalid ONNX" in r.stderr and "quantization] starting" not in r.stdout, (r.stdout, r.stderr)
    chk = cli("check-onnx", c, check=False)
    assert chk.returncode == 1 and "[FAIL] unet" in chk.stdout, chk.stdout
    cli("clean", c, "--stage", "onnx")
    assert "DONE" in cli("run", c).stdout


def test_onnx_report_missing_or_truncated_external_weights():
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("   (onnx not installed: test skipped)")
        return
    from onnx import TensorProto, helper, numpy_helper
    root = T / "onnx_ext"
    (root / "unet").mkdir(parents=True)
    big = np.arange(300_000, dtype=np.float32).reshape(300, 1000)
    g = helper.make_graph([helper.make_node("Add", ["X", "W"], ["Z"])], "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [300, 1000])],
                          [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [300, 1000])], [numpy_helper.from_array(big, "W")])
    onnx.save_model(helper.make_model(g, opset_imports=[helper.make_opsetid("", 14)]), str(root / "unet/model.onnx"),
                    save_as_external_data=True, all_tensors_to_one_file=True, location="weights.pb", size_threshold=1024)
    assert m.onnx_report(root / "unet/model.onnx")["problems"] == []
    w = root / "unet/weights.pb"
    data = w.read_bytes()
    w.write_bytes(data[:1000])
    assert any("truncated" in x for x in m.onnx_report(root / "unet/model.onnx")["problems"])
    w.unlink()
    assert any("external weights file" in x for x in m.onnx_report(root / "unet/model.onnx")["problems"])
    (root / "unet/model.onnx").write_bytes(b"")
    assert m.onnx_report(root / "unet/model.onnx")["problems"] == ["empty file"]
    expect_err(lambda: m.validate_onnx_dir(root), "invalid ONNX")


def test_cache_add_adopts_precompiled_vae():
    # converts a source model (own cache) and adopts its VAEs into a new cache
    cli("run", cfg_file("CAsrc", "models/A.safetensors", cache="CAsrc"))
    out = T / "work/CAsrc/backends/qnn-min/output_512/qnn_models_min"
    c = cfg_file("CA", "models/A.safetensors", cache="CA")
    cli("run", c, "--until", "onnx")
    for comp in ("vae_encoder", "vae_decoder"):
        cli("cache-add", c, "--component", comp, "--bin", out / f"{comp}.bin")
    r = cli("run", c)
    assert "[qnn/vae_encoder] CACHE" in r.stdout and "[qnn/vae_decoder] CACHE" in r.stdout and "qnn/unet: quantization] starting" in r.stdout, r.stdout


def test_mediatek_backend_fails_explicitly():
    r = cli("run", cfg_file("MT", "models/A.safetensors", cache="MT", backend={"name": "mediatek"}), check=False)
    assert r.returncode == 3 and "not implemented" in r.stderr


def test_vae_encoder_onnx_fix_pad_and_chunk():
    """Dynamic Pad + chunk with computed limits (like the torch 2.8 VAE encoder) -> Pad folded into the Conv and one Split; same numbers."""
    import onnx
    from onnx import TensorProto as TP, helper as h, numpy_helper as nh
    from onnx.reference import ReferenceEvaluator

    def c(n, a):
        return h.make_node("Constant", [], [n], value=nh.from_array(np.array(a), n + "_v"), name=n)
    r = np.random.default_rng(5)
    nodes = [c("pad_c", np.array([0, 1, 0, 1], np.int64)), c("two", np.array(2, np.int64)), c("m1_2", np.array([-1, 2], np.int64)),
             c("m1", np.array([-1], np.int64)), c("one", np.array([1], np.int64)), c("zf", np.array(0.0, np.float32)),
             c("st", np.array([-1], np.int64)), c("en", np.array([-2 ** 63], np.int64)), c("ax", np.array([0], np.int64)),
             c("sp", np.array([-1], np.int64)), c("zero", np.array([0], np.int64)), c("axis1", np.array([1], np.int64)),
             c("idx", np.array(1, np.int64)), c("two1", np.array([2], np.int64)),
             h.make_node("Shape", ["z"], ["s0"], name="/Shape"), h.make_node("Size", ["s0"], ["rk"], name="/Size"),
             h.make_node("Size", ["pad_c"], ["pl"], name="/Size_1"), h.make_node("Mul", ["rk", "two"], ["r2"], name="/Mul"),
             h.make_node("Sub", ["r2", "pl"], ["ext"], name="/Sub"), h.make_node("Reshape", ["ext", "one"], ["ext1"], name="/Reshape_e"),
             h.make_node("ConstantOfShape", ["ext1"], ["zs"], value=nh.from_array(np.array([0], np.int64)), name="/COS"),
             h.make_node("Cast", ["pad_c"], ["pcast"], to=TP.INT64, name="/down/Cast"),
             h.make_node("Concat", ["pcast", "zs"], ["cat"], axis=0, name="/Concat"),
             h.make_node("Reshape", ["cat", "m1_2"], ["r1"], name="/Reshape"),
             h.make_node("Slice", ["r1", "st", "en", "ax", "sp"], ["fl"], name="/down/Slice"),
             h.make_node("Transpose", ["fl"], ["tr"], perm=[1, 0], name="/Transpose"),
             h.make_node("Reshape", ["tr", "m1"], ["r3"], name="/Reshape_1"), h.make_node("Cast", ["r3"], ["pads"], to=TP.INT64, name="/Cast_1"),
             h.make_node("Pad", ["z", "pads", "zf"], ["zp"], mode="constant", name="/down/Pad"),
             h.make_node("Conv", ["zp", "dw"], ["d"], kernel_shape=[3, 3], strides=[2, 2], pads=[0, 0, 0, 0], name="/down/conv/Conv"),
             h.make_node("Conv", ["d", "qW", "qB"], ["qc"], kernel_shape=[1, 1], name="/quant_conv/Conv"),
             h.make_node("Shape", ["qc"], ["shp"], name="/Shape_q"), h.make_node("Gather", ["shp", "idx"], ["ch"], axis=0, name="/Gather"),
             h.make_node("Unsqueeze", ["ch", "zero"], ["ch1"], name="/Unsq"), h.make_node("Div", ["ch1", "two1"], ["half"], name="/Div"),
             h.make_node("Mul", ["half", "two1"], ["full"], name="/Mul_1"),
             h.make_node("Slice", ["qc", "zero", "half", "axis1"], ["mean"], name="/Slice"),
             h.make_node("Slice", ["qc", "half", "full", "axis1"], ["lv"], name="/Slice_1")]
    inits = [nh.from_array(r.standard_normal((8, 8, 3, 3)).astype("float32"), "dw"), nh.from_array(r.standard_normal((8, 8, 1, 1)).astype("float32"), "qW"),
             nh.from_array(r.standard_normal(8).astype("float32"), "qB")]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("z", TP.FLOAT, [1, 8, 8, 8])],
                     [h.make_tensor_value_info("mean", TP.FLOAT, [1, 4, 4, 4]), h.make_tensor_value_info("lv", TP.FLOAT, [1, 4, 4, 4])], inits)
    src, dst = T / "vaeenc_src.onnx", T / "vaeenc_fixed.onnx"
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 14)], ir_version=8), str(src))
    st = m.fix_vae_encoder_onnx(src, dst)
    assert st == {"pads": 1, "slices": 2, "chunks": 1}, st
    ops = [n.op_type for n in onnx.load(str(dst)).graph.node if n.op_type != "Constant"]
    assert ops == ["Conv", "Conv", "Split"], ops                                        # no Pad, no Slice, no limit computations
    z = (r.standard_normal((1, 8, 8, 8)) * 3).astype("float32")
    a = ReferenceEvaluator(str(src)).run(None, {"z": z})
    b = ReferenceEvaluator(str(dst)).run(None, {"z": z})
    assert all(np.allclose(p, q, atol=1e-5) for p, q in zip(a, b)), "the adjustment changed the numbers"
    # graph without problematic Pad/Slice: nothing to do and no file is written
    g2 = h.make_graph([h.make_node("Relu", ["x"], ["y"], name="/Relu")], "g2", [h.make_tensor_value_info("x", TP.FLOAT, [1, 2])],
                      [h.make_tensor_value_info("y", TP.FLOAT, [1, 2])])
    src2, dst2 = T / "vaeenc_src2.onnx", T / "vaeenc_fixed2.onnx"
    onnx.save(h.make_model(g2, opset_imports=[h.make_opsetid("", 14)], ir_version=8), str(src2))
    assert m.fix_vae_encoder_onnx(src2, dst2) == {"pads": 0, "slices": 0, "chunks": 0} and not dst2.exists()


def test_preflight_packages_oomd_and_resources():
    from importlib import metadata as md

    def gv(d):
        def f(n):
            if n in d:
                return d[n]
            raise md.PackageNotFoundError(n)
        return f
    good = dict(m.PINNED_PACKAGES, torch="2.5.1+cpu", Pillow="12.3.0", PyYAML="5.4.1")
    assert all(lv == "OK" for lv, _ in m.check_packages(True, gv(good))[1:])
    bad = m.check_packages(True, gv(dict(good, diffusers="0.41.0")))
    assert any(lv == "FAIL" and "diffusers" in t for lv, t in bad)
    warn = m.check_packages(False, gv(dict(good, diffusers="0.41.0")))
    assert any(lv == "WARN" and "diffusers" in t for lv, t in warn) and not any(lv == "FAIL" for lv, _ in warn)
    assert any(lv == "FAIL" and "numpy" in t for lv, t in m.check_packages(True, gv({k: v for k, v in good.items() if k != "numpy"})))
    q = m.check_oomd
    assert q("require", lambda: ("masked", "inactive"))[0][0] == "OK"
    assert q("require", lambda: ("enabled", "active"))[0][0] == "FAIL"
    assert q("warn", lambda: ("enabled", "active"))[0][0] == "WARN"
    assert q("require", lambda: ("disabled", "inactive"))[0][0] == "FAIL"
    assert q("require", lambda: ("not-found", "inactive"))[0][0] == "OK" and q("require", lambda: None)[0][0] == "OK"
    assert q("off", lambda: ("enabled", "active")) == []
    cfg = {"name": "x", "workdir": str(T / "w_pf"), "cache_dir": str(T / "cache_main"), "preflight": dict(m.DEFAULTS["preflight"])}
    mi = {"MemTotal": 11 * 1048576, "SwapTotal": 13 * 1048576}
    R = m.check_resources
    assert all(lv == "OK" for lv, _ in R(cfg, mi, lambda p: 100.0, 0.0))
    assert any(lv == "FAIL" and "RAM" in t for lv, t in R(cfg, {"MemTotal": 4 * 1048576, "SwapTotal": 2 * 1048576}, lambda p: 100.0, 0.0))
    assert any(lv == "FAIL" and "disk" in t for lv, t in R(cfg, mi, lambda p: 5.0, 0.0))
    assert all(lv == "OK" for lv, _ in R(cfg, mi, lambda p: 29.0, 13.0))      # resuming: discounts what the model already uses
    assert any(lv == "FAIL" for lv, _ in R(cfg, mi, lambda p: 12.0, 13.0))


def test_disk_guard_stops_the_step_cleanly():
    old = os.environ.get("SD15CONV_POLL_S")
    os.environ["SD15CONV_POLL_S"] = "0.5"
    try:
        cfg = m.deep_merge(m.DEFAULTS, {"name": "guard", "workdir": str(T / "w_guard"), "cache_dir": str(T / "cache_main"),
                                        "preflight": {"disk_stop_gb": 1e9}})
        ctx = m.Ctx(cfg)
        t0 = time.time()
        expect_err(lambda: m.run_cmd(ctx, "guard_test", ["sleep", "60"], cwd=T, heartbeat=600), "disk almost full")
        assert time.time() - t0 < 15
        s = m.sys_status(T)
        assert "RAM" in s and "disk free" in s
    finally:
        if old is None:
            os.environ.pop("SD15CONV_POLL_S", None)
        else:
            os.environ["SD15CONV_POLL_S"] = old


def main():
    sel = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    setup_world()
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and sel in n]
    order = ["test_mapping", "test_lora_merge", "test_bf16", "test_onnx_sanitizing", "test_full_pipeline", "test_vae_and_unet_cache", "test_keys", "test_interrupt",
             "test_tool_failure", "test_corrupt_onnx", "test_onnx_report", "test_cache_add", "test_pack", "test_config_validation", "test_mediatek", "test_vae_encoder_onnx_fix"]
    tests.sort(key=lambda t: next((i for i, o in enumerate(order) if t[0].startswith(o)), 99))
    ok = 0
    for name, fn in tests:
        try:
            t0 = time.time()
            fn()
            print(f"[ok]    {name} ({time.time() - t0:.1f}s)")
            ok += 1
        except Exception:
            print(f"[FAIL]  {name}")
            traceback.print_exc()
    print(f"\n{ok}/{len(tests)} tests OK  (temp dir: {T})")
    if ok == len(tests):
        shutil.rmtree(T, ignore_errors=True)
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
