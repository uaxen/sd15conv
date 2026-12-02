---
license: apache-2.0
tags:
  - stable-diffusion
  - stable-diffusion-1-5
  - qualcomm
  - qnn
  - npu
  - local-dream
  - model-conversion
---

# sd15conv

Converts **Stable Diffusion 1.5** checkpoints (`.safetensors`) into models for the **Qualcomm NPU (QNN 2.28, tier `min`)**, in the
format used by [Local Dream](https://github.com/xororz/local-dream) — **in phases, interruptible and resumable**, reusing compiled
components (VAE/UNet) between models. Implemented backend: QNN 2.28 `min`. MediaTek: interface only (not implemented).

> This repository **does not include or redistribute** the QNN SDK, the Local Dream toolkit, MNN or any checkpoints.
> See [Licenses and notices](#licenses-and-notices).

## Tested environment

| | |
|---|---|
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-149-generic, x86_64 |
| Python | 3.10.12 (`/usr/bin/python3`, the same one for the script and for the SDK's `qnn-onnx-converter`) |
| Machine | VM with 8 CPUs, 11 GiB RAM, 13 GiB swap (2 + 12 GiB), 126 GB disk |
| QNN SDK | QAIRT 2.28.0.241029 in `/opt/qcom/aistack/qairt/2.28.0.241029` |
| Packages | `torch 2.5.1`, `diffusers 0.32.2`, `transformers 4.48.3`, `onnx 1.16.2`, `protobuf 4.25.9`, `numpy 2.2.6`, … (see `requirements-sd15conv.txt`) |

With this environment, SD1.5 models were converted end to end and tested on a phone (txt2img and img2img).
Other environments may work but were not tested: by default the script **refuses** different package versions
(`preflight.packages: strict`; use `warn` at your own risk).

### Resources

- **RAM + swap ≥ 20 GiB** (tested with 11 + 13). UNet quantization uses swap.
- **Disk: ≥ 30 GiB free** for a full conversion. When resuming, the preflight discounts what the model already uses.
- Times observed on the test VM (order of magnitude, 400 calibration samples): VAE encoder ≈ 1 h, VAE decoder ≈ 2.5 h.
  The UNet is the heaviest step (its time was not recorded) and its quantization is ~proportional to `calibration.unet_samples`.

## Install

1. **Prepare the system** (once; the `mask` persists across reboots):
   ```bash
   chmod +x prepare.sh && ./prepare.sh
   ```
   It masks `systemd-oomd`, which can kill the converter when RAM/swap gets tight.
2. **Packages** (tested versions):
   ```bash
   python3 -m pip install -r requirements-sd15conv.txt                                # direct versions
   python3 -m pip install -r requirements-sd15conv.txt -c constraints-sd15conv.txt    # optional: also reproduces the indirect dependencies
   ```
   On machines without a GPU you can install the CPU build of PyTorch first (it avoids the NVIDIA libraries):
   `python3 -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`.
   The preflight accepts `2.5.1+cpu`; that variant was not tested with the script (the Local Dream toolkit uses it).
3. **QNN SDK 2.28.0.241029**: download it from Qualcomm after accepting their license agreement (this project cannot redistribute it)
   and install it, e.g., in `/opt/qcom/aistack/qairt/2.28.0.241029`. Check the license in `LICENSE.pdf` at the root of the SDK.
4. **Local Dream toolkit** (`export_onnx.py`, `redefined_modules/`, `MNNConvert`, `tokenizer.json`, `htp_*.json`): get it following the
   conversion guide linked from the Local Dream README. It is not included here.
5. Copy `sd15conv.py`, `presets.yaml` and (optionally) `selftest.py` into the same folder, e.g. the `toolkit_dir`.
6. Run `python3 sd15conv.py doctor config.yaml --deep` and `python3 selftest.py` (the latter needs neither torch nor the SDK).
7. Copy `config.example.yaml` to `<model>.yaml` and edit it (`name`, `checkpoint`, **`clip_skip`**, LoRAs, prompts…).
   `clip_skip` is required and must match the model's training.

## Usage

```
python3 sd15conv.py plan   model.yaml          # what it will do (images, steps, samples)
python3 sd15conv.py run    model.yaml          # runs/resumes (Ctrl+C is safe; repeat the same command)
python3 sd15conv.py run    model.yaml --until onnx     # only the COMMON part (serves any backend)
python3 sd15conv.py status model.yaml          # phases, times, RSS, swap and disk per tool
python3 sd15conv.py doctor model.yaml [--deep] # packages, prepare.sh, RAM/swap/disk, toolkit and SDK
python3 sd15conv.py pins                       # pinned versions (= requirements-sd15conv.txt)
python3 sd15conv.py check-onnx model.yaml [--sdk]   # are the ONNX files OK? (--sdk reads them in the SDK environment)
python3 sd15conv.py cache-add model.yaml --component vae_encoder --bin <file.bin>   # adopts an already compiled VAE
python3 sd15conv.py compare A.safetensors B.safetensors # same VAE/CLIP/UNet? (reuse)
python3 sd15conv.py pack|unpack ...            # moves the common part to another machine (e.g. GPU -> x86 VM)
python3 sd15conv.py --version
```

Several models, one after another (survives closing the terminal; to resume, repeat the same command):
```bash
nohup sh -c 'for c in a.yaml b.yaml; do python3 sd15conv.py run "$c" || echo "FAILED $c"; done' > batch.log 2>&1 &
```
Do not run conversions in parallel on the same machine: UNet quantization uses a lot of memory.

### Checks before starting (preflight)

`run` checks, in seconds and **before starting any phase**, and fails with the complete list of what is wrong:

- `prepare.sh` was run (`systemd-oomd` masked and inactive);
- Python and packages at the tested versions (`PINNED_PACKAGES` in `sd15conv.py`, equal to `requirements-sd15conv.txt`);
- enough RAM + swap and disk space (limits in the `preflight:` section of the YAML);
- toolkit and SDK present and usable (when the `backend` phase is going to run).

To skip it: `preflight.check: false`, `run --skip-preflight` or `SD15CONV_PREFLIGHT=off`.

### Monitoring and disk protection

Every 2 minutes (`backend.qnn.heartbeat_s: 120`) the screen shows, for each long step, the **RAM and swap used** and the **free disk**:

```
... qnn_unet_quantize: running for 2m00s | RAM 9.8/11.2 GiB | swap 1.3/13.0 GiB | disk free 28.4 GiB
```

Each step also writes `logs/<step>.mem.csv` (available memory, swap, free disk, page swaps).
If the free disk drops below `preflight.disk_stop_gb` (2 GiB), the step is **stopped cleanly** with a message, instead of the disk
filling up in the middle of it: free some space and repeat the same command.

## Phases (each with a content key; only what changed is redone)

`merge` (LoRA + hashes) → `gen` (calibration, 1 checkpoint per image) → `calibset` (neutral .npy) → `onnx` →
`backend` (clip, vae_encoder, vae_decoder, unet; each one: quantize → lib → HTP binary; zip).
The common part (`common/`) does not depend on the backend. UNet quantization (hours) is a single process: it cannot resume in the middle.

After a crash (e.g. full disk), repeat the same command: completed steps are skipped and what was in progress starts again.
If you suspect a truncated `.bin`, delete only that `.bin` (in `backends/qnn-min/output_512/qnn_models_min/`) and repeat the command.

## Reuse (`cache_dir`)

A compiled VAE is reused if the **VAE weights** are the same (`reuse.vae: donor`); the UNet if UNet + CLIP + generation + selection
+ options are the same (`reuse.unet: exact`). Changing the number of samples or the prompts invalidates the UNet cache.
Changing `threads`/`flush_denormal`/`channels_last` does **not** invalidate anything.

## ONNX compatibility with QNN 2.28 (fixed by the script)

Recent `torch.onnx.export` produces constructs that QNN 2.28 refuses. The script fixes them without changing the mathematical results:
`Reshape allowzero`/opset > 14, the `Slice` in `time_proj`, the GEGLU `chunk` in the UNet and the `Pad`/`chunk` of the VAE encoder. Before
quantizing it checks that no `Slice` with computed limits remains and aborts early if one does (`backend.qnn.strict_slices`). It also fails in seconds
if the checkpoint is not SD1.x (4-channel UNet, cross-attention 768).

## Known limits

- SD1.5 only, 512×512, QNN 2.28 tier `min`. It does not support SD2.x, SDXL or inpainting (the script rejects them early).
- LoRA: kohya only (diffusers or LDM names) with/without alpha; LoHa/LoKr/OFT/DoRA raise an error. The merge was validated only with synthetic data.
- bf16 checkpoints are read without torch (converted to fp32 in the merge). F8 is not supported.
- `cap_opset` only relabels the opset; if the export has operators from newer opsets, QNN may reject it.
- Changing `VERSION` or the export wrapper in `sd15conv.py` in the middle of a conversion redoes the ONNX (the keys change).
- Times and memory use depend heavily on the machine (see [Resources](#resources)).

## Licenses and notices

- **This project** (`sd15conv.py`, `selftest.py`, configuration files and helper scripts): Apache-2.0 (see `LICENSE` and `NOTICE`).
  It includes UNet name tables derived from `diffusers` (Apache-2.0).
- **Not included, with their own licenses** — read them before using or redistributing:
  - *QNN/QAIRT SDK* (Qualcomm): proprietary; the download requires accepting Qualcomm's license agreement (`LICENSE.pdf` in the SDK).
  - *Local Dream toolkit*: the Local Dream repository is under **CC BY-NC 4.0 (non-commercial use)**. The license of the conversion
    toolkit itself was not confirmed; check it with the author before redistributing it or using the flow commercially.
  - *MNN* (Alibaba): Apache-2.0.
- **Checkpoints and converted models**: a converted model is derived from the original checkpoint and is subject to its license
  (e.g. CreativeML Open RAIL-M for Stable Diffusion 1.x, or the model author's license on CivitAI). Check it before publishing.
- This text is not legal advice.
