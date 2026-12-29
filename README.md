# AeroTFC

**Multilevel Entropy Coding of Sparse Shallow Features for Low-Bitrate Aerial Object Detection**

[中文使用说明](README.zh-CN.md) · [Pretrained models](https://github.com/jkersmith/AeroTFC/releases/tag/v1.0.0) · [AGPL-3.0](LICENSE)

AeroTFC sends quantized shallow features to a remote detector. The sender uses a 128-bit channel mask and three conditional rANS streams for block activity, positions within active blocks, and nonzero values. The receiver recovers the quantized tensor exactly. It can reuse the same file for four-class detection, an optional van/bus head, or a coarse visual preview. The preview does not reproduce the original RGB image exactly.

## Quick start

Linux x86-64, Bash, Git, and Python 3.12 with venv. The first installation and model download require internet access. No dataset is required for the self-test.

```bash
git clone https://github.com/jkersmith/AeroTFC.git
cd AeroTFC
./setup.sh cpu
python3 fetch_models.py inference
./run.sh selftest
```

For an NVIDIA GPU with a CUDA 13.0 compatible driver, use `./setup.sh cu130` instead of the CPU setup. For an existing compatible environment, set `AEROTFC_PYTHON` to its Python executable. [VERSIONS.json](VERSIONS.json) records the reference offline Linux environment. The installer pins the main dependencies, including PyTorch 2.10.0 and Ultralytics 8.4.98. Transitive dependencies may vary.

### Send and receive

```bash
./run.sh encode /path/to/photo.jpg out/frame.seb
./run.sh decode out/frame.seb out/boxes.json
./run.sh decode out/frame.seb out/extended.json --extra --preview out/preview.png
```

The receiver needs only the file and the matching preinstalled assets. The default SEB1 profile uses static channel scales and 4×4 blocks. Pass `--q 12` to the encoder to change quantization, or `--device cuda` to either endpoint for GPU processing. Complete-file bpp includes headers and framing. Repeated encodes use distinct session IDs.

Predictions use pixel coordinates `[left, top, width, height]`. Project category IDs are 1 person, 3 car, 4 motorcycle, and 6 truck. The extra head adds 5 van and 9 bus. Use new output paths for each invocation.

### Training and calibration

Start with the GPU environment. Download the full training bundle once.

```bash
python3 fetch_models.py all
./run.sh check-train --init E21
./run.sh train --init E21 --data /data/train --output runs/base --epochs 1
./run.sh export runs/base/latest.pth /data/calibration/images runs/custom --device cuda
./run.sh selftest --profile runs/custom/profile.json
./run.sh evaluate --data /data/eval --output runs/eval --profile runs/custom/profile.json --device cuda
```

Use separate training, calibration, and evaluation sequences. Training and evaluation expect VisDrone DET directories with `images/` and `annotations/` containing matching stems. Calibration reads an image directory directly. Supply your own authorized data. This repository contains no dataset, labels, split lists, or evaluation samples.

Training continues from saved states. E21 is the joint-stage boundary and E28 is the selected base model. The original training objective uses the CTB6 rate surrogate. Export fits the deployment scales and probability tables after training. Use the exported profile at both endpoints.

- `train --stage joint` continues joint training. `train --resume` resumes a saved run.
- `train-preview` and `train-extra` train the optional receiver heads with the paper encoder frozen.
- `evaluate` reports complete-file bpp, macro AP, and ground-truth-weighted AP on your own data.
- See the [detailed Chinese guide](README.zh-CN.md) and `./run.sh <command> --help` for flags and examples.

### Model integrity and licensing

[models.json](models.json) pins release filenames, sizes, and SHA-256 hashes. Run `python3 fetch_models.py all --verify-only` for an offline check. The public reference detector retains its original tensors with local path and evaluation metadata removed. Some assets serialize full PyTorch objects. Only load trusted files.

The project source and accompanying AeroTFC models are distributed under [GNU AGPL v3.0](LICENSE). The detector uses [Ultralytics](https://github.com/ultralytics/ultralytics). Third-party packages and datasets remain subject to their own terms.
